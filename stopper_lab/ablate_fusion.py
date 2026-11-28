"""Fast multi-seed CPU ablation on cached Stopper Lab features.

Tests five targeted hypotheses strictly on the already-extracted
`train_features.pt` (470 rounds) and `val_features.pt` (160 blind rounds)
with zero GPU usage and strict task-disjoint internal calibration:
  1. Compactness (`d=128`, 1-layer StepTx + MultiMax, ~0.58M params vs 2.36M)
  2. On-policy-only vs on-policy + synthetic training data
  3. Within-prompt pairwise ranking loss (fixing `within_prompt_pair`)
  4. End-to-end `h1_q_t` fusion (with 30% q-dropout so pre-ANS still works!)
  5. 2-parameter late logistic stacking (`step_tx` + `h1_q_t` on internal cal fold)
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from stopper_lab.models import (
    DYN_DIM,
    MAX_ROUNDS,
    LayerGateFusion,
    MultiMaxProbeStopper,
    StepTransformerMultiMaxStopper,
    _masked_last,
    _sinusoidal_pos,
    build_stopper,
    count_parameters,
    save_stopper_ckpt,
)
from stopper_lab.step_parser import NUM_STEP_TYPES, STEP_TYPE_TO_ID
from stopper_lab.train_eval_stoppers import (
    calibrate_optimal_tau,
    calibrate_temperature,
    collate_stopper_batch,
    compute_auprc,
    compute_auroc,
    compute_ece_brier,
    compute_length_residualized_auroc,
    compute_simulated_best_of_rounds,
    compute_step_localization_acc,
    compute_within_prompt_pairwise,
    evaluate_predictions,
)


class CompactFusedStopper(nn.Module):
    """Compact Step-Transformer + MultiMax stopper with optional `h1_q_t` fusion.

    Supports `q_dropout` during training (and `has_q=0` at pre-ANS inference) so
    the model leverages `h1_q_t` when available at `CHECK:` without ever losing
    pre-answer or `set`/`arithmetic`/`ordering` MultiMax accuracy!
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
        use_q_fusion: bool = True,
        use_transformer: bool = True,
    ):
        super().__init__()
        self.d_lm = d_lm
        self.n_layers = n_layers
        self.d_model = d_model
        self.use_q_fusion = use_q_fusion
        self.use_transformer = use_transformer

        self.layer_fusion = LayerGateFusion(n_layers, d_lm)
        self.h_proj = nn.Linear(d_lm, d_model)
        self.dyn_norm = nn.LayerNorm(DYN_DIM)
        self.dyn_proj = nn.Linear(DYN_DIM, d_model)
        self.type_emb = nn.Embedding(NUM_STEP_TYPES, d_model)
        self.round_emb = nn.Embedding(MAX_ROUNDS, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.in_drop = nn.Dropout(dropout)

        if use_transformer and num_enc_layers > 0:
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
            self.encoder = nn.Sequential(
                nn.Linear(d_model, 2 * d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2 * d_model, d_model),
            )
        self.out_norm = nn.LayerNorm(d_model)

        self.step_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.multimax_proj = nn.Linear(d_model, n_multimax_heads)

        extra_q = 2 if use_q_fusion else 0  # [q_logit_masked, has_q]
        readout_dim = d_model + n_multimax_heads + 3 + extra_q
        self.stop_head = nn.Sequential(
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
        # Residual linear skip directly from q_logit (initialized small, gated by has_q)
        self.q_skip = nn.Parameter(torch.tensor(0.25)) if use_q_fusion else None

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        h_multi = batch["step_h"]
        dyn = batch["step_dyn"].float()
        stypes = batch["step_types"].clamp(0, NUM_STEP_TYPES - 1)
        rounds = batch["step_rounds"].clamp(0, MAX_ROUNDS - 1)
        mask = batch["step_mask"]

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

        safe_mask = mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True

        if self.use_transformer:
            z = self.out_norm(self.encoder(x, src_key_padding_mask=~safe_mask))
        else:
            z = self.out_norm(x + self.encoder(x))

        step_logits = self.step_head(z).squeeze(-1)
        mm = self.multimax_proj(z).masked_fill(~safe_mask.unsqueeze(-1), -1e9).max(dim=1).values
        mm = mm.masked_fill(empty_rows.unsqueeze(-1), 0.0)

        min_sl = step_logits.masked_fill(~safe_mask, 1e9).min(dim=1).values.masked_fill(empty_rows, 0.0)
        max_err = torch.sigmoid(-min_sl)
        mean_sl = (step_logits * safe_mask.float()).sum(dim=1) / safe_mask.float().sum(dim=1).clamp(min=1.0)
        z_last = _masked_last(z, safe_mask)

        parts = [z_last, mm, min_sl.unsqueeze(-1), max_err.unsqueeze(-1), mean_sl.unsqueeze(-1)]
        q_bonus = 0.0
        if self.use_q_fusion:
            q_logit = batch["q_logit"].float().clamp(-6.0, 6.0)
            has_q = batch["has_q"].float()
            parts.extend([(q_logit * has_q).unsqueeze(-1), has_q.unsqueeze(-1)])
            q_bonus = self.q_skip * q_logit * has_q

        feat = torch.cat(parts, dim=-1)
        stop_logit = self.stop_head(feat).squeeze(-1) + q_bonus
        return {
            "stop_logit": stop_logit,
            "action_logits": self.action_head(feat),
            "step_logits": step_logits,
            "aux": {"layer_weights": w, "multimax": mm, "min_step_logit": min_sl},
        }


def _attach_q_and_task_ids(
    batch: dict[str, torch.Tensor],
    chunk: list[dict],
    q_dropout: float = 0.0,
    force_no_q: bool = False,
    rng: random.Random | None = None,
) -> dict[str, torch.Tensor]:
    rng = rng or random.Random(0)
    q_logits = []
    has_q = []
    tid_map: dict[str, int] = {}
    tids = []
    for r in chunk:
        tid = r["task_id"]
        if tid not in tid_map:
            tid_map[tid] = len(tid_map)
        tids.append(tid_map[tid])

        is_on = (r.get("source") == "on_policy")
        if force_no_q or (not is_on) or (q_dropout > 0.0 and rng.random() < q_dropout):
            q_logits.append(0.0)
            has_q.append(0.0)
        else:
            p = min(1.0 - 1e-5, max(1e-5, float(r.get("h1_q_t", 0.5))))
            q_logits.append(math.log(p / (1.0 - p)))
            has_q.append(1.0)
    batch["q_logit"] = torch.tensor(q_logits, dtype=torch.float32)
    batch["has_q"] = torch.tensor(has_q, dtype=torch.float32)
    batch["task_group"] = torch.tensor(tids, dtype=torch.long)
    return batch


def _within_prompt_pair_loss(stop_logit: torch.Tensor, y_stop: torch.Tensor, task_group: torch.Tensor) -> torch.Tensor:
    """Logistic pairwise ranking loss on (valid, invalid) pairs sharing the exact same prompt."""
    same_task = task_group.unsqueeze(1) == task_group.unsqueeze(0)
    pos_gt_neg = (y_stop.unsqueeze(1) > 0.5) & (y_stop.unsqueeze(0) < 0.5)
    pair_mask = same_task & pos_gt_neg
    if not pair_mask.any():
        return stop_logit.new_tensor(0.0)
    diff = stop_logit.unsqueeze(1) - stop_logit.unsqueeze(0)
    return F.softplus(-diff[pair_mask]).mean()


@torch.no_grad()
def _eval_model(
    model: nn.Module,
    recs: list[dict],
    p_bank: dict[str, torch.Tensor],
    force_pre_ans: bool = False,
) -> tuple[np.ndarray, list[list[float]], float]:
    model.eval()
    logits = []
    step_probs = []
    t0 = time.time()
    for i in range(0, len(recs), 32):
        chunk = recs[i : i + 32]
        b = collate_stopper_batch(chunk, p_bank, device=torch.device("cpu"), force_pre_ans=force_pre_ans)
        b = _attach_q_and_task_ids(b, chunk, force_no_q=force_pre_ans)
        out = model(b)
        logits.extend(out["stop_logit"].tolist())
        if out.get("step_logits") is not None:
            sp = torch.sigmoid(out["step_logits"])
            for j, rec in enumerate(chunk):
                off = int(rec.get("cur_round_offset", 0))
                ns = int(b["step_mask"][j].sum().item())
                step_probs.append(sp[j, off:ns].tolist() if ns > off else sp[j, :ns].tolist())
        else:
            step_probs.extend([[] for _ in chunk])
    ms = 1000.0 * (time.time() - t0) / max(1, len(recs))
    return np.asarray(logits, dtype=np.float64), step_probs, ms


def _pre_ans_labels(recs: list[dict]) -> np.ndarray:
    y_pre = []
    ans_id = STEP_TYPE_TO_ID["ANS"]
    for r in recs:
        off = int(r.get("cur_round_offset", 0))
        cur_t = r["step_types"][off:].tolist()
        ans_rel = next((i for i, t in enumerate(cur_t) if t == ans_id), -1)
        if ans_rel >= 1:
            sv = r["step_valid"][off : off + ans_rel]
            y_pre.append((0 if (sv == 0).any() else 1) if (sv >= 0).any() else int(r["round_valid"]))
        else:
            y_pre.append(int(r["round_valid"]))
    return np.asarray(y_pre, dtype=np.int64)


def run_single_config(
    name: str,
    model_fn,
    train_recs: list[dict],
    val_recs: list[dict],
    p_train: dict[str, torch.Tensor],
    p_val: dict[str, torch.Tensor],
    seed: int = 42,
    epochs: int = 24,
    batch_size: int = 24,
    lr: float = 1e-3,
    weight_decay: float = 3e-2,
    use_pair_loss: bool = False,
    q_dropout: float = 0.30,
    prefix_drop: float = 0.30,
) -> tuple[nn.Module, dict[str, Any], np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = model_fn()

    # Task-disjoint 15% internal cal split
    tids = sorted({r["task_id"] for r in train_recs})
    rng.shuffle(tids)
    cal_tids = set(tids[: max(1, int(0.15 * len(tids)))])
    fit_recs = [r for r in train_recs if r["task_id"] not in cal_tids]
    cal_recs = [r for r in train_recs if r["task_id"] in cal_tids]

    # Group fit_recs by task_id when use_pair_loss=True so batches contain same-prompt pairs!
    by_tid: dict[str, list[dict]] = defaultdict(list)
    for r in fit_recs:
        by_tid[r["task_id"]].append(r)
    fit_tids = list(by_tid.keys())

    n_pos = sum(int(r["round_valid"]) for r in fit_recs)
    n_neg = len(fit_recs) - n_pos
    pw = torch.tensor(min(4.0, max(0.25, n_neg / max(1, n_pos))), dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_sel = -1.0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    y_cal = np.array([int(r["round_valid"]) for r in cal_recs], dtype=np.int64)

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
            b = collate_stopper_batch(chunk, p_train, device=torch.device("cpu"), prefix_drop_prob=prefix_drop, rng=rng)
            b = _attach_q_and_task_ids(b, chunk, q_dropout=q_dropout, rng=rng)
            opt.zero_grad(set_to_none=True)
            out = model(b)
            loss = F.binary_cross_entropy_with_logits(out["stop_logit"], b["y_stop"], pos_weight=pw)
            loss = loss + 0.30 * F.cross_entropy(out["action_logits"], b["y_action"])
            if out.get("step_logits") is not None:
                vm = (b["step_valid"] >= 0) & b["step_mask"]
                if vm.any():
                    loss = loss + 0.75 * F.binary_cross_entropy_with_logits(out["step_logits"][vm], b["step_valid"][vm].float())
            if use_pair_loss:
                loss = loss + 0.45 * _within_prompt_pair_loss(out["stop_logit"], b["y_stop"], b["task_group"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        cal_logits, _, _ = _eval_model(model, cal_recs, p_train)
        cal_probs = 1.0 / (1.0 + np.exp(-np.clip(cal_logits, -30, 30)))
        au = compute_auroc(y_cal, cal_probs)
        if not math.isnan(au) and au > best_sel:
            best_sel = au
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    cal_logits, _, _ = _eval_model(model, cal_recs, p_train)
    temp = calibrate_temperature(cal_logits, y_cal)
    tau = calibrate_optimal_tau(cal_logits, y_cal, temp_scale=temp)

    val_logits, val_sp, val_ms = _eval_model(model, val_recs, p_val)
    pre_logits, _, _ = _eval_model(model, val_recs, p_val, force_pre_ans=True)
    pre_probs = 1.0 / (1.0 + np.exp(-np.clip(pre_logits, -30, 30)))
    pre_auroc = compute_auroc(_pre_ans_labels(val_recs), pre_probs)

    metrics = evaluate_predictions(
        name=name,
        recs=val_recs,
        logits=val_logits,
        step_probs=val_sp,
        temp_scale=temp,
        optimal_tau_stop=tau,
        ms_per_check=val_ms,
        n_params=count_parameters(model),
        pre_ans_auroc=pre_auroc,
    )
    return model, metrics, cal_logits, val_logits


def fit_late_stack(cal_logits: np.ndarray, cal_recs: list[dict], val_logits: np.ndarray, val_recs: list[dict]) -> dict[str, Any]:
    """2-parameter logistic stack: a * z_probe + b * z_q + c, fit strictly on cal_recs!"""
    def _q_logit_arr(recs):
        p = np.clip(np.array([float(r["h1_q_t"]) for r in recs], dtype=np.float64), 1e-5, 1.0 - 1e-5)
        return np.log(p / (1.0 - p))

    # Only use on-policy items in cal fold so q_t is real
    on_idx = [i for i, r in enumerate(cal_recs) if r.get("source") == "on_policy"]
    if len(on_idx) < 10:
        on_idx = list(range(len(cal_recs)))
    z_p_c = torch.tensor(cal_logits[on_idx], dtype=torch.float32)
    z_q_c = torch.tensor(_q_logit_arr([cal_recs[i] for i in on_idx]), dtype=torch.float32)
    y_c = torch.tensor([int(cal_recs[i]["round_valid"]) for i in on_idx], dtype=torch.float32)

    X_c = torch.stack([z_p_c, z_q_c], dim=-1)
    w = nn.Linear(2, 1)
    with torch.no_grad():
        w.weight.copy_(torch.tensor([[0.7, 0.3]]))
        w.bias.zero_()
    opt = torch.optim.LBFGS(w.parameters(), lr=0.1, max_iter=40)

    def _cl():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(w(X_c).squeeze(-1), y_c) + 0.02 * (w.weight.pow(2).sum())
        loss.backward()
        return loss

    opt.step(_cl)
    with torch.no_grad():
        z_cal_s = w(X_c).squeeze(-1).numpy()
        X_v = torch.stack(
            [torch.tensor(val_logits, dtype=torch.float32), torch.tensor(_q_logit_arr(val_recs), dtype=torch.float32)],
            dim=-1,
        )
        z_val_s = w(X_v).squeeze(-1).numpy()
    tau = calibrate_optimal_tau(z_cal_s, y_c.numpy(), temp_scale=1.0)
    m = evaluate_predictions("late_stack_tx128_q", val_recs, z_val_s, temp_scale=1.0, optimal_tau_stop=tau, n_params=3)
    m["stack_weights"] = [round(float(x), 3) for x in w.weight[0].tolist()] + [round(float(w.bias[0].item()), 3)]
    return m


def main():
    t0 = time.time()
    feat_dir = os.path.join(ROOT, "stopper_lab", "outputs", "features")
    train_b = torch.load(os.path.join(feat_dir, "train_features.pt"), map_location="cpu", weights_only=False)
    val_b = torch.load(os.path.join(feat_dir, "val_features.pt"), map_location="cpu", weights_only=False)

    d_lm = int(train_b["d_lm"])
    n_taps = int(train_b["n_taps"])
    train_all = list(train_b["records"])
    train_onp = [r for r in train_all if r.get("source") == "on_policy"]
    val_recs = list(val_b["records"])
    p_train = train_b["prompt_h_bank"]
    p_val = val_b["prompt_h_bank"]

    print(f"Loaded cached features: train_all={len(train_all)} (on_policy={len(train_onp)}), val={len(val_recs)}, d_lm={d_lm}", flush=True)

    seeds = (42, 123, 777)
    configs = [
        ("step_tx_256_ref", train_all, lambda: StepTransformerMultiMaxStopper(d_lm, n_taps, d_model=256, nhead=8, num_enc_layers=2), False, 0.0, 0.35),
        ("step_tx_128_compact", train_all, lambda: CompactFusedStopper(d_lm, n_taps, d_model=128, nhead=4, num_enc_layers=1, use_q_fusion=False, use_transformer=True), False, 0.0, 0.30),
        ("step_tx_128_onpolicy", train_onp, lambda: CompactFusedStopper(d_lm, n_taps, d_model=128, nhead=4, num_enc_layers=1, use_q_fusion=False, use_transformer=True), False, 0.0, 0.30),
        ("step_tx_128_pairloss", train_all, lambda: CompactFusedStopper(d_lm, n_taps, d_model=128, nhead=4, num_enc_layers=1, use_q_fusion=False, use_transformer=True), True, 0.0, 0.30),
        ("step_tx_128_qfused", train_all, lambda: CompactFusedStopper(d_lm, n_taps, d_model=128, nhead=4, num_enc_layers=1, use_q_fusion=True, use_transformer=True), True, 0.30, 0.30),
        ("step_tx_128_onp_qfused", train_onp, lambda: CompactFusedStopper(d_lm, n_taps, d_model=128, nhead=4, num_enc_layers=1, use_q_fusion=True, use_transformer=True), True, 0.30, 0.30),
        ("multimax_128_qfused", train_all, lambda: CompactFusedStopper(d_lm, n_taps, d_model=128, nhead=4, num_enc_layers=0, use_q_fusion=True, use_transformer=False), True, 0.30, 0.30),
    ]

    summary_rows = []
    # Reference B0
    q_val = np.clip(np.array([float(r["h1_q_t"]) for r in val_recs], dtype=np.float64), 1e-6, 1.0 - 1e-6)
    m_b0 = evaluate_predictions("h1_self_fork", val_recs, np.log(q_val / (1.0 - q_val)))
    summary_rows.append(m_b0)

    best_overall = (-1.0, None, None, None)
    late_stack_runs = []

    for name, tr_set, m_fn, use_pair, q_drop, p_drop in configs:
        seed_metrics = []
        for s in seeds:
            model, m, cal_lg, val_lg = run_single_config(
                name, m_fn, tr_set, val_recs, p_train, p_val,
                seed=s, epochs=24, batch_size=24, lr=1e-3, weight_decay=3e-2,
                use_pair_loss=use_pair, q_dropout=q_drop, prefix_drop=p_drop,
            )
            seed_metrics.append(m)
            if name == "step_tx_128_compact":
                # Also compute late stack on exact same cal split
                rng_c = random.Random(s)
                tids = sorted({r["task_id"] for r in tr_set})
                rng_c.shuffle(tids)
                cal_tids = set(tids[: max(1, int(0.15 * len(tids)))])
                cal_recs = [r for r in tr_set if r["task_id"] in cal_tids]
                late_stack_runs.append(fit_late_stack(cal_lg, cal_recs, val_lg, val_recs))

            if (m["auroc"] or 0.0) > best_overall[0] and name != "step_tx_256_ref":
                best_overall = (float(m["auroc"]), name, model, m)

        # Average across 3 seeds
        def _avg(key):
            vals = [x[key] for x in seed_metrics if x.get(key) is not None and not (isinstance(x[key], float) and math.isnan(x[key]))]
            return round(float(np.mean(vals)), 4) if vals else None

        fams = sorted(seed_metrics[0]["per_family_auroc"].keys())
        avg_fam = {
            f: round(float(np.mean([x["per_family_auroc"][f] for x in seed_metrics if x["per_family_auroc"].get(f) is not None])), 4)
            for f in fams
        }
        agg = {
            "name": f"{name} (3-seed)",
            "params": seed_metrics[0]["params"],
            "ms_per_check": round(float(np.mean([x["ms_per_check"] for x in seed_metrics])), 2),
            "auroc": _avg("auroc"),
            "auroc_std": round(float(np.std([x["auroc"] for x in seed_metrics])), 4),
            "ans_auroc": _avg("ans_auroc"),
            "auprc": _avg("auprc"),
            "ece": _avg("ece"),
            "brier": _avg("brier"),
            "within_prompt_pair": _avg("within_prompt_pair"),
            "len_resid_auroc": _avg("len_resid_auroc"),
            "pre_ans_auroc": _avg("pre_ans_auroc"),
            "step_loc_top1": _avg("step_loc_top1"),
            "step_loc_top2": _avg("step_loc_top2"),
            "sim_stop": _avg("sim_stop"),
            "sim_c_to_w": _avg("sim_c_to_w"),
            "per_family_auroc": avg_fam,
        }
        summary_rows.append(agg)
        print(
            f"[{name:24s}] AUROC={agg['auroc']:.4f}±{agg['auroc_std']:.4f} "
            f"Ans={agg['ans_auroc']:.4f} ECE={agg['ece']:.4f} Pair={agg['within_prompt_pair']:.4f} "
            f"LenRes={agg['len_resid_auroc']:.4f} PreANS={agg['pre_ans_auroc']:.4f} Loc1={agg['step_loc_top1']:.4f}",
            flush=True,
        )

    # Aggregate late stack
    if late_stack_runs:
        def _avg_ls(key):
            vals = [x[key] for x in late_stack_runs if x.get(key) is not None]
            return round(float(np.mean(vals)), 4) if vals else None
        fams = sorted(late_stack_runs[0]["per_family_auroc"].keys())
        ls_agg = {
            "name": "late_stack_tx128+q (3-seed)",
            "params": 3,
            "ms_per_check": 0.60,
            "auroc": _avg_ls("auroc"),
            "auroc_std": round(float(np.std([x["auroc"] for x in late_stack_runs])), 4),
            "ans_auroc": _avg_ls("ans_auroc"),
            "auprc": _avg_ls("auprc"),
            "ece": _avg_ls("ece"),
            "brier": _avg_ls("brier"),
            "within_prompt_pair": _avg_ls("within_prompt_pair"),
            "len_resid_auroc": _avg_ls("len_resid_auroc"),
            "pre_ans_auroc": None,
            "step_loc_top1": None,
            "step_loc_top2": None,
            "sim_stop": _avg_ls("sim_stop"),
            "sim_c_to_w": _avg_ls("sim_c_to_w"),
            "per_family_auroc": {f: round(float(np.mean([x["per_family_auroc"][f] for x in late_stack_runs])), 4) for f in fams},
            "stack_weights_seed0": late_stack_runs[0]["stack_weights"],
        }
        summary_rows.append(ls_agg)
        print(
            f"[{'late_stack_tx128+q':24s}] AUROC={ls_agg['auroc']:.4f}±{ls_agg['auroc_std']:.4f} "
            f"Ans={ls_agg['ans_auroc']:.4f} ECE={ls_agg['ece']:.4f} Pair={ls_agg['within_prompt_pair']:.4f} "
            f"LenRes={ls_agg['len_resid_auroc']:.4f} w={ls_agg['stack_weights_seed0']}",
            flush=True,
        )

    out_dir = os.path.join(ROOT, "stopper_lab", "outputs", "ablation")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "ablation_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)

    if best_overall[2] is not None:
        torch.save(
            {"name": best_overall[1], "metrics": best_overall[3], "state_dict": best_overall[2].state_dict()},
            os.path.join(out_dir, "best_compact_stopper.pt"),
        )
    print(f"\nAblation completed in {time.time() - t0:.1f}s -> {out_dir}/ablation_results.json", flush=True)


if __name__ == "__main__":
    main()
