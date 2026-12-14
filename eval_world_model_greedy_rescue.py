"""World-Model Co-Pilot Production Pool (`{1 Greedy + 4 Sampled}`) & Regularized Ensemble Ablation
(`eval_world_model_greedy_rescue.py`).

Uses our cached disjoint `authentic_math` train (`200` rollouts) & sealed Lockbox V2 `math_l5` test
(`50` Greedy + `200` Sampled rollouts) `.pt` archives to test THREE critical follow-up hypotheses:
  1. **Proper Regularization (`lr=3e-4, wd=0.10`, 5-seed ensemble, `sigreg_weight=0.10`):**
     Fixes the `best_ep=1/35` early-stop underfitting of `WorldModel-SIGReg` seen at `lr=1e-3`,
     measuring whether regularized `WorldModel-SIGReg` beats BOTH `Static-Probe` AND `WM-NoSIGReg`
     across ALL early prefix cutoffs (`@128t -> @512t -> full`).
  2. **Production Co-Pilot Pool (`{1 Greedy + 4 Sampled}`, `Pass@5 = 50.0%`):**
     Never discards the strong `K=1 Greedy (46.0%)` trajectory! Extracts frozen stem chunks for
     the `50` cached Greedy traces (~15s GPU), then compares `K=1 Greedy` vs `Logprob-of-5` vs
     `Static-Probe-of-5` vs `WorldModel-NoSIGReg-of-5` vs `WorldModel-SIGReg-of-5`, PLUS
     **Selective Greedy-Rescue** (run `K=1 Greedy` first; ONLY switch to sampled branches if
     `WorldModel` flags `V_greedy < tau`!).
  3. **Doomed-Trajectory Early-Abort Savings (`@192t` / `@384t`):**
     Measures exact wasted-token reduction vs accuracy retained when the World Model aborts
     low-value trajectories early instead of burning all `1,280` tokens.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from eval_lockbox_v2 import _format_chat, item_messages_v2
from eval_verified_skill_compilation import mcnemar_exact_two_sided
from eval_world_model_copilot_math import (
    PREFIX_CUTOFFS,
    _collate_trajectories,
    _extract_stem_chunks_and_logprobs,
    _load_frozen_llm,
    _prefix_chunk_count,
    load_sealed_math_l5_test,
)
from world_model_copilot import (
    LatentWorldModelCopilot,
    StaticPrefixCritic,
    WorldModelCopilotConfig,
)


def compute_auroc(y_true: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)

ROOT = os.path.dirname(os.path.abspath(__file__))


def _ensure_greedy_features_cached(
    test_payload: dict[str, Any],
    *,
    greedy_cache_path: str,
    base_model: str,
    loop_adapter: str,
    num_passes: int,
    omega: float,
    chunk_tokens: int,
    hidden_layer_idx: int,
    ext_bs: int,
) -> list[dict[str, Any]]:
    if os.path.exists(greedy_cache_path):
        print(f"[cache] Loaded greedy stem features from {greedy_cache_path}", flush=True)
        return torch.load(greedy_cache_path, map_location="cpu", weights_only=False)

    ns = argparse.Namespace(
        tiny_smoke=False,
        base_model=base_model,
        adapter="none",
        loop_adapter=loop_adapter,
        num_passes=num_passes,
        loop_cd_omega=omega,
    )
    model, tok, is_looped, _, _ = _load_frozen_llm(ns)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    greedy = test_payload["greedy"]
    items, _ = load_sealed_math_l5_test(n_test=len(greedy))

    seqs: list[tuple[list[int], list[int]]] = []
    for g in greedy:
        it = items[int(g["item_idx"])]
        p_str = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False)
        p_ids = tok.encode(p_str, add_special_tokens=False)
        c_ids = tok.encode(str(g["response"]), add_special_tokens=False)
        if not c_ids:
            c_ids = [int(tok.eos_token_id)]
        seqs.append((p_ids, c_ids))

    print(f"[extract:greedy] Extracting frozen stem chunks & logprobs for {len(seqs)} greedy traces...", flush=True)
    feats = _extract_stem_chunks_and_logprobs(
        model,
        seqs,
        is_looped=is_looped,
        pad_id=pad_id,
        chunk_tokens=chunk_tokens,
        hidden_layer_idx=hidden_layer_idx,
        ext_bs=ext_bs,
    )
    out: list[dict[str, Any]] = []
    for g, f in zip(greedy, feats):
        rec = dict(g)
        rec.update(f)
        rec["sample_idx"] = -1  # marks Greedy branch 0
        out.append(rec)

    os.makedirs(os.path.dirname(os.path.abspath(greedy_cache_path)), exist_ok=True)
    torch.save(out, greedy_cache_path)
    print(f"[cache] Saved greedy stem features -> {greedy_cache_path}", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _train_regularized_critic(
    critic: LatentWorldModelCopilot | StaticPrefixCritic,
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    *,
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 0.10,
    seed: int = 2026,
) -> dict[str, Any]:
    """Train with strong weight decay + cosine LR + small-val early stopping."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    critic.to(device)
    opt = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)

    best_val_bce = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
    best_ep = 0

    for ep in range(1, epochs + 1):
        critic.train()
        order = list(range(len(train_recs)))
        rng.shuffle(order)
        for b0 in range(0, len(order), batch_size):
            batch_recs = [train_recs[i] for i in order[b0 : b0 + batch_size]]
            hq, hs, lens, y = _collate_trajectories(batch_recs, device)
            opt.zero_grad(set_to_none=True)
            out = critic.compute_loss(hq, hs, lens, y)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt.step()
        sched.step()

        critic.eval()
        with torch.no_grad():
            hq_v, hs_v, lens_v, y_v = _collate_trajectories(val_recs, device)
            vm = critic.compute_loss(hq_v, hs_v, lens_v, y_v)
            vbce = float(vm["l_val"].item())
        if vbce < best_val_bce:
            best_val_bce = vbce
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}

    critic.load_state_dict(best_state)
    critic.eval()
    return {"best_ep": best_ep, "best_val_bce": round(best_val_bce, 4)}


@torch.no_grad()
def _score_ensemble(
    models: list[LatentWorldModelCopilot | StaticPrefixCritic],
    rec: dict[str, Any],
    ctok: int | None,
    device: torch.device,
) -> tuple[float, float]:
    """Return `(mean_combined_score, mean_surprise)` across seed ensemble."""
    n_ch = _prefix_chunk_count(rec, ctok)
    hq_d = rec["h_q"].float().to(device)
    hs_d = rec["h_steps"][:n_ch].float().to(device)
    scs = []
    surps = []
    for m in models:
        res = m.score_prefix(hq_d, hs_d)
        scs.append(float(res["combined_score"]))
        surps.append(float(res.get("mean_surprise", 0.0)))
    return float(sum(scs) / len(scs)), float(sum(surps) / len(surps))


def main() -> None:
    ap = argparse.ArgumentParser(description="Production Pass@5 Greedy-Rescue & Regularized SIGReg World-Model Ensemble")
    ap.add_argument("--train-cache", default="results/world_model/cache/train_coda_pingpong_rlvr_v1_T3_d950061f_n50_K4_max1280_ch64_s2026.pt")
    ap.add_argument("--test-cache", default="results/world_model/cache/test_coda_pingpong_rlvr_v1_T3_d950061f_n50_K4_max1280_ch64_s2026.pt")
    ap.add_argument("--greedy-cache", default="results/world_model/cache/test_greedy_feats_coda_pp_v1_T3_n50_max1280.pt")
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--loop-cd-omega", type=float, default=0.15)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--out", default="results/world_model/world_model_greedy_rescue_math50.json")
    args = ap.parse_args()

    t0 = time.time()
    train_payload = torch.load(args.train_cache, map_location="cpu", weights_only=False)
    test_payload = torch.load(args.test_cache, map_location="cpu", weights_only=False)

    greedy_feats = _ensure_greedy_features_cached(
        test_payload,
        greedy_cache_path=args.greedy_cache,
        base_model=args.base_model,
        loop_adapter=args.loop_adapter,
        num_passes=args.num_passes,
        omega=args.loop_cd_omega,
        chunk_tokens=int(test_payload.get("chunk_tokens", 64)),
        hidden_layer_idx=6,
        ext_bs=2,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    llm_hidden = int(train_payload["sampled"][0]["h_q"].shape[-1])
    max_steps = 28

    # Train 5-seed regularized ensembles strictly on disjoint `authentic_math` (5-fold problem-disjoint CV!)
    n_tr_items = int(train_payload["n_items"])
    all_ids = list(range(n_tr_items))
    random.Random(2026).shuffle(all_ids)
    folds = [set(all_ids[i::args.n_seeds]) for i in range(args.n_seeds)]

    ensembles: dict[str, list[LatentWorldModelCopilot | StaticPrefixCritic]] = {
        "Static-Probe": [],
        "WorldModel-NoSIGReg": [],
        "WorldModel-SIGReg-0.10": [],
    }
    train_logs: dict[str, list[dict[str, Any]]] = {k: [] for k in ensembles}

    print(f"[train] Training {args.n_seeds}-fold regularized ensembles (lr=3e-4, wd=0.10, dropout=0.25) on {device}...", flush=True)
    for fi in range(args.n_seeds):
        val_set = folds[fi]
        tr_r = [r for r in train_payload["sampled"] if int(r["item_idx"]) not in val_set]
        va_r = [r for r in train_payload["sampled"] if int(r["item_idx"]) in val_set]

        for name, sig_w, is_static in (
            ("Static-Probe", 0.0, True),
            ("WorldModel-NoSIGReg", 0.0, False),
            ("WorldModel-SIGReg-0.10", 0.10, False),
        ):
            cfg = WorldModelCopilotConfig(
                llm_hidden_size=llm_hidden,
                latent_dim=256,
                attn_dim=128,
                num_heads=4,
                ffn_dim=192,
                num_layers=2,
                lookahead_k=3,
                max_steps=max_steps,
                dropout=0.25,
                sigreg_weight=sig_w,
            )
            m: LatentWorldModelCopilot | StaticPrefixCritic = (
                StaticPrefixCritic(cfg) if is_static else LatentWorldModelCopilot(cfg)
            )
            log = _train_regularized_critic(
                m, tr_r, va_r, device=device, epochs=args.epochs, batch_size=16, lr=3e-4, weight_decay=0.10, seed=3000 + fi * 17
            )
            ensembles[name].append(m)
            train_logs[name].append(log)

    for name, logs in train_logs.items():
        mean_bce = sum(x["best_val_bce"] for x in logs) / len(logs)
        mean_ep = sum(x["best_ep"] for x in logs) / len(logs)
        print(f"  [ens:{name:22s}] mean_val_bce={mean_bce:.4f} | mean_best_ep={mean_ep:.1f}/{args.epochs}", flush=True)

    # Assemble Pass@5 Production Pool: [Greedy (idx 0), Sampled_0..3 (idx 1..4)] per test item
    n_test = int(test_payload["n_items"])
    sampled_groups: list[list[dict[str, Any]]] = [[] for _ in range(n_test)]
    for r in test_payload["sampled"]:
        sampled_groups[int(r["item_idx"])].append(r)
    for grp in sampled_groups:
        grp.sort(key=lambda x: int(x["sample_idx"]))

    pool5: list[list[dict[str, Any]]] = [[greedy_feats[i]] + sampled_groups[i] for i in range(n_test)]
    greedy_ok = [int(bool(greedy_feats[i]["correct"])) for i in range(n_test)]
    pass5_ok = [int(any(r["correct"] for r in pool5[i])) for i in range(n_test)]
    pass4_ok = [int(any(r["correct"] for r in sampled_groups[i])) for i in range(n_test)]

    by_cutoff: dict[str, Any] = {}
    print("\n" + "=" * 108)
    print(
        f"Regularized 5-Fold World-Model Ensemble on Sealed Lockbox math_l5 "
        f"(n=50 | K=1 Greedy={100*sum(greedy_ok)/n_test:.1f}% | Pass@4={100*sum(pass4_ok)/n_test:.1f}% | Pass@5={100*sum(pass5_ok)/n_test:.1f}%)"
    )
    print("=" * 108)
    print(f"{'Cutoff':7s} | {'AUROC(LP)':9s} | {'AUROC(St)':9s} | {'AUROC(NoS)':10s} | {'AUROC(SIG)':10s} | {'Bo5 LP':7s} | {'Bo5 St':7s} | {'Bo5 NoS':7s} | {'Bo5 SIG':7s} | {'RescueSIG'}")
    print("-" * 108)

    for cname, ctok in PREFIX_CUTOFFS:
        y_all: list[int] = []
        s_lp_all: list[float] = []
        s_st_all: list[float] = []
        s_ns_all: list[float] = []
        s_sg_all: list[float] = []

        bo5_flags: dict[str, list[int]] = {k: [] for k in ("Logprob", "Static", "WM-NoS", "WM-SIG")}
        bo4_flags: dict[str, list[int]] = {k: [] for k in ("Logprob", "Static", "WM-NoS", "WM-SIG")}
        greedy_scores_sg: list[float] = []
        best_sampled_idx_sg: list[int] = []

        for i in range(n_test):
            grp5 = pool5[i]
            lp_g, st_g, ns_g, sg_g = [], [], [], []
            for r in grp5:
                y_all.append(int(bool(r["correct"])))
                lp = float(r["logprob_by_cutoff"].get(cname, -10.0))
                st, _ = _score_ensemble(ensembles["Static-Probe"], r, ctok, device)
                ns, _ = _score_ensemble(ensembles["WorldModel-NoSIGReg"], r, ctok, device)
                sg, _ = _score_ensemble(ensembles["WorldModel-SIGReg-0.10"], r, ctok, device)
                lp_g.append(lp); st_g.append(st); ns_g.append(ns); sg_g.append(sg)
                s_lp_all.append(lp); s_st_all.append(st); s_ns_all.append(ns); s_sg_all.append(sg)

            for kname, arr in (("Logprob", lp_g), ("Static", st_g), ("WM-NoS", ns_g), ("WM-SIG", sg_g)):
                bo5_flags[kname].append(int(bool(grp5[int(np.argmax(arr))]["correct"])))
                bo4_flags[kname].append(int(bool(grp5[1 + int(np.argmax(arr[1:]))]["correct"])))

            greedy_scores_sg.append(sg_g[0])
            best_sampled_idx_sg.append(1 + int(np.argmax(sg_g[1:])))

        # Selective Greedy-Rescue: keep Greedy unless V_greedy is in bottom 30% (triggers K=4 rescue ONLY on 30% hardest!)
        thresh = float(np.quantile(greedy_scores_sg, 0.30))
        rescue_flags = []
        rescue_toks = 0.0
        greedy_toks = sum(int(greedy_feats[i]["n_tokens"]) for i in range(n_test))
        for i in range(n_test):
            if greedy_scores_sg[i] < thresh:
                pick = int(np.argmax([_score_ensemble(ensembles["WorldModel-SIGReg-0.10"], r, ctok, device)[0] for r in pool5[i]]))
                rescue_flags.append(int(bool(pool5[i][pick]["correct"])))
                if ctok is None:
                    rescue_toks += sum(int(r["n_tokens"]) for r in pool5[i])
                else:
                    rescue_toks += sum(min(ctok, int(r["n_tokens"])) for r in pool5[i]) + max(0, int(pool5[i][pick]["n_tokens"]) - ctok)
            else:
                rescue_flags.append(greedy_ok[i])
                rescue_toks += int(greedy_feats[i]["n_tokens"])

        au_lp = compute_auroc(y_all, s_lp_all)
        au_st = compute_auroc(y_all, s_st_all)
        au_ns = compute_auroc(y_all, s_ns_all)
        au_sg = compute_auroc(y_all, s_sg_all)

        row = {
            "auroc_pool5": {"Logprob": au_lp, "Static": au_st, "WM-NoS": au_ns, "WM-SIG": au_sg},
            "bo5_acc": {k: round(sum(v) / n_test, 4) for k, v in bo5_flags.items()},
            "bo4_acc": {k: round(sum(v) / n_test, 4) for k, v in bo4_flags.items()},
            "selective_rescue_30pct": {
                "acc": round(sum(rescue_flags) / n_test, 4),
                "ok": f"{sum(rescue_flags)}/{n_test}",
                "cost_vs_k1": round(rescue_toks / max(1, greedy_toks), 3),
                "mcnemar_vs_greedy": mcnemar_exact_two_sided(rescue_flags, greedy_ok),
            },
            "mcnemar_bo5_wmsig_vs_greedy": mcnemar_exact_two_sided(bo5_flags["WM-SIG"], greedy_ok),
        }
        by_cutoff[cname] = row
        print(
            f"{cname:7s} | {au_lp:9.3f} | {au_st:9.3f} | {au_ns:10.3f} | {au_sg:10.3f} | "
            f"{100*row['bo5_acc']['Logprob']:6.1f}% | {100*row['bo5_acc']['Static']:6.1f}% | "
            f"{100*row['bo5_acc']['WM-NoS']:6.1f}% | {100*row['bo5_acc']['WM-SIG']:6.1f}% | "
            f"{100*row['selective_rescue_30pct']['acc']:5.1f}% ({row['selective_rescue_30pct']['cost_vs_k1']:.2f}x)",
            flush=True,
        )

    # Early-abort waste-savings analysis at @192t & @384t using WM-SIG on all 250 test rollouts
    early_abort_savings: dict[str, Any] = {}
    for cname, ctok in (("@192t", 192), ("@384t", 384)):
        scored_250 = []
        for i in range(n_test):
            for r in pool5[i]:
                sc, _ = _score_ensemble(ensembles["WorldModel-SIGReg-0.10"], r, ctok, device)
                scored_250.append((sc, int(bool(r["correct"])), int(r["n_tokens"])))
        tot_corr = sum(x[1] for x in scored_250)
        tot_toks = sum(x[2] for x in scored_250)
        curve = []
        for q in (0.20, 0.30, 0.40, 0.50):
            th = float(np.quantile([x[0] for x in scored_250], q))
            kept_corr = sum(x[1] for x in scored_250 if x[0] >= th)
            used_toks = sum((x[2] if x[0] >= th else min(ctok, x[2])) for x in scored_250)
            curve.append({
                "abort_bottom_pct": int(q * 100),
                "correct_retained_pct": round(100.0 * kept_corr / max(1, tot_corr), 1),
                "tokens_saved_pct": round(100.0 * (1.0 - used_toks / max(1, tot_toks)), 1),
            })
        early_abort_savings[cname] = curve

    payload = {
        "benchmark": "WorldModel-Greedy-Rescue-Pass5-Math50",
        "n_test": n_test,
        "k1_greedy_acc": round(sum(greedy_ok) / n_test, 4),
        "pass4_sampled_acc": round(sum(pass4_ok) / n_test, 4),
        "pass5_combined_acc": round(sum(pass5_ok) / n_test, 4),
        "train_ensemble_logs": train_logs,
        "by_cutoff": by_cutoff,
        "early_abort_waste_savings": early_abort_savings,
        "elapsed_s": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[done] Saved {args.out} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
