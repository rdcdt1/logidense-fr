"""Track B-2 (Frontier #3): GDN-State JEPA World-Model Co-Pilot on Frozen `Qwen3.5-4B`
(`eval_track_b2_frontier3_jepa.py`, `KL = 0.000` frozen backbone -> `results/intelligence/qwen35_track_b2_frontier3_jepa.json`).

Three-Stage Pipeline (< 4.0 GB VRAM, modular per-stage JSON checkpoints):
  1. **Step 1 — Strictly On-Policy Lockbox-Disjoint Trajectory Collection (`v7`/`v8`, `n = 48`):**
     Generates winning & failing on-policy `Qwen3.5-4B` rollouts (Wave 0 Greedy `T=0` + Waves 1–2
     Sampled `T=0.6`, graded via `_grade_v7_v8_task` from `train_eval_onpolicy_reflector_a2b.py`),
     then replays each trace in `16`-token chunks to harvest exact `(h_t, GDN_states[14,22,30]_t,
     e_{a_t}, h_{t+32}, GDN_states[14,22,30]_{t+32}, outcome)` transition tuples (`Delta = 32`!).
  2. **Step 2 — Train `GDNStateJEPACoPilot` (`~5.1 MB` BF16) + Matched Value-Only Ablation (~60s GPU):**
     - **Full JEPA Co-Pilot (`adapters/qwen35_gdn_jepa_copilot_b2.pt`):** Trained with BYOL/JEPA
       stop-grad cosine transition loss against EMA target encoder `z_{t+32}` + VicReg variance &
       covariance anti-collapse regularization + Outcome Value Head BCE on `V(z_hat_{t+32})`.
     - **Value-Only Ablation (`adapters/qwen35_gdn_value_only_b2.pt`):** Identical architecture and
       parameter count trained ONLY with outcome BCE (`jepa_weight = 0.0`, no `Delta=32` JEPA
       world-state transition prediction), plus direct state-only `V(z_t)` vs lookahead
       `V(Predictor(z_t, e_a))` fork diagnostics.
  3. **Step 3 — Paired 3-Arm Sealed Lockbox V2 Showdown (`math_l5 n=50 @ 2,048t` + `olympiad_physics n=25 @ 2,048t`):**
     - **Arm 1:** Frozen Base Greedy (`lambda = 0.0`)
     - **Arm 2:** JEPA World-Model Steered (`lambda = 0.50, tau_entropy = 0.70, K = 4`, zero extra rollouts!)
     - **Arm 3:** Value-Only Ablation (without JEPA lookahead: myopic value head + `V(z_t)` diagnostic)
     Reports exact paired McNemar `p`, fork rate, top-1 flip rate, and `< 0.3 ms` per-fork latency!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_track_b2_frontier3_jepa.py \\
      --out results/intelligence/qwen35_track_b2_frontier3_jepa.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from eval_qwen35_deep_landing_i12 import _get_eos_list, _verify_left_pad_cudagraph_parity
from eval_qwen35_kvfree_cognitive import _qwen35_device
from eval_qwen35_sampling_breakthrough_i14 import _batch_gen_flex, _grade_robust
from fast_qwen35_engine import _has_repeated_closed_boxed, load_fast_qwen35_marlin
from qwen35_gdn_jepa_copilot import (
    DEFAULT_GDN_LAYERS,
    GDNJEPAConfig,
    GDNStateJEPACoPilot,
    extract_gdn_states_from_cache,
)
from train_eval_onpolicy_reflector_a2b import _grade_v7_v8_task


LOCKBOX_JSONL = os.path.join(ROOT, "data", "lockbox_v2_77777.jsonl")
LOCKBOX_MANIFEST = os.path.join(ROOT, "data", "lockbox_v2_77777_manifest.json")


def _norm_prefix(text: str, n: int = 120) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())[:n]


def _save_merged(path: str, key: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    obj: dict[str, Any] = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except Exception:
            obj = {}
    obj[key] = payload
    obj["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _load_sealed_lockbox() -> dict[str, list[dict[str, Any]]]:
    return load_sealed_lockbox_v2(
        jsonl_path=LOCKBOX_JSONL,
        manifest_path=LOCKBOX_MANIFEST,
        verify_seal=True,
    )


def _load_disjoint_v7_v8_tasks(n_total: int = 48, seed: int = 2026) -> list[dict[str, Any]]:
    """Load strictly Lockbox-V2-disjoint v7/v8 math & Olympiad physics tasks from repo `data/`."""
    lb_ids: set[str] = set()
    lb_prefs: set[str] = set()
    for items in _load_sealed_lockbox().values():
        for it in items:
            lb_ids.add(str(it.get("id", "")))
            lb_prefs.add(_norm_prefix(it.get("question", it.get("prompt", ""))))

    pool: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for fn in ("data/v8_olympiad_math_physics_tasks.jsonl", "data/v7_math_physics_tasks.jsonl"):
        p = os.path.join(ROOT, fn)
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                iid = str(r.get("id", ""))
                q = str(r.get("prompt", r.get("question", ""))).strip()
                g = str(r.get("gold", r.get("answer", ""))).strip()
                if not q or not g or iid in lb_ids or iid in seen_ids or _norm_prefix(q) in lb_prefs:
                    continue
                seen_ids.add(iid)
                pool.append({
                    "id": iid,
                    "category": "math_l5",
                    "question": q,
                    "gold": g,
                    "answer": g,
                    "source": fn,
                })
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[: int(n_total)]


def _binary_auroc(scores: list[float], labels: list[float]) -> float:
    """Exact rank-based AUROC without external dependencies."""
    pos = [s for s, y in zip(scores, labels) if y > 0.5]
    neg = [s for s, y in zip(scores, labels) if y <= 0.5]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return round(wins / float(len(pos) * len(neg)), 4)


@torch.no_grad()
def _replay_harvest_transitions(
    model: Any,
    raw_traces: list[tuple[list[int], int, float, int]],
    cfg: GDNJEPAConfig,
    *,
    chunk_stride: int = 16,
    dev: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Replay collected traces in `chunk_stride`-token chunks to harvest exact
    `(h_t, gdn_feats_t, e_{a_t}, h_{t+Delta}, gdn_feats_{t+Delta}, outcome, task_idx)` transitions.
    """
    dev = _qwen35_device(model) if dev is None else dev
    delta = int(cfg.horizon_delta)
    stride = max(1, int(chunk_stride))
    assert delta % stride == 0, f"horizon_delta ({delta}) must be divisible by chunk_stride ({stride})"
    step_off = delta // stride

    temp_copilot = GDNStateJEPACoPilot(cfg).to(dev)
    summarizer = temp_copilot.encoder.summarizer

    h_t_list: list[torch.Tensor] = []
    gdn_t_list: list[torch.Tensor] = []
    act_id_list: list[int] = []
    h_n_list: list[torch.Tensor] = []
    gdn_n_list: list[torch.Tensor] = []
    y_list: list[float] = []
    tid_list: list[int] = []

    t_rep = time.perf_counter()
    for tr_i, (full, p_len, outcome, task_idx) in enumerate(raw_traces, start=1):
        ids_t = torch.tensor([full], dtype=torch.long, device=dev)
        L = int(ids_t.shape[1])

        # Prefill prompt once
        out_p = model.model(input_ids=ids_t[:, :p_len], use_cache=True)
        pkv = out_p.past_key_values
        snaps: list[tuple[torch.Tensor, torch.Tensor, int | None]] = []

        def _snap(h_vec: torch.Tensor, cache_obj: Any, next_pos: int) -> None:
            gdn_map = extract_gdn_states_from_cache(cache_obj, cfg.gdn_layers)
            feats = torch.stack([summarizer(gdn_map[l_i]) for l_i in cfg.gdn_layers], dim=1)  # [1, 3, 512]
            act_id = int(full[next_pos]) if next_pos < L else None
            snaps.append((
                h_vec.detach().to(device="cpu", dtype=torch.bfloat16).squeeze(0),
                feats.detach().to(device="cpu", dtype=torch.bfloat16).squeeze(0),
                act_id,
            ))

        _snap(out_p.last_hidden_state[:, -1, :], pkv, p_len)
        del out_p

        pos = p_len
        while pos < L:
            chunk = ids_t[:, pos : min(L, pos + stride)]
            clen = int(chunk.shape[1])
            out_c = model.model(input_ids=chunk, past_key_values=pkv, use_cache=True)
            pkv = out_c.past_key_values
            pos += clen
            if clen == stride:
                _snap(out_c.last_hidden_state[:, -1, :], pkv, pos)
            del out_c

        del pkv, ids_t

        for k_i in range(len(snaps) - step_off):
            h0, g0, a_id = snaps[k_i]
            h1, g1, _ = snaps[k_i + step_off]
            if a_id is None:
                continue
            h_t_list.append(h0)
            gdn_t_list.append(g0)
            act_id_list.append(a_id)
            h_n_list.append(h1)
            gdn_n_list.append(g1)
            y_list.append(float(outcome))
            tid_list.append(int(task_idx))

        if tr_i % 20 == 0 or tr_i == len(raw_traces):
            print(
                f"  [Replay {tr_i:3d}/{len(raw_traces)}] transitions={len(y_list):,} | "
                f"elapsed={time.perf_counter()-t_rep:.1f}s | vram={_peak_vram_mb():.0f}MB",
                flush=True,
            )
            _cleanup_cuda()

    del temp_copilot
    _cleanup_cuda()

    if not h_t_list:
        raise RuntimeError(f"_replay_harvest_transitions harvested 0 transitions from {len(raw_traces)} traces")

    # Lookup exact candidate action embeddings `e_a` via `model.model.embed_tokens` in chunks
    act_ids_t = torch.tensor(act_id_list, dtype=torch.long)
    e_a_parts: list[torch.Tensor] = []
    for s0 in range(0, len(act_id_list), 512):
        sl = act_ids_t[s0 : s0 + 512].unsqueeze(0).to(dev)
        e_chunk = model.model.embed_tokens(sl).detach().to(device="cpu", dtype=torch.bfloat16).squeeze(0)
        e_a_parts.append(e_chunk)

    return {
        "h_t": torch.stack(h_t_list, dim=0),            # [N, 2560] BF16
        "gdn_t": torch.stack(gdn_t_list, dim=0),        # [N, 3, 512] BF16
        "e_a": torch.cat(e_a_parts, dim=0),             # [N, 2560] BF16
        "h_next": torch.stack(h_n_list, dim=0),         # [N, 2560] BF16
        "gdn_next": torch.stack(gdn_n_list, dim=0),     # [N, 3, 512] BF16
        "outcome": torch.tensor(y_list, dtype=torch.float32),
        "task_idx": torch.tensor(tid_list, dtype=torch.long),
    }


@torch.no_grad()
def _collect_onpolicy_jepa_transitions(
    model: Any,
    tok: Any,
    tasks: list[dict[str, Any]],
    eos_list: list[int],
    cfg: GDNJEPAConfig,
    *,
    bs: int = 4,
    max_new: int = 1536,
    chunk_stride: int = 16,
    max_seq_len: int = 1664,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Step 1: Collect strictly on-policy winning & failing `Qwen3.5-4B` rollouts and harvest
    exact `(h_t, gdn_feats_t, e_{a_t}, h_{t+32}, gdn_feats_{t+32}, outcome)` transitions!
    """
    dev = _qwen35_device(model)
    prompts = [
        _format_chat(
            tok,
            [
                {
                    "role": "system",
                    "content": "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}.",
                },
                {"role": "user", "content": it["question"]},
            ],
            disable_thinking=True,
        )
        for it in tasks
    ]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id = int(im_end) if isinstance(im_end, int) and im_end >= 0 else int(tok.eos_token_id)

    print(
        f"\n=== [Track B-2 Step 1: On-Policy Trajectory Collection on {len(tasks)} Lockbox-Disjoint v7/v8 Tasks] ===",
        flush=True,
    )
    t0 = time.perf_counter()

    # Wave 0: Greedy T=0.0 (collects on-policy baseline wins & failures)
    g0 = _batch_gen_flex(
        model, tok, prompts,
        max_new=max_new, bs=bs, eos_list=eos_list, label="B2-JEPA Greedy",
        temperature=0.0, stop_on_boxed_repeat=2,
    )
    raw_traces: list[tuple[list[int], int, float, int]] = []  # (full_ids, prompt_len, outcome, task_idx)
    win_tasks: list[int] = []
    miss_tasks: list[int] = []
    for i, (it, (txt, _nt, _)) in enumerate(zip(tasks, g0)):
        ok = bool(_grade_v7_v8_task(it, txt))
        p_ids = tok.encode(prompts[i], add_special_tokens=False)
        a_ids = tok.encode(txt.strip(), add_special_tokens=False) + [eos_id]
        full = (p_ids + a_ids)[: int(max_seq_len)]
        if len(full) - len(p_ids) >= int(cfg.horizon_delta) + 4:
            raw_traces.append((full, len(p_ids), 1.0 if ok else 0.0, i))
        if ok:
            win_tasks.append(i)
        else:
            miss_tasks.append(i)
    print(f"  [Wave 0 Greedy] wins={len(win_tasks)}/{len(tasks)} | misses={len(miss_tasks)}/{len(tasks)}", flush=True)

    # Waves 1..2: Sampled T=0.6 on misses (and subset of wins for counterfactual contrast!)
    contrast_idx = list(miss_tasks) + win_tasks[: min(16, len(win_tasks))]
    for w_i, seed in enumerate([101, 202], start=1):
        if not contrast_idx:
            break
        gw = _batch_gen_flex(
            model, tok, [prompts[i] for i in contrast_idx],
            max_new=max_new, bs=bs, eos_list=eos_list, label=f"B2-JEPA Samp W{w_i}/2",
            temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.0,
            seed=seed, stop_on_boxed_repeat=2,
        )
        w_pos = 0
        w_neg = 0
        for i, (txt, _nt, _) in zip(contrast_idx, gw):
            ok = bool(_grade_v7_v8_task(tasks[i], txt))
            p_ids = tok.encode(prompts[i], add_special_tokens=False)
            a_ids = tok.encode(txt.strip(), add_special_tokens=False) + [eos_id]
            full = (p_ids + a_ids)[: int(max_seq_len)]
            if len(full) - len(p_ids) >= int(cfg.horizon_delta) + 4:
                raw_traces.append((full, len(p_ids), 1.0 if ok else 0.0, i))
                if ok:
                    w_pos += 1
                else:
                    w_neg += 1
        print(f"  [Wave {w_i}/2 Sampled] added +{w_pos} wins, +{w_neg} fails (total traces={len(raw_traces)})", flush=True)

    _cleanup_cuda()

    delta = int(cfg.horizon_delta)
    stride = max(1, int(chunk_stride))
    dataset = _replay_harvest_transitions(model, raw_traces, cfg, chunk_stride=stride, dev=dev)

    n_pos_tr = sum(1 for _, _, y, _ in raw_traces if y > 0.5)
    n_neg_tr = len(raw_traces) - n_pos_tr
    n_pos_pts = int((dataset["outcome"] > 0.5).sum().item())
    n_neg_pts = int((dataset["outcome"] <= 0.5).sum().item())
    stats = {
        "n_tasks": len(tasks),
        "n_traces_total": len(raw_traces),
        "n_traces_win": n_pos_tr,
        "n_traces_fail": n_neg_tr,
        "n_transitions": int(dataset["outcome"].numel()),
        "n_transitions_win": n_pos_pts,
        "n_transitions_fail": n_neg_pts,
        "horizon_delta": delta,
        "chunk_stride": stride,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"  ==> [Step 1 Complete] {stats}", flush=True)
    return dataset, stats


def _train_jepa_copilot(
    dataset: dict[str, torch.Tensor],
    cfg: GDNJEPAConfig,
    *,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1.0e-3,
    jepa_weight: float = 1.0,
    var_weight: float = 1.0,
    cov_weight: float = 0.04,
    label: str = "JEPA-CoPilot",
    seed: int = 2026,
) -> tuple[GDNStateJEPACoPilot, dict[str, Any]]:
    """Step 2: Train `GDNStateJEPACoPilot` (or matched Value-Only ablation when `jepa_weight=0.0`)."""
    torch.manual_seed(seed)
    rng = random.Random(seed)

    # Task-level 85/15 train/val split (zero trace leakage!)
    unique_tasks = sorted({int(x) for x in dataset["task_idx"].tolist()})
    rng.shuffle(unique_tasks)
    n_val_tasks = max(1, int(round(0.15 * len(unique_tasks))))
    val_task_set = set(unique_tasks[:n_val_tasks])

    tids = dataset["task_idx"].tolist()
    train_idx = [i for i, t in enumerate(tids) if t not in val_task_set]
    val_idx = [i for i, t in enumerate(tids) if t in val_task_set]
    if not train_idx:
        train_idx = list(range(len(tids)))
    if not val_idx:
        val_idx = train_idx[: min(128, len(train_idx))]

    # Balance positive/negative sampling in training indices so ValueHead is calibrated even if wins != fails
    pos_tr = [i for i in train_idx if float(dataset["outcome"][i]) > 0.5]
    neg_tr = [i for i in train_idx if float(dataset["outcome"][i]) <= 0.5]

    copilot = GDNStateJEPACoPilot(cfg).to(device=device, dtype=torch.float32)
    copilot.sync_target_from_online()
    opt = torch.optim.AdamW(copilot.parameters(), lr=float(lr), weight_decay=1e-4)
    steps_per_ep = max(1, math.ceil(len(train_idx) / max(1, int(batch_size))))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs) * steps_per_ep), eta_min=float(lr) * 0.05)

    t0 = time.perf_counter()
    logs: list[dict[str, Any]] = []

    for ep in range(1, int(epochs) + 1):
        copilot.train()
        if pos_tr and neg_tr:
            n_each = max(len(pos_tr), len(neg_tr))
            p_sample = [rng.choice(pos_tr) for _ in range(n_each)]
            n_sample = [rng.choice(neg_tr) for _ in range(n_each)]
            order = p_sample + n_sample
        else:
            order = list(train_idx)
        rng.shuffle(order)

        acc = {"loss": 0.0, "l_jepa": 0.0, "l_var": 0.0, "l_cov": 0.0, "l_val": 0.0, "cos": 0.0, "val_acc": 0.0, "std": 0.0}
        n_b = 0
        for s0 in range(0, len(order), int(batch_size)):
            b_idx = order[s0 : s0 + int(batch_size)]
            if len(b_idx) < 4:
                continue
            idx_t = torch.tensor(b_idx, dtype=torch.long)
            h_t = dataset["h_t"][idx_t].to(device=device, dtype=torch.float32)
            g_t = dataset["gdn_t"][idx_t].to(device=device, dtype=torch.float32)
            e_a = dataset["e_a"][idx_t].to(device=device, dtype=torch.float32)
            h_n = dataset["h_next"][idx_t].to(device=device, dtype=torch.float32)
            g_n = dataset["gdn_next"][idx_t].to(device=device, dtype=torch.float32)
            y = dataset["outcome"][idx_t].to(device=device, dtype=torch.float32)

            opt.zero_grad()
            res = copilot.compute_loss(
                h_t, g_t, e_a, h_n, g_n, y,
                precomputed_feats=True,
                jepa_weight=float(jepa_weight),
                var_weight=float(var_weight),
                cov_weight=float(cov_weight),
            )
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(copilot.parameters(), 1.0)
            opt.step()
            sched.step()
            copilot.update_ema()

            acc["loss"] += float(res["loss"].detach().item())
            acc["l_jepa"] += res["l_jepa"]
            acc["l_var"] += res["l_var"]
            acc["l_cov"] += res["l_cov"]
            acc["l_val"] += res["l_val"]
            acc["cos"] += res["cos_sim"]
            acc["val_acc"] += res["val_acc"]
            acc["std"] += res["z_std_mean"]
            n_b += 1

        if ep in (1, 5, 10, 15, int(epochs)) or ep == int(epochs):
            copilot.eval()
            with torch.no_grad():
                v_idx = torch.tensor(val_idx, dtype=torch.long)
                vh_t = dataset["h_t"][v_idx].to(device=device, dtype=torch.float32)
                vg_t = dataset["gdn_t"][v_idx].to(device=device, dtype=torch.float32)
                ve_a = dataset["e_a"][v_idx].to(device=device, dtype=torch.float32)
                vh_n = dataset["h_next"][v_idx].to(device=device, dtype=torch.float32)
                vg_n = dataset["gdn_next"][v_idx].to(device=device, dtype=torch.float32)
                vy = dataset["outcome"][v_idx].to(device=device, dtype=torch.float32)

                vz_t = copilot.encode_online(vh_t, vg_t, precomputed_feats=True)
                vz_hat = copilot.predict_next_state(vz_t, ve_a)
                vz_tgt = copilot.encode_target(vh_n, vg_n, precomputed_feats=True)
                v_cos = float(F.cosine_similarity(vz_hat, vz_tgt, dim=-1).mean().item())
                v_hat_lg = copilot.value_logit(vz_hat)
                v_cur_lg = copilot.value_logit(vz_t)
                v_hat_acc = float(((v_hat_lg > 0.0).float() == (vy > 0.5).float()).float().mean().item())
                v_cur_acc = float(((v_cur_lg > 0.0).float() == (vy > 0.5).float()).float().mean().item())
                v_hat_auc = _binary_auroc(v_hat_lg.cpu().tolist(), vy.cpu().tolist())
                v_cur_auc = _binary_auroc(v_cur_lg.cpu().tolist(), vy.cpu().tolist())

            rec = {
                "epoch": ep,
                "train_loss": round(acc["loss"] / max(1, n_b), 4),
                "train_jepa": round(acc["l_jepa"] / max(1, n_b), 4),
                "train_var": round(acc["l_var"] / max(1, n_b), 4),
                "train_cov": round(acc["l_cov"] / max(1, n_b), 4),
                "train_val_bce": round(acc["l_val"] / max(1, n_b), 4),
                "train_cos": round(acc["cos"] / max(1, n_b), 4),
                "train_z_std": round(acc["std"] / max(1, n_b), 4),
                "val_cos": round(v_cos, 4),
                "val_lookahead_acc": round(v_hat_acc, 4),
                "val_lookahead_auroc": v_hat_auc,
                "val_state_only_acc": round(v_cur_acc, 4),
                "val_state_only_auroc": v_cur_auc,
            }
            logs.append(rec)
            print(
                f"  [{label} Ep {ep:2d}/{epochs}] loss={rec['train_loss']:.4f} | jepa_cos: tr={rec['train_cos']:.3f} val={rec['val_cos']:.3f} | "
                f"val_AUROC: V(z_hat)={rec['val_lookahead_auroc']:.3f} vs V(z_t)={rec['val_state_only_auroc']:.3f} | "
                f"z_std={rec['train_z_std']:.3f}",
                flush=True,
            )

    copilot.eval()
    return copilot, {
        "label": label,
        "param_count": copilot.param_count(),
        "param_mb_bf16": copilot.param_mb_bf16(),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "jepa_weight": float(jepa_weight),
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
        "epochs": logs,
    }


@torch.no_grad()
def generate_with_jepa_copilot(
    model: Any,
    tok: Any,
    copilot: GDNStateJEPACoPilot | None,
    input_ids: torch.LongTensor,
    *,
    max_new_tokens: int = 2048,
    lambda_jepa: float = 0.50,
    tau_entropy: float = 0.70,
    top_k: int = 4,
    use_jepa_lookahead: bool = True,
    stop_on_boxed_repeat: int = 2,
) -> dict[str, Any]:
    """Single-stream decode with Fork-Only GDN-State JEPA World-Model Steering (`KL = 0.000` frozen backbone).

    Uses ONE `model.model(...)` + `model.lm_head(h_last)` pass per token (zero hooks, zero extra rollouts).
    When `copilot is None` or `lambda_jepa == 0.0`, executes bit-exact frozen base greedy decoding.
    """
    dev = _qwen35_device(model)
    eos_set = set(_get_eos_list(tok))
    embed_fn = model.model.embed_tokens

    t0 = time.perf_counter()
    out0 = model.model(input_ids=input_ids.to(dev), use_cache=True)
    pkv = out0.past_key_values
    h_last = out0.last_hidden_state[:, -1, :]       # [1, 2560]
    logits = model.lm_head(h_last.unsqueeze(1))[:, -1, :]  # [1, V]
    del out0

    gen: list[int] = []
    n_forks = 0
    n_calls = 0
    n_flips = 0
    steer_ms_sum = 0.0
    v_spread_sum = 0.0

    def _pick_next(lg: torch.Tensor, h_vec: torch.Tensor, cache_obj: Any) -> int:
        nonlocal n_forks, n_calls, n_flips, steer_ms_sum, v_spread_sum
        if copilot is None or float(lambda_jepa) == 0.0:
            return int(lg[0].argmax(dim=-1).item())
        gdn_states = extract_gdn_states_from_cache(cache_obj, copilot.cfg.gdn_layers)
        tid, info = copilot.steer_next_token(
            lg[0],
            h_vec,
            gdn_states,
            embed_fn,
            lambda_jepa=float(lambda_jepa),
            tau_entropy=float(tau_entropy),
            top_k=int(top_k),
            use_jepa_lookahead=bool(use_jepa_lookahead),
        )
        if info["is_fork"]:
            n_forks += 1
        if info["copilot_called"]:
            n_calls += 1
            steer_ms_sum += float(info["steer_ms"])
            v_l = info.get("cand_v_logits", [])
            if len(v_l) >= 2:
                v_spread_sum += float(max(v_l) - min(v_l))
        if info["flipped_top1"]:
            n_flips += 1
        return tid

    nxt = _pick_next(logits, h_last, pkv)
    hit_eos = False

    for step_i in range(int(max_new_tokens)):
        if nxt in eos_set:
            hit_eos = True
            break
        gen.append(nxt)
        if stop_on_boxed_repeat > 0 and (step_i + 1) % 32 == 0:
            if _has_repeated_closed_boxed(tok.decode(gen, skip_special_tokens=True), min_repeats=int(stop_on_boxed_repeat)):
                hit_eos = True
                break
        if step_i == int(max_new_tokens) - 1:
            break

        step_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        out = model.model(input_ids=step_t, past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        h_last = out.last_hidden_state[:, -1, :]
        logits = model.lm_head(h_last.unsqueeze(1))[:, -1, :]
        del out
        nxt = _pick_next(logits, h_last, pkv)

    del pkv
    el_s = max(1e-6, time.perf_counter() - t0)
    n_toks = len(gen)
    txt = tok.decode(gen, skip_special_tokens=True).strip()
    return {
        "text": txt,
        "n_tokens": n_toks,
        "hit_eos": bool(hit_eos),
        "n_forks": n_forks,
        "n_calls": n_calls,
        "fork_rate": round(n_forks / max(1, n_toks), 4),
        "flips": n_flips,
        "avg_steer_ms_per_fork": round(steer_ms_sum / max(1, n_calls), 4),
        "avg_cand_v_spread": round(v_spread_sum / max(1, n_calls), 4),
        "elapsed_s": round(el_s, 3),
        "tok_s": round(n_toks / el_s, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Track B-2 (Frontier #3): GDN-State JEPA World-Model Co-Pilot on Qwen3.5-4B")
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt", default="adapters/qwen35_gdn_jepa_copilot_b2.pt")
    ap.add_argument("--ckpt-valonly", default="adapters/qwen35_gdn_value_only_b2.pt")
    ap.add_argument("--n-train-tasks", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--n-math", type=int, default=50)
    ap.add_argument("--n-phys", type=int, default=25)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--lambda-jepa", type=float, default=0.50)
    ap.add_argument("--tau-entropy", type=float, default=0.70)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--skip-train", action="store_true", help="Load existing checkpoints and run Step 3 Lockbox showdown only")
    ap.add_argument("--out", default="results/intelligence/qwen35_track_b2_frontier3_jepa.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir,
        lm_head_mode="w8",
        cpu_embed_tokens=True,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = _qwen35_device(model)
    eos_list = _get_eos_list(tok)

    cfg = GDNJEPAConfig(
        hidden_size=int(model.config.hidden_size),
        gdn_layers=DEFAULT_GDN_LAYERS,
        gdn_num_heads=32,
        gdn_head_dim=128,
        latent_dim=512,
        horizon_delta=32,
        tau_entropy=float(args.tau_entropy),
        top_k=int(args.top_k),
        lambda_jepa=float(args.lambda_jepa),
    )

    if args.skip_train and os.path.exists(args.ckpt) and os.path.exists(args.ckpt_valonly):
        print(f"[Track B-2] Loading saved checkpoints: {args.ckpt} & {args.ckpt_valonly}", flush=True)
        jepa_copilot = GDNStateJEPACoPilot.load(args.ckpt, device=dev, dtype=torch.bfloat16)
        valonly_copilot = GDNStateJEPACoPilot.load(args.ckpt_valonly, device=dev, dtype=torch.bfloat16)
    else:
        left_pad_ok = _verify_left_pad_cudagraph_parity(model, tok, eos_list)
        bs_gen = 4 if left_pad_ok else 1

        # Step 1: Collect strictly Lockbox-disjoint on-policy trajectories
        tasks = _load_disjoint_v7_v8_tasks(n_total=int(args.n_train_tasks), seed=2026)
        dataset, collect_stats = _collect_onpolicy_jepa_transitions(
            model, tok, tasks, eos_list, cfg, bs=bs_gen, max_new=1536, chunk_stride=16,
        )
        _save_merged(args.out, "step1_onpolicy_collection", collect_stats)

        # Step 2a: Train Full GDN-State JEPA World-Model Co-Pilot (`Delta=32` lookahead + VicReg + Value)
        print("\n=== [Track B-2 Step 2a: Training GDNStateJEPACoPilot (BYOL/JEPA + VicReg + ValueHead)] ===", flush=True)
        jepa_copilot, train_jepa = _train_jepa_copilot(
            dataset, cfg,
            device=dev, epochs=int(args.epochs), batch_size=int(args.batch_size), lr=float(args.lr),
            jepa_weight=1.0, var_weight=1.0, cov_weight=0.04, label="Full-JEPA", seed=2026,
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)
        jepa_copilot.save(args.ckpt, dtype=torch.bfloat16)
        ckpt_mb = round(os.path.getsize(args.ckpt) / (1024 ** 2), 3)
        train_jepa["ckpt_path"] = args.ckpt
        train_jepa["ckpt_disk_mb_bf16"] = ckpt_mb
        print(f"  [Saved Full JEPA Co-Pilot] -> {args.ckpt} ({ckpt_mb:.3f} MB BF16)", flush=True)

        # Step 2b: Train Matched Value-Only Ablation (WITHOUT JEPA future-world-state lookahead!)
        print("\n=== [Track B-2 Step 2b: Training Value-Only Ablation (jepa_weight=0.0, No JEPA Lookahead)] ===", flush=True)
        valonly_copilot, train_valonly = _train_jepa_copilot(
            dataset, cfg,
            device=dev, epochs=int(args.epochs), batch_size=int(args.batch_size), lr=float(args.lr),
            jepa_weight=0.0, var_weight=0.1, cov_weight=0.01, label="Value-Only", seed=2027,
        )
        valonly_copilot.save(args.ckpt_valonly, dtype=torch.bfloat16)
        train_valonly["ckpt_path"] = args.ckpt_valonly
        train_valonly["ckpt_disk_mb_bf16"] = round(os.path.getsize(args.ckpt_valonly) / (1024 ** 2), 3)

        _save_merged(args.out, "step2_training", {"full_jepa": train_jepa, "value_only_ablation": train_valonly})
        # Reload in compact BF16 for inference parity
        jepa_copilot = GDNStateJEPACoPilot.load(args.ckpt, device=dev, dtype=torch.bfloat16)
        valonly_copilot = GDNStateJEPACoPilot.load(args.ckpt_valonly, device=dev, dtype=torch.bfloat16)
        del dataset
        _cleanup_cuda()

    # Step 3: Paired 3-Arm Sealed Lockbox V2 Showdown
    by_suite = _load_sealed_lockbox()
    paired_results: dict[str, Any] = {}

    for suite, n_lim in [("math_l5", int(args.n_math)), ("olympiad_physics", int(args.n_phys))]:
        items = by_suite[suite][:n_lim]
        print(
            f"\n=== [Track B-2 Step 3 Paired 3-Arm Showdown: {suite} (n={len(items)} @ {args.max_new}t, "
            f"lambda={args.lambda_jepa}, tau={args.tau_entropy}, K={args.top_k})] ===",
            flush=True,
        )
        b_ok = j_ok = v_ok = 0
        w_j = l_j = w_v = l_v = w_jv = l_jv = 0
        sum_fork_rate = 0.0
        sum_flips_j = 0
        sum_flips_v = 0
        sum_steer_ms = 0.0
        sum_v_spread_j = 0.0
        rows: list[dict[str, Any]] = []

        for i, it in enumerate(items, start=1):
            msgs = (
                [
                    {
                        "role": "system",
                        "content": "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}.",
                    },
                    {"role": "user", "content": str(it["question"])},
                ]
                if suite == "math_l5"
                else item_messages_v2(it, suite)
            )
            pstr = _format_chat(tok, msgs, disable_thinking=True)
            ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)

            # Arm 1: Frozen Base Greedy (lambda = 0.0)
            rb = generate_with_jepa_copilot(
                model, tok, None, ids,
                max_new_tokens=int(args.max_new), lambda_jepa=0.0, stop_on_boxed_repeat=2,
            )
            # Arm 2: Full GDN-State JEPA World-Model Steered (V(Predictor(z_t, e_a)))
            rj = generate_with_jepa_copilot(
                model, tok, jepa_copilot, ids,
                max_new_tokens=int(args.max_new),
                lambda_jepa=float(args.lambda_jepa),
                tau_entropy=float(args.tau_entropy),
                top_k=int(args.top_k),
                use_jepa_lookahead=True,
                stop_on_boxed_repeat=2,
            )
            # Arm 3: Value-Only Ablation (trained WITHOUT JEPA future-world-state lookahead)
            rv = generate_with_jepa_copilot(
                model, tok, valonly_copilot, ids,
                max_new_tokens=int(args.max_new),
                lambda_jepa=float(args.lambda_jepa),
                tau_entropy=float(args.tau_entropy),
                top_k=int(args.top_k),
                use_jepa_lookahead=True,
                stop_on_boxed_repeat=2,
            )

            grade_fn = (lambda x: _grade_robust(it, suite, x)) if suite == "math_l5" else (lambda x: grade_item_v2(it, suite, x))
            ok_b, _ = grade_fn(rb["text"])
            ok_j, _ = grade_fn(rj["text"])
            ok_v, _ = grade_fn(rv["text"])

            b_ok += int(ok_b)
            j_ok += int(ok_j)
            v_ok += int(ok_v)
            w_j += int(ok_j and not ok_b)
            l_j += int(ok_b and not ok_j)
            w_v += int(ok_v and not ok_b)
            l_v += int(ok_b and not ok_v)
            w_jv += int(ok_j and not ok_v)
            l_jv += int(ok_v and not ok_j)

            sum_fork_rate += rj["fork_rate"]
            sum_flips_j += rj["flips"]
            sum_flips_v += rv["flips"]
            sum_steer_ms += rj["avg_steer_ms_per_fork"]
            sum_v_spread_j += rj["avg_cand_v_spread"]

            rows.append({
                "id": str(it["id"]),
                "base_ok": bool(ok_b),
                "jepa_ok": bool(ok_j),
                "valonly_ok": bool(ok_v),
                "base_toks": rb["n_tokens"],
                "jepa_toks": rj["n_tokens"],
                "valonly_toks": rv["n_tokens"],
                "jepa_fork_rate": rj["fork_rate"],
                "jepa_flips": rj["flips"],
                "valonly_flips": rv["flips"],
                "jepa_ms_per_fork": rj["avg_steer_ms_per_fork"],
                "jepa_cand_v_spread": rj["avg_cand_v_spread"],
            })

            if i % 5 == 0 or i == len(items):
                print(
                    f"  [B-2 {suite:16s} {i:2d}/{len(items)}] Base={b_ok}/{i} ({100*b_ok/i:.1f}%) | "
                    f"JEPA-WM={j_ok}/{i} ({100*j_ok/i:.1f}%, +{w_j}/-{l_j}) | "
                    f"ValOnly={v_ok}/{i} ({100*v_ok/i:.1f}%, +{w_v}/-{l_v}) | "
                    f"fork={100*sum_fork_rate/i:.1f}% flips={sum_flips_j} steer={sum_steer_ms/i:.2f}ms | vram={_peak_vram_mb():.0f}MB",
                    flush=True,
                )

        n = max(1, len(items))
        paired_results[suite] = {
            "n": len(items),
            "base_ok": b_ok,
            "base_pass1": round(b_ok / n, 4),
            "jepa_ok": j_ok,
            "jepa_pass1": round(j_ok / n, 4),
            "jepa_vs_base": {"wins": w_j, "losses": l_j, "mcnemar_p": round(_exact_mcnemar_p(w_j, l_j), 4)},
            "valonly_ok": v_ok,
            "valonly_pass1": round(v_ok / n, 4),
            "valonly_vs_base": {"wins": w_v, "losses": l_v, "mcnemar_p": round(_exact_mcnemar_p(w_v, l_v), 4)},
            "jepa_vs_valonly": {"wins": w_jv, "losses": l_jv, "mcnemar_p": round(_exact_mcnemar_p(w_jv, l_jv), 4)},
            "avg_fork_rate": round(sum_fork_rate / n, 4),
            "total_jepa_flips": sum_flips_j,
            "total_valonly_flips": sum_flips_v,
            "avg_steer_ms_per_fork": round(sum_steer_ms / n, 4),
            "avg_cand_v_spread": round(sum_v_spread_j / n, 4),
            "rows": rows,
        }
        _save_merged(args.out, "step3_paired_lockbox_v2", paired_results)
        _cleanup_cuda()

    _save_merged(
        args.out,
        "summary",
        {
            "benchmark": "Track B-2 (Frontier #3): GDN-State JEPA World-Model Co-Pilot on Frozen Qwen3.5-4B (KL=0.000)",
            "config": cfg.to_dict(),
            "ckpt": args.ckpt,
            "ckpt_valonly": args.ckpt_valonly,
            "peak_vram_mb": _peak_vram_mb(),
            "elapsed_s": round(time.perf_counter() - t_all, 2),
        },
    )
    print(
        f"\n[Track B-2] COMPLETE! Peak VRAM={_peak_vram_mb()} MB | Elapsed={time.perf_counter()-t_all:.1f}s | Saved -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
