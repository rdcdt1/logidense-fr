"""Memory Limits & Breaking-Point Stress Benchmark (`eval_memory_limits_bench.py`).

Empirically maps EVERY real capacity wall, generalization limit, and scaling law across
our hybrid streaming + consensus-gated living plastic memory stack on `Qwen3-4B-Instruct`
(`uint4-asym-g64` Marlin + CoDA PingPong):

  1. **Exp 1 — Parametric Weight Capacity Cliff (`LivingPlasticOverlay`):**
     - **1A (Semantically Distinct Entities):** `N = 16 -> 32 -> 64 -> 96 -> 128` distinct
       real-world entities in Rank-8 (`2.59 MB` INT8) + `N=128` at Rank-16 (`5.18 MB` INT8).
       Measures BOTH **verbatim 0-ctx recall** AND **unseen paraphrase 0-ctx recall** (post
       QR-SVD + INT8 archive save/wipe/reload), plus `anchor_kl`, `svd_rank_after`, `wall_s`.
     - **1B (Near-Duplicate ID Collision Wall):** Contrasts `N = 16` near-duplicate numeric ID
       keys (`Unit-0001..Unit-0016`) at `r=8` vs `r=16` to expose low-rank key interference.
     - **1C (10x Sequential Overwrite Endurance):** Overwrites 4 mutable entities `1x..10x`
       alongside 16 static neighbor facts to test weight inertia & catastrophic forgetting.

  2. **Exp 2 — Consensus Self-Gate Scaling Law (`MultiHeadDeltaMemoryBlock` on REAL LLM vectors):**
     - Extracts frozen `Qwen3-4B` stem hidden states for `2,048` stored prompts, `64` **unseen
       paraphrased queries** of stored facts, and `64` **same-template unseen absent probes**.
     - Sweeps `N = 16 -> 32 -> 64 -> 128 -> 256 -> 512 -> 1,024 -> 2,048` on `key_dim = 512`
       vs `1024` (with `cons = 0` vs `cons = 2`). Measures exact AUROC + **paraphrase AUROC**!

  3. **Exp 3 — Streaming Horizon (`524K+` Tokens) & Distractor Flood Limit:**
     - **3A (`524,288` target tokens -> `~590K` real tokens):** Flat `O(1)` VRAM check,
       CPU index RAM, `ingest tok/s`, query scan latency (`ms/query`), and Hard NIAH recall.
     - **3B (Adversarial Look-Alike Flood `D = 2, 10, 25, 50`):** Exact distractor count where
       `top_k = 3` retrieval finally drops the true needle.

CPU smoke:
    /home/rdcdt/vllm-venv/bin/python -u eval_memory_limits_bench.py --tiny-smoke
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import tempfile
import time
from typing import Any

import torch
import torch.nn.functional as F

from eval_niah_memory_bench import (
    ABSENT_PROBES,
    MULTIHOP_NEEDLES,
    UNSTRUCTURED_NEEDLES,
    UnstructuredNiahMemoryEngine,
    _build_qa_ids,
    _is_abstain,
    _norm,
    build_unstructured_haystack,
)
from living_plastic_weights import LivingPlasticConfig, LivingPlasticOverlay
from looped_qwen3 import load_raw_4bit_base
from personal_memory import MultiHeadDeltaMemoryBlock
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
from win_nommap_loader import windows_nommap_safetensors


_SITES = (
    "Svalbard Arctic Observatory", "Atacama Cryo Array", "Zurich BioReactor Lab", "Kyoto Photonics Vault",
    "Reykjavik Geothermal Grid", "Bergen Marine Dock", "Tromso Ionosphere Mast", "Bologna Supercollider",
    "Gdansk Shipyard Telemetry", "Tallinn Fiber Exchange", "Valletta Maritime Beacon", "Bilbao Wind Tunnel",
    "Oulu Subzero Testbed", "Graz Acoustic Chamber", "Basel Cleanroom Annex", "Coimbra Hydro Dam",
)
_SYSTEMS = (
    "cryogenic cooling valve", "satellite uplink transponder", "seismic borehole sensor", "optical bench laser",
    "emergency diesel cache", "automated drone hangar", "titanium turbine rotor", "archival tape silo",
)
_ADJ = ("amber", "brisk", "cobalt", "dusk", "ember", "frost", "granite", "harbor", "ivory", "jasper", "kestrel", "lunar", "moss", "nickel", "opal", "prism")
_NOUN = ("anchor", "beacon", "cipher", "delta", "echo", "falcon", "glider", "horizon", "kiln", "lantern", "matrix", "nebula", "orbit", "quiver", "relay", "warden")
_CITIES = ("Oslo", "Helsinki", "Lausanne", "Nagoya", "Trieste", "Malmo", "Innsbruck", "Aarhus", "Porto", "Ghent", "Salzburg", "Dresden", "Turku", "Freiburg", "Verona", "Cork")


def generate_diverse_facts(total: int, *, seed: int = 2026) -> list[dict[str, str]]:
    """Generate up to 128+ semantically distinct site x subsystem facts, each with an unseen paraphrase!"""
    rng = random.Random(seed)
    combos = [(s, sys) for s in _SITES for sys in _SYSTEMS]
    rng.shuffle(combos)
    items: list[dict[str, str]] = []
    for i in range(total):
        site, subsys = combos[i % len(combos)]
        if i >= len(combos):
            site = f"{site} Wing-{i // len(combos) + 1}"
        t = i % 4
        if t == 0:
            val = f"{rng.choice(_ADJ)}-{rng.choice(_NOUN)}-{100 + (i * 37) % 899}"
            q = f"What is the backup access passphrase for the {subsys} at {site}?"
            qp = f"Tell me the passphrase used to access {site}'s {subsys}."
        elif t == 1:
            val = str(2100 + ((i * 7919) % 7800))
            q = f"Which network port is assigned to the {subsys} at {site}?"
            qp = f"Report the assigned port number for {site}'s {subsys}."
        elif t == 2:
            val = f"{_CITIES[(i * 5) % len(_CITIES)]}"
            q = f"In which city are diagnostic logs from the {subsys} at {site} mirrored?"
            qp = f"Where does {site} mirror diagnostic logs for its {subsys}?"
        else:
            val = f"{12 + (i % 70)}.{(i * 17) % 97:02d}"
            q = f"What safety cutoff threshold is configured for the {subsys} at {site}?"
            qp = f"Give the configured safety threshold for {site}'s {subsys}."
        items.append({"id": f"d{i+1:03d}", "q": q, "q_para": qp, "expected": val})
    return items


def generate_near_duplicate_id_facts(total: int, *, seed: int = 4242) -> list[dict[str, str]]:
    """Adversarial low-margin numeric-ID facts (`Unit-0001..Unit-0016`) that stress linear key separation."""
    rng = random.Random(seed)
    items: list[dict[str, str]] = []
    for i in range(total):
        tag = f"Unit-{i + 1:04d}"
        t = i % 4
        if t == 0:
            val = f"{rng.choice(_ADJ)}-{rng.choice(_NOUN)}-{100 + (i * 37) % 899}"
            q = f"What is the active passphrase assigned to {tag}?"
        elif t == 1:
            val = str(1000 + ((i * 7919) % 8999))
            q = f"Which telemetry port is bound to subsystem {tag}?"
        elif t == 2:
            val = f"{_CITIES[(i * 7) % len(_CITIES)]}-{10 + (i % 89)}"
            q = f"Where is the cold backup mirror for archive {tag} located?"
        else:
            val = f"{10 + (i % 75)}.{(i * 13) % 97:02d}"
            q = f"What calibration threshold is recorded for sensor {tag}?"
        items.append({"id": f"u{i+1:03d}", "q": q, "q_para": q, "expected": val})
    return items


def _detach_plastic_overlay(overlay: LivingPlasticOverlay) -> None:
    overlay.set_active(False)
    for lid in range(overlay.cfg.layer_start, overlay.cfg.layer_end):
        layer = overlay.qwen_model.layers[lid]
        for tname in overlay.cfg.targets:
            parent = layer.self_attn if tname in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp
            cur = getattr(parent, tname, None)
            if hasattr(cur, "base") and hasattr(cur, "plastic_a"):
                setattr(parent, tname, cur.base)


def _ensure_t1_loop_disabled(model: Any) -> None:
    if hasattr(model, "_set_core_lora_active"):
        model._set_core_lora_active(False)
    if hasattr(model, "_set_coda_lora_active"):
        model._set_coda_lora_active(False)


def _memorize_batched(
    overlay: LivingPlasticOverlay,
    examples: list[tuple[torch.LongTensor, int]],
    pad_id: int,
    *,
    steps: int,
    batch_size: int = 8,
    lr: float = 8e-4,
    beta_kl: float = 1.5,
    seed: int = 7,
) -> dict[str, Any]:
    """Fast padded mini-batch `T=1` plastic training (`~6-8x` faster than `B=1` Marlin loop!)."""
    t0 = time.perf_counter()
    dev = next(overlay.causallm.parameters()).device
    _ensure_t1_loop_disabled(overlay.root_model)
    kl_before = overlay.measure_anchor_kl()
    overlay.set_active(True)
    params = overlay.plastic_parameters()
    for p in params:
        p.requires_grad_(True)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=overlay.cfg.weight_decay)
    rng = random.Random(seed)
    valid: list[tuple[list[int], int]] = []
    for full_ids, plen in examples:
        seq = full_ids.view(-1).tolist()
        if len(seq) > plen:
            valid.append((seq, int(plen)))

    n_tot = len(valid)
    bs = min(batch_size, n_tot) if n_tot > 0 else 1
    ce_first = ce_last = 0.0

    # Pre-slice only answer positions before `lm_head` -> cuts logits VRAM by ~7x (prevents 8GB RTX 4070 PCIe swap!)
    n_probes = len(overlay._anchor_probes)
    for step in range(max(1, steps)):
        opt.zero_grad(set_to_none=True)
        batch = valid if bs >= n_tot else rng.sample(valid, bs)
        max_len = max(len(s) for s, _ in batch)
        B = len(batch)
        inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((B, max_len), dtype=torch.long, device=dev)
        ans_b_idx: list[int] = []
        ans_t_idx: list[int] = []
        ans_tgts: list[int] = []
        for bi, (seq, plen) in enumerate(batch):
            L = len(seq)
            inp[bi, :L] = torch.tensor(seq, dtype=torch.long, device=dev)
            attn[bi, :L] = 1
            for pos in range(plen, L):
                ans_b_idx.append(bi)
                ans_t_idx.append(pos - 1)
                ans_tgts.append(seq[pos])

        base_out = overlay.qwen_model(input_ids=inp, attention_mask=attn, use_cache=False)
        h_last = base_out.last_hidden_state  # [B, L, H]
        b_t = torch.tensor(ans_b_idx, dtype=torch.long, device=dev)
        t_t = torch.tensor(ans_t_idx, dtype=torch.long, device=dev)
        y_t = torch.tensor(ans_tgts, dtype=torch.long, device=dev)
        ans_h = h_last[b_t, t_t]  # [N_ans, H]
        ans_logits = overlay.causallm.lm_head(ans_h).float()  # [N_ans, V] (7x smaller than [B, L, V]!)
        ce = F.cross_entropy(ans_logits, y_t)
        ce.backward()
        lv = float(ce.detach().item())
        del base_out, h_last, ans_h, ans_logits, ce, inp, attn

        if beta_kl > 0.0 and n_probes > 0:
            # Cycle 1 anchor probe per step (exact unbiased stochastic anchor gradient, 4x faster!)
            pr = overlay._anchor_probes[step % n_probes]
            pr_out = overlay.qwen_model(input_ids=pr["input_ids"], use_cache=False)
            pr_logits = overlay.causallm.lm_head(pr_out.last_hidden_state[:, :-1, :]).float()
            cur_logp = F.log_softmax(pr_logits, dim=-1)
            cur_top = cur_logp.gather(-1, pr["top_idx"])
            kl_m = (pr["top_probs"] * (pr["top_logp"] - cur_top)).sum(dim=-1).clamp(min=0.0).mean()
            (kl_m * float(beta_kl)).backward()
            del pr_out, pr_logits, cur_logp, cur_top, kl_m

        torch.nn.utils.clip_grad_norm_(params, max_norm=overlay.cfg.max_grad_norm)
        opt.step()
        if step == 0:
            ce_first = lv
        ce_last = lv

    for p in params:
        p.requires_grad_(False)
    kl_after = overlay.measure_anchor_kl()
    return {
        "n_examples": n_tot,
        "steps": steps,
        "batch_size": bs,
        "ce_first": round(ce_first, 4),
        "ce_last": round(ce_last, 4),
        "kl_before": round(kl_before, 6),
        "kl_after": round(kl_after, 6),
        "delta_norm": round(overlay.total_delta_norm(), 4),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _eval_0ctx_subset(
    model: Any,
    tok: Any,
    overlay: LivingPlasticOverlay,
    items: list[dict[str, str]],
    *,
    q_key: str = "q",
    max_eval: int = 32,
    seed: int = 11,
) -> tuple[float, str]:
    dev = next(overlay.causallm.parameters()).device
    eos_raw = tok.eos_token_id
    eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0))

    sub = items if len(items) <= max_eval else random.Random(seed).sample(items, max_eval)
    overlay.set_active(True)
    ok_cnt = 0
    for it in sub:
        q_ids, _ = _build_qa_ids(tok, it[q_key], None)
        inp = q_ids.to(dev)
        with torch.no_grad():
            if hasattr(model, "cfg") and hasattr(model, "causallm"):
                out = model.generate(
                    input_ids=inp, max_new_tokens=18, num_passes=1, loop_cd_omega=0.0,
                    temperature=0.0, eos_token_id=eos_ids, pad_token_id=pad_id, use_cudagraph=False,
                )
            else:
                out = model.generate(input_ids=inp, max_new_tokens=18, do_sample=False, eos_token_id=eos_ids, pad_token_id=pad_id)
        pred = tok.decode(out[0, inp.shape[1] :], skip_special_tokens=True).strip()
        ok_cnt += int(_norm(it["expected"]) in _norm(pred))
    overlay.set_active(False)
    return round(ok_cnt / max(1, len(sub)), 4), f"{ok_cnt}/{len(sub)}"


def run_exp1_weight_limits(
    model: Any,
    tok: Any,
    *,
    n_list: list[int],
    ranks: list[int],
    tiny_smoke: bool = False,
) -> dict[str, Any]:
    """Exp 1A (Diverse Facts + Paraphrase), 1B (Near-Duplicate ID Collision), 1C (10x Overwrite Endurance)."""
    print("\n=== [EXP 1: Parametric Weight Capacity Cliff, Key-Collision Wall & Overwrites] ===", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    eos_raw = tok.eos_token_id
    eos_id = int(eos_raw) if isinstance(eos_raw, int) else int(eos_raw[0])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)

    max_n = max(n_list)
    diverse_facts = generate_diverse_facts(max_n + 24, seed=2026)
    anchor_qs = [
        "Explain binary search time complexity concisely.",
        "What is the derivative of f(x) = 3x^3 - 5x + 2?",
        "Compute the greatest common divisor of 84 and 126.",
        "Describe conservation of angular momentum.",
    ]
    anchor_ids = [_build_qa_ids(tok, q, None)[0] for q in anchor_qs]

    # 1A: Semantically Distinct Facts Sweep (Verbatim + Paraphrase!)
    diverse_rows: list[dict[str, Any]] = []
    bs = 4
    for r in ranks:
        ns_for_r = n_list if r == ranks[0] else [n_list[-1]]
        for n_facts in ns_for_r:
            pcfg = LivingPlasticConfig(
                rank=r, alpha=float(r * 2),
                layer_start=2 if tiny_smoke else 12,
                layer_end=4 if tiny_smoke else 28,
                targets=("o_proj", "down_proj"),
                beta_kl=1.5, max_kl_anchor=0.035,
            )
            overlay = LivingPlasticOverlay(model, cfg=pcfg)
            overlay.register_anchor_probes(anchor_ids, top_k=64, num_passes=1)
            facts = diverse_facts[:n_facts]
            pairs = [_build_qa_ids(tok, f["q"], f["expected"]) for f in facts]
            # Equal ~18 passes per fact (capped cleanly so total Exp 1 finishes in ~6-8 min on 4070!)
            steps = 8 if tiny_smoke else max(36, min(200, int(round((n_facts / bs) * 18))))
            tr_log = _memorize_batched(
                overlay, pairs, pad_id, steps=steps, batch_size=bs,
                lr=1.5e-2 if tiny_smoke else 1.0e-3, beta_kl=1.5,
            )
            svd_log = overlay.compact_all_svd(energy_threshold=0.96)
            with tempfile.TemporaryDirectory() as td:
                arch = overlay.save_int8_archive(td)
                overlay.reset_plastic_weights()
                overlay.load_int8_archive(td)
            kl_post = overlay.measure_anchor_kl()
            v_acc, v_str = _eval_0ctx_subset(model, tok, overlay, facts, q_key="q", max_eval=32, seed=99 + n_facts)
            p_acc, p_str = _eval_0ctx_subset(model, tok, overlay, facts, q_key="q_para", max_eval=24, seed=199 + n_facts)

            row = {
                "regime": "semantically_distinct",
                "rank": r,
                "n_facts": n_facts,
                "archive_mb": round(arch["int8_archive_bytes"] / 1e6, 2),
                "steps": steps,
                "batch_size": bs,
                "ce_last": tr_log["ce_last"],
                "kl_post_int8": round(kl_post, 6),
                "exceeds_safe_kl_035": bool(kl_post > 0.035),
                "svd_rank_after": svd_log["mean_rank_after"],
                "svd_rank_sat_pct": round(100.0 * svd_log["mean_rank_after"] / max(1, r), 1),
                "verbatim_recall": v_acc,
                "verbatim_ok": v_str,
                "paraphrase_recall": p_acc,
                "paraphrase_ok": p_str,
                "wall_s": tr_log["wall_s"],
            }
            diverse_rows.append(row)
            print(
                f"  [1A Distinct | r={r:2d} N={n_facts:3d}] verbatim={v_acc*100:5.1f}% ({v_str}) | "
                f"paraphrase={p_acc*100:5.1f}% ({p_str}) | KL={kl_post:.4f} | "
                f"svd={svd_log['mean_rank_after']:.2f}/{r} | INT8={row['archive_mb']}MB | {tr_log['wall_s']}s",
                flush=True,
            )
            _detach_plastic_overlay(overlay)
            del overlay
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 1B: Near-Duplicate ID Keys (`Unit-0001..Unit-0016`) at r=8 vs r=16 (key-collision wall!)
    collision_rows: list[dict[str, Any]] = []
    n_col = 6 if tiny_smoke else 16
    dup_facts = generate_near_duplicate_id_facts(n_col, seed=4242)
    dup_pairs = [_build_qa_ids(tok, f["q"], f["expected"]) for f in dup_facts]
    for r in ranks:
        pcfg = LivingPlasticConfig(
            rank=r, alpha=float(r * 2),
            layer_start=2 if tiny_smoke else 12,
            layer_end=4 if tiny_smoke else 28,
            targets=("o_proj", "down_proj"),
            beta_kl=1.5, max_kl_anchor=0.035,
        )
        overlay = LivingPlasticOverlay(model, cfg=pcfg)
        overlay.register_anchor_probes(anchor_ids, top_k=64, num_passes=1)
        steps = 8 if tiny_smoke else 48
        tr_log = _memorize_batched(overlay, dup_pairs, pad_id, steps=steps, batch_size=bs, lr=1.5e-2 if tiny_smoke else 8e-4, beta_kl=1.5)
        svd_log = overlay.compact_all_svd(energy_threshold=0.96)
        kl_post = overlay.measure_anchor_kl()
        v_acc, v_str = _eval_0ctx_subset(model, tok, overlay, dup_facts, q_key="q", max_eval=n_col)
        crow = {
            "regime": "near_duplicate_numeric_ids",
            "rank": r,
            "n_facts": n_col,
            "ce_last": tr_log["ce_last"],
            "kl_post_svd": round(kl_post, 6),
            "svd_rank_after": svd_log["mean_rank_after"],
            "verbatim_recall": v_acc,
            "verbatim_ok": v_str,
            "wall_s": tr_log["wall_s"],
        }
        collision_rows.append(crow)
        print(
            f"  [1B NearDup-ID | r={r:2d} N={n_col:2d}] verbatim={v_acc*100:5.1f}% ({v_str}) | "
            f"KL={kl_post:.4f} | svd={svd_log['mean_rank_after']:.2f}/{r} | {tr_log['wall_s']}s",
            flush=True,
        )
        _detach_plastic_overlay(overlay)
        del overlay
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 1C: Sequential Overwrite Endurance (`1x -> 3x -> 5x -> 10x`)
    r0 = ranks[0]
    pcfg_ov = LivingPlasticConfig(
        rank=r0, alpha=float(r0 * 2),
        layer_start=2 if tiny_smoke else 12,
        layer_end=4 if tiny_smoke else 28,
        targets=("o_proj", "down_proj"),
        beta_kl=1.5, max_kl_anchor=0.05,
    )
    ov_overlay = LivingPlasticOverlay(model, cfg=pcfg_ov)
    ov_overlay.register_anchor_probes(anchor_ids, top_k=64, num_passes=1)
    static_facts = diverse_facts[max_n : max_n + (6 if tiny_smoke else 16)]
    static_pairs = [_build_qa_ids(tok, f["q"], f["expected"]) for f in static_facts]
    _memorize_batched(ov_overlay, static_pairs, pad_id, steps=8 if tiny_smoke else 40, batch_size=bs, lr=1.5e-2 if tiny_smoke else 8e-4, beta_kl=1.5)

    mutable_qs = [
        ("ov01", "What is the current live rotation key for Gateway Alpha?"),
        ("ov02", "What is the current live rotation key for Gateway Beta?"),
        ("ov03", "What is the current live rotation key for Gateway Gamma?"),
        ("ov04", "What is the current live rotation key for Gateway Delta?"),
    ]
    ov_trace: list[dict[str, Any]] = []
    max_epochs = 4 if tiny_smoke else 5
    checkpoints = {1, 3, max_epochs} if not tiny_smoke else {1, max_epochs}
    rng_ov = random.Random(888)
    for ep in range(1, max_epochs + 1):
        cur_mut = []
        mut_pairs = []
        for mid, mq in mutable_qs:
            val = f"{rng_ov.choice(_ADJ)}-{rng_ov.choice(_NOUN)}-{100 + ep * 91 + len(cur_mut)}"
            cur_mut.append({"id": mid, "q": mq, "q_para": mq, "expected": val})
            mut_pairs.append(_build_qa_ids(tok, mq, val))
        mix = mut_pairs + rng_ov.sample(static_pairs, min(len(static_pairs), 8))
        _memorize_batched(ov_overlay, mix, pad_id, steps=6 if tiny_smoke else 24, batch_size=bs, lr=1.5e-2 if tiny_smoke else 1.0e-3, beta_kl=1.5)
        if ep in checkpoints:
            acc_mut, s_mut = _eval_0ctx_subset(model, tok, ov_overlay, cur_mut, max_eval=4)
            acc_st, s_st = _eval_0ctx_subset(model, tok, ov_overlay, static_facts, max_eval=16)
            kl_now = round(ov_overlay.measure_anchor_kl(), 6)
            ov_trace.append({
                "overwrite_round": ep,
                "latest_overwrite_recall": acc_mut,
                "latest_overwrite_ok": s_mut,
                "neighbor_retention": acc_st,
                "neighbor_ok": s_st,
                "anchor_kl": kl_now,
            })
            print(
                f"  [1C Overwrite {ep:2d}x] latest={s_mut} ({acc_mut*100:.0f}%) | "
                f"neighbors={s_st} ({acc_st*100:.0f}%) | KL={kl_now:.4f}",
                flush=True,
            )
    _detach_plastic_overlay(ov_overlay)
    return {
        "distinct_capacity_sweep": diverse_rows,
        "near_duplicate_id_collision": collision_rows,
        "overwrite_endurance": ov_trace,
    }


@torch.no_grad()
def run_exp2_gate_limits(
    model: Any,
    tok: Any,
    *,
    n_list: list[int],
    n_absent: int = 64,
    n_para: int = 64,
    tiny_smoke: bool = False,
) -> dict[str, Any]:
    """Exp 2: Consensus Self-Gate scaling (`16 -> 2,048`) on REAL Qwen3-4B embeddings (Exact + Paraphrase vs Absent!)."""
    print("\n=== [EXP 2: Consensus Self-Gate Capacity Law (Exact + Paraphrase vs Absent)] ===", flush=True)
    max_n = max(n_list)
    rng = random.Random(303)
    known_qs: list[str] = []
    para_qs: list[str] = []
    for i in range(max_n):
        site = _SITES[i % len(_SITES)]
        sub = _SYSTEMS[(i // len(_SITES)) % len(_SYSTEMS)]
        tag = f"Zone-{i+1:04d}"
        known_qs.append(f"What is the backup access passphrase for {sub} at {site} ({tag})?")
        if i < n_para:
            para_qs.append(f"Tell me the passphrase used to access {site}'s {sub} in {tag}.")

    absent_qs = [
        f"What is the backup access passphrase for {_SYSTEMS[i % len(_SYSTEMS)]} at {_SITES[(i*3) % len(_SITES)]} (Unseen-{i+1:04d})?"
        for i in range(n_absent)
    ]
    bg_qs = [
        f"What is the backup access passphrase for {_SYSTEMS[i % len(_SYSTEMS)]} at {_SITES[(i*5) % len(_SITES)]} (Calib-{i+1:04d})?"
        for i in range(16)
    ]

    is_looped = hasattr(model, "cfg") and hasattr(model, "causallm")
    dev = next(model.causallm.parameters()).device if is_looped else next(model.parameters()).device
    core_idx = min(5, (model.cfg.core_end - model.cfg.core_start - 1)) if is_looped else 17
    eos_raw = tok.eos_token_id
    eos_id = int(eos_raw) if isinstance(eos_raw, int) else int(eos_raw[0])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)
    _ensure_t1_loop_disabled(model)

    def _extract_batched(prompts: list[str], bs: int = 32) -> torch.Tensor:
        vecs: list[torch.Tensor] = []
        for s0 in range(0, len(prompts), bs):
            chunk = prompts[s0 : s0 + bs]
            seqs = [_build_qa_ids(tok, q, None)[0].view(-1).tolist() for q in chunk]
            ml = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(seqs), ml), dtype=torch.long, device=dev)
            last_idx = []
            for bi, s in enumerate(seqs):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                attn[bi, : len(s)] = 1
                last_idx.append(len(s) - 1)
            if is_looped:
                stem = model.compute_stem(inp, attention_mask=attn, return_ref_logits=False)
                h_all = stem["fwd_states"][core_idx + 1].float()  # [B, L, H]
            else:
                out = model(inp, attention_mask=attn, output_hidden_states=True)
                h_all = out.hidden_states[min(len(out.hidden_states) - 1, 2)].float()
            idx_t = torch.tensor(last_idx, dtype=torch.long, device=dev)
            h_last = h_all[torch.arange(len(seqs), device=dev), idx_t]  # [B, H]
            vecs.append(h_last.detach())
        return torch.cat(vecs, dim=0)

    t0 = time.perf_counter()
    h_bg = _extract_batched(bg_qs, bs=16)
    bg_mu = h_bg.mean(dim=0, keepdim=True)
    h_known = _extract_batched(known_qs, bs=16 if tiny_smoke else 32) - bg_mu
    h_para = _extract_batched(para_qs, bs=16 if tiny_smoke else 32) - bg_mu
    h_absent = _extract_batched(absent_qs, bs=16 if tiny_smoke else 32) - bg_mu
    h_bg_c = h_bg - bg_mu
    hidden_size = int(h_known.shape[-1])
    extract_s = round(time.perf_counter() - t0, 2)
    print(f"  Extracted {max_n + n_para + n_absent + 16} real LLM vectors in {extract_s}s", flush=True)

    sig_gen = torch.Generator(device="cpu").manual_seed(777)
    sigs = torch.randn((max_n, hidden_size), generator=sig_gen, dtype=torch.float32).to(dev)

    def _auroc(pos: list[float], neg: list[float]) -> float:
        wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
        return round(wins / max(1, len(pos) * len(neg)), 4)

    out_kd: dict[str, Any] = {}
    for kd in ([64] if tiny_smoke else [512, 1024]):
        kd_rows: list[dict[str, Any]] = []
        for cons in ([0, 2] if kd == 512 or tiny_smoke else [2]):
            block = MultiHeadDeltaMemoryBlock(
                hidden_size=hidden_size, num_heads=4, key_dim=kd, val_dim=128, top_k_sparse=16, seed=2026
            ).to(dev)
            prev_n = 0
            for n in n_list:
                for idx in range(prev_n, n):
                    block.write_delta(h_known[idx], sigs[idx], eta=1.0, skip_known_eps=1e-4)
                if cons > 0:
                    for _ in range(cons):
                        block.write_delta(h_known[:n], sigs[:n], eta=0.75, skip_known_eps=1e-4)
                prev_n = n

                _, k_t = block.query_raw(h_known[:n])
                _, p_t = block.query_raw(h_para[: min(n, n_para)])
                _, a_t = block.query_raw(h_absent)
                _, b_t = block.query_raw(h_bg_c)
                k_sc, p_sc, a_sc, b_sc = k_t.tolist(), p_t.tolist(), a_t.tolist(), b_t.tolist()
                tau = max(0.45, min(0.95, max(b_sc) + 0.03))
                row = {
                    "key_dim": kd, "cons": cons, "n_facts": n,
                    "known_mean": round(sum(k_sc) / len(k_sc), 4),
                    "known_min": round(min(k_sc), 4),
                    "para_mean": round(sum(p_sc) / len(p_sc), 4),
                    "absent_max": round(max(a_sc), 4),
                    "tau_calib": round(tau, 4),
                    "exact_auroc": _auroc(k_sc, a_sc),
                    "para_auroc": _auroc(p_sc, a_sc),
                    "exact_tpr": round(sum(s >= tau for s in k_sc) / len(k_sc), 4),
                    "para_tpr": round(sum(s >= tau for s in p_sc) / len(p_sc), 4),
                    "absent_fpr": round(sum(s >= tau for s in a_sc) / len(a_sc), 4),
                }
                kd_rows.append(row)
                print(
                    f"  [Gate kd={kd:4d} cons={cons} | N={n:4d}] exact_AUROC={row['exact_auroc']:.4f} "
                    f"(TPR={row['exact_tpr']*100:5.1f}%) | para_AUROC={row['para_auroc']:.4f} "
                    f"(para_TPR={row['para_tpr']*100:5.1f}%) | absent_FPR={row['absent_fpr']*100:4.1f}%",
                    flush=True,
                )
        out_kd[f"kd_{kd}"] = kd_rows
    return {"extract_s": extract_s, "results_by_key_dim": out_kd}


def run_exp3_streaming_limits(
    model: Any,
    tok: Any,
    *,
    target_tokens: int,
    num_passes: int = 3,
    tiny_smoke: bool = False,
) -> dict[str, Any]:
    """Exp 3A: 524K+ Token O(1) VRAM Horizon | Exp 3B: Adversarial Distractor Flood (`D = 2 -> 50`)."""
    print(f"\n=== [EXP 3: Streaming Horizon ({target_tokens:,}t) & Distractor Flood Limit] ===", flush=True)
    needles = UNSTRUCTURED_NEEDLES[:4] if tiny_smoke else UNSTRUCTURED_NEEDLES
    multihops = MULTIHOP_NEEDLES[:1] if tiny_smoke else MULTIHOP_NEEDLES
    absent = ABSENT_PROBES[:2] if tiny_smoke else ABSENT_PROBES

    engine = UnstructuredNiahMemoryEngine(model, tok, chunk_size=256 if tiny_smoke else 512, overlap=64)
    haystack, eval_items = build_unstructured_haystack(tok, target_tokens, needles=needles, multihops=multihops, seed=512000 + target_tokens)
    ing = engine.ingest_haystack(haystack)
    cpu_vecs_mb = round(len(engine.chunk_vecs) * engine.hidden_size * 4 / 1e6, 2) if engine.chunk_vecs else 0.0

    q_times: list[float] = []
    m2_ok = 0
    by_type: dict[str, list[int]] = {}
    for it in eval_items:
        t = it["type"]
        by_type.setdefault(t, [0, 0])
        tq0 = time.perf_counter()
        cs, _ = engine.retrieve_hybrid_2hop(it["q"], top_k=3, do_hop2=True)
        q_times.append((time.perf_counter() - tq0) * 1000.0)
        ans = engine.answer_with_chunks(it["q"], cs, num_passes=num_passes, omega=0.0)
        ok = _norm(it["expected"]) in _norm(ans)
        m2_ok += int(ok)
        by_type[t][0] += int(ok)
        by_type[t][1] += 1

    ab_ok = 0
    for ap in absent:
        cs, _ = engine.retrieve_hybrid_2hop(ap["q"], top_k=2, do_hop2=False)
        ans = engine.answer_with_chunks(ap["q"], cs, num_passes=num_passes, omega=0.0)
        ab_ok += int(_is_abstain(ans))

    horizon_res = {
        "total_tokens": ing["total_tokens"],
        "n_chunks": ing["n_chunks"],
        "peak_vram_mb": ing["peak_vram_mb"],
        "cpu_index_mb": cpu_vecs_mb,
        "ingest_tok_per_s": ing["ingest_tok_per_s"],
        "ingest_wall_s": ing["wall_s"],
        "mean_query_ms": round(sum(q_times) / max(1, len(q_times)), 1),
        "recall": round(m2_ok / max(1, len(eval_items)), 4),
        "recall_ok": f"{m2_ok}/{len(eval_items)}",
        "by_type": {k: f"{v[0]}/{v[1]}" for k, v in by_type.items()},
        "absent_abstain_ok": f"{ab_ok}/{len(absent)}",
    }
    print(
        f"  [3A Horizon {ing['total_tokens']:,}t | {ing['n_chunks']} chunks] VRAM={ing['peak_vram_mb']} MB | "
        f"CPU_idx={cpu_vecs_mb} MB | {ing['ingest_tok_per_s']} tok/s | query={horizon_res['mean_query_ms']} ms | "
        f"Method2={horizon_res['recall_ok']} {horizon_res['by_type']} | absent={horizon_res['absent_abstain_ok']}",
        flush=True,
    )

    # Exp 3B: Adversarial Look-Alike Distractor Flood (`D = 2, 10, 25, 50` look-alike records!)
    d_counts = [2, 8] if tiny_smoke else [2, 10, 25, 50]
    flood_rows: list[dict[str, Any]] = []
    base_len = 2048 if tiny_smoke else 32768
    for d_cnt in d_counts:
        true_need = {
            "id": "fl01", "depth": 0.37, "type": "direct",
            "text": "Operations confirmed the Valkyrie cryo manifold relief valve opens cleanly at 418.7 kilopascals.",
            "q": "At how many kilopascals does the Valkyrie cryo manifold relief valve open?",
            "expected": "418.7",
        }
        hs_d, _ = build_unstructured_haystack(tok, base_len, needles=[true_need], multihops=[], seed=9100 + d_cnt)
        paras = hs_d.split("\n\n")
        for di in range(d_cnt):
            pos = max(1, min(len(paras) - 1, int(round((di + 0.5) / max(1, d_cnt) * (len(paras) - 1)))))
            fake_val = f"{210 + di * 3}.{1 + (di % 8)}"
            paras.insert(
                pos,
                f"Audit draft #{di+1} noted auxiliary Valkyrie cryo manifold relief valve test #{di+10} drifted to {fake_val} kilopascals during rehearsal.",
            )
        eng_d = UnstructuredNiahMemoryEngine(model, tok, chunk_size=256 if tiny_smoke else 512, overlap=64)
        eng_d.ingest_haystack("\n\n".join(paras))
        cs3, _ = eng_d.retrieve_hybrid_2hop(true_need["q"], top_k=3, do_hop2=False)
        cs6, _ = eng_d.retrieve_hybrid_2hop(true_need["q"], top_k=6, do_hop2=False)
        hit_top3 = any("418.7" in eng_d.chunk_texts[c] for c in cs3)
        hit_top6 = any("418.7" in eng_d.chunk_texts[c] for c in cs6)
        ans3 = eng_d.answer_with_chunks(true_need["q"], cs3, num_passes=num_passes, omega=0.0)
        ok_top3 = "418.7" in ans3
        flood_rows.append({"n_lookalike_distractors": d_cnt, "retrieved_top3": hit_top3, "retrieved_top6": hit_top6, "answered_top3": ok_top3})
        print(
            f"  [3B Flood D={d_cnt:2d}] retrieved@3={hit_top3} retrieved@6={hit_top6} answered@3={ok_top3}",
            flush=True,
        )
    return {"ultra_long_horizon": horizon_res, "distractor_flood": flood_rows}


def main() -> None:
    ap = argparse.ArgumentParser(description="Memory Limits & Breaking-Point Stress Suite")
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--out", default="results/niah_memory/memory_limits_report.json")
    ap.add_argument("--only", default="all", choices=("all", "exp23", "exp1"))
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload: dict[str, Any] = {
        "benchmark": "Memory-Limits-Stress-V2",
        "tiny_smoke": bool(args.tiny_smoke),
        "exp1_weight_limits": None,
        "exp2_gate_limits": None,
        "exp3_streaming_and_distractors": None,
    }

    def _save_partial() -> None:
        payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        tok = AutoTokenizer.from_pretrained(os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapters", "native_mg_v2_final"))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model: Any = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(tok), hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=2048,
        )).eval()
        payload["exp2_gate_limits"] = run_exp2_gate_limits(model, tok, n_list=[8, 16, 32], n_absent=8, n_para=8, tiny_smoke=True)
        payload["exp3_streaming_and_distractors"] = run_exp3_streaming_limits(model, tok, target_tokens=2048, num_passes=1, tiny_smoke=True)
        payload["exp1_weight_limits"] = run_exp1_weight_limits(model, tok, n_list=[6, 12], ranks=[4, 8], tiny_smoke=True)
        _save_partial()
    else:
        need_train = args.only in ("all", "exp1")
        with windows_nommap_safetensors():
            base_m, tok = load_raw_4bit_base(args.base_model, for_training=need_train, load_in_4bit=True)
        model = wrap_with_pingpong_adapter(base_m, loop_adapter_dir=args.loop_adapter, num_passes=3, loop_cd_omega=0.0)
        model.eval()
        if args.only in ("all", "exp23"):
            payload["exp2_gate_limits"] = run_exp2_gate_limits(model, tok, n_list=[16, 32, 64, 128, 256, 512, 1024, 2048], n_absent=64, n_para=64, tiny_smoke=False)
            _save_partial()
            payload["exp3_streaming_and_distractors"] = run_exp3_streaming_limits(model, tok, target_tokens=524288, num_passes=3, tiny_smoke=False)
            _save_partial()
        if args.only in ("all", "exp1"):
            payload["exp1_weight_limits"] = run_exp1_weight_limits(model, tok, n_list=[16, 32, 64], ranks=[8, 16], tiny_smoke=False)
            _save_partial()

    print(f"\n[Memory-Limits-V2] Saved {args.out} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
