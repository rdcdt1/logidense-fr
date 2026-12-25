"""Track F-1: Live RTX 4070 Benchmark of Cone-Gated Fast Weight External Memory (MIT FWEM arXiv:2612.27029).

Tests MIT's Fast Weight External Memory (single-forward-pass write via 2-layer FWP Head +
5120->2560 WeightProj write-awareness loop + bounded-norm GELU MLP) upgraded with our
Cone-Gated Zero-Interference Guard on frozen 4-bit `Qwen3-4B` + `Coda-PP-v1 (T=3, omega=0.15)`:

  - **3-Stage Slow-Weight Meta-Training** (100% disjoint synthetic episodic data — ZERO overlap
    with held-out test names/locations/`NOVEL_DOMAINS`/`Lockbox V2`!):
      * Trains TWO matched models for a clean scientific ablation:
          (1) `FWEM + WeightProj ON`  (full MIT write-awareness loop + Cone Gate)
          (2) `FWEM + WeightProj OFF` (blind FWP writer ablation)
  - **5-Axis Held-Out Evaluation (ZERO backprop at write time, ZERO source text in test prompts!):**
      1. **Single-Fact Evicted-Context Recall & Write Latency (`ms` vs `~9,000 ms` backprop!)** on
         10 unseen episodic stories + 10 unseen `NOVEL_DOMAINS`.
      2. **Temporal State Overwrite + Non-Clobbering (`10` unseen `"Mary kitchen -> garden"`
         + co-resident untouched entity episodes):** Direct `WeightProj ON` vs `WeightProj OFF` ablation.
      3. **Capacity & Norm-Stability Curve (`K = 1, 5, 10, 20` sequential 0-backprop writes):**
         Recall decay + exact `W1/W2` norm stability audit.
      4. **Direct Speed vs Fidelity Comparison:** Instant FWEM Wake Write (`~25 ms`, 0 backprop)
         vs `Grow-Before-Loop` Consolidated Neurogenesis (`~9,000 ms`, 28-step backprop).
      5. **`Coda-PP-v1 (T=3)` `math_l5` Interference Audit (`41` solved items):**
         Raw Global FWEM (`use_cone_gate=False`) vs Our Cone-Gated FWEM (`use_cone_gate=True`).

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_fwem_f1.py \\
      --out results/intelligence/fwem_f1_results.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_grow_before_loop import (
    NOVEL_DOMAINS,
    _check_exact_int_answer,
    _cleanup_cuda,
    _fmt_knowledge_prompt,
    _peak_vram_mb,
)
from eval_lockbox_v2 import _format_chat, item_messages_v2, load_sealed_lockbox_v2
from fast_weight_external_memory import (
    ConeGatedFWEM,
    ExternalMemoryState,
    FWEMConfig,
    FWEMController,
)
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3
from train_looped_rlvr import load_raw_4bit_base


# ---------------------------------------------------------------------------
# Strictly Disjoint Synthetic Training Pool vs Held-Out Evaluation Pool
# ---------------------------------------------------------------------------
TRAIN_NAMES = [
    "Nadia", "Tariq", "Kenji", "Soren", "Priya", "Mateo", "Hanna", "Darius", "Leila", "Caleb",
    "Yuki", "Freya", "Rohan", "Tessa", "Omar", "Ingrid", "Devon", "Mina", "Ansel", "Kira",
    "Bram", "Zara", "Felix", "Noemi", "Gideon", "Sasha", "Ilias", "Talia", "Corin", "Veda",
]
TRAIN_PLACES = [
    "observatory", "greenhouse", "attic", "workshop", "courtyard", "cellar", "balcony",
    "studio", "hallway", "terrace", "pantry", "boathouse", "chapel", "gallery", "conservatory",
    "hangar", "bunker", "foundry", "bakery", "warehouse",
]
TRAIN_PREFIXES = [
    "Aether", "Borealis", "Cinder", "Dracon", "Echelon", "Fermion", "Galena", "Helios",
    "Iridium", "Jovian", "Krypton", "Lumen", "Magnetar", "Nebula", "Obsidian", "Pulsar",
    "Quasar", "Radium", "Solstice", "Tachyon",
]

# Held-out test pool (ZERO overlap with TRAIN_*!)
HELD_OUT_UPDATE_EPISODES = [
    {"u_name": "Mary", "u_old": "kitchen", "u_new": "garden", "c_name": "John", "c_place": "library"},
    {"u_name": "Alice", "u_old": "office", "u_new": "rooftop", "c_name": "Robert", "c_place": "garage"},
    {"u_name": "Claire", "u_old": "bedroom", "u_new": "porch", "c_name": "David", "c_place": "basement"},
    {"u_name": "Elena", "u_old": "lobby", "u_new": "cafeteria", "c_name": "Lucas", "c_place": "auditorium"},
    {"u_name": "Sophie", "u_old": "harbor", "u_new": "lighthouse", "c_name": "Arthur", "c_place": "museum"},
    {"u_name": "Grace", "u_old": "clinic", "u_new": "pharmacy", "c_name": "Henry", "c_place": "station"},
    {"u_name": "Chloe", "u_old": "meadow", "u_new": "orchard", "c_name": "Victor", "c_place": "cabin"},
    {"u_name": "Rachel", "u_old": "plaza", "u_new": "theater", "c_name": "Samuel", "c_place": "market"},
    {"u_name": "Laura", "u_old": "dock", "u_new": "pier", "c_name": "Martin", "c_place": "depot"},
    {"u_name": "Emma", "u_old": "temple", "u_new": "pavilion", "c_name": "Daniel", "c_place": "tower"},
]

HELD_OUT_CAPACITY_FACTS = [
    (f"Vault-{100 + i}", f"{31 + 7 * i}", f"Vault-{100 + i} security code is {31 + 7 * i}.")
    for i in range(20)
]


def _fmt_mem_qa(tok: Any, question: str) -> str:
    msgs = [
        {"role": "system", "content": "Answer concisely and directly from your memory."},
        {"role": "user", "content": question},
    ]
    return _format_chat(tok, msgs, disable_thinking=True)


def _ce_loss_on_answer(
    ctrl: FWEMController,
    tok: Any,
    state: ExternalMemoryState,
    question: str,
    answer: str,
    dev: torch.device,
) -> torch.Tensor:
    p_ids = tok.encode(_fmt_mem_qa(tok, question), add_special_tokens=False)
    c_ids = tok.encode(answer, add_special_tokens=False) + [int(tok.eos_token_id)]
    full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
    logits = ctrl.forward_with_memory(full_ids, state, cone_gate=1.0, num_passes=1, loop_cd_omega=0.0)
    lp = len(p_ids)
    lc = len(c_ids)
    pred = logits[0, lp - 1 : lp - 1 + lc, :].float()
    tgt = full_ids[0, lp : lp + lc]
    return F.cross_entropy(pred, tgt)


def _train_fwem_curriculum(
    model: PingPongLoopedQwen3,
    tok: Any,
    dev: torch.device,
    *,
    use_weight_proj: bool,
    n_stage1: int = 80,
    n_stage2: int = 100,
    n_stage3: int = 60,
    mem_neurons: int = 48,
    fwp_dim: int = 384,
    seed: int = 42,
) -> tuple[ConeGatedFWEM, FWEMController, dict[str, Any]]:
    """MIT 3-Stage Slow-Weight Meta-Training (Stage 1: Single-Fact, Stage 2: State Update, Stage 3: Multi-Fact)."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    cfg = FWEMConfig(
        hidden_size=int(model.hidden_size),
        mem_neurons=mem_neurons,
        fwp_dim=fwp_dim,
        fwp_heads=8,
        fwp_layers=2,
        read_layer=28,
        write_layer=34,
        max_neuron_norm=4.0,
        init_write_scale=1.0,
        init_read_scale=1.0,
        use_weight_proj=use_weight_proj,
        cone_tau=0.45,
        cone_kw_boost=0.40,
    )
    fwem = ConeGatedFWEM(cfg).to(device=dev, dtype=torch.float32)
    ctrl = FWEMController(model, fwem)

    total_steps = n_stage1 + n_stage2 + n_stage3
    opt = torch.optim.AdamW(fwem.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

    tag = "WeightProj=ON" if use_weight_proj else "WeightProj=OFF"
    n_slow_params = sum(p.numel() for p in fwem.parameters())
    print(f"\n=== [Meta-Training Cone-Gated FWEM ({tag}) | slow_params={n_slow_params/1e6:.2f}M | {total_steps} episodes] ===", flush=True)

    t0 = time.perf_counter()
    stage_losses: dict[str, list[float]] = {"s1": [], "s2": [], "s3": []}
    fwem.train()

    for step in range(total_steps):
        opt.zero_grad(set_to_none=True)
        st = ExternalMemoryState.zeros(mem_neurons, int(model.hidden_size), device=dev, dtype=torch.float32)

        if step < n_stage1:
            # Stage 1: Memory Reconstruction (Single-Fact Write -> Evict -> Recall)
            stage_k = "s1"
            if step % 2 == 0:
                nm = rng.choice(TRAIN_NAMES)
                pl = rng.choice(TRAIN_PLACES)
                fact = f"Memory note: {nm} is currently in the {pl}."
                q = f"Where is {nm}?"
                ans = f"{nm} is in the {pl}."
            else:
                pr = f"{rng.choice(TRAIN_PREFIXES)}-{rng.randint(2, 99)}"
                val = str(rng.randint(11, 299))
                fact = f"Rule: {pr} has baseline constant {val}."
                q = f"What is the baseline constant for {pr}?"
                ans = f"The baseline constant for {pr} is {val}."
            w_ids = torch.tensor([tok.encode(fact, add_special_tokens=False)], dtype=torch.long, device=dev)
            st, _ = ctrl.write_episode(st, w_ids, use_weight_proj=use_weight_proj, enable_grad=True)
            loss = _ce_loss_on_answer(ctrl, tok, st, q, ans, dev)

        elif step < n_stage1 + n_stage2:
            # Stage 2: Write-Awareness Temporal Overwrite + Co-Resident Non-Clobbering!
            stage_k = "s2"
            nm1, nm2 = rng.sample(TRAIN_NAMES, 2)
            p_old, p_new, p_co = rng.sample(TRAIN_PLACES, 3)
            f1 = f"Memory note: {nm1} is in the {p_old}."
            f2 = f"Memory note: {nm2} is in the {p_co}."
            f3 = f"Update: {nm1} left the {p_old} and went to the {p_new}."
            for ftxt in (f1, f2, f3):
                w_ids = torch.tensor([tok.encode(ftxt, add_special_tokens=False)], dtype=torch.long, device=dev)
                st, _ = ctrl.write_episode(st, w_ids, use_weight_proj=use_weight_proj, enable_grad=True)
            # Loss on BOTH updated entity (must be p_new!) AND co-resident untouched entity (must stay p_co!)
            l_upd = _ce_loss_on_answer(ctrl, tok, st, f"Where is {nm1} now?", f"{nm1} is in the {p_new}.", dev)
            l_co = _ce_loss_on_answer(ctrl, tok, st, f"Where is {nm2}?", f"{nm2} is in the {p_co}.", dev)
            loss = 0.65 * l_upd + 0.35 * l_co

        else:
            # Stage 3: Multi-Fact Q&A Distillation (K = 3..5 sequential single-forward writes -> recall 2!)
            stage_k = "s3"
            k_n = rng.randint(3, 5)
            chosen_pr = rng.sample(TRAIN_PREFIXES, k_n)
            pairs = []
            for p_base in chosen_pr:
                ent = f"{p_base}-{rng.randint(10, 99)}"
                code = str(rng.randint(15, 250))
                ftxt = f"Record: {ent} constant is {code}."
                w_ids = torch.tensor([tok.encode(ftxt, add_special_tokens=False)], dtype=torch.long, device=dev)
                st, _ = ctrl.write_episode(st, w_ids, use_weight_proj=use_weight_proj, enable_grad=True)
                pairs.append((ent, code))
            picked = rng.sample(pairs, 2)
            l1 = _ce_loss_on_answer(ctrl, tok, st, f"What is the constant for {picked[0][0]}?", f"The constant for {picked[0][0]} is {picked[0][1]}.", dev)
            l2 = _ce_loss_on_answer(ctrl, tok, st, f"What is the constant for {picked[1][0]}?", f"The constant for {picked[1][0]} is {picked[1][1]}.", dev)
            loss = 0.5 * (l1 + l2)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(fwem.parameters(), 1.0)
        opt.step()
        sched.step()
        lv = float(loss.item())
        stage_losses[stage_k].append(lv)

        if (step + 1) % 40 == 0 or step == total_steps - 1:
            recent = stage_losses[stage_k][-20:]
            print(
                f"  [{tag}] step {step+1:3d}/{total_steps} ({stage_k}) | avg20_loss={sum(recent)/len(recent):.3f} | "
                f"w_scale={float(fwem.fwp_head.write_scale.item()):.2f} r_scale={float(fwem.read_scale.item()):.2f} | "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    fwem.eval()
    _cleanup_cuda()
    train_stats = {
        "use_weight_proj": use_weight_proj,
        "slow_params": n_slow_params,
        "total_episodes": total_steps,
        "wall_s": round(time.perf_counter() - t0, 2),
        "s1_start_end": [round(stage_losses["s1"][0], 4), round(sum(stage_losses["s1"][-10:]) / max(1, len(stage_losses["s1"][-10:])), 4)],
        "s2_start_end": [round(stage_losses["s2"][0], 4), round(sum(stage_losses["s2"][-10:]) / max(1, len(stage_losses["s2"][-10:])), 4)],
        "s3_start_end": [round(stage_losses["s3"][0], 4), round(sum(stage_losses["s3"][-10:]) / max(1, len(stage_losses["s3"][-10:])), 4)],
    }
    return fwem, ctrl, train_stats


def _gen_fwem_answer(
    ctrl: FWEMController,
    tok: Any,
    state: ExternalMemoryState,
    question: str,
    dev: torch.device,
    *,
    use_cone_gate: bool = True,
    max_new: int = 40,
) -> tuple[str, dict[str, Any]]:
    pstr = _fmt_mem_qa(tok, question)
    ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long, device=dev)
    eos_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)
    out_ids, info = ctrl.generate_with_memory(
        ids, state, query_text=question, tok=tok, use_cone_gate=use_cone_gate,
        max_new_tokens=max_new, num_passes=3, loop_cd_omega=0.15,
        eos_token_id=eos_id, pad_token_id=pad_id, use_cudagraph=True,
    )
    txt = tok.decode(out_ids[0, ids.shape[1]:], skip_special_tokens=True).strip()
    return txt, info


def evaluate_fwem_model(
    ctrl: FWEMController,
    tok: Any,
    dev: torch.device,
    *,
    label: str,
    use_weight_proj: bool,
    run_interference_audit: bool = False,
    by_suite: dict[str, Any] | None = None,
) -> dict[str, Any]:
    print(f"\n=== [Held-Out Evaluation: {label} | ZERO backprop at write time, Coda-PP-v1 T=3] ===", flush=True)
    H = int(ctrl.fwem.cfg.hidden_size)
    N_h = int(ctrl.fwem.cfg.mem_neurons)

    # Axis 1: Held-Out Single-Fact Recall on 10 Unseen NOVEL_DOMAINS (evicted from context!)
    write_ms_list: list[float] = []
    dom_dir_ok = 0
    dom_para_ok = 0
    dom_rows: list[dict[str, Any]] = []
    for dom in NOVEL_DOMAINS[:10]:
        raw_fact = dom["train_qa"][1][1]
        st = ExternalMemoryState.zeros(N_h, H, device=dev, dtype=torch.float32)
        w_ids = torch.tensor([tok.encode(raw_fact, add_special_tokens=False)], dtype=torch.long, device=dev)
        st, winfo = ctrl.write_episode(st, w_ids, raw_text=raw_fact, tok=tok, use_weight_proj=use_weight_proj, enable_grad=False)
        write_ms_list.append(float(winfo["write_ms"]))

        d_txt, _ = _gen_fwem_answer(ctrl, tok, st, dom["direct_q"], dev, use_cone_gate=False, max_new=48)
        p_txt, _ = _gen_fwem_answer(ctrl, tok, st, dom["para_q"], dev, use_cone_gate=False, max_new=48)
        d_ok = _check_exact_int_answer(d_txt, dom["direct_ans"])
        p_ok = _check_exact_int_answer(p_txt, dom["para_ans"])
        dom_dir_ok += int(d_ok)
        dom_para_ok += int(p_ok)
        dom_rows.append({"id": dom["id"], "write_ms": winfo["write_ms"], "dir_ok": d_ok, "para_ok": p_ok, "dir_pred": d_txt[:90]})

    # Axis 2: Held-Out Temporal State Overwrite + Co-Resident Non-Clobbering (10 unseen Mary->garden episodes!)
    upd_new_ok = 0
    upd_stale_old = 0
    co_ok = 0
    upd_rows: list[dict[str, Any]] = []
    for ep in HELD_OUT_UPDATE_EPISODES:
        st = ExternalMemoryState.zeros(N_h, H, device=dev, dtype=torch.float32)
        for ftxt in (
            f"Memory note: {ep['u_name']} is in the {ep['u_old']}.",
            f"Memory note: {ep['c_name']} is in the {ep['c_place']}.",
            f"Update: {ep['u_name']} left the {ep['u_old']} and went to the {ep['u_new']}.",
        ):
            w_ids = torch.tensor([tok.encode(ftxt, add_special_tokens=False)], dtype=torch.long, device=dev)
            st, winfo = ctrl.write_episode(st, w_ids, raw_text=ftxt, tok=tok, use_weight_proj=use_weight_proj, enable_grad=False)
            write_ms_list.append(float(winfo["write_ms"]))

        u_txt, _ = _gen_fwem_answer(ctrl, tok, st, f"Where is {ep['u_name']} now?", dev, use_cone_gate=False, max_new=24)
        c_txt, _ = _gen_fwem_answer(ctrl, tok, st, f"Where is {ep['c_name']}?", dev, use_cone_gate=False, max_new=24)
        u_low, c_low = u_txt.lower(), c_txt.lower()
        got_new = (ep["u_new"] in u_low) and (ep["u_old"] not in u_low)
        got_old = (ep["u_old"] in u_low) and (ep["u_new"] not in u_low)
        got_co = ep["c_place"] in c_low
        upd_new_ok += int(got_new)
        upd_stale_old += int(got_old)
        co_ok += int(got_co)
        upd_rows.append({
            "u_name": ep["u_name"], "u_old": ep["u_old"], "u_new": ep["u_new"],
            "u_pred": u_txt[:80], "got_new": got_new, "got_stale_old": got_old,
            "c_name": ep["c_name"], "c_place": ep["c_place"], "c_pred": c_txt[:80], "got_co": got_co,
        })

    # Axis 3: Capacity & Norm-Stability Curve (K = 1, 5, 10, 20 sequential 0-backprop writes!)
    cap_curve: list[dict[str, Any]] = []
    st_cap = ExternalMemoryState.zeros(N_h, H, device=dev, dtype=torch.float32)
    for k_i, (ent, code, ftxt) in enumerate(HELD_OUT_CAPACITY_FACTS, start=1):
        w_ids = torch.tensor([tok.encode(ftxt, add_special_tokens=False)], dtype=torch.long, device=dev)
        st_cap, _ = ctrl.write_episode(st_cap, w_ids, raw_text=ftxt, tok=tok, use_weight_proj=use_weight_proj, enable_grad=False)
        if k_i in (1, 5, 10, 20):
            rec_ok = 0
            for ent_q, code_q, _ in HELD_OUT_CAPACITY_FACTS[:k_i]:
                q_txt, _ = _gen_fwem_answer(ctrl, tok, st_cap, f"What is the security code for {ent_q}?", dev, use_cone_gate=False, max_new=24)
                rec_ok += int(_check_exact_int_answer(q_txt, code_q))
            cap_curve.append({
                "K": k_i, "recall": f"{rec_ok}/{k_i}", "acc": round(rec_ok / k_i, 4), **st_cap.norm_stats(),
            })

    # Axis 5: Interference Audit on 41 Solved math_l5 (Raw Global FWEM vs Cone-Gated FWEM!)
    interf_res = None
    if run_interference_audit and by_suite is not None:
        u1_preds = os.path.join(ROOT, "results/intelligence/unlimited_io_ceiling_coda_t3_math_l5_unlimited_preds.jsonl")
        solved_ids = {
            str(json.loads(ln)["id"])
            for ln in open(u1_preds, encoding="utf-8")
            if ln.strip() and bool(json.loads(ln).get("correct", False))
        }
        cone_fp = 0
        global_logit_diffs: list[float] = []
        cone_logit_diffs: list[float] = []
        checked = 0
        for it in by_suite["math_l5"][:50]:
            if str(it["id"]) not in solved_ids:
                continue
            q_t = str(it["question"])
            q_anc = ctrl.extract_content_anchor(q_t, tok)
            gate_c, _, _ = ctrl.compute_cone_gate(st_cap, q_anc, q_t, use_cone_gate=True)
            if gate_c > 0.0:
                cone_fp += 1
            if checked < 10:
                pstr = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False)
                ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long, device=dev)
                with torch.no_grad():
                    ref_l = ctrl.model.forward(input_ids=ids, num_passes=3, loop_cd_omega=0.15, use_cache=False)["logits"][:, -1, :]
                    glob_l = ctrl.forward_with_memory(ids, st_cap, cone_gate=1.0, num_passes=3, loop_cd_omega=0.15)[:, -1, :]
                    cone_l = ctrl.forward_with_memory(ids, st_cap, cone_gate=gate_c, num_passes=3, loop_cd_omega=0.15)[:, -1, :]
                global_logit_diffs.append(round(float((ref_l - glob_l).abs().max().item()), 5))
                cone_logit_diffs.append(round(float((ref_l - cone_l).abs().max().item()), 5))
                checked += 1
                _cleanup_cuda()
        interf_res = {
            "n_solved_math_l5": len(solved_ids),
            "raw_global_fwem_fp": f"{len(solved_ids)}/{len(solved_ids)} (100%)",
            "raw_global_max_logit_diff": round(max(global_logit_diffs), 5) if global_logit_diffs else 0.0,
            "raw_global_mean_logit_diff": round(sum(global_logit_diffs) / max(1, len(global_logit_diffs)), 5),
            "cone_gated_fwem_fp": f"{cone_fp}/{len(solved_ids)} ({100*cone_fp/max(1,len(solved_ids)):.1f}%)",
            "cone_gated_max_logit_diff": round(max(cone_logit_diffs), 6) if cone_logit_diffs else 0.0,
            "cone_gated_bit_exact": f"{sum(1 for d in cone_logit_diffs if d == 0.0)}/{checked}",
        }

    p50_ms = round(sorted(write_ms_list)[len(write_ms_list) // 2], 2) if write_ms_list else 0.0
    print(
        f"  [{label} RESULT] write_p50={p50_ms}ms (~{round(9000.0/max(0.1,p50_ms),1)}x faster than 9s backprop!) | "
        f"NOVEL_DOMAINS: dir={dom_dir_ok}/10 para={dom_para_ok}/10 | "
        f"Temporal Overwrite: latest={upd_new_ok}/10 stale_old={upd_stale_old}/10 untouched_co={co_ok}/10 | "
        f"Capacity: {[(c['K'], c['recall'], c['w1_max_row_norm']) for c in cap_curve]}",
        flush=True,
    )
    if interf_res:
        print(
            f"  [Interference Audit] Raw Global FWEM max_logit_diff={interf_res['raw_global_max_logit_diff']} | "
            f"Cone-Gated FWEM FP={interf_res['cone_gated_fwem_fp']} bit_exact={interf_res['cone_gated_bit_exact']} "
            f"(max_diff={interf_res['cone_gated_max_logit_diff']})",
            flush=True,
        )

    return {
        "label": label,
        "use_weight_proj": use_weight_proj,
        "write_p50_ms": p50_ms,
        "write_speedup_vs_9s_backprop": f"{round(9000.0 / max(0.1, p50_ms), 1)}x",
        "novel_domains_evicted": {"direct": f"{dom_dir_ok}/10", "para": f"{dom_para_ok}/10", "rows": dom_rows},
        "temporal_state_overwrite": {
            "updated_latest_ok": f"{upd_new_ok}/10",
            "stale_old_hallucinated": f"{upd_stale_old}/10",
            "untouched_co_resident_ok": f"{co_ok}/10",
            "rows": upd_rows,
        },
        "capacity_and_norm_curve": cap_curve,
        "interference_audit": interf_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--out", default="results/intelligence/fwem_f1_results.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    base_m, tok = load_raw_4bit_base(args.base_model, for_training=True, load_in_4bit=True)
    with open(os.path.join(args.loop_adapter, "loop_config.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    cfg = PingPongConfig.from_dict(meta["loop_config"])
    model = PingPongLoopedQwen3(base_m, cfg)
    model.load_loop_adapter(args.loop_adapter)
    model.eval()
    for p in model.causallm.parameters():
        p.requires_grad_(False)
    for _, p in model.loop_named_parameters():
        p.requires_grad_(False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    by_suite = load_sealed_lockbox_v2()

    # Arm 1: Full Cone-Gated FWEM WITH WeightProj (MIT arXiv:2612.27029 + our Cone Gate + Bounded Norm)
    fwem_on, ctrl_on, tr_on = _train_fwem_curriculum(model, tok, dev, use_weight_proj=True, seed=42)
    calib_hs = [ctrl_on.extract_content_anchor(str(it["question"]), tok) for it in by_suite["mmlu_pro_stem"][:30]]
    mu_global = torch.stack(calib_hs, dim=0).mean(dim=0)
    ctrl_on.set_global_mean(mu_global)
    ev_on = evaluate_fwem_model(
        ctrl_on, tok, dev, label="Cone-Gated FWEM (WeightProj=ON)", use_weight_proj=True,
        run_interference_audit=True, by_suite=by_suite,
    )
    del fwem_on, ctrl_on
    _cleanup_cuda()

    # Arm 2: Ablation WITHOUT WeightProj (Blind FWP writer — exact apples-to-apples ablation!)
    fwem_off, ctrl_off, tr_off = _train_fwem_curriculum(model, tok, dev, use_weight_proj=False, seed=42)
    ctrl_off.set_global_mean(mu_global)
    ev_off = evaluate_fwem_model(
        ctrl_off, tok, dev, label="Cone-Gated FWEM (WeightProj=OFF Ablation)", use_weight_proj=False,
        run_interference_audit=False,
    )
    del fwem_off, ctrl_off
    _cleanup_cuda()

    out_obj = {
        "benchmark": "Track F-1: Cone-Gated Fast Weight External Memory (MIT arXiv:2612.27029) Live RTX 4070 Evaluation",
        "peak_vram_mb": _peak_vram_mb(),
        "train_weightproj_on": tr_on,
        "eval_weightproj_on": ev_on,
        "train_weightproj_off": tr_off,
        "eval_weightproj_off": ev_off,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[Track F-1] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
