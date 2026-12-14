"""Track B: Real `Qwen3-4B` Marlin INT4 `LLM -> Procrustes (Plato's Key) -> SIGReg JEPA World Model -> Inverse Procrustes -> LLM` Transposition Engine & Sealed `math_l5` Benchmark (`eval_llm_jepa_llm_math.py`).

Rigorous 2-Phase Evaluation on Sealed Lockbox V2 `math_l5`:

  - **Phase 1 — Platonic Geometry, Live Layer-17 Roundtrip KL, & Teacher-Forced Logit-Shift Audit (~2 min GPU):**
      * Loads cached disjoint `authentic_math` train `.pt` (`50` problems, `200` rollouts) & cached sealed
        Lockbox V2 `math_l5` test `.pt` (`50` problems, `200` rollouts) with `assert_zero_overlap` verification.
      * Trains `LatentWorldModelCopilot` (`SIGReg=0.10`, `lr=3e-4`, `wd=0.10`, `dropout=0.25`) strictly on
        disjoint `authentic_math` train rollouts, then freezes all world-model parameters.
      * Fits `ProcrustesJEPABridge`, `RidgeJEPABridge(lam=10.0)`, and `MLPJEPABridge` strictly on paired
        train `(H_llm, Z_jepa)`.
      * **1A — Platonic Geometry Table (`Procrustes` vs `Ridge` vs `MLP`):**
          Measures held-out sealed `math_l5` `pca_var_explained`, `fwd_cos`, `inv_cos`, `roundtrip_cos`,
          `rel_err`, identity-delta error, AND **live frozen `Qwen3-4B` layer-17 roundtrip next-token KL**!
      * **1B — Teacher-Forced Correct-Solution Logit-Shift Audit (`20` verified-correct `math_l5` traces):**
          Compares `Procrustes-Identity (0 delta)` vs `Random-Delta (norm-matched Platonic-subspace control)`
          vs `JEPA-Lookahead` vs `JEPA-Value-Planned` across `alpha in (0.05, 0.15, 0.30)`, measuring
          `delta log P(correct tokens)`, positive-trace fraction, completion KL, and Anchor KL!

  - **Phase 2 — Live Closed-Loop `LLM -> JEPA -> LLM` Generation on Sealed Lockbox V2 `math_l5` (`n=50`, `2048t`):**
      * Reuses cached `BEFORE T=1` baseline (`results/lockbox_v2_n50/base_marlin_t1_2048_n50_math_l5_preds.jsonl`,
        `23/50 = 46.0%`) with strict item-ID alignment verification.
      * Runs length-adaptive VRAM-safe (`bs=4/2/1`, `< 5.8 GiB` VRAM, OOM auto-fallback, per-batch `tok/s` & VRAM)
        live `T=1` greedy generation with `LLMJEPALLMHook` attached to layer 17 (zero LLM weight changes!):
          - **Arm 1 (`llm_jepa_lookahead_llm`)**: `LLM -> Procrustes -> JEPA Lookahead -> InvProcrustes -> LLM`
          - **Arm 2 (`llm_jepa_planned_llm`)**: `LLM -> Procrustes -> JEPA Value-Planned -> InvProcrustes -> LLM`
      * Reports exact accuracy, two-sided McNemar p-value (`+wins/-losses`) vs `46.0%` baseline, response length,
        `tok/s` + JEPA ms overhead, peak VRAM, and Anchor KL.

Usage:
  # 0-GPU CPU smoke verification (< 15s):
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u eval_llm_jepa_llm_math.py \
      --tiny-smoke --out /tmp/llm_jepa_llm_math_smoke.json

  # Full RTX 4070 8 GB evaluation (Phase 1 + Phase 2):
  /home/rdcdt/vllm-venv/bin/python -u eval_llm_jepa_llm_math.py \
      --n-test 50 --max-new-tokens 2048 \
      --reuse-cached-before-t1 results/lockbox_v2_n50/base_marlin_t1_2048_n50_math_l5_preds.jsonl \
      --out results/world_model/llm_jepa_llm_math50.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from eval_verified_skill_compilation import (
    ANCHOR_PROBES,
    BARE_SYSTEM_PROMPT,
    load_and_verify_cached_before_t1,
    mcnemar_exact_two_sided,
)
from eval_world_model_copilot_math import _collate_trajectories, assert_zero_overlap
from looped_qwen3 import load_raw_4bit_base
from procrustes_jepa_bridge import (
    LLMJEPALLMHook,
    MLPJEPABridge,
    ProcrustesJEPABridge,
    RidgeJEPABridge,
    _BaseJEPABridge,
    evolve_thought_in_jepa,
    resolve_qwen_layers,
)
from step_jepa import latent_effective_rank
from win_nommap_loader import windows_nommap_safetensors
from world_model_copilot import LatentWorldModelCopilot, WorldModelCopilotConfig, count_parameters


DEFAULT_TRAIN_CACHE = os.path.join(
    "results",
    "world_model",
    "cache",
    "train_coda_pingpong_rlvr_v1_T3_d950061f_n50_K4_max1280_ch64_s2026.pt",
)
DEFAULT_TEST_CACHE = os.path.join(
    "results",
    "world_model",
    "cache",
    "test_coda_pingpong_rlvr_v1_T3_d950061f_n50_K4_max1280_ch64_s2026.pt",
)
DEFAULT_CACHED_BEFORE_T1 = os.path.join(
    "results",
    "lockbox_v2_n50",
    "base_marlin_t1_2048_n50_math_l5_preds.jsonl",
)
DEFAULT_OUT_JSON = os.path.join("results", "world_model", "llm_jepa_llm_math50.json")


# --------------------------------------------------------------------------- #
# Small Utilities
# --------------------------------------------------------------------------- #
def _get_device(model: nn.Module) -> torch.device:
    if hasattr(model, "causallm"):
        return next(model.causallm.parameters()).device
    return next(model.parameters()).device


def _peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / 1e6, 1)
    return 0.0


def _eos_and_pad(tok: Any) -> tuple[list[int], int]:
    eos_raw = tok.eos_token_id
    eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0))
    return eos_ids, pad_id


def _build_anchor_prompt_ids(tok: Any, question: str) -> list[int]:
    msgs = [
        {"role": "system", "content": BARE_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    p_str = _format_chat(tok, msgs, disable_thinking=False)
    return tok.encode(p_str, add_special_tokens=False)


def _get_backbone_and_head(model: Any) -> tuple[nn.Module, nn.Module]:
    if hasattr(model, "qwen_model") and hasattr(model, "causallm"):
        return model.qwen_model, model.causallm.lm_head
    return model.model, model.lm_head


# --------------------------------------------------------------------------- #
# 1. Tiny-Smoke 0-GPU CPU Fixture (Real 4-Layer Qwen3 + Extracted Hidden States)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _extract_tiny_smoke_payload(
    model: nn.Module,
    tok: Any,
    items: list[dict[str, Any]],
    responses_per_item: list[list[tuple[str, bool]]],
    *,
    inject_layer: int,
    chunk_tokens: int,
    split_name: str,
) -> dict[str, Any]:
    """Extract genuine layer-`inject_layer` hidden chunks from the 4-layer CPU smoke model."""
    dev = _get_device(model)
    layers = resolve_qwen_layers(model)
    backbone, _ = _get_backbone_and_head(model)
    captured: list[torch.Tensor] = []

    def _cap(_m: nn.Module, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h.detach().float().cpu())

    handle = layers[inject_layer].register_forward_hook(_cap)
    sampled: list[dict[str, Any]] = []
    try:
        for item_idx, (it, resps) in enumerate(zip(items, responses_per_item)):
            p_str = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False)
            p_ids = tok.encode(p_str, add_special_tokens=False)
            lp = len(p_ids)
            for sample_idx, (resp_text, is_ok) in enumerate(resps):
                c_ids = tok.encode(resp_text, add_special_tokens=False)
                if not c_ids:
                    c_ids = [int(tok.eos_token_id)]
                full = p_ids + c_ids
                ids = torch.tensor([full], dtype=torch.long, device=dev)
                captured.clear()
                backbone(input_ids=ids, use_cache=False)
                h_mid = captured[0][0]  # [L, H]
                h_q = h_mid[:lp].mean(dim=0).to(torch.float16)
                comp_h = h_mid[lp : lp + len(c_ids)]
                chunks: list[torch.Tensor] = []
                end_toks: list[int] = []
                for c0 in range(0, len(c_ids), max(1, chunk_tokens)):
                    c1 = min(len(c_ids), c0 + max(1, chunk_tokens))
                    chunks.append(comp_h[c0:c1].mean(dim=0))
                    end_toks.append(int(c1))
                h_steps = torch.stack(chunks, dim=0).to(torch.float16)
                sampled.append({
                    "item_idx": item_idx,
                    "sample_idx": sample_idx,
                    "id": str(it["id"]),
                    "correct": bool(is_ok),
                    "ans_key": str(it.get("gold", "") if is_ok else "0"),
                    "n_tokens": len(c_ids),
                    "chunk_end_toks": end_toks,
                    "logprob_by_cutoff": {"full": -1.0},
                    "h_q": h_q,
                    "h_steps": h_steps,
                    "response": resp_text,
                })
    finally:
        handle.remove()

    return {
        "split": split_name,
        "model_tag": "tiny_smoke_qwen3_4L",
        "n_items": len(items),
        "k_samples": len(responses_per_item[0]) if responses_per_item else 1,
        "chunk_tokens": int(chunk_tokens),
        "max_new_tokens": 64,
        "synthetic_smoke_labels": True,
        "items": [{"id": it["id"], "gold": it["gold"], "question": it["question"]} for it in items],
        "greedy": [],
        "sampled": sampled,
    }


def build_tiny_smoke_bundle(seed: int = 2026) -> tuple[nn.Module, Any, dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Build a 4-layer CPU `Qwen3ForCausalLM` + genuine extracted train/test caches for `< 15s` CPU smoke."""
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    torch.manual_seed(int(seed))
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(tok),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=2048,
        )
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    train_items = [
        {"id": "smoke-tr-01", "category": "math_bench", "suite": "math_l5", "gold": "106", "question": "Compute 17 * 6 + 4 using integer arithmetic."},
        {"id": "smoke-tr-02", "category": "math_bench", "suite": "math_l5", "gold": "87", "question": "Evaluate 25 * 4 - 13 step by step."},
        {"id": "smoke-tr-03", "category": "math_bench", "suite": "math_l5", "gold": "91", "question": "Find the exact value of 13 * 7."},
        {"id": "smoke-tr-04", "category": "math_bench", "suite": "math_l5", "gold": "42", "question": "Solve for x when 3x + 9 = 135."},
        {"id": "smoke-tr-05", "category": "math_bench", "suite": "math_l5", "gold": "64", "question": "What is the square of 8 minus 0?"},
        {"id": "smoke-tr-06", "category": "math_bench", "suite": "math_l5", "gold": "15", "question": "Compute the sum of the first five positive integers."},
    ]
    train_resps = [
        [
            ("Multiply 17 by 6 to get 102, then add 4 to obtain 106. Thus \\boxed{106}.", True),
            ("17 * 6 = 98 and 98 + 4 = 102, so \\boxed{102}.", False),
        ],
        [
            ("First 25 * 4 = 100. Next subtract 13 to get 87. Final answer: \\boxed{87}.", True),
            ("25 * 4 = 90 and 90 - 13 = 77 so \\boxed{77}.", False),
        ],
        [
            ("Split 13 * 7 into 10 * 7 + 3 * 7 = 70 + 21 = 91. Therefore \\boxed{91}.", True),
            ("13 * 7 is roughly 85 so \\boxed{85}.", False),
        ],
        [
            ("Subtract 9 from both sides: 3x = 126. Divide by 3 to get x = 42. \\boxed{42}.", True),
            ("3x = 144 so x = 48. \\boxed{48}.", False),
        ],
        [
            ("We compute 8 * 8 = 64 directly. Final answer \\boxed{64}.", True),
            ("8 + 8 = 16 so \\boxed{16}.", False),
        ],
        [
            ("1 + 2 + 3 + 4 + 5 = 15 by Gauss formula 5 * 6 / 2. \\boxed{15}.", True),
            ("1 + 2 + 3 + 4 + 5 = 14 so \\boxed{14}.", False),
        ],
    ]

    by_suite = load_sealed_lockbox_v2(verify_seal=True)
    test_items = list(by_suite["math_l5"])[:3]
    test_resps = [
        [
            (
                "Step 1: analyze the algebraic structure carefully and simplify each term. "
                f"Step 2: verify arithmetic consistency and substitute back. Final answer: \\boxed{{{it['gold']}}}.",
                True,
            ),
            (
                "Guessing quickly without checking the constraints yields an inconsistent result \\boxed{0}.",
                False,
            ),
        ]
        for it in test_items
    ]

    train_payload = _extract_tiny_smoke_payload(
        model, tok, train_items, train_resps, inject_layer=2, chunk_tokens=8, split_name="train"
    )
    test_payload = _extract_tiny_smoke_payload(
        model, tok, test_items, test_resps, inject_layer=2, chunk_tokens=8, split_name="test"
    )
    return model, tok, train_payload, test_payload, test_items


# --------------------------------------------------------------------------- #
# 2. World Model Training & Paired (H_llm, Z_jepa) Extraction
# --------------------------------------------------------------------------- #
def train_world_model_on_train_cache(
    train_payload: dict[str, Any],
    *,
    device: torch.device,
    latent_dim: int = 256,
    sigreg_weight: float = 0.10,
    dropout: float = 0.25,
    epochs: int = 24,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 0.10,
    seed: int = 2026,
    tiny_smoke: bool = False,
) -> tuple[LatentWorldModelCopilot, dict[str, Any]]:
    """Train `LatentWorldModelCopilot` strictly on disjoint `authentic_math` train rollouts."""
    t0 = time.perf_counter()
    sampled = list(train_payload["sampled"])
    llm_hidden = int(sampled[0]["h_q"].shape[-1])
    max_s = max(int(r["h_steps"].shape[0]) for r in sampled)

    # Problem-disjoint 90/10 internal validation split strictly within train items
    unique_item_idxs = sorted({int(r["item_idx"]) for r in sampled})
    rng = random.Random(int(seed))
    rng.shuffle(unique_item_idxs)
    n_val_items = max(1, len(unique_item_idxs) // 10)
    val_set = set(unique_item_idxs[:n_val_items])
    tr_recs = [r for r in sampled if int(r["item_idx"]) not in val_set]
    va_recs = [r for r in sampled if int(r["item_idx"]) in val_set]
    if not tr_recs:
        tr_recs, va_recs = sampled, sampled[: max(1, len(sampled) // 4)]

    cfg = WorldModelCopilotConfig(
        llm_hidden_size=llm_hidden,
        latent_dim=int(latent_dim),
        attn_dim=32 if tiny_smoke else 128,
        num_heads=4,
        ffn_dim=64 if tiny_smoke else 192,
        num_layers=2,
        lookahead_k=3,
        max_steps=max(28, max_s + 4),
        dropout=float(dropout),
        sigreg_weight=float(sigreg_weight),
    )
    torch.manual_seed(int(seed))
    wm = LatentWorldModelCopilot(cfg).to(device)
    opt = torch.optim.AdamW(wm.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.1
    )

    best_val_bce = float("inf")
    best_ep = 0
    best_state = {k: v.detach().cpu().clone() for k, v in wm.state_dict().items()}
    last_train: dict[str, float] = {}

    for ep in range(1, int(epochs) + 1):
        wm.train()
        order = list(range(len(tr_recs)))
        rng.shuffle(order)
        s_tot, s_jepa, s_sig, s_val, nb = 0.0, 0.0, 0.0, 0.0, 0
        for b0 in range(0, len(order), max(1, int(batch_size))):
            batch = [tr_recs[i] for i in order[b0 : b0 + max(1, int(batch_size))]]
            hq, hs, lens, ys = _collate_trajectories(batch, device)
            opt.zero_grad(set_to_none=True)
            out = wm.compute_loss(hq, hs, lens, ys)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
            opt.step()
            s_tot += float(out["loss"].item())
            s_jepa += float(out["l_jepa"].item())
            s_sig += float(out["l_sigreg"].item())
            s_val += float(out["l_val"].item())
            nb += 1
        sched.step()
        last_train = {
            "loss": round(s_tot / max(1, nb), 4),
            "l_jepa": round(s_jepa / max(1, nb), 4),
            "l_sigreg": round(s_sig / max(1, nb), 4),
            "l_val": round(s_val / max(1, nb), 4),
        }

        wm.eval()
        with torch.no_grad():
            hq_v, hs_v, lens_v, ys_v = _collate_trajectories(va_recs, device)
            v_out = wm.compute_loss(hq_v, hs_v, lens_v, ys_v)
            vbce = float(v_out["l_val"].item())
        if vbce < best_val_bce:
            best_val_bce = vbce
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in wm.state_dict().items()}

    wm.load_state_dict(best_state)
    wm.to(device).eval()
    for p in wm.parameters():
        p.requires_grad_(False)

    summary = {
        "params": count_parameters(LatentWorldModelCopilot(cfg)),
        "llm_hidden_size": llm_hidden,
        "latent_dim": int(latent_dim),
        "sigreg_weight": float(sigreg_weight),
        "dropout": float(dropout),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "epochs": int(epochs),
        "best_ep": int(best_ep),
        "best_val_bce": round(best_val_bce, 4),
        "n_train_rollouts": len(tr_recs),
        "n_val_rollouts": len(va_recs),
        "final_train": last_train,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return wm, summary


@torch.no_grad()
def collect_paired_states(
    payload: dict[str, Any],
    world_model: LatentWorldModelCopilot,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect paired `(H_llm [N, H_llm], Z_jepa [N, D_lat])` step chunks from a cached split."""
    h_list: list[torch.Tensor] = []
    z_list: list[torch.Tensor] = []
    for r in payload["sampled"]:
        hs = r["h_steps"].float()
        if hs.ndim != 2 or hs.shape[0] == 0:
            continue
        z = world_model.encode_steps(hs.to(device)).cpu()
        h_list.append(hs.cpu())
        z_list.append(z)
    H = torch.cat(h_list, dim=0)
    Z = torch.cat(z_list, dim=0)
    return H, Z


# --------------------------------------------------------------------------- #
# 3. Phase 1A: Live Layer-17 Roundtrip Next-Token KL Audit
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_live_roundtrip_kl(
    model: nn.Module,
    tok: Any,
    bridges: dict[str, _BaseJEPABridge],
    prompts_ids: list[list[int]],
    *,
    inject_layer: int,
) -> dict[str, dict[str, float]]:
    """Measure live frozen `Qwen3-4B` next-token KL when injecting bridge roundtrip at layer 17."""
    dev = _get_device(model)
    backbone, lm_head = _get_backbone_and_head(model)
    layers = resolve_qwen_layers(model)
    eff_layer = min(int(inject_layer), len(layers) - 1)

    # 1. Baseline unhooked next-token distributions
    base_dists: list[tuple[torch.Tensor, torch.Tensor]] = []
    for p_ids in prompts_ids:
        ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
        out = backbone(input_ids=ids, use_cache=False)
        logits = lm_head(out.last_hidden_state[:, -1:, :]).float().squeeze(0).squeeze(0)  # [V]
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        base_dists.append((p.cpu(), log_p.cpu()))
        del ids, out, logits

    results: dict[str, dict[str, float]] = {}
    for name, bridge in bridges.items():
        pure_kls: list[float] = []
        resid_kls: list[float] = []

        for mode_kind, dst_list in (("pure", pure_kls), ("residual", resid_kls)):
            def _make_hook(br: _BaseJEPABridge, mk: str):
                def _fn(_m: nn.Module, _inp: Any, output: Any) -> Any:
                    is_tup = isinstance(output, tuple)
                    h = output[0] if is_tup else output
                    h_last = h[:, -1, :]
                    if mk == "pure":
                        h_new = br.jepa_to_llm(br.llm_to_jepa(h_last)).to(device=h.device, dtype=h.dtype)
                    else:
                        delta = br.transpose_delta(h_last, br.llm_to_jepa(h_last)).to(device=h.device, dtype=h.dtype)
                        h_new = h_last + delta
                    h_mod = h.clone()
                    h_mod[:, -1, :] = h_new
                    return (h_mod,) + output[1:] if is_tup else h_mod
                return _fn

            handle = layers[eff_layer].register_forward_hook(_make_hook(bridge, mode_kind))
            try:
                for p_ids, (p_base_cpu, log_p_base_cpu) in zip(prompts_ids, base_dists):
                    ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
                    out = backbone(input_ids=ids, use_cache=False)
                    logits = lm_head(out.last_hidden_state[:, -1:, :]).float().squeeze(0).squeeze(0)
                    log_p_q = F.log_softmax(logits, dim=-1).cpu()
                    kl = float((p_base_cpu * (log_p_base_cpu - log_p_q)).sum().clamp(min=0.0).item())
                    dst_list.append(kl)
                    del ids, out, logits
            finally:
                handle.remove()

        results[name] = {
            "live_roundtrip_kl_pure": round(float(np.mean(pure_kls)), 6),
            "live_roundtrip_kl_pure_max": round(float(np.max(pure_kls)), 6),
            "live_roundtrip_kl_residual": round(float(np.mean(resid_kls)), 6),
            "n_prompts": len(prompts_ids),
        }

    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
    return results


# --------------------------------------------------------------------------- #
# 4. Phase 1B: Teacher-Forced Correct-Solution Logit-Shift & Anchor KL Audit
# --------------------------------------------------------------------------- #
@torch.no_grad()
def measure_anchor_kl_with_hook(
    model: nn.Module,
    tok: Any,
    hook: LLMJEPALLMHook,
) -> float:
    """Measure mean next-token KL on `ANCHOR_PROBES` between unhooked baseline and active `LLMJEPALLMHook`."""
    dev = _get_device(model)
    backbone, lm_head = _get_backbone_and_head(model)
    anchor_seqs = [_build_anchor_prompt_ids(tok, q) for q in ANCHOR_PROBES]

    was_attached = hook._handle is not None
    if was_attached:
        hook.detach()

    base_dists: list[tuple[torch.Tensor, torch.Tensor]] = []
    for p_ids in anchor_seqs:
        ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
        out = backbone(input_ids=ids, use_cache=False)
        logits = lm_head(out.last_hidden_state[:, -1:, :]).float().squeeze(0).squeeze(0)
        log_p = F.log_softmax(logits, dim=-1)
        base_dists.append((log_p.exp().cpu(), log_p.cpu()))
        del ids, out, logits

    kls: list[float] = []
    hook.attach()
    try:
        for p_ids, (pb, lpb) in zip(anchor_seqs, base_dists):
            ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
            mask = torch.ones_like(ids)
            hook.reset(prompt_attention_mask=mask)
            out = backbone(input_ids=ids, use_cache=False)
            logits = lm_head(out.last_hidden_state[:, -1:, :]).float().squeeze(0).squeeze(0)
            lpq = F.log_softmax(logits, dim=-1).cpu()
            kl = float((pb * (lpb - lpq)).sum().clamp(min=0.0).item())
            kls.append(kl)
            del ids, mask, out, logits
    finally:
        if not was_attached:
            hook.detach()
        hook.reset()

    return round(float(np.mean(kls)), 6)


def _select_verified_correct_test_traces(
    test_payload: dict[str, Any],
    *,
    max_traces: int = 20,
) -> list[dict[str, Any]]:
    """Select up to `max_traces` verified-correct (`correct == True`) traces round-robin across unique problems."""
    items_by_idx = list(test_payload.get("items") or [])
    by_prob: dict[int, list[dict[str, Any]]] = {}
    prob_order: list[int] = []

    for r in test_payload["sampled"]:
        if not bool(r.get("correct")):
            continue
        resp = str(r.get("response") or "").strip()
        if not resp:
            continue
        idx = int(r["item_idx"])
        if idx not in by_prob:
            by_prob[idx] = []
            prob_order.append(idx)
        by_prob[idx].append(r)

    for idx in prob_order:
        by_prob[idx].sort(key=lambda x: (int(x.get("n_tokens", 0)), int(x.get("sample_idx", 0))))

    selected: list[dict[str, Any]] = []
    slot = 0
    while len(selected) < max_traces:
        added_any = False
        for idx in prob_order:
            if len(selected) >= max_traces:
                break
            bucket = by_prob[idx]
            if slot < len(bucket):
                r = dict(bucket[slot])
                raw_it = dict(items_by_idx[idx])
                raw_it.setdefault("category", "math_bench")
                raw_it.setdefault("suite", "math_l5")
                r["item"] = raw_it
                selected.append(r)
                added_any = True
        if not added_any:
            break
        slot += 1
    return selected


@torch.no_grad()
def run_teacher_forced_logit_shift_audit(
    model: nn.Module,
    tok: Any,
    world_model: LatentWorldModelCopilot,
    bridge: ProcrustesJEPABridge,
    test_payload: dict[str, Any],
    *,
    inject_layer: int = 17,
    chunk_tokens: int = 64,
    lookahead_k: int = 2,
    n_plan_steps: int = 8,
    plan_lr: float = 0.15,
    lambda_prox: float = 0.5,
    max_rel_norm: float = 0.15,
    decay_gamma: float = 0.96,
    alphas: tuple[float, ...] = (0.05, 0.15, 0.30),
    max_traces: int = 20,
    max_eval_len: int = 768,
    lm_head_chunk: int = 128,
    seed: int = 2026,
) -> dict[str, Any]:
    """Phase 1B: Measure `delta log P(correct tokens)` & KL across 20 verified-correct `math_l5` traces."""
    t0 = time.perf_counter()
    dev = _get_device(model)
    backbone, lm_head = _get_backbone_and_head(model)
    layers = resolve_qwen_layers(model)
    eff_layer = min(int(inject_layer), len(layers) - 1)
    wm_dev = next(world_model.parameters()).device

    traces = _select_verified_correct_test_traces(test_payload, max_traces=max_traces)
    if not traces:
        return {"n_traces": 0, "warning": "No verified-correct traces found in test_payload", "by_arm": {}}

    arms = ("Procrustes-Identity", "Random-Delta", "JEPA-Lookahead", "JEPA-Value-Planned")
    # Per-(arm, alpha) accumulators
    accum: dict[str, dict[str, dict[str, list[float]]]] = {
        arm: {
            f"{a:.2f}": {"trace_dlogp": [], "trace_kl": [], "tok_dlogp_sum": [0.0], "tok_count": [0.0]}
            for a in alphas
        }
        for arm in arms
    }
    v_gains_planned: list[float] = []
    rel_norms_lookahead: list[float] = []
    rel_norms_planned: list[float] = []
    rand_gen = torch.Generator(device=bridge.U_pca.device).manual_seed(int(seed) + 999)

    # Pre-run baseline & build per-token delta schedules for each verified-correct trace
    n_used = 0
    for tr in traces:
        it = tr["item"]
        p_str = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False)
        p_ids = tok.encode(p_str, add_special_tokens=False)
        c_ids = tok.encode(str(tr["response"]), add_special_tokens=False)
        full_ids = (p_ids + c_ids)[: int(max_eval_len)]
        lp = len(p_ids)
        L_tot = len(full_ids)
        Lc = L_tot - lp
        if Lc < 2:
            continue

        ids = torch.tensor([full_ids], dtype=torch.long, device=dev)
        captured: list[torch.Tensor] = []

        def _cap_fn(_m: nn.Module, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            captured.append(h.detach().float())

        h_cap = layers[eff_layer].register_forward_hook(_cap_fn)
        try:
            base_out = backbone(input_ids=ids, use_cache=False)
        finally:
            h_cap.remove()

        h_layer = captured[0][0]  # [L_tot, H] on `dev`
        h_final_base = base_out.last_hidden_state[0]  # [L_tot, H]

        # Compute base per-token logp for completion positions [lp .. L_tot-1] (predicted from [lp-1 .. L_tot-2])
        pred_h_base = h_final_base[lp - 1 : L_tot - 1]
        tgt_ids = ids[0, lp:L_tot]
        base_tok_logp_parts: list[torch.Tensor] = []
        base_top_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        for c0 in range(0, Lc, max(1, int(lm_head_chunk))):
            c1 = min(Lc, c0 + max(1, int(lm_head_chunk)))
            lg = lm_head(pred_h_base[c0:c1]).float()
            lp_sl = F.log_softmax(lg, dim=-1)
            base_tok_logp_parts.append(lp_sl.gather(-1, tgt_ids[c0:c1].unsqueeze(-1)).squeeze(-1).cpu())
            # Keep top-64 probs on CPU for fast low-VRAM KL estimation
            top_lp, top_idx = torch.topk(lp_sl, k=min(64, lp_sl.shape[-1]), dim=-1)
            base_top_cache.append((top_lp.exp().cpu(), top_lp.cpu(), top_idx.cpu()))
            del lg, lp_sl
        base_tok_logp = torch.cat(base_tok_logp_parts, dim=0)  # [Lc]
        del base_out, h_final_base, pred_h_base

        # Build chunked delta schedules `[L_tot, H]` for all 4 arms
        h_q = h_layer[:lp].mean(dim=0).to(wm_dev)  # [H]
        comp_h = h_layer[lp:L_tot].to(wm_dev)  # [Lc, H]
        ch_sz = max(1, int(chunk_tokens))

        # Collect chunk boundary updates: pos_comp = 0 (from prompt), ch_sz, 2*ch_sz, ...
        arm_sched: dict[str, torch.Tensor] = {
            arm: torch.zeros((L_tot, h_layer.shape[-1]), dtype=torch.float32, device=dev)
            for arm in arms
        }
        completed_chunks: list[torch.Tensor] = []
        steered_mask = torch.zeros(Lc, dtype=torch.bool)

        boundaries = list(range(0, Lc, ch_sz))
        for b_idx, pos_c in enumerate(boundaries):
            seq_start = lp - 1 + pos_c  # position predicting completion token `pos_c`
            seq_end = min(L_tot - 1, seq_start + ch_sz)  # exclusive on prediction positions
            if seq_start >= L_tot - 1:
                break

            h_cur_vec = h_layer[seq_start].to(wm_dev)
            h_pref = torch.stack(completed_chunks, dim=0) if completed_chunks else None

            # 1. Procrustes-Identity (exact 0.0!)
            d_id = bridge.transpose_delta(h_cur_vec, bridge.llm_to_jepa(h_cur_vec))

            # 2. JEPA-Lookahead
            res_la = evolve_thought_in_jepa(
                h_q,
                h_pref,
                world_model,
                bridge,
                h_cur=h_cur_vec,
                mode="jepa_lookahead",
                lookahead_k=lookahead_k,
                max_rel_norm=max_rel_norm,
            )
            d_la = res_la["delta_h"]
            rel_norms_lookahead.append(float(res_la["rel_delta_norm"]))

            # 3. JEPA-Value-Planned
            res_pl = evolve_thought_in_jepa(
                h_q,
                h_pref,
                world_model,
                bridge,
                h_cur=h_cur_vec,
                mode="jepa_value_planned",
                lookahead_k=lookahead_k,
                n_plan_steps=n_plan_steps,
                plan_lr=plan_lr,
                lambda_prox=lambda_prox,
                max_rel_norm=max_rel_norm,
            )
            d_pl = res_pl["delta_h"]
            v_gains_planned.append(float(res_pl["v_gain"]))
            rel_norms_planned.append(float(res_pl["rel_delta_norm"]))

            # 4. Norm-matched Random-Delta strictly inside the D_lat Platonic subspace
            pl_norm = torch.linalg.vector_norm(d_pl.float(), ord=2, dim=-1)
            d_rn = bridge.sample_subspace_random_delta(h_cur_vec, pl_norm, generator=rand_gen)

            # Fill exponentially decayed schedule over [seq_start, seq_end)
            n_span = seq_end - seq_start
            decays = torch.tensor(
                [decay_gamma ** step_i for step_i in range(n_span)],
                dtype=torch.float32,
                device=dev,
            ).unsqueeze(-1)
            arm_sched["Procrustes-Identity"][seq_start:seq_end] = decays * d_id.to(dev)
            arm_sched["Random-Delta"][seq_start:seq_end] = decays * d_rn.to(dev)
            arm_sched["JEPA-Lookahead"][seq_start:seq_end] = decays * d_la.to(dev)
            arm_sched["JEPA-Value-Planned"][seq_start:seq_end] = decays * d_pl.to(dev)
            steered_mask[pos_c : min(Lc, pos_c + n_span)] = True

            # Append chunk mean for next boundary
            c_end_tok = min(Lc, pos_c + ch_sz)
            completed_chunks.append(comp_h[pos_c:c_end_tok].mean(dim=0))
            if len(completed_chunks) > int(world_model.cfg.max_steps) - 1:
                completed_chunks = completed_chunks[-(int(world_model.cfg.max_steps) - 1) :]

        n_steered = int(steered_mask.sum().item())
        if n_steered == 0:
            continue
        n_used += 1

        # Evaluate each (arm, alpha) in ONE forward pass with chunked lm_head
        for arm in arms:
            sched_mat = arm_sched[arm]  # [L_tot, H]
            sched_is_zero = float(sched_mat.abs().max().item()) == 0.0
            for a in alphas:
                a_key = f"{a:.2f}"
                if sched_is_zero:
                    accum[arm][a_key]["trace_dlogp"].append(0.0)
                    accum[arm][a_key]["trace_kl"].append(0.0)
                    accum[arm][a_key]["tok_count"][0] += float(n_steered)
                    continue

                def _inj_fn(_m: nn.Module, _inp: Any, out: Any, _sm: torch.Tensor = sched_mat, _al: float = a) -> Any:
                    is_tup = isinstance(out, tuple)
                    h = out[0] if is_tup else out
                    h_mod = h + (_al * _sm.unsqueeze(0)).to(device=h.device, dtype=h.dtype)
                    return (h_mod,) + out[1:] if is_tup else h_mod

                h_inj = layers[eff_layer].register_forward_hook(_inj_fn)
                try:
                    st_out = backbone(input_ids=ids, use_cache=False)
                finally:
                    h_inj.remove()

                pred_h_st = st_out.last_hidden_state[0, lp - 1 : L_tot - 1]
                st_logp_parts: list[torch.Tensor] = []
                kl_parts: list[float] = []
                for chunk_i, c0 in enumerate(range(0, Lc, max(1, int(lm_head_chunk)))):
                    c1 = min(Lc, c0 + max(1, int(lm_head_chunk)))
                    lg = lm_head(pred_h_st[c0:c1]).float()
                    lp_sl = F.log_softmax(lg, dim=-1)
                    st_logp_parts.append(lp_sl.gather(-1, tgt_ids[c0:c1].unsqueeze(-1)).squeeze(-1).cpu())

                    p_top, lp_top, idx_top = base_top_cache[chunk_i]
                    q_top = lp_sl.cpu().gather(-1, idx_top)
                    kl_sl = (p_top * (lp_top - q_top)).sum(dim=-1).clamp(min=0.0)
                    kl_parts.extend(kl_sl.tolist())
                    del lg, lp_sl

                st_tok_logp = torch.cat(st_logp_parts, dim=0)
                diff = (st_tok_logp - base_tok_logp)[steered_mask]
                mean_d = float(diff.mean().item())
                mean_kl = float(np.mean([kl_parts[j] for j in range(Lc) if steered_mask[j]]))

                accum[arm][a_key]["trace_dlogp"].append(mean_d)
                accum[arm][a_key]["trace_kl"].append(mean_kl)
                accum[arm][a_key]["tok_dlogp_sum"][0] += float(diff.sum().item())
                accum[arm][a_key]["tok_count"][0] += float(n_steered)
                del st_out, pred_h_st

        del ids, h_layer, base_tok_logp, base_top_cache, arm_sched
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

    # Anchor KL per (arm, alpha) using live LLMJEPALLMHook (and random control)
    anchor_kl_map: dict[str, dict[str, float]] = {arm: {} for arm in arms}
    for arm, mode_str in (
        ("Procrustes-Identity", "identity"),
        ("JEPA-Lookahead", "jepa_lookahead"),
        ("JEPA-Value-Planned", "jepa_value_planned"),
    ):
        for a in alphas:
            hk = LLMJEPALLMHook(
                model,
                world_model,
                bridge,
                inject_layer=eff_layer,
                alpha=a,
                mode=mode_str,
                chunk_tokens=chunk_tokens,
                lookahead_k=lookahead_k,
                n_plan_steps=n_plan_steps,
                plan_lr=plan_lr,
                lambda_prox=lambda_prox,
                max_rel_norm=max_rel_norm,
                decay_gamma=decay_gamma,
                inject_on_prefill=True,
            )
            anchor_kl_map[arm][f"{a:.2f}"] = measure_anchor_kl_with_hook(model, tok, hk)

    # Random-Delta Anchor KL (norm-matched to JEPA-Value-Planned on anchor prompts)
    anchor_seqs = [_build_anchor_prompt_ids(tok, q) for q in ANCHOR_PROBES]
    base_anc_dists: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for p_ids in anchor_seqs:
        ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
        cap_a: list[torch.Tensor] = []
        hc = layers[eff_layer].register_forward_hook(
            lambda _m, _i, o: cap_a.append((o[0] if isinstance(o, tuple) else o)[:, -1, :].detach().float())
        )
        try:
            out = backbone(input_ids=ids, use_cache=False)
        finally:
            hc.remove()
        lg = lm_head(out.last_hidden_state[:, -1:, :]).float().squeeze(0).squeeze(0)
        lp_b = F.log_softmax(lg, dim=-1)
        base_anc_dists.append((lp_b.exp().cpu(), lp_b.cpu(), cap_a[0].to(wm_dev)))
    for a in alphas:
        r_kls: list[float] = []
        for p_ids, (pb, lpb, h_last_a) in zip(anchor_seqs, base_anc_dists):
            res_p = evolve_thought_in_jepa(
                h_last_a[0], None, world_model, bridge, mode="jepa_value_planned",
                lookahead_k=lookahead_k, n_plan_steps=n_plan_steps, plan_lr=plan_lr,
                lambda_prox=lambda_prox, max_rel_norm=max_rel_norm,
            )
            d_r = bridge.sample_subspace_random_delta(
                h_last_a[0], torch.tensor(res_p["clamped_delta_norm"], device=bridge.U_pca.device), generator=rand_gen
            )
            def _rh(_m: nn.Module, _i: Any, o: Any, _dr: torch.Tensor = d_r, _al: float = a) -> Any:
                is_t = isinstance(o, tuple)
                h = o[0] if is_t else o
                hm = h.clone()
                hm[:, -1, :] = hm[:, -1, :] + (_al * _dr).to(device=h.device, dtype=h.dtype)
                return (hm,) + o[1:] if is_t else hm
            hh = layers[eff_layer].register_forward_hook(_rh)
            try:
                ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
                out = backbone(input_ids=ids, use_cache=False)
                lg = lm_head(out.last_hidden_state[:, -1:, :]).float().squeeze(0).squeeze(0)
                lpq = F.log_softmax(lg, dim=-1).cpu()
                r_kls.append(float((pb * (lpb - lpq)).sum().clamp(min=0.0).item()))
            finally:
                hh.remove()
        anchor_kl_map["Random-Delta"][f"{a:.2f}"] = round(float(np.mean(r_kls)), 6)

    # Summarize results table
    by_arm: dict[str, dict[str, Any]] = {}
    for arm in arms:
        by_arm[arm] = {}
        for a in alphas:
            a_key = f"{a:.2f}"
            d_list = accum[arm][a_key]["trace_dlogp"]
            k_list = accum[arm][a_key]["trace_kl"]
            t_sum = accum[arm][a_key]["tok_dlogp_sum"][0]
            t_cnt = max(1.0, accum[arm][a_key]["tok_count"][0])
            by_arm[arm][a_key] = {
                "mean_delta_logp": round(float(np.mean(d_list)), 6) if d_list else 0.0,
                "tok_weighted_delta_logp": round(float(t_sum / t_cnt), 6),
                "median_delta_logp": round(float(np.median(d_list)), 6) if d_list else 0.0,
                "pos_trace_frac": round(float(np.mean([1.0 if x > 0.0 else 0.0 for x in d_list])), 4) if d_list else 0.0,
                "mean_comp_kl": round(float(np.mean(k_list)), 6) if k_list else 0.0,
                "anchor_kl": anchor_kl_map[arm][a_key],
            }

    return {
        "n_traces": n_used,
        "alphas": [float(a) for a in alphas],
        "chunk_tokens": int(chunk_tokens),
        "max_eval_len": int(max_eval_len),
        "mean_planned_v_gain": round(float(np.mean(v_gains_planned)), 5) if v_gains_planned else 0.0,
        "mean_lookahead_rel_norm": round(float(np.mean(rel_norms_lookahead)), 5) if rel_norms_lookahead else 0.0,
        "mean_planned_rel_norm": round(float(np.mean(rel_norms_planned)), 5) if rel_norms_planned else 0.0,
        "by_arm": by_arm,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# --------------------------------------------------------------------------- #
# 5. Phase 2: Length-Adaptive VRAM-Safe Live Generation with `LLMJEPALLMHook`
# --------------------------------------------------------------------------- #
@torch.no_grad()
def eval_live_generation_with_hook(
    model: nn.Module,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    hook: LLMJEPALLMHook | None,
    max_new_tokens: int = 2048,
    gen_bs: int = 4,
    label: str = "T=1",
    preds_jsonl: str | None = None,
) -> dict[str, Any]:
    """Length-adaptive VRAM-safe batched greedy `T=1` generation (`bs=4/2/1`, `< 5.8 GiB`, NO CUDA graphs!).

    When `hook` is provided, attaches it cleanly before generation, calls `hook.reset(prompt_attention_mask)`
    for every batch so batched left-padded prompts pool `h_q` accurately, and detaches it in `finally`.
    """
    t0 = time.perf_counter()
    dev = _get_device(model)
    eos_ids, pad_id = _eos_and_pad(tok)
    eos_set = set(eos_ids)

    prompts = [_format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False) for it in items]
    prompt_tok_lens = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: prompt_tok_lens[i])

    outs: list[str] = [""] * len(items)
    tok_lens: list[int] = [0] * len(items)

    anchor_kl = 0.0
    if hook is not None:
        hook.reset_stats()
        anchor_kl = measure_anchor_kl_with_hook(model, tok, hook)
        hook.reset_stats()
        hook.attach()

    prev_side = tok.padding_side
    tok.padding_side = "left"
    cur_bs = max(1, int(gen_bs))
    pos = 0

    try:
        while pos < len(order):
            lead_len = prompt_tok_lens[order[pos]]
            if dev.type == "cuda":
                if lead_len > 320:
                    eff_bs = 1
                elif lead_len > 180:
                    eff_bs = min(cur_bs, 2)
                else:
                    eff_bs = min(cur_bs, 4)
            else:
                eff_bs = cur_bs

            idxs = order[pos : pos + eff_bs]
            if dev.type == "cuda" and len(idxs) > 1:
                max_in_b = max(prompt_tok_lens[i] for i in idxs)
                if max_in_b > 320:
                    idxs = idxs[:1]
                elif max_in_b > 180 and len(idxs) > 2:
                    idxs = idxs[:2]

            tb = time.perf_counter()
            try:
                enc = tok(
                    [prompts[i] for i in idxs],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2800,
                    add_special_tokens=False,
                ).to(dev)
                in_len = int(enc["input_ids"].shape[1])

                if hook is not None:
                    hook.reset(prompt_attention_mask=enc["attention_mask"])

                # IMPORTANT: pure HF `.generate(..., use_cache=True, do_sample=False)` executes Python
                # forward hooks dynamically at EVERY decode step (no CUDA graph replay)!
                out_ids = model.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                )

                batch_toks = 0
                for r_i, orig_i in enumerate(idxs):
                    raw_new = out_ids[r_i, in_len:].detach().cpu().tolist()
                    c_ids: list[int] = []
                    for tid in raw_new:
                        if tid == pad_id and pad_id not in eos_set:
                            break
                        c_ids.append(int(tid))
                        if tid in eos_set:
                            break
                    nt_i = len(c_ids)
                    tok_lens[orig_i] = nt_i
                    batch_toks += nt_i
                    outs[orig_i] = tok.decode(c_ids, skip_special_tokens=True).strip()

                pos += len(idxs)
                b_dt = max(1e-3, time.perf_counter() - tb)
                print(
                    f"  [{label}] {pos:2d}/{len(order)} | bs={len(idxs)} in={in_len:3d}t | "
                    f"{batch_toks:4d}t in {b_dt:5.1f}s ({batch_toks / b_dt:5.1f} tok/s) | "
                    f"peak_vram={_peak_vram_mb():.0f} MB",
                    flush=True,
                )
                del enc, out_ids
                if torch.cuda.is_available():
                    gc.collect()
                    torch.cuda.empty_cache()
            except torch.cuda.OutOfMemoryError:
                if torch.cuda.is_available():
                    gc.collect()
                    torch.cuda.empty_cache()
                if cur_bs == 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                print(f"  [{label}] CUDA OOM -> reducing gen_bs to {cur_bs}", flush=True)
    finally:
        tok.padding_side = prev_side
        if hook is not None:
            hook.detach()
            hook.reset()

    correct_vec: list[int] = []
    per_item: list[dict[str, Any]] = []
    trunc_n = 0

    pf = open(preds_jsonl, "w", encoding="utf-8") if preds_jsonl else None
    try:
        for it, raw, nt in zip(items, outs, tok_lens):
            ok, ak = grade_item_v2(it, "math_l5", raw)
            correct_vec.append(1 if ok else 0)
            trunc_n += int(nt >= int(max_new_tokens) - 2)
            per_item.append({
                "id": str(it["id"]),
                "correct": bool(ok),
                "ans_key": str(ak),
                "n_tokens": int(nt),
            })
            if pf is not None:
                pf.write(
                    json.dumps(
                        {
                            "id": str(it["id"]),
                            "suite": "math_l5",
                            "subfamily": str(it.get("subfamily") or "math_l5"),
                            "correct": bool(ok),
                            "ans_key": str(ak),
                            "n_tokens": int(nt),
                            "response": raw,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        if pf is not None:
            pf.close()

    wall_s = max(1e-6, time.perf_counter() - t0)
    n = max(1, len(items))
    tot_toks = int(sum(tok_lens))
    n_ok = int(sum(correct_vec))
    hook_telemetry = hook.stats() if hook is not None else None
    jepa_overhead_pct = (
        round(100.0 * (hook_telemetry["total_jepa_ms"] / 1000.0) / wall_s, 3)
        if hook_telemetry is not None
        else 0.0
    )

    return {
        "label": label,
        "n": len(items),
        "ok": n_ok,
        "acc": round(n_ok / n, 4),
        "avg_tokens": round(tot_toks / n, 1),
        "trunc_rate": round(trunc_n / n, 4),
        "agg_tok_per_s": round(tot_toks / wall_s, 2),
        "peak_vram_mb": _peak_vram_mb(),
        "wall_s": round(wall_s, 2),
        "anchor_kl": anchor_kl,
        "jepa_overhead_pct": jepa_overhead_pct,
        "hook_stats": hook_telemetry,
        "preds_jsonl": preds_jsonl,
        "correct_vec": correct_vec,
        "per_item": per_item,
    }


# --------------------------------------------------------------------------- #
# 6. Main Orchestrator
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Track B: Real Qwen3-4B Marlin INT4 LLM -> Procrustes -> SIGReg JEPA -> InvProcrustes -> LLM Benchmark"
    )
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--train-cache", default=DEFAULT_TRAIN_CACHE)
    ap.add_argument("--test-cache", default=DEFAULT_TEST_CACHE)
    ap.add_argument(
        "--reuse-cached-before-t1",
        default=DEFAULT_CACHED_BEFORE_T1,
        help="Path to cached BEFORE T=1 predictions JSONL (pass 'none' to run fresh baseline)",
    )
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--gen-bs", type=int, default=4)

    # World model & bridge hyperparameters
    ap.add_argument("--latent-dim", type=int, default=256)
    ap.add_argument("--wm-epochs", type=int, default=24)
    ap.add_argument("--wm-lr", type=float, default=3e-4)
    ap.add_argument("--wm-wd", type=float, default=0.10)
    ap.add_argument("--wm-dropout", type=float, default=0.25)
    ap.add_argument("--sigreg-weight", type=float, default=0.10)
    ap.add_argument("--ridge-lambda", type=float, default=10.0)
    ap.add_argument("--mlp-hidden", type=int, default=512)
    ap.add_argument("--mlp-epochs", type=int, default=80)

    # JEPA thought evolution & hook hyperparameters
    ap.add_argument("--inject-layer", type=int, default=17)
    ap.add_argument("--chunk-tokens", type=int, default=64)
    ap.add_argument("--lookahead-k", type=int, default=2)
    ap.add_argument("--plan-steps", type=int, default=8)
    ap.add_argument("--plan-lr", type=float, default=0.15)
    ap.add_argument("--lambda-prox", type=float, default=0.5)
    ap.add_argument("--max-rel-norm", type=float, default=0.15)
    ap.add_argument("--alpha", type=float, default=0.15)
    ap.add_argument("--decay-gamma", type=float, default=0.96)
    ap.add_argument("--n-kl-prompts", type=int, default=12)
    ap.add_argument("--n-tf-traces", type=int, default=20)
    ap.add_argument("--max-tf-len", type=int, default=768)

    # Execution control flags
    ap.add_argument("--phase1-only", action="store_true", help="Run Phase 1 (Geometry + KL + Logit-Shift) only")
    ap.add_argument("--skip-lookahead-gen", action="store_true", help="Skip Arm 1 lookahead live generation in Phase 2")
    ap.add_argument("--out", default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tiny-smoke", action="store_true", help="Fast 0-GPU CPU end-to-end verification (< 15s)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    # 1. Load model, train/test cached hidden states, and sealed Lockbox V2 math_l5
    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        device = torch.device("cpu")
        model, tok, train_payload, test_payload, test_items = build_tiny_smoke_bundle(seed=int(args.seed))
        by_suite = load_sealed_lockbox_v2(verify_seal=True)
        all_lockbox_math = list(by_suite["math_l5"]) + list(by_suite.get("aime_24_25", []))
        latent_dim = 16
        wm_epochs = 6
        mlp_hidden = 32
        mlp_epochs = 20
        inject_layer = 2
        chunk_tokens = 8
        n_kl_prompts = 3
        n_tf_traces = 3
        max_tf_len = 96
        max_new_tokens = min(int(args.max_new_tokens), 18)
        gen_bs = 2
        reuse_before_t1 = None
        train_cache_src = "<tiny_smoke_extracted>"
        test_cache_src = "<tiny_smoke_extracted>"
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not os.path.exists(args.train_cache):
            raise FileNotFoundError(f"Train cache not found: {args.train_cache}")
        if not os.path.exists(args.test_cache):
            raise FileNotFoundError(f"Test cache not found: {args.test_cache}")
        train_payload = torch.load(args.train_cache, map_location="cpu", weights_only=False)
        test_payload = torch.load(args.test_cache, map_location="cpu", weights_only=False)

        by_suite = load_sealed_lockbox_v2(verify_seal=True)
        all_lockbox_math = list(by_suite["math_l5"]) + list(by_suite.get("aime_24_25", []))
        n_test_eff = min(int(args.n_test), len(by_suite["math_l5"]))
        test_items = list(by_suite["math_l5"])[:n_test_eff]

        with windows_nommap_safetensors():
            model, tok = load_raw_4bit_base(args.base_model, for_training=False, load_in_4bit=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.do_sample = False
            model.generation_config.temperature = None
            model.generation_config.top_p = None
            model.generation_config.top_k = None

        latent_dim = int(args.latent_dim)
        wm_epochs = int(args.wm_epochs)
        mlp_hidden = int(args.mlp_hidden)
        mlp_epochs = int(args.mlp_epochs)
        inject_layer = int(args.inject_layer)
        chunk_tokens = int(args.chunk_tokens)
        n_kl_prompts = int(args.n_kl_prompts)
        n_tf_traces = int(args.n_tf_traces)
        max_tf_len = int(args.max_tf_len)
        max_new_tokens = int(args.max_new_tokens)
        gen_bs = int(args.gen_bs)
        reuse_before_t1 = (
            None
            if (not args.reuse_cached_before_t1 or str(args.reuse_cached_before_t1).lower() == "none")
            else str(args.reuse_cached_before_t1)
        )
        train_cache_src = str(args.train_cache)
        test_cache_src = str(args.test_cache)

    # Zero-leakage audit
    leakage_audit = assert_zero_overlap(list(train_payload.get("items") or []), all_lockbox_math)
    print(
        f"[audit] Zero-leakage PASSED: {leakage_audit['n_train']} train vs {leakage_audit['n_test_checked']} "
        f"Lockbox math items (exact=0, max_6gram_jaccard={leakage_audit['max_6gram_jaccard']})",
        flush=True,
    )

    report: dict[str, Any] = {
        "experiment": "TrackB_Qwen3_4B_Procrustes_SIGReg_JEPA_LLM_Transposition_MathL5",
        "tiny_smoke": bool(args.tiny_smoke),
        "base_model": "tiny_smoke_4L" if args.tiny_smoke else str(args.base_model),
        "train_cache": train_cache_src,
        "test_cache": test_cache_src,
        "n_test": len(test_items),
        "max_new_tokens": max_new_tokens,
        "hyperparams": {
            "inject_layer": inject_layer,
            "chunk_tokens": chunk_tokens,
            "latent_dim": latent_dim,
            "lookahead_k": int(args.lookahead_k),
            "plan_steps": int(args.plan_steps),
            "plan_lr": float(args.plan_lr),
            "lambda_prox": float(args.lambda_prox),
            "max_rel_norm": float(args.max_rel_norm),
            "alpha": float(args.alpha),
            "decay_gamma": float(args.decay_gamma),
        },
        "zero_leakage_audit": leakage_audit,
        "world_model_train": None,
        "phase1": None,
        "phase2": None,
    }

    def _flush() -> None:
        report["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        with open(out_abs, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    # ======================================================================= #
    # PHASE 1: World Model + Platonic Geometry + Live KL + Teacher-Forced Shift
    # ======================================================================= #
    print("\n=== [PHASE 1: SIGReg JEPA World Model, Platonic Geometry & Logit-Shift Audit] ===", flush=True)
    world_model, wm_summary = train_world_model_on_train_cache(
        train_payload,
        device=device,
        latent_dim=latent_dim,
        sigreg_weight=float(args.sigreg_weight),
        dropout=float(args.wm_dropout),
        epochs=wm_epochs,
        lr=float(args.wm_lr),
        weight_decay=float(args.wm_wd),
        seed=int(args.seed),
        tiny_smoke=bool(args.tiny_smoke),
    )
    report["world_model_train"] = wm_summary
    print(
        f"  [wm] params={wm_summary['params']:,} best_ep={wm_summary['best_ep']}/{wm_epochs} "
        f"val_bce={wm_summary['best_val_bce']:.4f} ({wm_summary['wall_s']}s)",
        flush=True,
    )

    H_train, Z_train = collect_paired_states(train_payload, world_model, device)
    H_test, Z_test = collect_paired_states(test_payload, world_model, device)
    llm_dim = int(H_train.shape[-1])
    z_test_rank = latent_effective_rank(Z_test)
    print(
        f"  [pairs] train={tuple(H_train.shape)} -> {tuple(Z_train.shape)} | "
        f"held-out math_l5={tuple(H_test.shape)} | Z_test eff_rank={z_test_rank['effective_rank']:.1f}/{latent_dim}",
        flush=True,
    )

    # Fit all three bridges strictly on disjoint train pairs
    procrustes_bridge = ProcrustesJEPABridge(llm_dim=llm_dim, latent_dim=latent_dim).to(device)
    ridge_bridge = RidgeJEPABridge(llm_dim=llm_dim, latent_dim=latent_dim, lam=float(args.ridge_lambda)).to(device)
    mlp_bridge = MLPJEPABridge(
        llm_dim=llm_dim,
        latent_dim=latent_dim,
        hidden_dim=mlp_hidden,
        epochs=mlp_epochs,
        seed=int(args.seed),
    ).to(device)

    fit_logs = {
        "Procrustes": procrustes_bridge.fit(H_train, Z_train),
        "Ridge": ridge_bridge.fit(H_train, Z_train),
        "MLP": mlp_bridge.fit(H_train, Z_train),
    }

    bridges: dict[str, _BaseJEPABridge] = {
        "Procrustes": procrustes_bridge,
        "Ridge": ridge_bridge,
        "MLP": mlp_bridge,
    }

    # 1A: Held-out Geometry Table + Live Layer-17 Roundtrip KL
    H_test_dev = H_test.to(device)
    Z_test_dev = Z_test.to(device)
    geometry_table: dict[str, Any] = {}
    for bname, br in bridges.items():
        g = br.evaluate_geometry(H_test_dev, Z_test_dev)
        if isinstance(br, ProcrustesJEPABridge):
            g["pca_var_explained"] = round(br.pca_explained_var_ratio, 6)
            g["global_scale"] = round(float(br.scale.item()), 6)
            g["R_orthogonality_fro_err"] = br.orthogonality_err
        else:
            g["pca_var_explained"] = None
        g["fit_ms"] = fit_logs[bname]["fit_ms"]
        geometry_table[bname] = g

    kl_prompts_ids: list[list[int]] = []
    for it in test_items[: min(n_kl_prompts, len(test_items))]:
        p_str = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False)
        kl_prompts_ids.append(tok.encode(p_str, add_special_tokens=False))
    for q in ANCHOR_PROBES[: (2 if args.tiny_smoke else 4)]:
        kl_prompts_ids.append(_build_anchor_prompt_ids(tok, q))

    live_rt_kl = evaluate_live_roundtrip_kl(
        model, tok, bridges, kl_prompts_ids, inject_layer=inject_layer
    )
    for bname in bridges:
        geometry_table[bname].update(live_rt_kl[bname])

    print("\n  [Phase 1A: Platonic Geometry & Live Layer-17 Roundtrip KL on Sealed math_l5]", flush=True)
    print(
        f"  {'Bridge':12s} | {'PCA Var':8s} | {'FwdCos':7s} | {'InvCos':7s} | {'RTCos':7s} | "
        f"{'RelErr':7s} | {'KL(pure)':9s} | {'KL(resid)':9s}",
        flush=True,
    )
    print("  " + "-" * 86, flush=True)
    for bname in ("Procrustes", "Ridge", "MLP"):
        g = geometry_table[bname]
        pv = f"{g['pca_var_explained']:.4f}" if g["pca_var_explained"] is not None else "   N/A  "
        print(
            f"  {bname:12s} | {pv:8s} | {g['fwd_cos']:7.4f} | {g['inv_cos']:7.4f} | "
            f"{g['roundtrip_cos']:7.4f} | {g['rel_err']:7.4f} | "
            f"{g['live_roundtrip_kl_pure']:9.5f} | {g['live_roundtrip_kl_residual']:9.6f}",
            flush=True,
        )

    # 1B: Teacher-Forced Correct-Solution Logit-Shift Audit
    tf_audit = run_teacher_forced_logit_shift_audit(
        model,
        tok,
        world_model,
        procrustes_bridge,
        test_payload,
        inject_layer=inject_layer,
        chunk_tokens=chunk_tokens,
        lookahead_k=int(args.lookahead_k),
        n_plan_steps=int(args.plan_steps),
        plan_lr=float(args.plan_lr),
        lambda_prox=float(args.lambda_prox),
        max_rel_norm=float(args.max_rel_norm),
        decay_gamma=float(args.decay_gamma),
        alphas=(0.05, 0.15, 0.30),
        max_traces=n_tf_traces,
        max_eval_len=max_tf_len,
        seed=int(args.seed),
    )

    print(
        f"\n  [Phase 1B: Teacher-Forced Logit Shift on {tf_audit['n_traces']} Verified-Correct math_l5 Traces "
        f"(mean_v_gain={tf_audit.get('mean_planned_v_gain', 0.0):+.4f}, {tf_audit.get('wall_s', 0.0)}s)]",
        flush=True,
    )
    print(
        f"  {'Arm':20s} | {'alpha':5s} | {'dLogP(mean)':11s} | {'PosFrac':7s} | {'CompKL':9s} | {'AnchorKL':9s}",
        flush=True,
    )
    print("  " + "-" * 76, flush=True)
    for arm, amap in tf_audit.get("by_arm", {}).items():
        for a_key, vals in amap.items():
            print(
                f"  {arm:20s} | {a_key:5s} | {vals['mean_delta_logp']:+11.6f} | "
                f"{vals['pos_trace_frac']:7.3f} | {vals['mean_comp_kl']:9.5f} | {vals['anchor_kl']:9.6f}",
                flush=True,
            )

    report["phase1"] = {
        "n_train_vectors": int(H_train.shape[0]),
        "n_test_vectors": int(H_test.shape[0]),
        "z_test_effective_rank": z_test_rank,
        "bridge_fit_logs": fit_logs,
        "geometry_table": geometry_table,
        "live_roundtrip_kl": live_rt_kl,
        "teacher_forced_logit_shift": tf_audit,
    }
    _flush()

    if args.phase1_only:
        print(f"\n[Phase 1 ONLY DONE] Saved {out_abs} ({report['elapsed_s']}s)", flush=True)
        return

    # ======================================================================= #
    # PHASE 2: Live Closed-Loop `LLM -> JEPA -> LLM` Generation on Sealed math_l5
    # ======================================================================= #
    print("\n=== [PHASE 2: Live Closed-Loop LLM -> Procrustes -> JEPA -> InvProcrustes -> LLM on math_l5] ===", flush=True)
    phase2: dict[str, Any] = {
        "baseline_t1": None,
        "llm_jepa_lookahead_llm": None,
        "llm_jepa_planned_llm": None,
        "mcnemar_vs_baseline": {},
    }
    report["phase2"] = phase2

    # 2.0 Baseline T=1 (reused cached JSONL or fresh run)
    if reuse_before_t1 is not None and os.path.exists(reuse_before_t1):
        baseline_t1 = load_and_verify_cached_before_t1(
            reuse_before_t1, test_items, max_new_tokens=max_new_tokens
        )
        print(
            f"  [BASELINE T=1 CACHED] {baseline_t1['ok']}/{baseline_t1['n']} ({baseline_t1['acc'] * 100:.1f}%) | "
            f"avg_tok={baseline_t1['avg_tokens']} | exact_order={baseline_t1['exact_prefix_order_match']} | "
            f"path={reuse_before_t1}",
            flush=True,
        )
    else:
        base_preds = os.path.splitext(out_abs)[0] + "_baseline_t1_preds.jsonl"
        baseline_t1 = eval_live_generation_with_hook(
            model,
            tok,
            test_items,
            hook=None,
            max_new_tokens=max_new_tokens,
            gen_bs=gen_bs,
            label="BASE-T1",
            preds_jsonl=base_preds,
        )
        print(
            f"  [BASELINE T=1 FRESH ] {baseline_t1['ok']}/{baseline_t1['n']} ({baseline_t1['acc'] * 100:.1f}%) | "
            f"avg_tok={baseline_t1['avg_tokens']} | {baseline_t1['agg_tok_per_s']} tok/s | wall={baseline_t1['wall_s']}s",
            flush=True,
        )
    phase2["baseline_t1"] = baseline_t1
    _flush()

    # 2.1 Arm 1: Live `LLM -> Procrustes -> JEPA Lookahead -> InvProcrustes -> LLM`
    if not args.skip_lookahead_gen:
        lookahead_hook = LLMJEPALLMHook(
            model,
            world_model,
            procrustes_bridge,
            inject_layer=inject_layer,
            alpha=float(args.alpha),
            mode="jepa_lookahead",
            chunk_tokens=chunk_tokens,
            lookahead_k=int(args.lookahead_k),
            n_plan_steps=0,
            max_rel_norm=float(args.max_rel_norm),
            decay_gamma=float(args.decay_gamma),
            inject_on_prefill=True,
        )
        la_preds = os.path.splitext(out_abs)[0] + "_lookahead_preds.jsonl"
        arm1_res = eval_live_generation_with_hook(
            model,
            tok,
            test_items,
            hook=lookahead_hook,
            max_new_tokens=max_new_tokens,
            gen_bs=gen_bs,
            label="JEPA-LOOKAHEAD",
            preds_jsonl=la_preds,
        )
        mc1 = mcnemar_exact_two_sided(baseline_t1["correct_vec"], arm1_res["correct_vec"])
        phase2["llm_jepa_lookahead_llm"] = arm1_res
        phase2["mcnemar_vs_baseline"]["llm_jepa_lookahead_llm"] = mc1
        print(
            f"  [ARM 1 LOOKAHEAD] {arm1_res['ok']}/{arm1_res['n']} ({arm1_res['acc'] * 100:.1f}%) | "
            f"delta={mc1['delta_pp']:+.2f} pp (+{mc1['wins']}/-{mc1['losses']}, p={mc1['p_value']:.4f}) | "
            f"avg_tok={arm1_res['avg_tokens']} | {arm1_res['agg_tok_per_s']} tok/s | "
            f"jepa_ovh={arm1_res['jepa_overhead_pct']:.2f}% | anchor_kl={arm1_res['anchor_kl']:.5f}",
            flush=True,
        )
        _flush()

    # 2.2 Arm 2: Live `LLM -> Procrustes -> JEPA Value-Planned -> InvProcrustes -> LLM`
    planned_hook = LLMJEPALLMHook(
        model,
        world_model,
        procrustes_bridge,
        inject_layer=inject_layer,
        alpha=float(args.alpha),
        mode="jepa_value_planned",
        chunk_tokens=chunk_tokens,
        lookahead_k=int(args.lookahead_k),
        n_plan_steps=int(args.plan_steps),
        plan_lr=float(args.plan_lr),
        lambda_prox=float(args.lambda_prox),
        max_rel_norm=float(args.max_rel_norm),
        decay_gamma=float(args.decay_gamma),
        inject_on_prefill=True,
    )
    pl_preds = os.path.splitext(out_abs)[0] + "_planned_preds.jsonl"
    arm2_res = eval_live_generation_with_hook(
        model,
        tok,
        test_items,
        hook=planned_hook,
        max_new_tokens=max_new_tokens,
        gen_bs=gen_bs,
        label="JEPA-PLANNED",
        preds_jsonl=pl_preds,
    )
    mc2 = mcnemar_exact_two_sided(baseline_t1["correct_vec"], arm2_res["correct_vec"])
    phase2["llm_jepa_planned_llm"] = arm2_res
    phase2["mcnemar_vs_baseline"]["llm_jepa_planned_llm"] = mc2
    print(
        f"  [ARM 2 PLANNED  ] {arm2_res['ok']}/{arm2_res['n']} ({arm2_res['acc'] * 100:.1f}%) | "
        f"delta={mc2['delta_pp']:+.2f} pp (+{mc2['wins']}/-{mc2['losses']}, p={mc2['p_value']:.4f}) | "
        f"avg_tok={arm2_res['avg_tokens']} | {arm2_res['agg_tok_per_s']} tok/s | "
        f"jepa_ovh={arm2_res['jepa_overhead_pct']:.2f}% | anchor_kl={arm2_res['anchor_kl']:.5f}",
        flush=True,
    )
    _flush()

    print(
        f"\n[Track B DONE] Saved {out_abs} ({report['elapsed_s']}s) | "
        f"Base={baseline_t1['acc']*100:.1f}% | Planned={arm2_res['acc']*100:.1f}% "
        f"({mc2['delta_pp']:+.2f}pp, +{mc2['wins']}/-{mc2['losses']}, p={mc2['p_value']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
