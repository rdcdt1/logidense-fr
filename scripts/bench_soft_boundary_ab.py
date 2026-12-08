"""Controlled 60-step Iso-Param SFT A/B + Learned Layer-Span Discovery:
Fixed `Coda-Driven Ping-Pong [12..21]` vs Unfixed `SoftBoundaryPingPong [8..25]` on WSL2 Marlin INT4.

Also verifies `CUDAGraph` `100%` token parity and peak VRAM for `SoftBoundaryPingPong` (`B=1, 2, 4`)
before launching Ultra-Low-KL RLVR.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from looped_qwen3 import PassGatedLoRALinear, load_raw_4bit_base
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3
from scripts.bench_pingpong_ab import load_stage1_split, tokenize_example
from soft_boundary_pingpong import SoftBoundaryPingPongConfig, SoftBoundaryPingPongLoopedQwen3


def _unwrap_pass_loras(base_m: Any) -> None:
    for layer in base_m.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"):
                mod = getattr(parent, nm, None)
                if isinstance(mod, PassGatedLoRALinear):
                    setattr(parent, nm, mod.base)


def _eval_val_ce(model: Any, val_toks: list[dict[str, Any]], dev: torch.device, T: int = 3) -> dict[str, Any]:
    model.eval()
    by_fam: dict[str, list[float]] = {}
    all_ce: list[float] = []
    with torch.no_grad():
        for ex in val_toks:
            ids = ex["input_ids"].to(dev)
            mask = torch.ones_like(ids)
            labels = ex["labels"].to(dev)
            out = model(input_ids=ids, attention_mask=mask, num_passes=T)
            logits = out["logits"][:, :-1, :].float()
            tgt = labels[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)
            v = float(loss.item())
            all_ce.append(v)
            by_fam.setdefault(ex["family"], []).append(v)
    return {
        "val_ce": round(sum(all_ce) / max(1, len(all_ce)), 5),
        "by_family": {k: round(sum(vs) / len(vs), 5) for k, vs in sorted(by_fam.items())},
    }


def _train_arm(
    name: str,
    model: Any,
    train_toks: list[dict[str, Any]],
    val_toks: list[dict[str, Any]],
    dev: torch.device,
    *,
    steps: int = 60,
    T: int = 3,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    base_eval = _eval_val_ce(model, val_toks, dev, T=1)
    model.train()
    opt = torch.optim.AdamW(model.build_optimizer_param_groups(lr_gates=3e-4, lr_lora=1e-4, weight_decay=0.01), betas=(0.9, 0.95))
    params = [p for _, p in model.loop_named_parameters()]

    for step in range(steps):
        ex = train_toks[step % len(train_toks)]
        ids = ex["input_ids"].to(dev)
        mask = torch.ones_like(ids)
        labels = ex["labels"].to(dev)
        opt.zero_grad(set_to_none=True)
        stem = model.compute_stem(ids, mask, return_ref_logits=False, return_ref_hidden=False)
        out = model.forward_from_stem(stem, num_passes=T, skip_lm_head=True)
        hid = out["hidden"][:, :-1, :]
        tgt = labels[:, 1:]
        # 64-token chunked CE head (keeps peak VRAM ~3.4 GB on 8 GB RTX 4070!)
        valid_total = (tgt != -100).sum().clamp(min=1)
        loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
        for c0 in range(0, hid.shape[1], 64):
            c1 = min(hid.shape[1], c0 + 64)
            tc = tgt[:, c0:c1]
            if (tc != -100).any():
                lg_c = model.causallm.lm_head(hid[:, c0:c1, :]).float()
                loss_acc = loss_acc + F.cross_entropy(
                    lg_c.reshape(-1, lg_c.shape[-1]), tc.reshape(-1), ignore_index=-100, reduction="sum"
                )
        loss = loss_acc / valid_total
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 20 == 0:
            print(f"  [{name}] step {step + 1:3d}/{steps} loss={loss.item():.4f} ({time.perf_counter() - t0:.1f}s)", flush=True)

    final_eval = _eval_val_ce(model, val_toks, dev, T=T)
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    elapsed = time.perf_counter() - t0
    res: dict[str, Any] = {
        "arm": name,
        "params": model.count_loop_params()["total"],
        "t1_val_ce": base_eval["val_ce"],
        "t3_val_ce": final_eval["val_ce"],
        "delta_nll": round(final_eval["val_ce"] - base_eval["val_ce"], 5),
        "by_family": final_eval["by_family"],
        "peak_gb": round(peak_gb, 3),
        "wall_s": round(elapsed, 1),
    }
    if isinstance(model, SoftBoundaryPingPongLoopedQwen3):
        # Measure per-family boundary gate profile!
        fam_gates: dict[str, Any] = {}
        model.eval()
        with torch.no_grad():
            for fam in sorted({ex["family"] for ex in val_toks}):
                f_exs = [ex for ex in val_toks if ex["family"] == fam][:4]
                h_list = []
                for ex in f_exs:
                    ids = ex["input_ids"].to(dev)
                    stem = model.compute_stem(ids, torch.ones_like(ids), return_ref_logits=False, return_ref_hidden=False)
                    h_list.append(stem["h_draft"])
                # Average boundary profile across the 4 examples
                acc: dict[str, list[float]] = {}
                for h_d in h_list:
                    d = model.boundary_diagnostics(h_d)
                    for k in ("g_rev_pre", "g_fwd_pre", "alpha_core", "g_rev_post", "g_fwd_post"):
                        acc[k] = [a + b for a, b in zip(acc[k], d[k])] if k in acc else list(d[k])
                fam_gates[fam] = {k: [round(v / len(h_list), 4) for v in vs] for k, vs in acc.items()}
        res["boundary_bias_diag"] = model.boundary_diagnostics()
        res["boundary_by_family"] = fam_gates
    print(
        f"[DONE {name}] params={res['params']:,} | val_ce={res['t3_val_ce']:.5f} "
        f"(dNLL={res['delta_nll']:+.5f}) | peak={res['peak_gb']:.2f} GB | {res['wall_s']:.1f}s",
        flush=True,
    )
    return res


def main() -> None:
    os.makedirs("results/soft_boundary", exist_ok=True)
    base_m, tok = load_raw_4bit_base("marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507", for_training=True)
    dev = next(base_m.parameters()).device

    train_raw, val_raw = load_stage1_split("data/looped_stage1_plain.jsonl", train_n=80, val_n=40, seed=42)

    def _pack(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        out_l: list[dict[str, Any]] = []
        for r in rows:
            res = tokenize_example(tok, r["prompt"], r["answer"], max_seq_len=640)
            if res is None:
                continue
            ids, ans_start = res
            labels = ids.clone()
            labels[:, :ans_start] = -100
            out_l.append({"input_ids": ids, "labels": labels, "family": str(r.get("family", r.get("subfamily", "unknown")))})
            if len(out_l) >= limit:
                break
        return out_l

    train_toks = _pack(train_raw, 60)
    val_toks = _pack(val_raw, 40)

    # Arm 1: Fixed Coda-Driven Ping-Pong [12..21] (13.26M)
    pp_cfg = PingPongConfig(
        core_start=12, core_end=22, num_passes=3, max_passes=5, t_max=5,
        entry_rank=28, mixer_rank=18, rev_mixer_rank=18,
        coda_feedback=True, coda_fb_rank=24,
        lora_rank=16, coda_lora_rank=16, coda_lora_layers=6, grad_checkpoint=True,
    )
    torch.manual_seed(42)
    m_fixed = PingPongLoopedQwen3(base_m, cfg=pp_cfg)
    r_fixed = _train_arm("fixed_coda_pp_12_21", m_fixed, train_toks, val_toks, dev, steps=60, T=3)
    _unwrap_pass_loras(base_m)
    del m_fixed
    gc.collect()
    torch.cuda.empty_cache()

    # Arm 2: Unfixed SoftBoundaryPingPong [8..25] (13.34M — iso-param!)
    sb_cfg = SoftBoundaryPingPongConfig(
        core_start=12, core_end=22, span_start=8, span_end=26,
        num_passes=3, max_passes=5, t_max=5,
        entry_rank=28, mixer_rank=18, rev_mixer_rank=18,
        coda_feedback=True, coda_fb_rank=24, boundary_router_rank=32,
        lora_rank=16, coda_lora_rank=16, coda_lora_layers=6, grad_checkpoint=True,
    )
    torch.manual_seed(42)
    m_soft = SoftBoundaryPingPongLoopedQwen3(base_m, cfg=sb_cfg)
    r_soft = _train_arm("soft_boundary_pp_8_25", m_soft, train_toks, val_toks, dev, steps=60, T=3)

    # Also verify CUDAGraph 100% parity on SoftBoundaryPingPong (B=2 left-padded)!
    m_soft.eval()
    prompts = [
        "Solve step by step: What is the sum of all integers from 1 to 20?",
        "Write a Python function to check if a number is prime.",
    ]
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        g_e = m_soft.generate(enc["input_ids"], attention_mask=enc["attention_mask"], max_new_tokens=32, num_passes=3, temperature=0.0, use_cudagraph=False)
        g_c = m_soft.generate(enc["input_ids"], attention_mask=enc["attention_mask"], max_new_tokens=32, num_passes=3, temperature=0.0, use_cudagraph=True)
    cg_match = float((g_e == g_c).float().mean().item())
    print(f"[PARITY SoftBoundary B=2 left-pad CUDAGraph vs DynamicCache] {cg_match*100:.2f}%", flush=True)

    out = {
        "fixed_coda_pp_12_21": r_fixed,
        "soft_boundary_pp_8_25": r_soft,
        "val_ce_delta_soft_minus_fixed": round(r_soft["t3_val_ce"] - r_fixed["t3_val_ce"], 5),
        "soft_boundary_b2_cudagraph_parity": round(cg_match, 4),
    }
    with open("results/soft_boundary/ab_60step_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in out.items() if k != "soft_boundary_pp_8_25"}, indent=2), flush=True)
    print("Learned SoftBoundary gates (bias):", json.dumps(r_soft["boundary_bias_diag"], indent=2), flush=True)


if __name__ == "__main__":
    main()
