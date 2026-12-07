"""Controlled Iso-Param, Iso-FLOP A/B Benchmark: Standard `F->F->F` vs Ping-Pong `F->R->F`.

Compares on identical frozen `Qwen3-4B-Instruct-2507`, identical seed, identical data split,
identical `T=3` compute budget (30 core layer evals), and iso-parameter budget:
  - Arm A (`forward`):  `LoopedQwen3`         (`F_0 -> F_1 -> F_2`)
  - Arm B (`pingpong`): `PingPongLoopedQwen3` (`F_0 -> R_1 -> F_2`, predictive-coding top-down sweep)

Measures held-out reasoning NLL gain (`val_ce_T3 - val_ce_T1`), KL anchor drift,
per-family breakdown (math vs code), wall-clock speed, peak VRAM, and per-layer
signed symplectic gate diagnostics (`g_sym < 0` backward-Euler vs `g_sym > 0` additive).

Supports `--cpu-smoke` for 0-GPU verification on a mini 6-layer Qwen3.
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

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from looped_qwen3 import LoopConfig, LoopedQwen3, PassGatedLoRALinear, load_raw_4bit_base
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


def topk_kl_loss(student_logits: torch.Tensor, ref_logits: torch.Tensor, top_k: int = 64) -> torch.Tensor:
    """Memory-efficient top-k KL(p_ref || p_student) on valid answer token positions."""
    k = min(int(top_k), student_logits.shape[-1])
    ref_vals, ref_idx = torch.topk(ref_logits.float(), k=k, dim=-1)
    stu_vals = torch.gather(student_logits.float(), dim=-1, index=ref_idx)
    p_ref = F.softmax(ref_vals, dim=-1)
    log_p_ref = F.log_softmax(ref_vals, dim=-1)
    log_p_stu = F.log_softmax(stu_vals, dim=-1)
    return (p_ref * (log_p_ref - log_p_stu)).sum(dim=-1).mean()


def load_stage1_split(
    data_path: str,
    train_n: int,
    val_n: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("prompt") and obj.get("answer"):
                rows.append(obj)
    rng = random.Random(seed)
    rng.shuffle(rows)
    need = train_n + val_n
    if len(rows) < need:
        raise ValueError(f"Dataset {data_path} has only {len(rows)} rows, need {need}")
    return rows[:train_n], rows[train_n : train_n + val_n]


def tokenize_example(
    tok: Any,
    prompt: str,
    answer: str,
    max_seq_len: int,
) -> tuple[torch.LongTensor, int] | None:
    msgs_p = [{"role": "user", "content": prompt}]
    msgs_full = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    p_str = tok.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
    f_str = tok.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)
    p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
    f_ids = tok(f_str, add_special_tokens=False)["input_ids"]
    if len(f_ids) > max_seq_len:
        f_ids = f_ids[:max_seq_len]
    ans_start = len(p_ids)
    if ans_start >= len(f_ids) - 4:
        return None
    return torch.tensor([f_ids], dtype=torch.long), ans_start


def build_arm_configs(
    num_layers: int,
    iso_param: bool,
    grad_checkpoint: bool,
    mini: bool = False,
) -> tuple[LoopConfig, PingPongConfig, PingPongConfig]:
    if mini:
        c0, c1, coda_l = 2, 4, 2
        if iso_param:
            fwd_cfg = LoopConfig(
                core_start=c0, core_end=c1, num_passes=3, max_passes=5, t_max=5,
                entry_rank=16, mixer_rank=16, lora_rank=8, coda_lora_rank=8, coda_lora_layers=coda_l,
                grad_checkpoint=grad_checkpoint,
            )
            pp_cfg = PingPongConfig(
                core_start=c0, core_end=c1, num_passes=3, max_passes=5, t_max=5,
                entry_rank=10, mixer_rank=6, rev_mixer_rank=6, lora_rank=8, coda_lora_rank=8, coda_lora_layers=coda_l,
                grad_checkpoint=grad_checkpoint,
            )
            coda_pp_cfg = PingPongConfig(
                core_start=c0, core_end=c1, num_passes=3, max_passes=5, t_max=5,
                entry_rank=8, mixer_rank=5, rev_mixer_rank=5, coda_feedback=True, coda_fb_rank=8,
                lora_rank=8, coda_lora_rank=8, coda_lora_layers=coda_l,
                grad_checkpoint=grad_checkpoint,
            )
        else:
            fwd_cfg = LoopConfig(
                core_start=c0, core_end=c1, num_passes=3, max_passes=5, t_max=5,
                entry_rank=16, mixer_rank=16, lora_rank=8, coda_lora_rank=8, coda_lora_layers=coda_l,
                grad_checkpoint=grad_checkpoint,
            )
            pp_cfg = PingPongConfig(
                core_start=c0, core_end=c1, num_passes=3, max_passes=5, t_max=5,
                entry_rank=16, mixer_rank=16, rev_mixer_rank=16, lora_rank=8, coda_lora_rank=8, coda_lora_layers=coda_l,
                grad_checkpoint=grad_checkpoint,
            )
            coda_pp_cfg = PingPongConfig(
                core_start=c0, core_end=c1, num_passes=3, max_passes=5, t_max=5,
                entry_rank=16, mixer_rank=16, rev_mixer_rank=16, coda_feedback=True, coda_fb_rank=16,
                lora_rank=8, coda_lora_rank=8, coda_lora_layers=coda_l,
                grad_checkpoint=grad_checkpoint,
            )
        return fwd_cfg, pp_cfg, coda_pp_cfg

    c0, c1, coda_l = 12, 22, min(6, num_layers - 22)
    fwd_cfg = LoopConfig(
        core_start=c0, core_end=c1, num_passes=3, max_passes=5, t_max=5,
        entry_rank=64, mixer_rank=64, lora_rank=16, coda_lora_rank=16, coda_lora_layers=coda_l,
        grad_checkpoint=grad_checkpoint,
    )
    if iso_param:
        # Matches ~13.3M params of standard LoopedQwen3 so all 3 arms are strictly iso-param!
        pp_cfg = PingPongConfig(
            core_start=c0, core_end=c1, num_passes=3, max_passes=5, t_max=5,
            entry_rank=36, mixer_rank=20, rev_mixer_rank=20, lora_rank=16, coda_lora_rank=16, coda_lora_layers=coda_l,
            grad_checkpoint=grad_checkpoint,
        )
        coda_pp_cfg = PingPongConfig(
            core_start=c0, core_end=c1, num_passes=3, max_passes=5, t_max=5,
            entry_rank=28, mixer_rank=18, rev_mixer_rank=18, coda_feedback=True, coda_fb_rank=24,
            lora_rank=16, coda_lora_rank=16, coda_lora_layers=coda_l,
            grad_checkpoint=grad_checkpoint,
        )
    else:
        pp_cfg = PingPongConfig(
            core_start=c0, core_end=c1, num_passes=3, max_passes=5, t_max=5,
            entry_rank=64, mixer_rank=64, rev_mixer_rank=48, lora_rank=16, coda_lora_rank=16, coda_lora_layers=coda_l,
            grad_checkpoint=grad_checkpoint,
        )
        coda_pp_cfg = PingPongConfig(
            core_start=c0, core_end=c1, num_passes=3, max_passes=5, t_max=5,
            entry_rank=64, mixer_rank=64, rev_mixer_rank=48, coda_feedback=True, coda_fb_rank=48,
            lora_rank=16, coda_lora_rank=16, coda_lora_layers=coda_l,
            grad_checkpoint=grad_checkpoint,
        )
    return fwd_cfg, pp_cfg, coda_pp_cfg


@torch.no_grad()
def evaluate_arm(
    model: LoopedQwen3,
    val_items: list[tuple[torch.LongTensor, int, str]],
    dev: torch.device,
    num_passes: int = 3,
    top_k: int = 64,
) -> dict[str, Any]:
    model.eval()
    ce_t1_sum, ce_t3_sum, kl_sum, tok_sum = 0.0, 0.0, 0.0, 0
    by_fam: dict[str, dict[str, float]] = {}

    for ids_cpu, ans_start, fam in val_items:
        ids = ids_cpu.to(dev)
        # Predict tokens at positions [ans_start .. L-1] from logits at [ans_start-1 .. L-2]
        sl = slice(ans_start - 1, ids.shape[1] - 1)
        targets = ids[:, ans_start:]
        n_tok = int(targets.numel())

        stem = model.compute_stem(ids, logit_slice=sl, return_ref_logits=True)
        ref_lg = stem["ref_logits"]
        out_t3 = model.forward_from_stem(stem, num_passes=num_passes, logit_slice=sl)
        stu_lg = out_t3["logits"]

        ce1 = F.cross_entropy(ref_lg.float().reshape(-1, ref_lg.shape[-1]), targets.reshape(-1), reduction="sum").item()
        ce3 = F.cross_entropy(stu_lg.float().reshape(-1, stu_lg.shape[-1]), targets.reshape(-1), reduction="sum").item()
        kl = topk_kl_loss(stu_lg, ref_lg, top_k=top_k).item() * n_tok

        ce_t1_sum += ce1
        ce_t3_sum += ce3
        kl_sum += kl
        tok_sum += n_tok

        fb = by_fam.setdefault(fam, {"ce1": 0.0, "ce3": 0.0, "tok": 0.0})
        fb["ce1"] += ce1
        fb["ce3"] += ce3
        fb["tok"] += n_tok

    ce_t1 = ce_t1_sum / max(1, tok_sum)
    ce_t3 = ce_t3_sum / max(1, tok_sum)
    fam_summary = {
        k: {
            "ce_t1": v["ce1"] / max(1.0, v["tok"]),
            "ce_t3": v["ce3"] / max(1.0, v["tok"]),
            "delta_nll": (v["ce3"] - v["ce1"]) / max(1.0, v["tok"]),
            "tokens": int(v["tok"]),
        }
        for k, v in sorted(by_fam.items())
    }
    return {
        "val_ce_t1": ce_t1,
        "val_ce_t3": ce_t3,
        "delta_nll": ce_t3 - ce_t1,
        "val_ppl_t1": math.exp(min(20.0, ce_t1)),
        "val_ppl_t3": math.exp(min(20.0, ce_t3)),
        "val_kl": kl_sum / max(1, tok_sum),
        "val_tokens": tok_sum,
        "by_family": fam_summary,
    }


def run_arm(
    arm_name: str,
    model: LoopedQwen3,
    train_items: list[tuple[torch.LongTensor, int, str]],
    val_items: list[tuple[torch.LongTensor, int, str]],
    dev: torch.device,
    *,
    steps: int,
    grad_accum: int,
    beta_kl: float,
    lr_gates: float,
    lr_lora: float,
    num_passes: int,
    seed: int,
    save_dir: str | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    param_counts = model.count_loop_params()
    print(f"\n=== ARM [{arm_name}] | trainable_params={param_counts['total']:,} | {param_counts} ===")

    val_init = evaluate_arm(model, val_items, dev, num_passes=num_passes)
    print(
        f"[{arm_name} step=0] val_ce_t1={val_init['val_ce_t1']:.4f} "
        f"val_ce_t3={val_init['val_ce_t3']:.4f} delta_nll={val_init['delta_nll']:+.5f}"
    )

    opt = torch.optim.AdamW(model.build_optimizer_param_groups(lr_gates=lr_gates, lr_lora=lr_lora))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=1e-5)

    t0 = time.perf_counter()
    model.train()
    curve: list[dict[str, float]] = []
    mid_step = max(1, steps // 2)
    val_mid: dict[str, Any] | None = None

    order = list(range(len(train_items)))
    ptr = 0
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_ce, step_kl, step_loss = 0.0, 0.0, 0.0
        for _ in range(grad_accum):
            if ptr >= len(order):
                rng.shuffle(order)
                ptr = 0
            ids_cpu, ans_start, _ = train_items[order[ptr]]
            ptr += 1

            ids = ids_cpu.to(dev)
            sl = slice(ans_start - 1, ids.shape[1] - 1)
            targets = ids[:, ans_start:]

            stem = model.compute_stem(ids, logit_slice=sl, return_ref_logits=(beta_kl > 0.0))
            out = model.forward_from_stem(stem, num_passes=num_passes, logit_slice=sl)
            lg = out["logits"]
            ce = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), targets.reshape(-1))
            kl = topk_kl_loss(lg, stem["ref_logits"]) if beta_kl > 0.0 else torch.zeros_like(ce)
            loss = (ce + beta_kl * kl) / float(grad_accum)
            loss.backward()

            step_ce += ce.item() / float(grad_accum)
            step_kl += kl.item() / float(grad_accum)
            step_loss += (ce.item() + beta_kl * kl.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_([p for _, p in model.loop_named_parameters()], 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % max(1, steps // 6) == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            print(
                f"[{arm_name} step={step:3d}/{steps}] loss={step_loss:.4f} ce={step_ce:.4f} "
                f"kl={step_kl:.4f} wall={elapsed:.1f}s"
            )
            curve.append({"step": step, "loss": step_loss, "ce": step_ce, "kl": step_kl, "wall_s": elapsed})

        if step == mid_step and steps >= 6:
            val_mid = evaluate_arm(model, val_items, dev, num_passes=num_passes)
            print(
                f"[{arm_name} MID step={step}] val_ce_t3={val_mid['val_ce_t3']:.4f} "
                f"delta_nll={val_mid['delta_nll']:+.4f} kl={val_mid['val_kl']:.4f}"
            )
            model.train()

    wall_s = time.perf_counter() - t0
    val_final = evaluate_arm(model, val_items, dev, num_passes=num_passes)
    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if dev.type == "cuda" else 0.0
    print(
        f"[{arm_name} FINAL] val_ce_t1={val_final['val_ce_t1']:.4f} -> val_ce_t3={val_final['val_ce_t3']:.4f} "
        f"(delta_nll={val_final['delta_nll']:+.4f}, ppl {val_final['val_ppl_t1']:.2f}->{val_final['val_ppl_t3']:.2f}, "
        f"kl={val_final['val_kl']:.4f}, wall={wall_s:.1f}s, peak_vram={peak_gb:.2f} GB)"
    )

    diag = model.reverse_flow_diagnostics() if isinstance(model, PingPongLoopedQwen3) else None
    if diag is not None:
        extra_coda = ""
        if "coda_fb_g_state_abs_mean" in diag:
            extra_coda = (
                f" coda_fb_g_state_abs={diag['coda_fb_g_state_abs_mean']:.5f}"
                f" coda_fb_g_mix_abs={diag['coda_fb_g_mix_abs_mean']:.5f}"
            )
        print(
            f"[{arm_name} REVERSE DIAGNOSTICS] overall_g_sym_mean={diag['overall_g_sym_mean']:+.5f} "
            f"frac_neg(backward-Euler)={diag['overall_g_sym_frac_neg']*100:.1f}% "
            f"overall_g_td_abs={diag['overall_g_td_abs']:.5f}{extra_coda}"
        )

    if save_dir:
        model.save_loop_adapter(os.path.join(save_dir, arm_name))

    return {
        "arm": arm_name,
        "param_counts": param_counts,
        "wall_s": wall_s,
        "peak_vram_gb": peak_gb,
        "val_init": val_init,
        "val_mid": val_mid,
        "val_final": val_final,
        "curve": curve,
        "reverse_diagnostics": diag,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Iso-Param A/B Benchmark: Forward F->F->F vs Ping-Pong F->R->F")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data", default="data/looped_stage1_plain.jsonl")
    ap.add_argument("--train-n", type=int, default=120)
    ap.add_argument("--val-n", type=int, default=40)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--beta-kl", type=float, default=0.10)
    ap.add_argument("--lr-gates", type=float, default=4e-4)
    ap.add_argument("--lr-lora", type=float, default=1.5e-4)
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--iso-param", action="store_true", default=True)
    ap.add_argument("--no-iso-param", dest="iso_param", action="store_false")
    ap.add_argument("--out-json", default="results/pingpong_ab/summary.json")
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--cpu-smoke", action="store_true")
    args = ap.parse_args()

    if args.cpu_smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        dev = torch.device("cpu")
        torch.manual_seed(args.seed)
        cfg = Qwen3Config(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=128,
        )
        # Create deterministic synthetic structured sequences (prompt + repeated/shifted pattern answer)
        rng = random.Random(args.seed)
        def _synth(n: int) -> list[tuple[torch.LongTensor, int, str]]:
            out = []
            for i in range(n):
                p = [rng.randint(10, 200) for _ in range(10)]
                # Reversed-order pattern answer to test reasoning capacity
                a = list(reversed(p))[:8]
                out.append((torch.tensor([p + a], dtype=torch.long), 10, "synth_rev" if i % 2 == 0 else "synth_alg"))
            return out

        train_items = _synth(16)
        val_items = _synth(8)
        fwd_cfg, pp_cfg, coda_pp_cfg = build_arm_configs(6, iso_param=args.iso_param, grad_checkpoint=False, mini=True)

        torch.manual_seed(args.seed)
        base_a = Qwen3ForCausalLM(cfg)
        run_arm(
            "forward_FFF", LoopedQwen3(base_a, fwd_cfg), train_items, val_items, dev,
            steps=6, grad_accum=2, beta_kl=args.beta_kl, lr_gates=1e-3, lr_lora=5e-4,
            num_passes=3, seed=args.seed,
        )

        torch.manual_seed(args.seed)
        base_b = Qwen3ForCausalLM(cfg)
        run_arm(
            "pingpong_FRF", PingPongLoopedQwen3(base_b, pp_cfg), train_items, val_items, dev,
            steps=6, grad_accum=2, beta_kl=args.beta_kl, lr_gates=1e-3, lr_lora=5e-4,
            num_passes=3, seed=args.seed,
        )

        torch.manual_seed(args.seed)
        base_c = Qwen3ForCausalLM(cfg)
        run_arm(
            "coda_pingpong_DFRF", PingPongLoopedQwen3(base_c, coda_pp_cfg), train_items, val_items, dev,
            steps=6, grad_accum=2, beta_kl=args.beta_kl, lr_gates=1e-3, lr_lora=5e-4,
            num_passes=3, seed=args.seed,
        )
        print("\n[CPU SMOKE PASS] All 3 A/B/C arms trained, evaluated, and reported diagnostics cleanly!")
        return

    def _unwrap_pass_loras(base_m: Any) -> None:
        for layer in base_m.model.layers:
            for parent in (layer.self_attn, layer.mlp):
                for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"):
                    mod = getattr(parent, nm, None)
                    if isinstance(mod, PassGatedLoRALinear):
                        setattr(parent, nm, mod.base)

    # Full GPU 3-way run on frozen 4-bit Qwen3-4B-Instruct-2507
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    train_raw, val_raw = load_stage1_split(args.data, args.train_n, args.val_n, args.seed)

    # Load tokenizer + frozen base ONCE (reused across all 3 arms via _unwrap_pass_loras)
    base_m, tok = load_raw_4bit_base(args.base_model)
    dev = next(base_m.parameters()).device
    num_layers = int(base_m.config.num_hidden_layers)

    train_items: list[tuple[torch.LongTensor, int, str]] = []
    for r in train_raw:
        t = tokenize_example(tok, r["prompt"], r["answer"], args.max_seq_len)
        if t is not None:
            train_items.append((t[0], t[1], str(r.get("family", "unknown"))))
    val_items: list[tuple[torch.LongTensor, int, str]] = []
    for r in val_raw:
        t = tokenize_example(tok, r["prompt"], r["answer"], args.max_seq_len)
        if t is not None:
            val_items.append((t[0], t[1], str(r.get("family", "unknown"))))
    print(f"Tokenized train={len(train_items)}, val={len(val_items)} (max_seq_len={args.max_seq_len})")

    fwd_cfg, pp_cfg, coda_pp_cfg = build_arm_configs(num_layers, iso_param=args.iso_param, grad_checkpoint=True, mini=False)
    save_dir = args.save_dir or None

    model_a = LoopedQwen3(base_m, fwd_cfg)
    res_a = run_arm(
        "forward_FFF", model_a, train_items, val_items, dev,
        steps=args.steps, grad_accum=args.grad_accum, beta_kl=args.beta_kl,
        lr_gates=args.lr_gates, lr_lora=args.lr_lora, num_passes=args.num_passes,
        seed=args.seed, save_dir=save_dir,
    )
    _unwrap_pass_loras(base_m)
    del model_a
    gc.collect()
    torch.cuda.empty_cache()

    model_b = PingPongLoopedQwen3(base_m, pp_cfg)
    res_b = run_arm(
        "pingpong_FRF", model_b, train_items, val_items, dev,
        steps=args.steps, grad_accum=args.grad_accum, beta_kl=args.beta_kl,
        lr_gates=args.lr_gates, lr_lora=args.lr_lora, num_passes=args.num_passes,
        seed=args.seed, save_dir=save_dir,
    )
    _unwrap_pass_loras(base_m)
    del model_b
    gc.collect()
    torch.cuda.empty_cache()

    model_c = PingPongLoopedQwen3(base_m, coda_pp_cfg)
    res_c = run_arm(
        "coda_pingpong_DFRF", model_c, train_items, val_items, dev,
        steps=args.steps, grad_accum=args.grad_accum, beta_kl=args.beta_kl,
        lr_gates=args.lr_gates, lr_lora=args.lr_lora, num_passes=args.num_passes,
        seed=args.seed, save_dir=save_dir,
    )
    del model_c, base_m
    gc.collect()
    torch.cuda.empty_cache()

    deltas = {
        "forward_FFF": res_a["val_final"]["delta_nll"],
        "pingpong_FRF": res_b["val_final"]["delta_nll"],
        "coda_pingpong_DFRF": res_c["val_final"]["delta_nll"],
    }
    winner = min(deltas, key=lambda k: deltas[k])
    summary = {
        "args": vars(args),
        "winner_by_val_delta_nll": winner,
        "advantage_pingpong_minus_forward": deltas["pingpong_FRF"] - deltas["forward_FFF"],
        "advantage_coda_pingpong_minus_forward": deltas["coda_pingpong_DFRF"] - deltas["forward_FFF"],
        "advantage_coda_pingpong_minus_pingpong": deltas["coda_pingpong_DFRF"] - deltas["pingpong_FRF"],
        "forward_FFF": res_a,
        "pingpong_FRF": res_b,
        "coda_pingpong_DFRF": res_c,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ 3-WAY A/B/C SUMMARY ================")
    print(f"Arm A Forward  F->F->F    : params={res_a['param_counts']['total']:,} | delta_nll={deltas['forward_FFF']:+.4f} | wall={res_a['wall_s']:.1f}s")
    print(f"Arm B PingPong F->R->F    : params={res_b['param_counts']['total']:,} | delta_nll={deltas['pingpong_FRF']:+.4f} | wall={res_b['wall_s']:.1f}s")
    print(f"Arm C Coda-PP  D->R->F->C : params={res_c['param_counts']['total']:,} | delta_nll={deltas['coda_pingpong_DFRF']:+.4f} | wall={res_c['wall_s']:.1f}s")
    print(f"Winner                    : {winner} (C vs A = {deltas['coda_pingpong_DFRF'] - deltas['forward_FFF']:+.4f} nats)")
    print(f"Saved report              : {args.out_json}")


if __name__ == "__main__":
    main()
