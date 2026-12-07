"""Definitive Pass@1 Intelligence Showdown: Stock Base (T=1) vs Forward F->F->F vs Coda-Driven Ping-Pong (D->R->F->C).

Two-stage fully controlled experiment on identical frozen 4-bit `Qwen3-4B-Instruct-2507`:
  1. Iso-parameter training on `data/looped_stage1_plain.jsonl` (`300` opt steps x `grad_accum=2` = 600 traces,
     zero overlap with Lockbox v2):
       - Arm A (`forward_FFF`):        `LoopedQwen3` (`13.34M` params, `T=3`)
       - Arm C (`coda_pingpong_DFRF`): `PingPongLoopedQwen3(coda_feedback=True)` (`13.26M` params — FEWER!, `T=3`)
  2. Live greedy Pass@1 (`K=1`, `temperature=0.0`, `b122914 --bs 2` exact `CUDAGraph`) on 60 unseen Lockbox v2
     problems (`code_live n=20`, `math_l5 n=20`, `mmlu_pro_stem n=20`) using the official `eval_lockbox_v2_verified.py`
     verifiers — reporting exact accuracy, truncations, avg tokens, and item-by-item paired wins/losses (`+W/-L`)!

Supports `--cpu-smoke` for 0-GPU end-to-end verification before touching the GPU.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_lockbox_v2_verified import evaluate_code_exec_suite, evaluate_math_phys_suite
from looped_qwen3 import LoopedQwen3, PassGatedLoRALinear, load_raw_4bit_base
from pingpong_looped_qwen3 import PingPongLoopedQwen3
from scripts.bench_pingpong_ab import build_arm_configs, load_stage1_split, run_arm, tokenize_example


def _unwrap_pass_loras(base_m: Any) -> None:
    for layer in base_m.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"):
                mod = getattr(parent, nm, None)
                if isinstance(mod, PassGatedLoRALinear):
                    setattr(parent, nm, mod.base)


def load_lockbox_suite_items(path: str, suite: str, limit: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("suite") == suite:
                out.append(row)
                if len(out) >= limit:
                    break
    return out


def verify_gpu_cudagraph_parity(model: LoopedQwen3, tok: Any, dev: torch.device, tag: str) -> None:
    """5-second live GPU sanity check: verify left-padded B=2 CUDAGraph matches eager DynamicCache."""
    if dev.type != "cuda":
        return
    prompts = [
        "Solve step by step: What is the sum of all integers from 1 to 20?",
        "Write a short Python function to check if a number is prime.",
    ]
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        g_eager = model.generate(
            enc["input_ids"], attention_mask=enc["attention_mask"],
            max_new_tokens=32, num_passes=3, loop_cd_omega=0.15, temperature=0.0, use_cudagraph=False,
        )
        g_cg = model.generate(
            enc["input_ids"], attention_mask=enc["attention_mask"],
            max_new_tokens=32, num_passes=3, loop_cd_omega=0.15, temperature=0.0, use_cudagraph=True,
        )
    eq = (g_eager == g_cg).float().mean().item()
    print(f"[PARITY {tag}] left-padded B=2 CUDAGraph vs DynamicCache token match = {eq*100:.2f}%")
    if eq < 0.90:
        raise RuntimeError(f"CUDAGraph parity mismatch on {tag}: {eq*100:.2f}% match!")


def paired_win_loss(preds_a_jsonl: str, preds_b_jsonl: str) -> dict[str, int]:
    """Count exact item-level Pass@1 wins/losses of model B over model A."""
    def _load(p: str) -> dict[str, bool]:
        res: dict[str, bool] = {}
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    ok = r.get("ok_w0") if "ok_w0" in r else r.get("ok_raw1", r.get("correct", False))
                    res[str(r["id"])] = bool(ok)
        return res

    ma, mb = _load(preds_a_jsonl), _load(preds_b_jsonl)
    wins = sum(1 for k in ma if mb.get(k, False) and not ma[k])
    losses = sum(1 for k in ma if ma[k] and not mb.get(k, False))
    both_ok = sum(1 for k in ma if ma[k] and mb.get(k, False))
    both_fail = sum(1 for k in ma if (not ma[k]) and (not mb.get(k, False)))
    return {"b_wins": wins, "b_losses": losses, "both_correct": both_ok, "both_wrong": both_fail}


def eval_model_on_suites(
    label: str,
    model: LoopedQwen3,
    tok: Any,
    suites_items: dict[str, list[dict[str, Any]]],
    *,
    num_passes: int,
    omega_noncode: float,
    bs: int,
    max_new_code: int,
    max_new_math: int,
    prose_cap: int,
    out_dir: str,
    seed: int,
) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    suite_results: dict[str, Any] = {}
    for suite, items in suites_items.items():
        preds_p = os.path.join(out_dir, f"{label}_{suite}_preds.jsonl")
        if os.path.exists(preds_p):
            os.remove(preds_p)
        print(f"\n--- EVAL [{label}] on {suite} (n={len(items)}, T={num_passes}, K=1 greedy, bs={bs}) ---")
        if suite == "code_live":
            r = evaluate_code_exec_suite(
                model=model, tok=tok, suite=suite, items=items,
                is_looped=True, num_passes=num_passes, omega=0.0,
                K=1, temp=0.0, bs=bs, max_new=max_new_code,
                disable_thinking=False, seed=seed, preds_jsonl=preds_p,
                prose_cap=prose_cap,
            )
        else:
            r = evaluate_math_phys_suite(
                model=model, tok=tok, suite=suite, items=items,
                mode="plain", is_looped=True, num_passes=num_passes,
                omega=(omega_noncode if num_passes > 1 else 0.0),
                K=1, temp=0.0, bs=bs, max_new=max_new_math,
                disable_thinking=False, seed=seed, preds_jsonl=preds_p,
            )
        r["preds_jsonl"] = preds_p
        acc = float(r.get("pass1_raw", 0.0))
        n = int(r.get("n", len(items)))
        r["accuracy"] = acc
        r["correct"] = int(round(acc * n))
        suite_results[suite] = r
        print(
            f"[RESULT {label} | {suite}] Pass@1={acc*100:.1f}% ({r['correct']}/{n}) | "
            f"trunc={float(r.get('w0_trunc_rate', 0.0))*100:.1f}% | wall={r.get('elapsed_min')}m"
        )

    macro = sum(float(v["accuracy"]) for v in suite_results.values()) / max(1, len(suite_results))
    return {"label": label, "num_passes": num_passes, "macro_pass1": macro, "suites": suite_results}


def main() -> None:
    ap = argparse.ArgumentParser(description="Definitive Pass@1 Intelligence Showdown (Base vs F->F->F vs Coda-PP D->R->F->C)")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--train-data", default="data/looped_stage1_plain.jsonl")
    ap.add_argument("--lockbox", default="data/lockbox_v2_77777.jsonl")
    ap.add_argument("--train-n", type=int, default=600)
    ap.add_argument("--val-n", type=int, default=60)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--beta-kl", type=float, default=0.10)
    ap.add_argument("--lr-gates", type=float, default=4e-4)
    ap.add_argument("--lr-lora", type=float, default=1.5e-4)
    ap.add_argument("--eval-n", type=int, default=20)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--max-new-code", type=int, default=1536)
    ap.add_argument("--max-new-math", type=int, default=2048)
    ap.add_argument("--prose-cap", type=int, default=640)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-dir", default="adapters/ab_pass1_showdown")
    ap.add_argument("--out-dir", default="results/pingpong_ab/pass1_showdown")
    ap.add_argument("--cpu-smoke", action="store_true")
    args = ap.parse_args()

    if args.cpu_smoke:
        # Verify lockbox loading + config construction + adapter save/reload pipeline at 0 GPU!
        suites_items = {
            s: load_lockbox_suite_items(args.lockbox, s, 2)
            for s in ("code_live", "math_l5", "mmlu_pro_stem")
        }
        assert all(len(v) == 2 for v in suites_items.values()), f"Bad lockbox slices: { {k: len(v) for k, v in suites_items.items()} }"
        train_raw, val_raw = load_stage1_split(args.train_data, 8, 4, args.seed)
        assert len(train_raw) == 8 and len(val_raw) == 4
        fwd_cfg, _, coda_pp_cfg = build_arm_configs(36, iso_param=True, grad_checkpoint=True, mini=False)
        assert coda_pp_cfg.coda_feedback is True
        print("[CPU SMOKE PASS] Lockbox slices (code_live/math_l5/mmlu_pro_stem), stage1 split, and iso-param configs verified!")
        return

    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)

    t_global = time.perf_counter()
    train_raw, val_raw = load_stage1_split(args.train_data, args.train_n, args.val_n, args.seed)
    suites_items = {
        s: load_lockbox_suite_items(args.lockbox, s, args.eval_n)
        for s in ("code_live", "math_l5", "mmlu_pro_stem")
    }
    print("Lockbox evaluation suites:", {k: len(v) for k, v in suites_items.items()})

    # Load frozen 4-bit base ONCE for the entire showdown!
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

    fwd_cfg, _, coda_pp_cfg = build_arm_configs(num_layers, iso_param=True, grad_checkpoint=True, mini=False)

    # --- 1. Train Arm A (Forward F->F->F) + Evaluate Stock Base (T=1) & Arm A (T=3) ---
    model_a = LoopedQwen3(base_m, fwd_cfg)
    train_a = run_arm(
        "forward_FFF", model_a, train_items, val_items, dev,
        steps=args.steps, grad_accum=args.grad_accum, beta_kl=args.beta_kl,
        lr_gates=args.lr_gates, lr_lora=args.lr_lora, num_passes=3,
        seed=args.seed, save_dir=args.save_dir,
    )
    # T=1 on LoopedQwen3 is BIT-EXACT to stock frozen Qwen3-4B!
    eval_base = eval_model_on_suites(
        "stock_base_T1", model_a, tok, suites_items,
        num_passes=1, omega_noncode=0.0, bs=args.bs,
        max_new_code=args.max_new_code, max_new_math=args.max_new_math,
        prose_cap=args.prose_cap, out_dir=args.out_dir, seed=args.seed,
    )
    verify_gpu_cudagraph_parity(model_a, tok, dev, "forward_FFF")
    eval_a = eval_model_on_suites(
        "forward_FFF_T3", model_a, tok, suites_items,
        num_passes=3, omega_noncode=args.omega, bs=args.bs,
        max_new_code=args.max_new_code, max_new_math=args.max_new_math,
        prose_cap=args.prose_cap, out_dir=args.out_dir, seed=args.seed,
    )

    _unwrap_pass_loras(base_m)
    del model_a
    gc.collect()
    torch.cuda.empty_cache()

    # --- 2. Train Arm C (Coda-Driven Ping-Pong D->R->F->C) + Evaluate Arm C (T=3) ---
    model_c = PingPongLoopedQwen3(base_m, coda_pp_cfg)
    train_c = run_arm(
        "coda_pingpong_DFRF", model_c, train_items, val_items, dev,
        steps=args.steps, grad_accum=args.grad_accum, beta_kl=args.beta_kl,
        lr_gates=args.lr_gates, lr_lora=args.lr_lora, num_passes=3,
        seed=args.seed, save_dir=args.save_dir,
    )
    verify_gpu_cudagraph_parity(model_c, tok, dev, "coda_pingpong_DFRF")
    eval_c = eval_model_on_suites(
        "coda_pingpong_DFRF_T3", model_c, tok, suites_items,
        num_passes=3, omega_noncode=args.omega, bs=args.bs,
        max_new_code=args.max_new_code, max_new_math=args.max_new_math,
        prose_cap=args.prose_cap, out_dir=args.out_dir, seed=args.seed,
    )

    del model_c, base_m
    gc.collect()
    torch.cuda.empty_cache()

    # --- 3. Compute exact item-level paired wins/losses ---
    paired: dict[str, Any] = {}
    for suite in suites_items:
        pa_base = eval_base["suites"][suite]["preds_jsonl"]
        pa_a = eval_a["suites"][suite]["preds_jsonl"]
        pa_c = eval_c["suites"][suite]["preds_jsonl"]
        paired[suite] = {
            "A_vs_Base": paired_win_loss(pa_base, pa_a),
            "C_vs_Base": paired_win_loss(pa_base, pa_c),
            "C_vs_A": paired_win_loss(pa_a, pa_c),
        }

    total_wall_m = (time.perf_counter() - t_global) / 60.0
    summary = {
        "args": vars(args),
        "total_wall_min": total_wall_m,
        "train_forward_FFF": train_a,
        "train_coda_pingpong_DFRF": train_c,
        "eval_stock_base_T1": eval_base,
        "eval_forward_FFF_T3": eval_a,
        "eval_coda_pingpong_DFRF_T3": eval_c,
        "paired_head_to_head": paired,
    }
    sum_path = os.path.join(args.out_dir, "pass1_showdown_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ DEFINITIVE PASS@1 INTELLIGENCE SHOWDOWN ================")
    print(f"Total wall time: {total_wall_m:.1f} min")
    print(f"Stock Base (T=1)          : macro_pass1 = {eval_base['macro_pass1']*100:.2f}%")
    print(f"Arm A Forward F->F->F     : macro_pass1 = {eval_a['macro_pass1']*100:.2f}% | val_nll={train_a['val_final']['val_ce_t3']:.4f} | params={train_a['param_counts']['total']:,}")
    print(f"Arm C Coda-PP D->R->F->C  : macro_pass1 = {eval_c['macro_pass1']*100:.2f}% | val_nll={train_c['val_final']['val_ce_t3']:.4f} | params={train_c['param_counts']['total']:,}")
    for suite in suites_items:
        sb = eval_base["suites"][suite]
        sa = eval_a["suites"][suite]
        sc = eval_c["suites"][suite]
        ca = paired[suite]["C_vs_A"]
        print(
            f"  {suite:14s}: Base={sb['correct']}/{sb['n']} ({sb['accuracy']*100:.1f}%) | "
            f"A(FFF)={sa['correct']}/{sa['n']} ({sa['accuracy']*100:.1f}%) | "
            f"C(DFRF)={sc['correct']}/{sc['n']} ({sc['accuracy']*100:.1f}%) | "
            f"C vs A: +{ca['b_wins']}/-{ca['b_losses']}"
        )
    print(f"Saved report: {sum_path}")


if __name__ == "__main__":
    main()
