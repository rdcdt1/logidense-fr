"""Unified Phase-1 & Phase-2 Real-GPU Evaluation Suite (`eval_phase1_phase2_gpu.py`).

Evaluates strictly on unseen Lockbox v2 problems (`data/lockbox_v2_77777.jsonl`) using
a SINGLE frozen 4-bit `Qwen3-4B-Instruct-2507` load (reused via `_unwrap_pass_loras`):
  - Phase 1: Pure zero-SFT low-KL `Coda-Driven Ping-Pong` RLVR (`adapters/coda_pingpong_rlvr_v1/final`)
    on `code_live (n=20)`, `math_l5 (n=20)`, and `mmlu_pro_stem (n=20)` (`K=1` greedy Pass@1,
    `--bs 2` exact `CUDAGraph`, `omega=0.0`) compared directly against Stock Base (`41.67%`).
  - Phase 2A: Adaptive per-token depth (`T(x) in {1, 3}`, `generate_adaptive_depth`) on proven
    `BL-Unified-v1` (`adapters/base_looped_unified_v1`) across `conf_threshold in (1.01, 0.95, 0.85)`
    on `math_l5 (n=10)` — measuring exact Pass@1 preservation, early-exit %, and avg layers/token!
  - Phase 2B: Reverse-Time Retroactive `[CAS]` Chunk KV Refinement (`retroactive_refine_kv_chunk`,
    `damping=0.25` vs `0.0`) on `BL-Unified-v1` over `aime_24_25 (n=10)` — measuring exact accuracy,
    future->past KV shift, and latency overhead!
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

from adaptive_reverse_inference import generate_adaptive_depth, retroactive_refine_kv_chunk
from cas_alu import PersistentCasWorker, ThrashGuard, build_cas_messages, check_cas_trigger, get_trigger_token_sets
from epoch_cas_loop import build_epoch_messages
from eval_lockbox_v2_verified import (
    _format_chat,
    build_compact_messages,
    evaluate_code_exec_suite,
    evaluate_math_phys_suite,
    grade_item_v2,
)
from looped_qwen3 import LoopedDynamicCache, LoopedQwen3, PassGatedLoRALinear, load_raw_4bit_base, wrap_with_loop_adapter
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
from scripts.run_pass1_showdown import load_lockbox_suite_items, verify_gpu_cudagraph_parity
from win_nommap_loader import windows_nommap_safetensors


def _unwrap_pass_loras(base_m: Any) -> None:
    for layer in base_m.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"):
                mod = getattr(parent, nm, None)
                if isinstance(mod, PassGatedLoRALinear):
                    setattr(parent, nm, mod.base)


@torch.no_grad()
def run_cas_with_retroactive_refinement(
    model: LoopedQwen3,
    tok: Any,
    prompt_str: str,
    *,
    num_passes: int = 3,
    omega: float = 0.15,
    max_new_tokens: int = 1024,
    damping: float = 0.25,
    chunk_window: int = 96,
    cas_worker: PersistentCasWorker,
) -> dict[str, Any]:
    """Single-trajectory greedy `[CAS]` generation with optional Reverse-Time Retroactive KV Refinement."""
    dev = next(model.parameters()).device
    enc = tok(prompt_str, return_tensors="pt").to(dev)
    input_ids = enc["input_ids"]
    L0 = int(input_ids.shape[1])

    cache = LoopedDynamicCache(model.config, num_passes=num_passes)
    out = model(input_ids, past_key_values=cache, use_cache=True, num_passes=num_passes, loop_cd_omega=omega, logit_slice=slice(-1, None))
    next_logits = out["logits"][:, -1, :]

    all_ids = input_ids
    gen_ids: list[int] = []
    eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    close_tok_ids, nl_tok_ids = get_trigger_token_sets(tok)
    guard = ThrashGuard()

    cas_worker.reset()
    cas_calls = 0
    cas_ok = 0
    refinements = 0
    refine_deltas: list[float] = []
    refine_ms_tot = 0.0
    last_chunk_start = L0

    for _ in range(int(max_new_tokens)):
        nxt = next_logits.argmax(dim=-1)
        tid = int(nxt.item())
        gen_ids.append(tid)
        all_ids = torch.cat([all_ids, nxt.view(1, 1)], dim=-1)
        if tid in eos_ids:
            break

        # Advance 1 token in cache
        out = model(nxt.view(1, 1), past_key_values=cache, use_cache=True, num_passes=num_passes, loop_cd_omega=omega)
        next_logits = out["logits"][:, -1, :]

        # Check if `[CAS] <expr> =>` just triggered (matching exact `cas_alu.py` protocol!)
        if tid in close_tok_ids and cas_calls < 16:
            txt_so_far = tok.decode(gen_ids, skip_special_tokens=True)
            expr = check_cas_trigger(txt_so_far)
            if expr is not None:
                cas_calls += 1
                ev = cas_worker.eval_line(expr)
                if ev.get("ok"):
                    cas_ok += 1
                    inj_body = str(ev.get("result", ""))
                else:
                    inj_body = f"ERR({str(ev.get('error', 'err'))[:48]})"
                trailing_sp = txt_so_far.endswith((" ", "\t"))
                inject_str = ("" if trailing_sp else " ") + inj_body + "\n"
                inj_ids = tok.encode(inject_str, add_special_tokens=False)
                if inj_ids:
                    inj_t = torch.tensor([inj_ids], dtype=torch.long, device=dev)
                    gen_ids.extend(inj_ids)
                    all_ids = torch.cat([all_ids, inj_t], dim=-1)
                    out = model(inj_t, past_key_values=cache, use_cache=True, num_passes=num_passes, loop_cd_omega=omega, logit_slice=slice(-1, None))
                    next_logits = out["logits"][:, -1, :]

                    # REVERSE-TIME RETROACTIVE KV REFINEMENT: propagate verified `[CAS]` result backward into the preceding thought chunk!
                    if damping > 0.0:
                        cur_len = int(all_ids.shape[1])
                        c_start = max(L0, max(last_chunk_start, cur_len - int(chunk_window)))
                        if cur_len - c_start >= 4:
                            st = retroactive_refine_kv_chunk(
                                model, cache, all_ids[:, c_start:], c_start, damping=damping,
                                refine_layers=(model.cfg.core_start, model.num_layers),
                            )
                            refinements += 1
                            refine_deltas.append(float(st["mean_kv_delta"]))
                            refine_ms_tot += float(st["wall_ms"])
                            last_chunk_start = cur_len
                continue

        # Newline-aligned ThrashGuard pivot -> nudges `[CAS]` cleanly if model loops in prose
        if len(gen_ids) >= 120 and tid in nl_tok_ids:
            txt_so_far = tok.decode(gen_ids, skip_special_tokens=True)
            piv = guard.check(txt_so_far)
            if piv is not None:
                piv_ids = tok.encode(piv, add_special_tokens=False)
                if piv_ids and len(gen_ids) + len(piv_ids) < int(max_new_tokens):
                    piv_t = torch.tensor([piv_ids], dtype=torch.long, device=dev)
                    gen_ids.extend(piv_ids)
                    all_ids = torch.cat([all_ids, piv_t], dim=-1)
                    out = model(piv_t, past_key_values=cache, use_cache=True, num_passes=num_passes, loop_cd_omega=omega, logit_slice=slice(-1, None))
                    next_logits = out["logits"][:, -1, :]

    text = tok.decode(gen_ids, skip_special_tokens=True)
    return {
        "text": text,
        "n_tokens": len(gen_ids),
        "cas_calls": cas_calls,
        "cas_ok": cas_ok,
        "refinements": refinements,
        "mean_kv_delta": float(sum(refine_deltas) / max(1, len(refine_deltas))) if refine_deltas else 0.0,
        "refine_ms_tot": refine_ms_tot,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Phase-1 (Zero-SFT Coda-PP RLVR) & Phase-2 (Adaptive Depth + Reverse-Time CAS)")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--lockbox", default="data/lockbox_v2_77777.jsonl")
    ap.add_argument("--phase1-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--phase1-label", default="coda_pp_rlvr")
    ap.add_argument("--bl-unified-adapter", default="adapters/base_looped_unified_v1")
    ap.add_argument("--phase1-n", type=int, default=20)
    ap.add_argument("--phase2a-n", type=int, default=10)
    ap.add_argument("--phase2b-n", type=int, default=10)
    ap.add_argument("--phase2b-max-new", type=int, default=1536)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--out-dir", default="results/pingpong_ab/phase1_phase2_eval")
    ap.add_argument("--skip-phase1", action="store_true")
    ap.add_argument("--skip-phase2a", action="store_true")
    ap.add_argument("--skip-phase2b", action="store_true")
    ap.add_argument("--cpu-smoke", action="store_true")
    args = ap.parse_args()

    if args.cpu_smoke:
        assert len(load_lockbox_suite_items(args.lockbox, "code_live", 2)) == 2
        assert len(load_lockbox_suite_items(args.lockbox, "math_l5", 2)) == 2
        assert len(load_lockbox_suite_items(args.lockbox, "mmlu_pro_stem", 2)) == 2
        assert len(load_lockbox_suite_items(args.lockbox, "aime_24_25", 2)) == 2
        print("[CPU SMOKE PASS] eval_phase1_phase2_gpu.py imports and Lockbox slices verified!")
        return

    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.makedirs(args.out_dir, exist_ok=True)
    t0_all = time.perf_counter()

    with windows_nommap_safetensors():
        base_m, tok = load_raw_4bit_base(args.base_model)
    dev = next(base_m.parameters()).device
    results: dict[str, Any] = {"args": vars(args)}

    # ==================== PHASE 1: Pure Zero-SFT Low-KL RLVR 60-Problem Pass@1 ====================
    if (not args.skip_phase1) and os.path.exists(os.path.join(args.phase1_adapter, "loop_adapter.safetensors")):
        print(f"\n================ PHASE 1: Evaluating {args.phase1_adapter} ({args.phase1_label}) ================")
        cfg_p = os.path.join(args.phase1_adapter, "loop_config.json")
        is_pp = bool(os.path.exists(cfg_p) and json.load(open(cfg_p, encoding="utf-8")).get("arch") == "pingpong_looped_qwen3")
        if is_pp:
            pp_m: Any = wrap_with_pingpong_adapter(base_m, args.phase1_adapter, num_passes=3, loop_cd_omega=0.0)
        else:
            pp_m = wrap_with_loop_adapter(base_m, args.phase1_adapter, num_passes=3, loop_cd_omega=0.0)
        pp_m.eval()
        verify_gpu_cudagraph_parity(pp_m, tok, dev, args.phase1_label)
        p1_suites = {}
        for suite in ("code_live", "math_l5", "mmlu_pro_stem"):
            items = load_lockbox_suite_items(args.lockbox, suite, args.phase1_n)
            preds_p = os.path.join(args.out_dir, f"phase1_{args.phase1_label}_{suite}_preds.jsonl")
            if os.path.exists(preds_p):
                os.remove(preds_p)
            if suite == "code_live":
                r = evaluate_code_exec_suite(
                    model=pp_m, tok=tok, suite=suite, items=items,
                    is_looped=True, num_passes=3, omega=0.0,
                    K=1, temp=0.0, bs=args.bs, max_new=1536,
                    disable_thinking=False, seed=42, preds_jsonl=preds_p, prose_cap=640,
                )
            else:
                r = evaluate_math_phys_suite(
                    model=pp_m, tok=tok, suite=suite, items=items,
                    mode="plain", is_looped=True, num_passes=3, omega=0.0,
                    K=1, temp=0.0, bs=args.bs, max_new=2048,
                    disable_thinking=False, seed=42, preds_jsonl=preds_p,
                )
            r["accuracy"] = float(r.get("pass1_raw", 0.0))
            r["correct"] = int(round(r["accuracy"] * len(items)))
            p1_suites[suite] = r
            print(f"[PHASE 1 | {args.phase1_label} | {suite}] Pass@1={r['accuracy']*100:.1f}% ({r['correct']}/{len(items)}) | trunc={float(r.get('w0_trunc_rate', 0.0))*100:.1f}%")
        p1_macro = sum(v["accuracy"] for v in p1_suites.values()) / len(p1_suites)
        results[f"phase1_{args.phase1_label}"] = {
            "macro_pass1": p1_macro,
            "suites": p1_suites,
            "reverse_diagnostics": pp_m.reverse_flow_diagnostics() if hasattr(pp_m, "reverse_flow_diagnostics") else {},
        }
        print(f"[PHASE 1 SUMMARY] {args.phase1_label} Zero-SFT RLVR Macro Pass@1 = {p1_macro*100:.2f}% (vs Stock Base 41.67%)")

        _unwrap_pass_loras(base_m)
        del pp_m
        gc.collect()
        torch.cuda.empty_cache()

    # ==================== PHASE 2A & 2B on proven BL-Unified-v1 ====================
    if ((not args.skip_phase2a) or (not args.skip_phase2b)) and os.path.exists(os.path.join(args.bl_unified_adapter, "loop_adapter.safetensors")):
        bl_m = wrap_with_loop_adapter(base_m, args.bl_unified_adapter, num_passes=3, loop_cd_omega=0.15)
        bl_m.eval()

        if not args.skip_phase2a:
            print(f"\n================ PHASE 2A: Adaptive Per-Token Depth on {args.bl_unified_adapter} ================")
            math_items = load_lockbox_suite_items(args.lockbox, "math_l5", args.phase2a_n)
            p2a_res: dict[str, Any] = {}
            for tau in (1.01, 0.95, 0.85):
                ok_cnt = 0
                exit_rates, avg_layers, speeds = [], [], []
                for it in math_items:
                    msgs = build_compact_messages(it, "math_l5", use_python=False)
                    p_str = _format_chat(tok, msgs, disable_thinking=False)
                    enc = tok(p_str, return_tensors="pt").to(dev)
                    out = generate_adaptive_depth(
                        bl_m, enc["input_ids"], max_new_tokens=1024, num_passes=3,
                        loop_cd_omega=0.15, conf_threshold=tau, temperature=0.0,
                        eos_token_id=tok.eos_token_id,
                    )
                    txt = tok.decode(out["sequences"][0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    ok, _ = grade_item_v2(it, "math_l5", txt)
                    ok_cnt += int(ok)
                    exit_rates.append(float(out["early_exit_rate"]))
                    avg_layers.append(float(out["avg_layers_per_token"]))
                    speeds.append(float(out["tok_per_s"]))
                key = f"tau_{tau:.2f}"
                p2a_res[key] = {
                    "conf_threshold": tau,
                    "correct": ok_cnt,
                    "n": len(math_items),
                    "accuracy": ok_cnt / max(1, len(math_items)),
                    "mean_early_exit_rate": sum(exit_rates) / max(1, len(exit_rates)),
                    "mean_layers_per_tok": sum(avg_layers) / max(1, len(avg_layers)),
                    "mean_tok_per_s": sum(speeds) / max(1, len(speeds)),
                }
                print(
                    f"[PHASE 2A | tau={tau:.2f}] acc={ok_cnt}/{len(math_items)} ({p2a_res[key]['accuracy']*100:.1f}%) | "
                    f"early_exit={p2a_res[key]['mean_early_exit_rate']*100:.1f}% | "
                    f"layers/tok={p2a_res[key]['mean_layers_per_tok']:.1f} | {p2a_res[key]['mean_tok_per_s']:.2f} tok/s"
                )
            results["phase2a_adaptive_depth"] = p2a_res

        if not args.skip_phase2b:
            print(f"\n================ PHASE 2B: Reverse-Time Retroactive [CAS] KV Refinement on aime_24_25 (n={args.phase2b_n}) ================")
            aime_items = load_lockbox_suite_items(args.lockbox, "aime_24_25", args.phase2b_n)
            cas_worker = PersistentCasWorker()
            p2b_res: dict[str, Any] = {}
            try:
                for damp in (0.0, 0.25):
                    ok_cnt = 0
                    tot_calls, tot_ok, tot_ref, ref_ms_list, kv_deltas = 0, 0, 0, [], []
                    per_item = []
                    for idx_i, it in enumerate(aime_items):
                        msgs = build_epoch_messages(it, "aime_24_25", epoch_idx=1, max_epochs=4)
                        p_str = _format_chat(tok, msgs, disable_thinking=False)
                        r = run_cas_with_retroactive_refinement(
                            bl_m, tok, p_str, num_passes=3, omega=0.15,
                            max_new_tokens=args.phase2b_max_new, damping=damp, chunk_window=96, cas_worker=cas_worker,
                        )
                        ok, _ = grade_item_v2(it, "aime_24_25", r["text"])
                        ok_cnt += int(ok)
                        tot_calls += r["cas_calls"]
                        tot_ok += r["cas_ok"]
                        tot_ref += r["refinements"]
                        if r["refinements"] > 0:
                            ref_ms_list.append(r["refine_ms_tot"] / r["refinements"])
                            kv_deltas.append(r["mean_kv_delta"])
                        per_item.append({
                            "id": it.get("id"), "ok": bool(ok), "n_tokens": r["n_tokens"],
                            "cas_calls": r["cas_calls"], "cas_ok": r["cas_ok"],
                            "refinements": r["refinements"], "mean_kv_delta": round(r["mean_kv_delta"], 4),
                        })
                        print(
                            f"  [P2B damp={damp:.2f}] {idx_i+1:2d}/{len(aime_items)} id={it.get('id')} "
                            f"ok={int(ok)} cas={r['cas_ok']}/{r['cas_calls']} ref={r['refinements']} "
                            f"kv_d={r['mean_kv_delta']:.4f} toks={r['n_tokens']}",
                            flush=True,
                        )
                    key = f"damping_{damp:.2f}"
                    p2b_res[key] = {
                        "damping": damp,
                        "correct": ok_cnt,
                        "n": len(aime_items),
                        "accuracy": ok_cnt / max(1, len(aime_items)),
                        "cas_calls": tot_calls,
                        "cas_ok": tot_ok,
                        "refinements": tot_ref,
                        "mean_refine_ms": sum(ref_ms_list) / max(1, len(ref_ms_list)) if ref_ms_list else 0.0,
                        "mean_kv_delta": sum(kv_deltas) / max(1, len(kv_deltas)) if kv_deltas else 0.0,
                        "items": per_item,
                    }
                    print(
                        f"[PHASE 2B | damping={damp:.2f}] AIME={ok_cnt}/{len(aime_items)} ({p2b_res[key]['accuracy']*100:.1f}%) | "
                        f"cas={tot_ok}/{tot_calls} | refinements={tot_ref} | "
                        f"avg_ms={p2b_res[key]['mean_refine_ms']:.1f}ms | kv_delta={p2b_res[key]['mean_kv_delta']:.4f}"
                    )
            finally:
                cas_worker.close()
            results["phase2b_retroactive_cas"] = p2b_res

        del bl_m, base_m
        gc.collect()
        torch.cuda.empty_cache()

    results["total_wall_min"] = (time.perf_counter() - t0_all) / 60.0
    sum_p = os.path.join(args.out_dir, "phase1_phase2_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete Phase-1 & Phase-2 evaluation report -> {sum_p} ({results['total_wall_min']:.1f}m)")


if __name__ == "__main__":
    main()
