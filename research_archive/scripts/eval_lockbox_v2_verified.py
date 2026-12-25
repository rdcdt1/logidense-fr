"""Batched Sealed Virgin Lockbox V2 Evaluator with Lever 4 Python Verification & Anti-Loop Exec-K8 (`eval_lockbox_v2_verified.py`).

Unifies all three high-EV compression & verification levers on our cryptographically sealed Virgin Lockbox V2
(`data/lockbox_v2_77777.jsonl`, `n=360`, 7 unsaturated suites, `0` train overlap):
  1. **Compact Anti-Bloat Prompts (`--mode compact_cot` or `--mode compact_verify`):**
     Eliminates redundant `$$...$$` LaTeX re-copying on AIME / Olympiad Physics / MATH-L5, and kills the
     `51.9%` verbal planning loop on `code_live` / `code_hard`.
  2. **CoT-Preserving Isolated Python Execution (`--mode compact_verify`, `sympy`/`numpy`/`fractions`):**
     Executes extracted Python calculation blocks in AST-guarded `python -I`, runs 1 fast batched crash-only
     repair on Wave 0 syntax/runtime failures, and selects via Verifier-Weighted Consensus across `K` waves
     (preserving Plain-CoT fallback whenever no runnable Python block is emitted).
  3. **Higher Decode Budget (`--max-new 2048` default at `--bs 2`, or `1024` at `--bs 4`):**
     Directly fixes the `95%` AIME / `62%` Olympiad Physics truncation wall on 8 GB RTX 4070.
  4. **Anti-Loop `Exec-K8` on `code_live` & `code_hard`:**
     Uses prompt-only public-sample execution (zero hidden tests, zero gold) + 1 batched crash-only repair.

Supports `Super-V4 (T=1)`, `Lever 3C (T=2)`, and `Lever 3D (T=3)` seamlessly with per-suite `--resume`.

Usage:
  # 0-GPU CPU verification:
  python -u eval_lockbox_v2_verified.py --tiny-smoke --num-passes 2 --loop-cd-omega 0.15

  # RTX 4070 Lever 4 Olympiad evaluation (`max_new=2048, K=4, bs=2`):
  python -u eval_lockbox_v2_verified.py --adapter adapters/native_mg_halt_v4_super/final \
      --loop-adapter adapters/looped_qwen3_v3_rlvr_v7/final --num-passes 2 --loop-cd-omega 0.15 \
      --suites aime_24_25,olympiad_physics,math_l5 --mode compact_verify --K 4 --max-new 2048 --bs 2 --resume
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from build_lockbox_v2 import LOCKBOX_V2_SUITES
from eval_frontier_hard import _format_chat
from eval_lockbox_v2 import CODE_V2_SUITES, EXTERNAL_V2_SUITES, grade_item_v2, load_sealed_lockbox_v2
from looped_qwen3 import LoopConfig, LoopedQwen3, load_raw_4bit_base, resolve_loop_cd_omega, wrap_with_loop_adapter
from cas_alu import PersistentCasWorker, build_cas_messages, generate_with_cas_alu
from epoch_cas_loop import run_epoch_cas_loop
from math_phys_verifier import (
    build_compact_messages,
    select_verified_consensus,
    verify_and_score_candidate,
)
from train_native_rlvr import load_native_model
from win_nommap_loader import windows_nommap_safetensors


@torch.no_grad()
def _generate_batch_strings(
    model: Any,
    tok: Any,
    p_strs: list[str],
    is_looped: bool,
    num_passes: int,
    omega: float,
    temp: float,
    max_new: int,
    bs: int,
) -> tuple[list[str], list[int]]:
    if not p_strs:
        return [], []
    dev = next(model.workspace_entry.parameters()).device if is_looped else next(model.parameters()).device
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    order = sorted(range(len(p_strs)), key=lambda i: len(p_strs[i]))
    outs: list[str] = [""] * len(p_strs)
    tlens: list[int] = [0] * len(p_strs)

    for b0 in range(0, len(order), max(1, bs)):
        idxs = order[b0 : b0 + max(1, bs)]
        enc = tok(
            [p_strs[i] for i in idxs],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=3072,
            add_special_tokens=False,
        ).to(dev)
        in_len = int(enc["input_ids"].shape[1])
        if is_looped:
            out_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new,
                num_passes=num_passes,
                loop_cd_omega=omega,
                temperature=float(temp),
                top_p=0.95,
                eos_token_id=tok.eos_token_id,
                pad_token_id=pad_id,
            )
        else:
            kw: dict[str, Any] = dict(
                max_new_tokens=max_new,
                use_cache=True,
                eos_token_id=tok.eos_token_id,
                pad_token_id=pad_id,
            )
            if temp > 0.0:
                kw.update(do_sample=True, temperature=float(temp), top_p=0.95)
            else:
                kw.update(do_sample=False)
            out_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                **kw,
            )
        for ri, oi in enumerate(idxs):
            new_ids = out_ids[ri, in_len:]
            tlens[oi] = int((new_ids != pad_id).sum().item())
            outs[oi] = tok.decode(new_ids, skip_special_tokens=True).strip()
        del out_ids, enc
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
    return outs, tlens


def evaluate_math_phys_suite(
    model: Any,
    tok: Any,
    suite: str,
    items: list[dict[str, Any]],
    mode: str,
    is_looped: bool,
    num_passes: int,
    omega: float,
    K: int,
    temp: float,
    bs: int,
    max_new: int,
    disable_thinking: bool,
    seed: int,
    preds_jsonl: str,
) -> dict[str, Any]:
    t0 = time.time()
    use_py = (mode == "compact_verify") and (suite != "mmlu_pro_stem")
    msgs_list = [build_compact_messages(it, suite, use_python=use_py) for it in items]
    p_strs = [_format_chat(tok, m, disable_thinking=disable_thinking) for m in msgs_list]
    n = len(items)

    cand_pools: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    tok_totals: list[int] = [0] * n
    n_calls_tot = 0
    active = list(range(n))

    for wave in range(max(1, K)):
        if not active:
            break
        torch.manual_seed(seed + 1000 * wave)
        tk = 0.0 if wave == 0 else float(temp)
        sub_ps = [p_strs[i] for i in active]
        outs_w, tlens_w = _generate_batch_strings(
            model, tok, sub_ps, is_looped, num_passes, omega, tk, max_new, bs
        )
        n_calls_tot += len(active)

        repair_jobs: list[tuple[int, str, dict[str, Any]]] = []
        for idx, raw, nt in zip(active, outs_w, tlens_w):
            tok_totals[idx] += nt
            if use_py:
                c = verify_and_score_candidate(suite, raw, timeout=3.0)
            else:
                ok_raw, ak_raw = grade_item_v2(items[idx], suite, raw)
                c = {
                    "raw_text": raw,
                    "verified_text": raw,
                    "chosen_ans": ak_raw,
                    "weight": 1.0 if ak_raw else 0.1,
                    "source": "compact_cot",
                    "exec_ok": False,
                    "consistent": False,
                    "has_code": False,
                    "exec_info": {"error_kind": "none", "feedback": ""},
                    "last_code": "",
                }
            c["wave"] = wave
            c["n_tokens"] = nt
            c["repaired"] = False
            cand_pools[idx].append(c)

            if (
                use_py
                and wave == 0
                and c["has_code"]
                and (not c["exec_ok"])
                and c["exec_info"].get("error_kind") in ("syntax", "runtime", "no_output")
            ):
                rep_m = [
                    {
                        "role": "system",
                        "content": "Fix the bug in this Python calculation snippet and return a concise corrected ```python block that prints the final answer, ending with \\boxed{...}.",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"{msgs_list[idx][-1]['content']}\n\nPrevious Python calculation failed:\n"
                            f"```python\n{c['last_code'][:2500]}\n```\nError: {c['exec_info'].get('feedback', '')}\n\n"
                            f"Fix the bug cleanly and print the final answer."
                        ),
                    },
                ]
                repair_jobs.append((idx, _format_chat(tok, rep_m, disable_thinking=disable_thinking), c))

        # Batched crash-only repair on Wave 0
        if repair_jobs:
            torch.manual_seed(seed + 777)
            rep_outs, rep_tlens = _generate_batch_strings(
                model, tok, [x[1] for x in repair_jobs], is_looped, num_passes, omega, 0.20, min(max_new, 1536), bs
            )
            n_calls_tot += len(repair_jobs)
            for (idx, _, orig_c), raw_r, nt_r in zip(repair_jobs, rep_outs, rep_tlens):
                tok_totals[idx] += nt_r
                cr = verify_and_score_candidate(suite, raw_r, timeout=3.0)
                cr["wave"] = 0
                cr["n_tokens"] = nt_r
                cr["repaired"] = True
                if cr["weight"] > orig_c["weight"]:
                    cand_pools[idx][0] = cr

        # Fast-exit optimization for Wave >= 1 when Wave 0 and Wave 1 BOTH pass Python verification & agree!
        if use_py and wave >= 1:
            next_active = []
            for idx in active:
                g = cand_pools[idx]
                if len(g) >= 2 and g[0]["consistent"] and g[-1]["consistent"] and g[0]["chosen_ans"] == g[-1]["chosen_ans"]:
                    continue
                next_active.append(idx)
            active = next_active

    # Grade raw Wave-0, verified Wave-0, consensus@K, and Oracle@K
    ok_raw1 = ok_ver1 = ok_cons = ok_orc = 0
    exec_ok_w0 = cons_match_w0 = trunc_w0 = 0
    with open(preds_jsonl, "w", encoding="utf-8") as pf:
        for i, it in enumerate(items):
            pool = cand_pools[i]
            c0 = pool[0]
            r0_ok, _ = grade_item_v2(it, suite, c0["raw_text"])
            v0_ok, _ = grade_item_v2(it, suite, c0["verified_text"])
            chosen = select_verified_consensus(pool, suite)
            ck_ok, ak_fin = grade_item_v2(it, suite, chosen["verified_text"])
            orc_ok = any(grade_item_v2(it, suite, c["verified_text"])[0] or grade_item_v2(it, suite, c["raw_text"])[0] for c in pool)

            ok_raw1 += int(r0_ok)
            ok_ver1 += int(v0_ok)
            ok_cons += int(ck_ok)
            ok_orc += int(orc_ok)
            exec_ok_w0 += int(c0["exec_ok"])
            cons_match_w0 += int(c0["consistent"])
            trunc_w0 += int(c0["n_tokens"] >= max_new - 2)

            pf.write(json.dumps({
                "id": it.get("id"),
                "suite": suite,
                "ok_raw1": bool(r0_ok),
                "ok_ver1": bool(v0_ok),
                "ok_cons": bool(ck_ok),
                "ok_oracle": bool(orc_ok),
                "chosen_ans": ak_fin,
                "chosen_source": chosen["source"],
                "w0_tokens": c0["n_tokens"],
                "w0_exec_ok": c0["exec_ok"],
                "n_cands": len(pool),
            }, ensure_ascii=False) + "\n")

    denom = max(1, n)
    return {
        "suite": suite,
        "mode": mode,
        "n": n,
        "K": K,
        "pass1_raw": round(ok_raw1 / denom, 4),
        "pass1_verified": round(ok_ver1 / denom, 4),
        "consensus_k": round(ok_cons / denom, 4),
        "oracle_k": round(ok_orc / denom, 4),
        "w0_exec_ok_rate": round(exec_ok_w0 / denom, 4),
        "w0_consistent_rate": round(cons_match_w0 / denom, 4),
        "w0_trunc_rate": round(trunc_w0 / denom, 4),
        "avg_calls": round(n_calls_tot / denom, 2),
        "avg_toks_total": round(sum(tok_totals) / denom, 1),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }


def evaluate_cas_alu_suite(
    model: Any,
    tok: Any,
    suite: str,
    items: list[dict[str, Any]],
    is_looped: bool,
    num_passes: int,
    omega: float,
    K: int,
    temp: float,
    max_new: int,
    disable_thinking: bool,
    seed: int,
    preds_jsonl: str,
) -> dict[str, Any]:
    """Symbolic Thinking v2 evaluator: live inline `[CAS] ... =>` SymPy injection + `ThrashGuard`."""
    t0 = time.time()
    n = len(items)
    msgs_list = [build_cas_messages(it, suite) for it in items]
    p_strs = [_format_chat(tok, m, disable_thinking=disable_thinking) for m in msgs_list]

    cand_pools: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    tok_totals: list[int] = [0] * n
    n_calls_tot = 0
    active = list(range(n))

    with PersistentCasWorker(timeout_s=2.0) as worker:
        for wave in range(max(1, K)):
            if not active:
                break
            tk = 0.0 if wave == 0 else float(temp)
            for idx in active:
                torch.manual_seed(seed + 1000 * wave + idx)
                gen = generate_with_cas_alu(
                    model=model,
                    tok=tok,
                    prompt_str=p_strs[idx],
                    is_looped=is_looped,
                    num_passes=num_passes,
                    omega=omega,
                    max_new_tokens=max_new,
                    temperature=tk,
                    cas_backend=worker,
                    enable_cas=True,
                    enable_thrash_guard=True,
                )
                n_calls_tot += 1
                tok_totals[idx] += int(gen["n_tokens"])
                _, ak = grade_item_v2(items[idx], suite, gen["text"])
                w = (2.5 if gen["cas_ok"] > 0 else 1.0) if ak else 0.1
                cand_pools[idx].append({
                    "raw_text": gen["text"],
                    "verified_text": gen["text"],
                    "chosen_ans": ak,
                    "weight": w,
                    "source": "cas_alu" if gen["cas_ok"] > 0 else "cas_cot",
                    "exec_ok": gen["cas_ok"] > 0,
                    "consistent": bool(ak and gen["cas_ok"] > 0),
                    "cas_calls": int(gen["cas_calls"]),
                    "cas_ok": int(gen["cas_ok"]),
                    "cas_err": int(gen["cas_err"]),
                    "thrash_interventions": int(gen["thrash_interventions"]),
                    "n_tokens": int(gen["n_tokens"]),
                    "wave": wave,
                })
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if wave >= 1:
                next_active = []
                for idx in active:
                    g = cand_pools[idx]
                    if len(g) >= 2 and g[0]["chosen_ans"] and g[0]["chosen_ans"] == g[-1]["chosen_ans"] and (g[0]["cas_ok"] > 0 or g[-1]["cas_ok"] > 0):
                        continue
                    next_active.append(idx)
                active = next_active

    ok_raw1 = ok_cons = ok_orc = 0
    cas_used_w0 = trunc_w0 = 0
    cas_calls_sum = cas_ok_sum = thrash_sum = w0_tok_sum = 0
    with open(preds_jsonl, "w", encoding="utf-8") as pf:
        for i, it in enumerate(items):
            pool = cand_pools[i]
            c0 = pool[0]
            r0_ok, _ = grade_item_v2(it, suite, c0["raw_text"])
            chosen = select_verified_consensus(pool, suite)
            ck_ok, ak_fin = grade_item_v2(it, suite, chosen["verified_text"])
            orc_ok = any(grade_item_v2(it, suite, c["raw_text"])[0] for c in pool)

            ok_raw1 += int(r0_ok)
            ok_cons += int(ck_ok)
            ok_orc += int(orc_ok)
            cas_used_w0 += int(c0["cas_ok"] > 0)
            trunc_w0 += int(c0["n_tokens"] >= max_new - 2)
            cas_calls_sum += int(c0["cas_calls"])
            cas_ok_sum += int(c0["cas_ok"])
            thrash_sum += int(c0["thrash_interventions"])
            w0_tok_sum += int(c0["n_tokens"])

            pf.write(json.dumps({
                "id": it.get("id"),
                "suite": suite,
                "ok_raw1": bool(r0_ok),
                "ok_cons": bool(ck_ok),
                "ok_oracle": bool(orc_ok),
                "chosen_ans": ak_fin,
                "chosen_source": chosen["source"],
                "w0_tokens": c0["n_tokens"],
                "w0_cas_calls": c0["cas_calls"],
                "w0_cas_ok": c0["cas_ok"],
                "w0_thrash": c0["thrash_interventions"],
                "n_cands": len(pool),
                "w0_response": c0["raw_text"],
            }, ensure_ascii=False) + "\n")

    denom = max(1, n)
    return {
        "suite": suite,
        "mode": "cas_alu",
        "n": n,
        "K": K,
        "pass1_raw": round(ok_raw1 / denom, 4),
        "pass1_verified": round(ok_raw1 / denom, 4),
        "consensus_k": round(ok_cons / denom, 4),
        "oracle_k": round(ok_orc / denom, 4),
        "w0_exec_ok_rate": round(cas_used_w0 / denom, 4),
        "w0_avg_cas_calls": round(cas_calls_sum / denom, 2),
        "w0_avg_cas_ok": round(cas_ok_sum / denom, 2),
        "w0_avg_thrash": round(thrash_sum / denom, 2),
        "w0_avg_toks": round(w0_tok_sum / denom, 1),
        "w0_trunc_rate": round(trunc_w0 / denom, 4),
        "avg_calls": round(n_calls_tot / denom, 2),
        "avg_toks_total": round(sum(tok_totals) / denom, 1),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }


def evaluate_epoch_cas_suite(
    model: Any,
    tok: Any,
    suite: str,
    items: list[dict[str, Any]],
    is_looped: bool,
    num_passes: int,
    omega: float,
    K: int,
    temp: float,
    max_epochs: int,
    epoch_max_new: int,
    disable_thinking: bool,
    seed: int,
    preds_jsonl: str,
    resume_items: bool = False,
    retroactive_damping: float = 0.0,
) -> dict[str, Any]:
    """Outer Conclusion-Block Carry-Over Loop + Live Inline SymPy CAS (`--mode epoch_cas`)."""
    t0 = time.time()
    n = len(items)
    cand_pools: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    tok_totals: list[int] = [0] * n
    n_calls_tot = 0
    active = list(range(n))

    ckpt_path = preds_jsonl + ".ckpt.jsonl"
    done_by_wave_idx: dict[tuple[int, int], dict[str, Any]] = {}
    if resume_items and os.path.exists(ckpt_path):
        with open(ckpt_path, encoding="utf-8") as cf:
            for ln in cf:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                done_by_wave_idx[(int(rec["wave"]), int(rec["idx"]))] = rec
        if done_by_wave_idx:
            print(f"  [epoch-cas] Resuming {suite}: loaded {len(done_by_wave_idx)} cached item-waves from {ckpt_path}", flush=True)
    elif os.path.exists(ckpt_path):
        try:
            os.remove(ckpt_path)
        except OSError:
            pass

    with PersistentCasWorker(timeout_s=2.0) as worker:
        for wave in range(max(1, K)):
            if not active:
                break
            tk = 0.0 if wave == 0 else float(temp)
            for idx in active:
                cached = done_by_wave_idx.get((wave, idx))
                if cached is not None:
                    cand = cached["cand"]
                    n_calls_tot += int(cand["epochs_used"])
                    tok_totals[idx] += int(cand["n_tokens"])
                    cand_pools[idx].append(cand)
                    continue
                torch.manual_seed(seed + 1000 * wave + idx)
                res = run_epoch_cas_loop(
                    model=model,
                    tok=tok,
                    item=items[idx],
                    suite=suite,
                    is_looped=is_looped,
                    num_passes=num_passes,
                    omega=omega,
                    max_epochs=max_epochs,
                    epoch_max_new=epoch_max_new,
                    summary_max_new=min(220, max(32, epoch_max_new // 4)),
                    temperature=tk,
                    disable_thinking=disable_thinking,
                    cas_backend=worker,
                    enable_cas=True,
                    enable_thrash_guard=True,
                    retroactive_damping=retroactive_damping,
                )
                n_calls_tot += int(res["epochs_used"])
                tok_totals[idx] += int(res["n_tokens"])
                ok_i, ak = grade_item_v2(items[idx], suite, res["text"])
                r_ref = int(res.get("retroactive_refinements", 0))
                ref_s = f" ref={r_ref}" if retroactive_damping > 0.0 else ""
                print(
                    f"  [epoch-cas] {suite} w{wave} {idx+1:2d}/{n} id={items[idx].get('id')} "
                    f"ok={int(ok_i)} ep={res['epochs_used']}/{max_epochs}({res['halt_reason']}) "
                    f"cas={res['cas_ok']}/{res['cas_calls']} thr={res['thrash_resets']}{ref_s} "
                    f"toks={res['n_tokens']} peak_kv={res['peak_epoch_tokens']} ({res['elapsed_s']:.0f}s)",
                    flush=True,
                )
                w = (2.5 if res["cas_ok"] > 0 else 1.0) if ak else 0.1
                cand = {
                    "raw_text": res["text"],
                    "verified_text": res["text"],
                    "chosen_ans": ak,
                    "weight": w,
                    "source": "epoch_cas" if res["cas_ok"] > 0 else "epoch_cot",
                    "exec_ok": res["cas_ok"] > 0,
                    "consistent": bool(ak and res["cas_ok"] > 0),
                    "epochs_used": int(res["epochs_used"]),
                    "halt_reason": str(res["halt_reason"]),
                    "cas_calls": int(res["cas_calls"]),
                    "cas_ok": int(res["cas_ok"]),
                    "thrash_resets": int(res["thrash_resets"]),
                    "peak_epoch_tokens": int(res["peak_epoch_tokens"]),
                    "n_tokens": int(res["n_tokens"]),
                    "wave": wave,
                }
                cand_pools[idx].append(cand)
                with open(ckpt_path, "a", encoding="utf-8") as cf:
                    cf.write(json.dumps({"wave": wave, "idx": idx, "id": items[idx].get("id"), "cand": cand}, ensure_ascii=False) + "\n")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if wave >= 1:
                next_active = []
                for idx in active:
                    g = cand_pools[idx]
                    if len(g) >= 2 and g[0]["chosen_ans"] and g[0]["chosen_ans"] == g[-1]["chosen_ans"]:
                        continue
                    next_active.append(idx)
                active = next_active

    ok_raw1 = ok_cons = ok_orc = 0
    cas_used_w0 = solved_halt_w0 = 0
    ep_sum = cas_calls_sum = cas_ok_sum = thr_sum = w0_tok_sum = peak_ep_sum = 0
    with open(preds_jsonl, "w", encoding="utf-8") as pf:
        for i, it in enumerate(items):
            pool = cand_pools[i]
            c0 = pool[0]
            r0_ok, _ = grade_item_v2(it, suite, c0["raw_text"])
            chosen = select_verified_consensus(pool, suite)
            ck_ok, ak_fin = grade_item_v2(it, suite, chosen["verified_text"])
            orc_ok = any(grade_item_v2(it, suite, c["raw_text"])[0] for c in pool)

            ok_raw1 += int(r0_ok)
            ok_cons += int(ck_ok)
            ok_orc += int(orc_ok)
            cas_used_w0 += int(c0["cas_ok"] > 0)
            solved_halt_w0 += int(c0["halt_reason"] == "solved")
            ep_sum += int(c0["epochs_used"])
            cas_calls_sum += int(c0["cas_calls"])
            cas_ok_sum += int(c0["cas_ok"])
            thr_sum += int(c0["thrash_resets"])
            w0_tok_sum += int(c0["n_tokens"])
            peak_ep_sum += int(c0["peak_epoch_tokens"])

            pf.write(json.dumps({
                "id": it.get("id"),
                "suite": suite,
                "ok_raw1": bool(r0_ok),
                "ok_cons": bool(ck_ok),
                "ok_oracle": bool(orc_ok),
                "chosen_ans": ak_fin,
                "chosen_source": chosen["source"],
                "w0_epochs": c0["epochs_used"],
                "w0_halt_reason": c0["halt_reason"],
                "w0_tokens": c0["n_tokens"],
                "w0_peak_epoch_tokens": c0["peak_epoch_tokens"],
                "w0_cas_calls": c0["cas_calls"],
                "w0_cas_ok": c0["cas_ok"],
                "w0_thrash_resets": c0["thrash_resets"],
                "n_cands": len(pool),
                "w0_response": c0["raw_text"],
            }, ensure_ascii=False) + "\n")

    denom = max(1, n)
    return {
        "suite": suite,
        "mode": "epoch_cas",
        "n": n,
        "K": K,
        "max_epochs": max_epochs,
        "epoch_max_new": epoch_max_new,
        "pass1_raw": round(ok_raw1 / denom, 4),
        "pass1_verified": round(ok_raw1 / denom, 4),
        "consensus_k": round(ok_cons / denom, 4),
        "oracle_k": round(ok_orc / denom, 4),
        "w0_exec_ok_rate": round(cas_used_w0 / denom, 4),
        "w0_avg_epochs": round(ep_sum / denom, 2),
        "w0_solved_halt_rate": round(solved_halt_w0 / denom, 4),
        "w0_avg_cas_calls": round(cas_calls_sum / denom, 2),
        "w0_avg_cas_ok": round(cas_ok_sum / denom, 2),
        "w0_avg_thrash_resets": round(thr_sum / denom, 2),
        "w0_avg_toks": round(w0_tok_sum / denom, 1),
        "w0_avg_peak_epoch_toks": round(peak_ep_sum / denom, 1),
        "w0_trunc_rate": round((denom - solved_halt_w0) / denom, 4),
        "avg_calls": round(n_calls_tot / denom, 2),
        "avg_toks_total": round(sum(tok_totals) / denom, 1),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }


def evaluate_code_exec_suite(
    model: Any,
    tok: Any,
    suite: str,
    items: list[dict[str, Any]],
    is_looped: bool,
    num_passes: int,
    omega: float,
    K: int,
    temp: float,
    bs: int,
    max_new: int,
    disable_thinking: bool,
    seed: int,
    preds_jsonl: str,
    prose_cap: int = 0,
) -> dict[str, Any]:
    """Batched Anti-Loop Compact Prompt + Exec-K8 (prompt-only public sample execution, zero hidden tests!)."""
    from code_prose_guard import generate_code_with_prose_cap
    from eval.code_tasks import extract_code
    from grounded_exec_loop import execute_code_against_public_samples, extract_public_samples_from_prompt
    from stopper_lab.blind_code_audit import audit_super_draft_blind

    t0 = time.time()
    n = len(items)
    msgs_list = [build_compact_messages(it, suite, use_python=True) for it in items]
    p_strs = [_format_chat(tok, m, disable_thinking=disable_thinking) for m in msgs_list]
    specs = [extract_public_samples_from_prompt(str(it.get("question") or it.get("prompt") or "")) for it in items]

    def _rk(ev: dict[str, Any], raw_txt: str, code_txt: str) -> tuple[int, int, int, int, int]:
        aud = audit_super_draft_blind(raw_txt, mode="code_cot")
        return (
            int(ev["all_passed"]),
            int(ev["passed"]),
            int(ev["syntax_ok"]),
            int(aud.get("hard_fail", 0) == 0),
            min(len(code_txt), 4000),
        )

    best_cands: list[dict[str, Any] | None] = [None] * n
    best_keys: list[tuple[int, int, int, int, int] | None] = [None] * n
    all_raws: list[list[str]] = [[] for _ in range(n)]
    active = list(range(n))
    n_calls_tot = 0
    w0_toks = [0] * n
    bridged_tot = 0

    for wave in range(max(1, K)):
        if not active:
            break
        torch.manual_seed(seed + 1000 * wave)
        tk = 0.0 if wave == 0 else float(temp)
        if prose_cap > 0:
            def _gen_fn(ps_sub: list[str], cap_sub: int) -> tuple[list[str], list[int]]:
                return _generate_batch_strings(
                    model, tok, ps_sub, is_looped, num_passes, omega, tk, cap_sub, bs
                )
            outs_w, tlens_w, cg_st = generate_code_with_prose_cap(
                _gen_fn, [p_strs[i] for i in active], max_new=max_new, prose_cap=prose_cap
            )
            bridged_tot += int(cg_st["bridged_prose"])
        else:
            outs_w, tlens_w = _generate_batch_strings(
                model, tok, [p_strs[i] for i in active], is_looped, num_passes, omega, tk, max_new, bs
            )
            cg_st = {"done_stage_a": len(active), "continued_code": 0, "bridged_prose": 0}
        n_calls_tot += len(active)
        next_active = []
        for idx, raw, nt in zip(active, outs_w, tlens_w):
            if wave == 0:
                w0_toks[idx] = nt
            all_raws[idx].append(raw)
            code = extract_code(raw)
            ev = execute_code_against_public_samples(code, specs[idx], timeout=2.5)
            rk = _rk(ev, raw, code)
            if best_keys[idx] is None or rk > best_keys[idx]:
                best_keys[idx] = rk
                best_cands[idx] = {"raw": raw, "code": code, "ev": ev, "wave": wave}
            if not (ev["all_passed"] and specs[idx]["samples"]):
                next_active.append(idx)
        pub_now = sum(1 for c in best_cands if c is not None and c["ev"]["all_passed"])
        print(
            f"  [code-exec] {suite} w{wave} active={len(active)}/{n} -> next={len(next_active)} "
            f"pub_all={pub_now}/{n} bridged={cg_st['bridged_prose']} cont={cg_st['continued_code']} "
            f"({(time.time()-t0)/60:.1f}m)",
            flush=True,
        )
        active = next_active

    # 1 batched crash-only repair for tasks still failing with syntax/runtime
    rep_jobs: list[tuple[int, str]] = []
    for i in range(n):
        bc = best_cands[i]
        if bc and (not bc["ev"]["all_passed"]) and bc["ev"]["error_kind"] in ("syntax", "runtime"):
            rm = [
                {"role": "system", "content": "Fix the syntax or runtime error concisely and return the complete Python code inside a ```python block."},
                {"role": "user", "content": f"{msgs_list[i][-1]['content']}\n\nPrevious attempt crashed:\n```python\n{bc['code'][:3500]}\n```\nError:\n{bc['ev']['feedback']}\n\nReturn the fixed complete Python code."},
            ]
            rep_jobs.append((i, _format_chat(tok, rm, disable_thinking=disable_thinking)))
    if rep_jobs:
        torch.manual_seed(seed + 9999)
        r_outs, _ = _generate_batch_strings(
            model, tok, [x[1] for x in rep_jobs], is_looped, num_passes, omega, 0.25, max_new, bs
        )
        n_calls_tot += len(rep_jobs)
        for (i, _), raw_r in zip(rep_jobs, r_outs):
            all_raws[i].append(raw_r)
            code_r = extract_code(raw_r)
            ev_r = execute_code_against_public_samples(code_r, specs[i], timeout=2.5)
            rk_r = _rk(ev_r, raw_r, code_r)
            if best_keys[i] is None or rk_r > best_keys[i]:
                best_keys[i] = rk_r
                best_cands[i] = {"raw": raw_r, "code": code_r, "ev": ev_r, "wave": K}

    ok_w0 = ok_ex = ok_orc = pub_all = true_on_pub = 0
    with open(preds_jsonl, "w", encoding="utf-8") as pf:
        for i, it in enumerate(items):
            bc = best_cands[i]
            assert bc is not None
            w0_ok, _ = grade_item_v2(it, suite, all_raws[i][0])
            ex_ok, _ = grade_item_v2(it, suite, bc["raw"])
            orc_ok = ex_ok or w0_ok or any(grade_item_v2(it, suite, r)[0] for r in all_raws[i][1:])
            ok_w0 += int(w0_ok)
            ok_ex += int(ex_ok)
            ok_orc += int(orc_ok)
            if bc["ev"]["all_passed"] and specs[i]["samples"]:
                pub_all += 1
                true_on_pub += int(ex_ok)
            pf.write(json.dumps({
                "id": it.get("id"), "suite": suite, "ok_w0": bool(w0_ok), "ok_exec": bool(ex_ok),
                "ok_oracle": bool(orc_ok), "pub_all": bool(bc["ev"]["all_passed"]), "w0_tokens": w0_toks[i],
            }, ensure_ascii=False) + "\n")

    denom = max(1, n)
    return {
        "suite": suite,
        "mode": "anti_loop_exec_k",
        "n": n,
        "K": K,
        "pass1_raw": round(ok_w0 / denom, 4),
        "pass1_verified": round(ok_w0 / denom, 4),
        "consensus_k": round(ok_ex / denom, 4),
        "oracle_k": round(ok_orc / denom, 4),
        "pub_precision": f"{true_on_pub}/{pub_all}",
        "w0_trunc_rate": round(sum(int(t >= max_new - 2) for t in w0_toks) / denom, 4),
        "avg_calls": round(n_calls_tot / denom, 2),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Lever 4 Verified Compact Evaluator for Sealed Virgin Lockbox V2")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default="adapters/native_mg_halt_v4_super/final")
    ap.add_argument("--loop-adapter", default=None)
    ap.add_argument("--num-passes", type=int, default=1)
    ap.add_argument("--loop-cd-omega", default="0.15", help="Float or 'auto'")
    ap.add_argument("--suites", default="aime_24_25,olympiad_physics,math_l5")
    ap.add_argument("--mode", choices=["compact_verify", "compact_cot", "cas_alu", "epoch_cas"], default="compact_verify")
    ap.add_argument("--max-epochs", type=int, default=4, help="Max outer reasoning epochs for --mode epoch_cas")
    ap.add_argument("--epoch-max-new", type=int, default=1536, help="Per-epoch KV-bounded token cap for --mode epoch_cas")
    ap.add_argument("--retroactive-damping", type=float, default=0.0, help="Reverse-time retroactive [CAS] KV refinement damping in epoch_cas (0.0 = off, e.g. 0.25)")
    ap.add_argument("--n-per-suite", type=int, default=0)
    ap.add_argument("--K", type=int, default=4, help="K waves for math/physics consensus")
    ap.add_argument("--code-K", type=int, default=8, help="K waves for code Exec-K8")
    ap.add_argument("--temp", type=float, default=0.60)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument(
        "--code-max-new",
        type=int,
        default=0,
        help="Optional decode cap for code_live/code_hard (0 = use --max-new)",
    )
    ap.add_argument(
        "--code-prose-cap",
        type=int,
        default=0,
        help="Optional blind CodeNow prose cap (e.g. 640) before injecting ```python bridge; 0 = disabled",
    )
    ap.add_argument("--seed", type=int, default=77777)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "lockbox_v2_77777", "lever4_verified"))
    ap.add_argument("--label", default="lockbox_v2_lever4_verified")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    by_suite = load_sealed_lockbox_v2(verify_seal=True)
    use_loop = bool(args.loop_adapter) or (args.tiny_smoke and args.num_passes > 1)
    adapter_arg = None if (not args.adapter or str(args.adapter).lower() == "none") else args.adapter

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base_m = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(tok), hidden_size=64, intermediate_size=128,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=3072,
        )).eval()
        if use_loop:
            lcfg = LoopConfig(core_start=2, core_end=4, coda_lora_layers=1, entry_rank=4, mixer_rank=4, lora_rank=4, coda_lora_rank=4, num_passes=args.num_passes)
            model: Any = LoopedQwen3(base_m, cfg=lcfg).eval()
        else:
            model = base_m
        args.n_per_suite = 2
        args.K = 2
        args.code_K = 2
        args.bs = 2
        args.max_new = 24
        args.max_epochs = 2
        args.epoch_max_new = 24
        suites = ["aime_24_25", "olympiad_physics", "code_live"]
    else:
        tm = "all-linear" if ("3.5" in args.base_model or "3_5" in args.base_model) else None
        with windows_nommap_safetensors():
            if adapter_arg is None:
                base_m, tok = load_raw_4bit_base(args.base_model, for_training=False, load_in_4bit=True)
            else:
                base_m, tok = load_native_model(
                    args.base_model, adapter_dir=adapter_arg, lora_r=16, load_in_4bit=True, target_modules=tm
                )
        if use_loop:
            cfg_p = os.path.join(args.loop_adapter, "loop_config.json") if args.loop_adapter else ""
            arch_str = json.load(open(cfg_p, encoding="utf-8")).get("arch", "") if (cfg_p and os.path.exists(cfg_p)) else ""
            if arch_str == "soft_boundary_pingpong":
                from soft_boundary_pingpong import wrap_with_soft_boundary_adapter
                model = wrap_with_soft_boundary_adapter(
                    base_m,
                    loop_adapter_dir=args.loop_adapter,
                    num_passes=args.num_passes,
                    loop_cd_omega=resolve_loop_cd_omega(args.loop_cd_omega, is_code=False),
                )
            elif arch_str == "pingpong_looped_qwen3":
                from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
                model = wrap_with_pingpong_adapter(
                    base_m,
                    loop_adapter_dir=args.loop_adapter,
                    num_passes=args.num_passes,
                    loop_cd_omega=resolve_loop_cd_omega(args.loop_cd_omega, is_code=False),
                )
            else:
                model = wrap_with_loop_adapter(
                    base_m,
                    loop_adapter_dir=args.loop_adapter,
                    num_passes=args.num_passes,
                    loop_cd_omega=resolve_loop_cd_omega(args.loop_cd_omega, is_code=False),
                )
        else:
            model = base_m
            if hasattr(model, "config"):
                model.config.use_cache = True
            if hasattr(model, "base_model") and hasattr(model.base_model, "config"):
                model.base_model.config.use_cache = True
            if hasattr(model, "generation_config") and model.generation_config is not None:
                model.generation_config.do_sample = False
                model.generation_config.temperature = None
                model.generation_config.top_p = None
                model.generation_config.top_k = None

    model.eval()
    out_json = os.path.join(args.out_dir, f"{args.label}_summary.json")
    out_md = os.path.join(args.out_dir, f"{args.label}_REPORT.md")
    results: dict[str, Any] = {
        "label": args.label,
        "mode": args.mode,
        "base_model": "tiny_smoke" if args.tiny_smoke else args.base_model,
        "adapter": adapter_arg,
        "loop_adapter": args.loop_adapter,
        "num_passes": args.num_passes if use_loop else 1,
        "loop_cd_omega": str(args.loop_cd_omega) if use_loop else "0.0",
        "max_new": args.max_new,
        "K": args.K,
        "code_K": args.code_K,
        "suites": {},
    }
    if args.resume and os.path.exists(out_json):
        results["suites"].update(json.load(open(out_json, encoding="utf-8")).get("suites", {}))

    def _flush() -> None:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        lines = [
            f"# Sealed Virgin Lockbox V2 Lever 4 Verified Report: `{args.label}`",
            "",
            f"- **Mode:** `{args.mode}` | **Loop:** `{args.loop_adapter}` (`T={results['num_passes']}`, `omega={results['loop_cd_omega']}`) | **max_new:** `{args.max_new}` | **K:** `{args.K}` (`code_K={args.code_K}`)",
            "",
            "| Suite | n | Raw `K=1` | Verified `K=1` | **Verified `Consensus@K`** | `Oracle@K` | `W0 ExecOK` | `W0 Trunc` | Avg Calls | Min |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in suites:
            r = results["suites"].get(s)
            if not r:
                continue
            ex_s = f"{100*r['w0_exec_ok_rate']:.1f}%" if "w0_exec_ok_rate" in r else r.get("pub_precision", "—")
            lines.append(
                f"| `{s}` | {r['n']} | {100*r['pass1_raw']:.1f}% | {100*r['pass1_verified']:.1f}% | "
                f"**{100*r['consensus_k']:.1f}%** | {100*r['oracle_k']:.1f}% | {ex_s} | "
                f"{100*r['w0_trunc_rate']:.1f}% | {r['avg_calls']} | {r['elapsed_min']} |"
            )
        with open(out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    for s in suites:
        if args.resume and s in results["suites"]:
            print(f"[v2-lever4] Skipping completed suite: {s}", flush=True)
            continue
        items = by_suite[s]
        if args.n_per_suite > 0:
            items = items[: args.n_per_suite]
        omega_s = resolve_loop_cd_omega(args.loop_cd_omega, is_code=(s in CODE_V2_SUITES)) if use_loop else 0.0
        preds_p = os.path.join(args.out_dir, f"{args.label}_{s}_preds.jsonl")
        if s in CODE_V2_SUITES:
            code_cap = int(args.code_max_new) if int(args.code_max_new) > 0 else int(args.max_new)
            rep = evaluate_code_exec_suite(
                model, tok, s, items, use_loop, args.num_passes, omega_s,
                args.code_K, max(0.70, args.temp), args.bs, code_cap,
                args.disable_thinking, args.seed, preds_p,
                prose_cap=int(args.code_prose_cap),
            )
        elif args.mode == "cas_alu":
            rep = evaluate_cas_alu_suite(
                model, tok, s, items, use_loop, args.num_passes, omega_s,
                args.K, args.temp, args.max_new, args.disable_thinking, args.seed, preds_p,
            )
        elif args.mode == "epoch_cas":
            rep = evaluate_epoch_cas_suite(
                model, tok, s, items, use_loop, args.num_passes, omega_s,
                args.K, args.temp, args.max_epochs, args.epoch_max_new,
                args.disable_thinking, args.seed, preds_p,
                resume_items=bool(args.resume),
                retroactive_damping=float(args.retroactive_damping),
            )
        else:
            rep = evaluate_math_phys_suite(
                model, tok, s, items, args.mode, use_loop, args.num_passes, omega_s,
                args.K, args.temp, args.bs, args.max_new, args.disable_thinking, args.seed, preds_p,
            )
        results["suites"][s] = rep
        _flush()
        print(f"[v2-lever4] {s:18s}: {json.dumps(rep)}", flush=True)

    _flush()
    print(f"[v2-lever4] Saved {out_md} and {out_json}", flush=True)


if __name__ == "__main__":
    main()
