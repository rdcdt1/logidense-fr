"""Track I-12: Breaking ALL Single-Model 4B Intelligence Ceilings on `Qwen3.5-4B` via Fast Full-Model CUDAGraph
Selective Deep Full-KV Landing (`math_l5 n=50 @ 12,288t` + `AIME 24/25 n=20 @ 12,288t` + `mmlu_pro_stem n=50 @ 4,096t->8,192t`)!

Why `Qwen3.5-4B` Unlocks Deep `12,288t` Full-KV Natively on a Single 8 GB RTX 4070:
  - Only `8/32` layers are full attention (`32 KB/tok` KV = `4.50x` smaller than `Qwen3-4B`'s `144 KB/tok`!).
  - Full-KV at `12,288t` is only `~393 MB` per stream (fitting `bs=3` inside `~4.6 GB` VRAM with ZERO PCIe spill!).
  - Combined with `fast_qwen35_engine.generate_qwen35_cudagraph` (W4 Marlin + untied W8 `lm_head` + CPU `embed_tokens`
    + fused Triton `causal_conv1d_update` + full-model `CUDAGraph`), decode jumps from `10-20 tok/s` eager to
    `~150-205 agg tok/s` (`~10x` speedup, bit-exact greedy parity!).

Targets (ZERO wasted compute — re-running ONLY still-truncated items from Tracks I-11 & Q35-PP-v2):
  1. `math_l5` (`n=50`): `10` remaining truncated items from Track I-11 (`full_kv_OL @ 4,096t = 37/50 = 74.0%`,
     `36/40 = 90.0%` finished-only precision) -> landed at **`12,288t` Full-KV**.
  2. `AIME 24/25` (`n=20`): `15` remaining truncated items from Track I-11 (`O(1) Win1024 @ 4,096t = 5/20 = 25.0%`,
     `5/5 = 100.0%` finished precision) -> switched from `O(1)` eviction to **`12,288t` Full-KV**.
  3. `mmlu_pro_stem` (`n=50`): `19` remaining truncated items from Track Q35-PP-v2 (`1,536t = 29/50 = 58.0%`,
     `26/31 = 83.9%` finished precision) -> landed at **`4,096t` Full-KV** (plus automatic `8,192t` pass if any remain truncated!).
  4. Offline Complementarity Cascade Analysis: `Qwen3.5-4B` vs `Qwen3-4B Coda-PP-v1` (`Union` + Zero-Oracle Truncation Fallback).

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_qwen35_deep_landing_i12.py \\
      --out results/intelligence/qwen35_deep_landing_i12.json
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

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from fast_qwen35_engine import generate_qwen35_cudagraph, load_fast_qwen35_marlin


def _get_eos_list(tok: Any) -> list[int]:
    eos_raw = tok.eos_token_id
    eos_list = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_list:
        eos_list.append(im_end)
    return eos_list


def _build_prompt(tok: Any, it: dict[str, Any], suite: str) -> str:
    if suite == "math_l5":
        msgs = [
            {"role": "system", "content": "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}."},
            {"role": "user", "content": str(it["question"])},
        ]
    elif suite == "aime_24_25":
        msgs = [
            {"role": "system", "content": "Solve the AIME competition math problem step by step concisely and put your final integer answer in \\boxed{...}."},
            {"role": "user", "content": str(it["question"])},
        ]
    else:
        msgs = item_messages_v2(it, suite)
    return _format_chat(tok, msgs, disable_thinking=True)


@torch.no_grad()
def _verify_left_pad_cudagraph_parity(model: Any, tok: Any, eos_list: list[int]) -> bool:
    """Verify left-padded B=2 CUDAGraph matches eager B=1 on the SHORTER (left-padded!) prompt."""
    p_long = _format_chat(
        tok,
        [
            {"role": "system", "content": "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}."},
            {"role": "user", "content": "Find the sum of all positive integers n such that n^2 + 3n + 2 is divisible by n + 5. Show every step clearly."},
        ],
        disable_thinking=True,
    )
    p_short = _format_chat(
        tok,
        [
            {"role": "system", "content": "Solve concisely and put your answer in \\boxed{...}."},
            {"role": "user", "content": "Compute 7^3 mod 13."},
        ],
        disable_thinking=True,
    )
    tok.padding_side = "left"
    enc_s = tok([p_short], return_tensors="pt", add_special_tokens=False)
    ref = model.generate(
        input_ids=enc_s["input_ids"].cuda(),
        max_new_tokens=48,
        do_sample=False,
        eos_token_id=eos_list,
        pad_token_id=int(tok.pad_token_id),
    )
    ref_ids = ref[0, enc_s["input_ids"].shape[1] :].tolist()

    enc2 = tok([p_long, p_short], return_tensors="pt", padding=True, add_special_tokens=False)
    left_pads = (enc2["attention_mask"] == 0).sum(dim=1).tolist()
    r2 = generate_qwen35_cudagraph(
        model,
        enc2["input_ids"],
        attention_mask=enc2["attention_mask"],
        max_new_tokens=48,
        eos_token_id=eos_list,
        pad_token_id=int(tok.pad_token_id),
        max_cache_cap=1024,
    )
    cg_ids = r2["sequences"][1, enc2["input_ids"].shape[1] :].tolist()
    n_cmp = min(len(ref_ids), len(cg_ids))
    match = sum(1 for a, b in zip(ref_ids[:n_cmp], cg_ids[:n_cmp]) if a == b)
    ok = (n_cmp > 0) and (match == n_cmp)
    print(
        f"[Parity Check] Left-padded B=2 item1 (pad={left_pads[1]}t): {match}/{n_cmp} exact token match "
        f"| B=2 speed={r2['decode_tok_s']} agg tok/s | PASS={ok}",
        flush=True,
    )
    del ref, r2
    _cleanup_cuda()
    return ok


@torch.no_grad()
def _run_cudagraph_batches(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    suite: str,
    *,
    max_new: int,
    bs: int,
    eos_list: list[int],
    label: str,
) -> list[dict[str, Any]]:
    tok.padding_side = "left"
    prompts = [_build_prompt(tok, it, suite) for it in items]
    # Sort by prompt length so left-padding waste inside each batch is minimal!
    order = sorted(range(len(items)), key=lambda i: len(prompts[i]))
    results_by_orig: dict[int, dict[str, Any]] = {}

    t0 = time.perf_counter()
    done = 0
    ok_acc = 0
    tr_acc = 0

    for s0 in range(0, len(order), int(bs)):
        idxs = order[s0 : s0 + int(bs)]
        b_items = [items[i] for i in idxs]
        b_prompts = [prompts[i] for i in idxs]
        enc = tok(b_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        inp = enc["input_ids"]
        amask = enc["attention_mask"] if len(idxs) > 1 else None
        in_len = int(inp.shape[1])
        cap = in_len + int(max_new) + 32

        r = generate_qwen35_cudagraph(
            model,
            inp,
            attention_mask=amask,
            max_new_tokens=int(max_new),
            eos_token_id=eos_list,
            pad_token_id=int(tok.pad_token_id),
            max_cache_cap=cap,
        )
        seqs = r["sequences"].cpu()
        dec_tps = float(r["decode_tok_s"])
        dec_s = float(r["decode_s"])
        del r
        gc.collect()
        torch.cuda.empty_cache()

        for bi, orig_i in enumerate(idxs):
            it = b_items[bi]
            gen_ids = seqs[bi, in_len:].tolist()
            trimmed: list[int] = []
            hit_eos = False
            for tid in gen_ids:
                if tid in eos_list or tid == int(tok.pad_token_id):
                    hit_eos = True
                    break
                trimmed.append(tid)
            txt = tok.decode(trimmed, skip_special_tokens=True).strip()
            nt = len(trimmed)
            tr = (not hit_eos) and (nt >= int(max_new) - 2)
            ok, ans = grade_item_v2(it, suite, txt)
            ok_acc += int(ok)
            tr_acc += int(tr)
            done += 1
            kv_mb = round((in_len + nt) * 32.0 / 1024.0, 2)
            results_by_orig[orig_i] = {
                "id": it["id"],
                "ok": bool(ok),
                "ans": str(ans)[:48],
                "gold": str(it.get("answer", it.get("gold", "")))[:48],
                "toks": nt,
                "prompt_toks": int((amask[bi].sum().item()) if amask is not None else in_len),
                "trunc": bool(tr),
                "hit_eos": bool(hit_eos),
                "est_full_kv_mb": kv_mb,
                "tail_text": txt[-1200:] if len(txt) > 1200 else txt,
            }

        el_m = (time.perf_counter() - t0) / 60.0
        print(
            f"  [{label:20s} {done:2d}/{len(items)}] ok={ok_acc}/{done} | trunc={tr_acc}/{done} | "
            f"batch_spd={dec_tps:5.1f} agg tok/s ({dec_s:5.1f}s) | el={el_m:.1f}m | vram={_peak_vram_mb():.0f}MB",
            flush=True,
        )

    return [results_by_orig[i] for i in range(len(items))]


def _load_qwen3_per_id(path: str, arm: str, suite: str) -> dict[str, dict[str, Any]]:
    """Extract per-ID {ok, trunc} map from Qwen3-4B JSON artifacts (`ultra_horizon_8192` or `unlimited_io_ceiling`)."""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    stages = d.get("stages", {}).get(arm, {}).get(suite, {})
    out: dict[str, dict[str, Any]] = {}
    # Case 1: unlimited_io_ceiling style (`per_item` directly inside stages[arm][suite])
    if isinstance(stages, dict) and "per_item" in stages:
        for it in stages["per_item"]:
            iid = str(it.get("id", it.get("item_id", "")))
            out[iid] = {
                "ok": bool(it.get("correct", it.get("ok", False))),
                "trunc": bool(it.get("still_truncated_unlimited", it.get("still_truncated", it.get("truncated", False)))),
            }
        return out
    # Case 2: ultra_horizon_8192 style (`stage_6144_to_8192` -> `per_item`)
    for st_k in ("stage_6144_to_8192", "stage_4096_to_6144"):
        sub = stages.get(st_k, {})
        if isinstance(sub, dict):
            rows = sub.get("per_item") or sub.get("all_items") or sub.get("items") or []
            for it in rows:
                iid = str(it.get("id", it.get("item_id", "")))
                if iid and iid not in out:
                    out[iid] = {
                        "ok": bool(it.get("correct", it.get("ok", False))),
                        "trunc": bool(it.get("still_truncated_target", it.get("still_truncated", it.get("truncated", False)))),
                    }
    return out


def _compute_cascade(
    q35_map: dict[str, dict[str, Any]],
    q3_map: dict[str, dict[str, Any]],
    suite_ids: list[str],
) -> dict[str, Any]:
    common = [i for i in suite_ids if i in q35_map and i in q3_map]
    if not common:
        return {"n_common": 0}
    n = len(common)
    q35_ok = sum(1 for i in common if q35_map[i]["ok"])
    q3_ok = sum(1 for i in common if q3_map[i]["ok"])
    union_ok = sum(1 for i in common if q35_map[i]["ok"] or q3_map[i]["ok"])
    both_ok = sum(1 for i in common if q35_map[i]["ok"] and q3_map[i]["ok"])
    q35_only = sum(1 for i in common if q35_map[i]["ok"] and not q3_map[i]["ok"])
    q3_only = sum(1 for i in common if q3_map[i]["ok"] and not q35_map[i]["ok"])
    # Zero-oracle Truncation-Fallback Cascade: use Qwen3.5 unless Qwen3.5 truncated, then fall back to Qwen3!
    fb_ok = 0
    fb_triggers = 0
    for i in common:
        if q35_map[i]["trunc"]:
            fb_triggers += 1
            fb_ok += int(q3_map[i]["ok"])
        else:
            fb_ok += int(q35_map[i]["ok"])
    return {
        "n_common": n,
        "qwen35_ok": q35_ok,
        "qwen35_pass1": round(q35_ok / n, 4),
        "qwen3_ok": q3_ok,
        "qwen3_pass1": round(q3_ok / n, 4),
        "q35_vs_q3_wins": q35_only,
        "q35_vs_q3_losses": q3_only,
        "q35_vs_q3_mcnemar_p": round(_exact_mcnemar_p(q35_only, q3_only), 4),
        "both_ok": both_ok,
        "oracle_union_ok": union_ok,
        "oracle_union_pass1": round(union_ok / n, 4),
        "zero_oracle_trunc_fallback_triggers": fb_triggers,
        "zero_oracle_trunc_fallback_ok": fb_ok,
        "zero_oracle_trunc_fallback_pass1": round(fb_ok / n, 4),
    }


def _save_json(path: str, obj: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--math-max-new", type=int, default=12288)
    ap.add_argument("--aime-max-new", type=int, default=12288)
    ap.add_argument("--mmlu-max-new", type=int, default=4096)
    ap.add_argument("--mmlu-deep-max-new", type=int, default=8192)
    ap.add_argument("--bs-deep", type=int, default=3)
    ap.add_argument("--bs-4k", type=int, default=4)
    ap.add_argument("--out", default="results/intelligence/qwen35_deep_landing_i12.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    eos_list = _get_eos_list(tok)

    # Verify left-padded CUDAGraph exactness before launching any batch > 1!
    left_pad_ok = _verify_left_pad_cudagraph_parity(model, tok, eos_list)
    bs_deep = int(args.bs_deep) if left_pad_ok else 1
    bs_4k = int(args.bs_4k) if left_pad_ok else 1
    if not left_pad_ok:
        print("[WARNING] Left-padded B>1 parity mismatch; falling back safely to bs=1 CUDAGraph!", flush=True)

    by_suite = load_sealed_lockbox_v2()

    # Load prior baselines cleanly
    with open(os.path.join(ROOT, "results/intelligence/qwen35_pp_v2_lockbox_n50.json"), "r", encoding="utf-8") as f:
        d_ppv2 = json.load(f)
    with open(os.path.join(ROOT, "results/intelligence/qwen35_4096_o1_intelligence_i11.json"), "r", encoding="utf-8") as f:
        d_i11 = json.load(f)

    out_obj: dict[str, Any] = {
        "benchmark": "Track I-12: Qwen3.5-4B Fast CUDAGraph Selective Deep Full-KV Landing (math_l5 12k + AIME 12k + mmlu_pro_stem 4k->8k)",
        "left_pad_cudagraph_parity": left_pad_ok,
        "bs_deep": bs_deep,
        "bs_4k": bs_4k,
    }

    # =========================================================================
    # Part 1: math_l5 (n=50) -> Selective 12,288t Full-KV Landing on 10 Remaining Truncated Items
    # =========================================================================
    math_items = by_suite["math_l5"][:50]
    m1536_by_id = {str(r["id"]): r for r in d_ppv2["base_t1"]["math_l5"]["rows"]}
    m4096_tr_by_id = {str(r["id"]): r for r in d_i11["math_l5_n50_4096t"]["full_kv_OL"]["truncated_rows"]}

    # Assemble exact 4,096t state for all 50 items
    math_state: dict[str, dict[str, Any]] = {}
    for it in math_items:
        iid = str(it["id"])
        if iid in m4096_tr_by_id:
            r = m4096_tr_by_id[iid]
            math_state[iid] = {"ok": bool(r["ok"]), "trunc": bool(r["trunc"]), "toks": int(r["toks"]), "stage": "4096t"}
        else:
            r = m1536_by_id[iid]
            math_state[iid] = {"ok": bool(r["ok"]), "trunc": bool(r["trunc"]), "toks": int(r["toks"]), "stage": "1536t"}

    math_trunc_items = [it for it in math_items if math_state[str(it["id"])]["trunc"]]
    print(f"\n=== [Part 1: math_l5 Selective {args.math_max_new}t Full-KV Landing on {len(math_trunc_items)} Truncated Items (bs={bs_deep})] ===", flush=True)
    t_p1 = time.perf_counter()
    math_new_rows = _run_cudagraph_batches(
        model, tok, math_trunc_items, "math_l5", max_new=int(args.math_max_new), bs=bs_deep, eos_list=eos_list, label="I-12 math_l5 12k"
    )
    for r in math_new_rows:
        math_state[str(r["id"])] = {"ok": bool(r["ok"]), "trunc": bool(r["trunc"]), "toks": int(r["toks"]), "stage": f"{args.math_max_new}t"}

    # Exact horizon curve across 1,536t -> 4,096t -> 8,192t -> 12,288t
    m_ok_12k = sum(1 for v in math_state.values() if v["ok"])
    m_fin_12k = sum(1 for v in math_state.values() if not v["trunc"])
    m_fin_ok_12k = sum(1 for v in math_state.values() if (not v["trunc"]) and v["ok"])
    m_tr_12k = sum(1 for v in math_state.values() if v["trunc"])
    # Exact <= 8,192t score: items from 12k stage that finished within <=8,192t count as landed; >8,192t count as not landed (fallback to 4k status)
    m_ok_8k = 0
    for it in math_items:
        iid = str(it["id"])
        st = math_state[iid]
        if st["stage"] == f"{args.math_max_new}t":
            if (not st["trunc"]) and st["toks"] <= 8192:
                m_ok_8k += int(st["ok"])
            else:
                m_ok_8k += int(m4096_tr_by_id[iid]["ok"])
        else:
            m_ok_8k += int(st["ok"])

    out_obj["math_l5_n50"] = {
        "n": 50,
        "pass1_1536t": 0.56,
        "pass1_4096t": 0.74,
        "ok_8192t": m_ok_8k,
        "pass1_8192t": round(m_ok_8k / 50.0, 4),
        "ok_12288t": m_ok_12k,
        "pass1_12288t": round(m_ok_12k / 50.0, 4),
        "delta_vs_4096t_pp": round(100.0 * (m_ok_12k / 50.0 - 0.74), 2),
        "finished_n": m_fin_12k,
        "finished_only_ok": m_fin_ok_12k,
        "finished_only_prec": round(m_fin_ok_12k / max(1, m_fin_12k), 4),
        "still_truncated": m_tr_12k,
        "elapsed_min": round((time.perf_counter() - t_p1) / 60.0, 2),
        "landed_rows": math_new_rows,
        "per_id_50": math_state,
    }
    print(
        f"  ==> [Part 1 DONE] math_l5 n=50: 1.5k=56.0% -> 4k=74.0% -> 8k={2*m_ok_8k:.1f}% ({m_ok_8k}/50) -> "
        f"12k={2*m_ok_12k:.1f}% ({m_ok_12k}/50) | fin_prec={m_fin_ok_12k}/{m_fin_12k} ({100*m_fin_ok_12k/max(1,m_fin_12k):.1f}%) | trunc={m_tr_12k}/50",
        flush=True,
    )
    _save_json(args.out, out_obj)

    # =========================================================================
    # Part 2: AIME 24/25 (n=20) -> 12,288t Full-KV Landing on 15 Truncated Items
    # =========================================================================
    aime_items = by_suite["aime_24_25"][:20]
    a4096_by_id = {str(r["id"]): r for r in d_i11["aime_24_25_n20_4096t_o1"]["rows"]}
    aime_state: dict[str, dict[str, Any]] = {}
    for it in aime_items:
        iid = str(it["id"])
        r = a4096_by_id[iid]
        aime_state[iid] = {"ok": bool(r["ok"]), "trunc": bool(r["trunc"]), "toks": int(r["toks"]), "stage": "4096t_o1"}

    aime_trunc_items = [it for it in aime_items if aime_state[str(it["id"])]["trunc"]]
    print(f"\n=== [Part 2: AIME 24/25 Full-KV {args.aime_max_new}t Landing on {len(aime_trunc_items)} Truncated Items (bs={bs_deep})] ===", flush=True)
    t_p2 = time.perf_counter()
    aime_new_rows = _run_cudagraph_batches(
        model, tok, aime_trunc_items, "aime_24_25", max_new=int(args.aime_max_new), bs=bs_deep, eos_list=eos_list, label="I-12 AIME 12k"
    )
    for r in aime_new_rows:
        aime_state[str(r["id"])] = {"ok": bool(r["ok"]), "trunc": bool(r["trunc"]), "toks": int(r["toks"]), "stage": f"{args.aime_max_new}t_full"}

    a_ok_12k = sum(1 for v in aime_state.values() if v["ok"])
    a_fin_12k = sum(1 for v in aime_state.values() if not v["trunc"])
    a_fin_ok_12k = sum(1 for v in aime_state.values() if (not v["trunc"]) and v["ok"])
    a_tr_12k = sum(1 for v in aime_state.values() if v["trunc"])
    a_ok_4k_full = sum(
        1 for iid, st in aime_state.items()
        if (st["stage"] == "4096t_o1" and st["ok"]) or ((not st["trunc"]) and st["toks"] <= 4096 and st["ok"])
    )
    a_ok_8k_full = sum(
        1 for iid, st in aime_state.items()
        if (st["stage"] == "4096t_o1" and st["ok"]) or ((not st["trunc"]) and st["toks"] <= 8192 and st["ok"])
    )

    out_obj["aime_24_25_n20"] = {
        "n": 20,
        "pass1_4096t_o1": 0.25,
        "ok_4096t_full": a_ok_4k_full,
        "pass1_4096t_full": round(a_ok_4k_full / 20.0, 4),
        "ok_8192t_full": a_ok_8k_full,
        "pass1_8192t_full": round(a_ok_8k_full / 20.0, 4),
        "ok_12288t_full": a_ok_12k,
        "pass1_12288t_full": round(a_ok_12k / 20.0, 4),
        "delta_vs_4096t_o1_pp": round(100.0 * (a_ok_12k / 20.0 - 0.25), 2),
        "finished_n": a_fin_12k,
        "finished_only_ok": a_fin_ok_12k,
        "finished_only_prec": round(a_fin_ok_12k / max(1, a_fin_12k), 4),
        "still_truncated": a_tr_12k,
        "elapsed_min": round((time.perf_counter() - t_p2) / 60.0, 2),
        "landed_rows": aime_new_rows,
        "per_id_20": aime_state,
    }
    print(
        f"  ==> [Part 2 DONE] AIME 24/25 n=20: 4k_O1=25.0% -> 4k_Full={5*a_ok_4k_full:.1f}% ({a_ok_4k_full}/20) -> "
        f"8k_Full={5*a_ok_8k_full:.1f}% ({a_ok_8k_full}/20) -> 12k_Full={5*a_ok_12k:.1f}% ({a_ok_12k}/20) | "
        f"fin_prec={a_fin_ok_12k}/{a_fin_12k} ({100*a_fin_ok_12k/max(1,a_fin_12k):.1f}%) | trunc={a_tr_12k}/20",
        flush=True,
    )
    _save_json(args.out, out_obj)

    # =========================================================================
    # Part 3: mmlu_pro_stem (n=50) -> Selective 4,096t (and auto 8,192t if needed) Full-KV Landing
    # =========================================================================
    mmlu_items = by_suite["mmlu_pro_stem"][:50]
    u1536_by_id = {str(r["id"]): r for r in d_ppv2["base_t1"]["mmlu_pro_stem"]["rows"]}
    mmlu_state: dict[str, dict[str, Any]] = {
        str(it["id"]): {"ok": bool(u1536_by_id[str(it["id"])]["ok"]), "trunc": bool(u1536_by_id[str(it["id"])]["trunc"]), "toks": int(u1536_by_id[str(it["id"])]["toks"]), "stage": "1536t"}
        for it in mmlu_items
    }
    mmlu_trunc_items = [it for it in mmlu_items if mmlu_state[str(it["id"])]["trunc"]]
    print(f"\n=== [Part 3: mmlu_pro_stem Selective {args.mmlu_max_new}t Full-KV Landing on {len(mmlu_trunc_items)} Truncated Items (bs={bs_4k})] ===", flush=True)
    t_p3 = time.perf_counter()
    mmlu_4k_rows = _run_cudagraph_batches(
        model, tok, mmlu_trunc_items, "mmlu_pro_stem", max_new=int(args.mmlu_max_new), bs=bs_4k, eos_list=eos_list, label="I-12 mmlu 4k"
    )
    for r in mmlu_4k_rows:
        mmlu_state[str(r["id"])] = {"ok": bool(r["ok"]), "trunc": bool(r["trunc"]), "toks": int(r["toks"]), "stage": f"{args.mmlu_max_new}t"}

    u_ok_4k = sum(1 for v in mmlu_state.values() if v["ok"])
    u_fin_4k = sum(1 for v in mmlu_state.values() if not v["trunc"])
    u_fin_ok_4k = sum(1 for v in mmlu_state.values() if (not v["trunc"]) and v["ok"])
    u_tr_4k = sum(1 for v in mmlu_state.values() if v["trunc"])

    # Auto-land any still-truncated mmlu_pro_stem items at 8,192t!
    mmlu_8k_rows: list[dict[str, Any]] = []
    mmlu_still_tr = [it for it in mmlu_items if mmlu_state[str(it["id"])]["trunc"]]
    if mmlu_still_tr and int(args.mmlu_deep_max_new) > int(args.mmlu_max_new):
        print(f"  [Part 3b] Landing {len(mmlu_still_tr)} still-truncated mmlu_pro_stem items at {args.mmlu_deep_max_new}t (bs={bs_deep})...", flush=True)
        mmlu_8k_rows = _run_cudagraph_batches(
            model, tok, mmlu_still_tr, "mmlu_pro_stem", max_new=int(args.mmlu_deep_max_new), bs=bs_deep, eos_list=eos_list, label="I-12 mmlu 8k"
        )
        for r in mmlu_8k_rows:
            mmlu_state[str(r["id"])] = {"ok": bool(r["ok"]), "trunc": bool(r["trunc"]), "toks": int(r["toks"]), "stage": f"{args.mmlu_deep_max_new}t"}

    u_ok_8k = sum(1 for v in mmlu_state.values() if v["ok"])
    u_fin_8k = sum(1 for v in mmlu_state.values() if not v["trunc"])
    u_fin_ok_8k = sum(1 for v in mmlu_state.values() if (not v["trunc"]) and v["ok"])
    u_tr_8k = sum(1 for v in mmlu_state.values() if v["trunc"])

    out_obj["mmlu_pro_stem_n50"] = {
        "n": 50,
        "pass1_1536t": 0.58,
        "ok_4096t": u_ok_4k,
        "pass1_4096t": round(u_ok_4k / 50.0, 4),
        "finished_n_4096t": u_fin_4k,
        "finished_only_prec_4096t": round(u_fin_ok_4k / max(1, u_fin_4k), 4),
        "still_truncated_4096t": u_tr_4k,
        "ok_8192t": u_ok_8k,
        "pass1_8192t": round(u_ok_8k / 50.0, 4),
        "finished_n_8192t": u_fin_8k,
        "finished_only_prec_8192t": round(u_fin_ok_8k / max(1, u_fin_8k), 4),
        "still_truncated_8192t": u_tr_8k,
        "delta_vs_1536t_pp": round(100.0 * (u_ok_8k / 50.0 - 0.58), 2),
        "elapsed_min": round((time.perf_counter() - t_p3) / 60.0, 2),
        "landed_4k_rows": mmlu_4k_rows,
        "landed_8k_rows": mmlu_8k_rows,
        "per_id_50": mmlu_state,
    }
    print(
        f"  ==> [Part 3 DONE] mmlu_pro_stem n=50: 1.5k=58.0% -> 4k={2*u_ok_4k:.1f}% ({u_ok_4k}/50, tr={u_tr_4k}) -> "
        f"8k={2*u_ok_8k:.1f}% ({u_ok_8k}/50, tr={u_tr_8k}) | fin_prec={u_fin_ok_8k}/{u_fin_8k} ({100*u_fin_ok_8k/max(1,u_fin_8k):.1f}%)",
        flush=True,
    )

    # =========================================================================
    # Part 4: Offline Complementarity Cascade (`Qwen3.5-4B` + `Qwen3-4B Coda-PP-v1`)
    # =========================================================================
    u8_path = os.path.join(ROOT, "results/intelligence/ultra_horizon_8192.json")
    uinf_path = os.path.join(ROOT, "results/intelligence/unlimited_io_ceiling.json")
    cascades = {
        "math_l5_vs_qwen3_coda_8k": _compute_cascade(
            math_state, _load_qwen3_per_id(u8_path, "coda_t3", "math_l5"), [str(it["id"]) for it in math_items]
        ),
        "math_l5_vs_qwen3_coda_26k": _compute_cascade(
            math_state, _load_qwen3_per_id(uinf_path, "coda_t3", "math_l5"), [str(it["id"]) for it in math_items]
        ),
        "aime_vs_qwen3_coda_8k": _compute_cascade(
            aime_state, _load_qwen3_per_id(u8_path, "coda_t3", "aime_24_25"), [str(it["id"]) for it in aime_items]
        ),
        "aime_vs_qwen3_coda_26k": _compute_cascade(
            aime_state, _load_qwen3_per_id(uinf_path, "coda_t3", "aime_24_25"), [str(it["id"]) for it in aime_items]
        ),
        "mmlu_vs_qwen3_coda_8k": _compute_cascade(
            mmlu_state, _load_qwen3_per_id(u8_path, "coda_t3", "mmlu_pro_stem"), [str(it["id"]) for it in mmlu_items]
        ),
    }
    out_obj["offline_cascade_qwen35_plus_qwen3"] = cascades
    out_obj["peak_vram_mb"] = _peak_vram_mb()
    out_obj["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    _save_json(args.out, out_obj)

    print("\n=== [Part 4: Offline Complementarity Cascade Summary] ===", flush=True)
    for k, v in cascades.items():
        if v.get("n_common", 0) > 0:
            print(
                f"  {k:28s}: Q3.5={100*v['qwen35_pass1']:.1f}% vs Q3={100*v['qwen3_pass1']:.1f}% "
                f"(+{v['q35_vs_q3_wins']}/-{v['q35_vs_q3_losses']}, p={v['q35_vs_q3_mcnemar_p']}) | "
                f"Zero-Oracle Fallback={100*v['zero_oracle_trunc_fallback_pass1']:.1f}% (trig={v['zero_oracle_trunc_fallback_triggers']}) | "
                f"Oracle Union={100*v['oracle_union_pass1']:.1f}%",
                flush=True,
            )
    print(f"\n[Track I-12] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Elapsed={out_obj['elapsed_s']}s | Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
