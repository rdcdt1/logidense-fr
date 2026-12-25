"""Track Q35-O1: True `O(1)` Constant-Memory Working Window on Hybrid Gated-DeltaNet `Qwen3.5-4B`!

Tests the "clincher" hypothesis for our "Beyond the KV Cache" paper:
  On `Qwen3.5-4B` (`24` Gated-DeltaNet `O(1)` layers + `8` Full-Attention layers), Tier-2
  Pre-Loop Neurogenesis already eliminates long-term memory KV (`0.00 MB`) and Tier-3 NVMe
  eliminates passive archive VRAM (`51.2B` tokens @ `0.00 MB` VRAM).
  The ONLY remaining `O(L)` KV cache lives in the `8` Full-Attention layers inside the active
  working window (`128 MB` @ `4,096t`, `512 MB` @ `16,384t`).

  Can we cap those `8` Full-Attention layers to a **STRICTLY CONSTANT `O(1)` sliding window**
  (`sink_tokens` + `window_tokens`, e.g., `64 + 512 = 576t = 18.0 MB` FIXED!) while the `24`
  Gated-DeltaNet layers preserve global `O(1)` memory (`49.5 MB` FIXED!) across evicted tokens?

Benchmarks (100% real RTX 4070, paired exact evaluation, zero cherry-picking):
  1. **Needle-in-a-Haystack (`L = 1,024 / 2,048 / 4,096 / 8,192` tokens × `4` depths `15%, 40%, 65%, 90%`):**
     Compares:
       - `Full-KV O(L)` baseline (`8L` full KV)
       - `O(1) Sink64+Win512` (`18.0 MB` FIXED KV + `49.5 MB` DeltaNet = **`67.5 MB` TOTAL `O(1)`** — needles at `15%/40%/65%` of `4k/8k` are **100% EVICTED** from ALL 8 Full-Attn KV layers, testing pure 24L DeltaNet long-range recall!)
       - `O(1) Ultra-Local Sink16+Win64` (`2.5 MB` FIXED KV + `49.5 MB` DeltaNet = **`52.0 MB` TOTAL `O(1)`** — near-0 KV!)
  2. **Long-Horizon Reasoning (`Sealed Lockbox V2 math_l5`, `n = 20 @ 2,048t`):**
     Preserves ONLY the problem prompt in the sink (`S = prompt_len`) and evicts middle thinking
     tokens past `W = 512` (`~16 MB` CoT KV) and `W = 256` (`~8 MB` CoT KV), paired head-to-head
     against Full `O(L)` KV (`2,048t`)!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_qwen35_o1_window.py \\
      --out results/intelligence/qwen35_o1_window.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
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
from eval_lockbox_v2 import _format_chat, grade_item_v2, load_sealed_lockbox_v2
from eval_qwen35_kvfree_cognitive import _qwen35_cache_bytes, _qwen35_device
from fast_qwen35_engine import load_fast_qwen35_marlin


def _evict_full_attn_kv(cache: Any, sink_tokens: int, window_tokens: int) -> int:
    """Evict middle tokens from ONLY Full-Attention `DynamicLayer`s while keeping ALL 24 DeltaNet
    `LinearAttentionLayer`s 100% UNTOUCHED (`O(1)` global state!). Returns post-eviction KV length."""
    cap = int(sink_tokens) + int(window_tokens)
    kept_len = 0
    for lyr in getattr(cache, "layers", []):
        ks = getattr(lyr, "keys", None)
        vs = getattr(lyr, "values", None)
        if isinstance(ks, torch.Tensor) and ks.ndim == 4 and ks.shape[-2] > cap:
            if sink_tokens > 0 and window_tokens > 0:
                lyr.keys = torch.cat([ks[:, :, :sink_tokens, :], ks[:, :, -window_tokens:, :]], dim=-2).contiguous()
                lyr.values = torch.cat([vs[:, :, :sink_tokens, :], vs[:, :, -window_tokens:, :]], dim=-2).contiguous()
            elif window_tokens > 0:
                lyr.keys = ks[:, :, -window_tokens:, :].contiguous()
                lyr.values = vs[:, :, -window_tokens:, :].contiguous()
            else:
                lyr.keys = ks[:, :, :sink_tokens, :].contiguous()
                lyr.values = vs[:, :, :sink_tokens, :].contiguous()
        if isinstance(getattr(lyr, "keys", None), torch.Tensor) and lyr.keys.ndim == 4:
            kept_len = int(lyr.keys.shape[-2])
    return kept_len


@torch.no_grad()
def generate_qwen35_o1_window(
    model: Any,
    tok: Any,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 2048,
    sink_tokens: int | None = None,
    window_tokens: int | None = None,
    prefill_chunk: int = 256,
) -> dict[str, Any]:
    """Chunked prefill + greedy decode with optional `O(1)` Sink+Window KV eviction on ONLY the 8 Full-Attn layers.

    Uses monotonic true `position_ids` (`0, 1, 2, ...`) + exact cache-aligned `cache_position` so RoPE
    relative distances stay exact across eviction while ALL 24 DeltaNet layers retain full `O(1)` state!
    """
    dev = _qwen35_device(model)
    eos_raw = tok.eos_token_id
    eos_ids = {int(eos_raw)} if isinstance(eos_raw, int) else {int(e) for e in (eos_raw or [])}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    bounded = (sink_tokens is not None) and (window_tokens is not None)
    S = int(sink_tokens or 0)
    W = int(window_tokens or 0)

    ids = input_ids.to(dev)
    L_in = int(ids.shape[1])
    pkv: Any = None
    pos_seen = 0
    max_kv_bytes = 0
    max_tot_bytes = 0
    evictions = 0

    t0 = time.perf_counter()
    # 1. Chunked prefill (caps peak KV during long 4k/8k ingestion to O(1) as well!)
    c_sz = max(1, int(prefill_chunk)) if bounded else L_in
    logits_last: torch.Tensor | None = None
    for s0 in range(0, L_in, c_sz):
        chunk = ids[:, s0 : s0 + c_sz]
        clen = int(chunk.shape[1])
        pos_ids = torch.arange(pos_seen, pos_seen + clen, device=dev, dtype=torch.long).unsqueeze(0)
        cache_len_now = pkv.get_seq_length() if pkv is not None else 0
        # Exact chunk causal mask when monotonic `position_ids` > post-eviction `cache_len_now`:
        # every query `i` attends to ALL kept keys `[0..cache_len_now-1]` + causal `[cache_len_now..cache_len_now+i]`.
        if clen > 1 and pos_seen > cache_len_now:
            kv_len = cache_len_now + clen
            q_idx = torch.arange(clen, device=dev).view(clen, 1)
            k_idx = torch.arange(kv_len, device=dev).view(1, kv_len)
            m4d = (k_idx <= (cache_len_now + q_idx)).view(1, 1, clen, kv_len)
            amask: Any = {"full_attention": m4d, "linear_attention": None}
        else:
            amask = None
        out = model(
            input_ids=chunk,
            attention_mask=amask,
            position_ids=pos_ids,
            past_key_values=pkv,
            use_cache=True,
            logits_to_keep=1,
        )
        pkv = out.past_key_values
        logits_last = out.logits[:, -1, :]
        pos_seen += clen
        if bounded:
            before = pkv.get_seq_length()
            after = _evict_full_attn_kv(pkv, S, W)
            if after < before:
                evictions += 1
        cb = _qwen35_cache_bytes(pkv)
        max_kv_bytes = max(max_kv_bytes, cb["full_attn_kv_bytes"])
        max_tot_bytes = max(max_tot_bytes, cb["total_bytes"])

    assert logits_last is not None
    nxt = int(logits_last[0].argmax().item())
    gen: list[int] = []
    t_dec0 = time.perf_counter()

    # 2. Greedy autoregressive decode with exact monotonic `position_ids` + `O(1)` eviction!
    for step_i in range(int(max_new_tokens)):
        if nxt in eos_ids:
            break
        gen.append(nxt)
        step_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        pos_ids = torch.tensor([[pos_seen]], dtype=torch.long, device=dev)
        out = model(
            input_ids=step_t,
            attention_mask={"full_attention": None, "linear_attention": None},
            position_ids=pos_ids,
            past_key_values=pkv,
            use_cache=True,
            logits_to_keep=1,
        )
        pkv = out.past_key_values
        pos_seen += 1
        if bounded and pkv.get_seq_length() > (S + W):
            _evict_full_attn_kv(pkv, S, W)
            evictions += 1
        if step_i % 64 == 0 or step_i == int(max_new_tokens) - 1:
            cb = _qwen35_cache_bytes(pkv)
            max_kv_bytes = max(max_kv_bytes, cb["full_attn_kv_bytes"])
            max_tot_bytes = max(max_tot_bytes, cb["total_bytes"])
        nxt = int(out.logits[0, -1, :].argmax().item())

    final_cb = _qwen35_cache_bytes(pkv)
    el_dec = max(1e-4, time.perf_counter() - t_dec0)
    el_tot = round(time.perf_counter() - t0, 2)
    del pkv
    return {
        "text": tok.decode(gen, skip_special_tokens=True).strip(),
        "n_tokens": len(gen),
        "input_tokens": L_in,
        "total_tokens": pos_seen,
        "evictions": evictions,
        "final_gdn_mb": round(final_cb["gdn_ssm_bytes"] / (1024 ** 2), 2),
        "final_kv_mb": round(final_cb["full_attn_kv_bytes"] / (1024 ** 2), 2),
        "peak_kv_mb": round(max_kv_bytes / (1024 ** 2), 2),
        "peak_total_state_mb": round(max_tot_bytes / (1024 ** 2), 2),
        "decode_tok_s": round(len(gen) / el_dec, 2),
        "wall_s": el_tot,
    }


_FILLER_SENTENCES = [
    "Automated telemetry logs recorded nominal barometric readings across the northern coastal weather observatory during standard shift inspection.",
    "Quarterly municipal transit schedules were updated to reflect seasonal ferry departures and routine bridge maintenance intervals.",
    "Botanical archival notes cataloged perennial fern specimens collected from temperate hillside ravines throughout late autumn.",
    "Regional hydrological bulletins reported steady reservoir levels following moderate rainfall across the upper watershed basin.",
    "Maritime navigation buoys along the outer channel underwent scheduled battery diagnostics and lantern calibration without incident.",
    "Industrial metallurgy summaries described routine annealing temperatures and surface hardness verification for structural steel beams.",
    "Historical cartography journals compared nineteenth-century harbor soundings with contemporary sonar bathymetry surveys.",
    "Agricultural extension newsletters outlined crop rotation timelines and soil moisture monitoring practices for highland orchards.",
]


def _build_niah_prompt(tok: Any, target_len: int, depth_frac: float, code_key: str, code_val: str) -> tuple[str, bool]:
    needle = f"CRITICAL ARCHIVE RECORD: The secret override passcode for Vault {code_key} is {code_val}."
    header = (
        "<|im_start|>system\nYou are a precise archive reader. Read the entire document carefully and answer "
        "the question with ONLY the exact passcode value.<|im_end|>\n<|im_start|>user\nDocument:\n"
    )
    footer = f"\n\nQuestion: What is the exact secret override passcode for Vault {code_key}? Reply with ONLY the passcode.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    h_len = len(tok.encode(header, add_special_tokens=False))
    f_len = len(tok.encode(footer, add_special_tokens=False))
    n_len = len(tok.encode(needle, add_special_tokens=False))
    budget = max(64, int(target_len) - h_len - f_len - n_len)

    # Build filler chunks to exact approximate token budget
    sent_lens = [len(tok.encode(s + " ", add_special_tokens=False)) for s in _FILLER_SENTENCES]
    before_budget = int(budget * float(depth_frac))
    after_budget = max(0, budget - before_budget)

    before_parts: list[str] = []
    acc = 0
    idx = 0
    while acc < before_budget:
        before_parts.append(_FILLER_SENTENCES[idx % len(_FILLER_SENTENCES)])
        acc += sent_lens[idx % len(sent_lens)]
        idx += 1

    after_parts: list[str] = []
    acc2 = 0
    while acc2 < after_budget:
        after_parts.append(_FILLER_SENTENCES[idx % len(_FILLER_SENTENCES)])
        acc2 += sent_lens[idx % len(sent_lens)]
        idx += 1

    full = header + " ".join(before_parts) + f"\n{needle}\n" + " ".join(after_parts) + footer
    return full, True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--math-n", type=int, default=20)
    ap.add_argument("--math-max-new", type=int, default=2048)
    ap.add_argument("--out", default="results/intelligence/qwen35_o1_window.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    # Pure inference benchmark -> use ultra-fast W8 Marlin lm_head + CPU embed (~2.5 GB VRAM!)
    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    dev = _qwen35_device(model)

    # =========================================================================
    # Benchmark 1: Needle-in-a-Haystack (`L = 1024, 2048, 4096, 8192` × `4` depths)
    # =========================================================================
    print("\n=== [Benchmark 1: Qwen3.5-4B O(1) Bounded-KV Needle-in-a-Haystack (Evicted from 8L KV, Preserved in 24L DeltaNet!)] ===", flush=True)
    niah_arms = [
        ("full_kv_OL", None, None),
        ("o1_sink64_win512", 64, 512),
        ("o1_sink16_win64_near0kv", 16, 64),
    ]
    lengths = [1024, 2048, 4096, 8192]
    depths = [0.15, 0.40, 0.65, 0.90]
    niah_res: dict[str, Any] = {}

    for arm_name, s_tok, w_tok in niah_arms:
        arm_rows: list[dict[str, Any]] = []
        tot_ok = 0
        evicted_ok = 0
        evicted_tot = 0
        peak_kv_arm = 0.0
        for li, L in enumerate(lengths):
            l_ok = 0
            for di, df in enumerate(depths):
                ckey = f"K{li}{di}"
                cval = f"ORBIT-{317 + li * 101 + di * 37}"
                pstr, _ = _build_niah_prompt(tok, L, df, ckey, cval)
                ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)
                r = generate_qwen35_o1_window(
                    model, tok, ids, max_new_tokens=24, sink_tokens=s_tok, window_tokens=w_tok, prefill_chunk=256
                )
                ok = cval.lower() in r["text"].lower()
                # Was the needle strictly evicted from all 8 Full-Attn KV layers?
                needle_pos = int(r["input_tokens"] * df)
                was_evicted = bool(
                    s_tok is not None and w_tok is not None
                    and needle_pos >= s_tok
                    and (r["input_tokens"] - needle_pos) > w_tok
                )
                tot_ok += int(ok)
                l_ok += int(ok)
                if was_evicted:
                    evicted_tot += 1
                    evicted_ok += int(ok)
                peak_kv_arm = max(peak_kv_arm, r["final_kv_mb"])
                arm_rows.append({
                    "L": L, "actual_in": r["input_tokens"], "depth": df, "code": cval,
                    "ok": ok, "needle_evicted_from_8L_kv": was_evicted,
                    "final_kv_mb": r["final_kv_mb"], "final_gdn_mb": r["final_gdn_mb"],
                    "pred": r["text"][:48],
                })
            print(
                f"  [{arm_name:24s} | L={L:4d}t] hit={l_ok}/{len(depths)} | "
                f"final_kv={arm_rows[-1]['final_kv_mb']:5.2f}MB + 24L_GDN={arm_rows[-1]['final_gdn_mb']:5.2f}MB",
                flush=True,
            )
            _cleanup_cuda()
        niah_res[arm_name] = {
            "total_hit": f"{tot_ok}/{len(arm_rows)}",
            "acc": round(tot_ok / len(arm_rows), 4),
            "strictly_evicted_from_8L_kv_hit": f"{evicted_ok}/{evicted_tot}" if evicted_tot else "n/a",
            "max_final_kv_mb": round(peak_kv_arm, 2),
            "rows": arm_rows,
        }
        print(
            f"  ==> [{arm_name:24s} SUMMARY] total={tot_ok}/{len(arm_rows)} ({100*tot_ok/len(arm_rows):.1f}%) | "
            f"evicted_8L_kv_only_24L_GDN={evicted_ok}/{evicted_tot} | max_final_kv={peak_kv_arm:.2f}MB",
            flush=True,
        )

    # =========================================================================
    # Benchmark 2: Long-Horizon Reasoning (`Sealed Lockbox V2 math_l5`, `n=20 @ 2,048t`)
    # =========================================================================
    print(f"\n=== [Benchmark 2: Sealed Lockbox V2 math_l5 (n={args.math_n} @ {args.math_max_new}t) — Full O(L) KV vs O(1) Bounded KV] ===", flush=True)
    by_suite = load_sealed_lockbox_v2()
    items = by_suite["math_l5"][: int(args.math_n)]

    math_arms = [
        ("full_kv_OL", False, None),
        ("o1_prompt_sink_win512", True, 512),
        ("o1_prompt_sink_win256", True, 256),
    ]
    math_res: dict[str, Any] = {}
    for arm_name, use_o1, win_sz in math_arms:
        ok_cnt = 0
        trunc_cnt = 0
        toks_sum = 0
        kv_peaks: list[float] = []
        tot_peaks: list[float] = []
        per_id: dict[str, bool] = {}
        rows: list[dict[str, Any]] = []
        t_arm = time.perf_counter()
        for idx_i, it in enumerate(items, start=1):
            msgs = [
                {"role": "system", "content": "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}."},
                {"role": "user", "content": str(it["question"])},
            ]
            pstr = _format_chat(tok, msgs, disable_thinking=True)
            p_ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)
            p_len = int(p_ids.shape[1])
            s_tok = p_len if use_o1 else None
            r = generate_qwen35_o1_window(
                model, tok, p_ids, max_new_tokens=int(args.math_max_new),
                sink_tokens=s_tok, window_tokens=win_sz, prefill_chunk=512,
            )
            ok, ans = grade_item_v2(it, "math_l5", r["text"])
            ok_cnt += int(ok)
            toks_sum += r["n_tokens"]
            tr = r["n_tokens"] >= int(args.math_max_new)
            trunc_cnt += int(tr)
            kv_peaks.append(r["final_kv_mb"])
            tot_peaks.append(r["final_kv_mb"] + r["final_gdn_mb"])
            per_id[str(it["id"])] = bool(ok)
            rows.append({
                "id": it["id"], "ok": bool(ok), "ans": ans, "toks": r["n_tokens"],
                "trunc": tr, "evictions": r["evictions"],
                "final_kv_mb": r["final_kv_mb"], "decode_tok_s": r["decode_tok_s"],
            })
            if idx_i % 5 == 0 or idx_i == len(items):
                print(
                    f"  [{arm_name:24s} {idx_i:2d}/{len(items)}] acc={ok_cnt}/{idx_i} ({100*ok_cnt/idx_i:.1f}%) | "
                    f"last={r['n_tokens']:4d}t ({r['decode_tok_s']:4.1f} tok/s) evict={r['evictions']:4d} | "
                    f"final_kv={r['final_kv_mb']:5.2f}MB | vram={_peak_vram_mb():.0f}MB",
                    flush=True,
                )
        el_m = round((time.perf_counter() - t_arm) / 60.0, 2)
        math_res[arm_name] = {
            "n": len(items), "ok": ok_cnt, "pass1": round(ok_cnt / len(items), 4),
            "avg_toks": round(toks_sum / len(items), 1), "trunc_rate": round(trunc_cnt / len(items), 4),
            "avg_final_kv_mb": round(sum(kv_peaks) / len(kv_peaks), 2),
            "max_final_kv_mb": round(max(kv_peaks), 2),
            "max_total_state_mb": round(max(tot_peaks), 2),
            "elapsed_min": el_m, "per_id": per_id, "rows": rows,
        }
        _cleanup_cuda()

    # Paired McNemar comparison vs Full-KV baseline!
    p_full = math_res["full_kv_OL"]["per_id"]
    comp: dict[str, Any] = {}
    for arm_name in ("o1_prompt_sink_win512", "o1_prompt_sink_win256"):
        p_arm = math_res[arm_name]["per_id"]
        w = sum(1 for k in p_full if p_arm[k] and not p_full[k])
        l = sum(1 for k in p_full if p_full[k] and not p_arm[k])
        comp[arm_name] = {
            "full_pass1": math_res["full_kv_OL"]["pass1"],
            "arm_pass1": math_res[arm_name]["pass1"],
            "delta_pp": round(100.0 * (math_res[arm_name]["pass1"] - math_res["full_kv_OL"]["pass1"]), 2),
            "wins": w, "losses": l, "mcnemar_p": round(_exact_mcnemar_p(w, l), 4),
            "kv_reduction_x": round(math_res["full_kv_OL"]["max_final_kv_mb"] / max(0.01, math_res[arm_name]["max_final_kv_mb"]), 2),
        }
        print(
            f"  [Math O(1) vs Full-KV | {arm_name}] {100*comp[arm_name]['full_pass1']:.1f}% -> {100*comp[arm_name]['arm_pass1']:.1f}% "
            f"({comp[arm_name]['delta_pp']:+.1f} pp, +{w}/-{l}, p={comp[arm_name]['mcnemar_p']}) | "
            f"KV {comp[arm_name]['kv_reduction_x']:.2f}x smaller!",
            flush=True,
        )

    out_obj = {
        "benchmark": "Track Q35-O1: True O(1) Constant-Memory Working Window on Hybrid Gated-DeltaNet Qwen3.5-4B",
        "peak_vram_mb": _peak_vram_mb(),
        "benchmark1_niah": niah_res,
        "benchmark2_math_l5": math_res,
        "math_paired_comparison": comp,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Track Q35-O1] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
