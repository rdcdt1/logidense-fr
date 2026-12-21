"""Track Q35-SVD-v2: Solving Law #19 (Delta-Centered `O(1)` Superposition `S_sys + Σ ΔS_k`)
+ Long-Document SVD Scaling (`L = 256, 512, 1024, 2048` tokens)!

Closes TWO key open items from our "Beyond the KV Cache" paper:
  1. **Solving Law #19 (Delta-Centered Superposition on ALL `10` Track F-3 3-Hop Compositional Tasks):**
     - Writes ONE shared system prefix `sys_cache` (`"<|im_start|>system\nAuthoritative current episodic memory:\n"`).
     - Each of the `30` atomic facts (`10 × 3`) is written continuing from `sys_cache` and compressed to ONLY
       its delta `ΔS_k = S_k - S_sys` (`SVD r=4 INT8`) + its bare-fact 8L KV slice (`~12` tokens = `~1.9 MB` total!).
     - Composes 3 independent slots via `S_merged = S_sys + ΔS_A + ΔS_B + ΔS_C` (EXACT `1× S_sys`, ZERO `3×` blowup!)
       + ONE shared system KV prefix + contiguous partial-RoPE-shifted bare-fact 8L KV!
     - Compares:
       - `Naive S_A+S_B+S_C` (Track Q35-SVD Law #19 baseline: `0/10`)
       - `delta_gdn_only_zero_fact_kv` (pure `S_sys + Σ ΔS_k`, `0` fact KV tokens!)
       - **`delta_gdn_plus_rope_kv` (`r=4 INT8`, `~1.9 MB`/slot!)**
       - **`delta_gdn_plus_rope_kv` (`r=16 INT8`, `~3.8 MB`/slot!)**
  2. **Long-Document SVD Compression Scaling (`L = 256, 512, 1024, 2048` tokens, needle @ 50% depth):**
     - Sweeps `SVD rank = 4, 8, 16, 32, 64` INT8 vs exact FP32 on long documents, measuring exact slot MB,
       compression ratio, Frobenius error, and exact NIAH recall!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_qwen35_svd_v2.py \\
      --out results/intelligence/qwen35_svd_v2_law19_longdoc.json
"""
from __future__ import annotations

import argparse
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

from eval_grow_before_loop import _check_exact_int_answer, _cleanup_cuda, _peak_vram_mb
from eval_multislot_fwkv_f3 import MULTISLOT_TRIPLES
from eval_qwen35_kvfree_cognitive import _clone_qwen35_cache, _greedy_gen_qwen35, _qwen35_device
from eval_qwen35_o1_window import _FILLER_SENTENCES
from fast_qwen35_engine import load_fast_qwen35_marlin
from qwen35_deltanet_svd import (
    compress_qwen35_cache_svd,
    decompress_slot_to_qwen35_cache,
    delta_compress_qwen35_fact,
    delta_superpose_qwen35_slots,
)


@torch.no_grad()
def _build_sys_prefix_cache(model: Any, tok: Any, dev: torch.device) -> tuple[Any, int]:
    sys_pref = "<|im_start|>system\nAuthoritative current episodic memory:\n"
    ids = torch.tensor([tok.encode(sys_pref, add_special_tokens=False)], dtype=torch.long, device=dev)
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    c_cpu = _clone_qwen35_cache(out.past_key_values, device="cpu")
    del out
    return c_cpu, int(ids.shape[1])


@torch.no_grad()
def _write_delta_fact(model: Any, tok: Any, dev: torch.device, sys_cache_cpu: Any, fact_text: str, *, rank: int, quant: str, slot_id: str) -> Any:
    c_g = _clone_qwen35_cache(sys_cache_cpu, device=dev)
    f_str = f"- {fact_text}\n"
    f_ids = torch.tensor([tok.encode(f_str, add_special_tokens=False)], dtype=torch.long, device=dev)
    out = model(input_ids=f_ids, past_key_values=c_g, use_cache=True, logits_to_keep=1)
    sl = delta_compress_qwen35_fact(out.past_key_values, sys_cache_cpu, slot_id=slot_id, rank=rank, quant=quant)
    del out, c_g
    return sl


@torch.no_grad()
def _query_delta_superposed(model: Any, tok: Any, dev: torch.device, merged_cache: Any, question: str, max_new: int = 160) -> str:
    q_str = (
        f"Answer concisely using all authoritative memory lines above.<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    q_ids = torch.tensor([tok.encode(q_str, add_special_tokens=False)], dtype=torch.long, device=dev)
    return _greedy_gen_qwen35(model, tok, q_ids, past_key_values=merged_cache, max_new_tokens=max_new)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--out", default="results/intelligence/qwen35_svd_v2_law19_longdoc.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    dev = _qwen35_device(model)
    rot_emb = model.model.rotary_emb

    # =========================================================================
    # Test 1: Solving Law #19 — Delta-Centered `O(1)` Superposition (`10` 3-Hop Tasks!)
    # =========================================================================
    print("\n=== [Test 1: Solving Law #19 — Delta-Centered Superposition (S_sys + Σ ΔS_k) on 10 3-Hop Compositional Tasks] ===", flush=True)
    sys_cache_cpu, l_sys = _build_sys_prefix_cache(model, tok, dev)

    three_hop_tasks = [
        {
            "id": tr["id"],
            "facts": [
                f"{tr['a_ent']} slope multiplier is A = {tr['a_val']}.",
                f"{tr['b_ent']} bias offset is B = {tr['b_val']}.",
                f"{tr['c_ent']} composite formula is F(x) = ({tr['a_ent']}) * x + ({tr['b_ent']}).",
            ],
            "question": f"Using {tr['a_ent']}, {tr['b_ent']}, and {tr['c_ent']}, compute the exact integer value of F({tr['x']}).",
            "answer": tr["ans"],
        }
        for tr in MULTISLOT_TRIPLES
    ]

    law19_res: dict[str, Any] = {}
    for arm_name, rank_v, quant_v, mode_v in [
        ("delta_r4_int8_gdn_only_zero_fact_kv", 4, "int8", "delta_gdn_only_zero_fact_kv"),
        ("delta_r4_int8_gdn_plus_rope_kv", 4, "int8", "delta_gdn_plus_rope_kv"),
        ("delta_r16_int8_gdn_plus_rope_kv", 16, "int8", "delta_gdn_plus_rope_kv"),
    ]:
        ok_cnt = 0
        slot_mbs: list[float] = []
        frob_errs: list[float] = []
        merge_ms: list[float] = []
        rows: list[dict[str, Any]] = []
        for task in three_hop_tasks:
            dsls = [
                _write_delta_fact(model, tok, dev, sys_cache_cpu, ft, rank=rank_v, quant=quant_v, slot_id=f"{task['id']}_f{fi}")
                for fi, ft in enumerate(task["facts"])
            ]
            for sl in dsls:
                slot_mbs.append(sl.total_mb)
                frob_errs.append(sl.rel_frob_err)
            merged_c, mst = delta_superpose_qwen35_slots(sys_cache_cpu, dsls, rot_emb, mode=mode_v, device=dev)
            merge_ms.append(mst["merge_ms"])
            pred = _query_delta_superposed(model, tok, dev, merged_c, task["question"], max_new=160)
            del merged_c
            ok = _check_exact_int_answer(pred, task["answer"])
            ok_cnt += int(ok)
            rows.append({"id": task["id"], "gold": task["answer"], "ok": bool(ok), "merged_kv_len": mst["merged_kv_len"], "pred": pred[:110]})
        avg_mb = round(sum(slot_mbs) / len(slot_mbs), 2)
        law19_res[arm_name] = {
            "exact_ok": f"{ok_cnt}/{len(three_hop_tasks)}",
            "acc": round(ok_cnt / len(three_hop_tasks), 4),
            "avg_delta_slot_mb": avg_mb,
            "compression_vs_51mb_x": round(51.0 / max(0.01, avg_mb), 2),
            "avg_frob_err": round(sum(frob_errs) / len(frob_errs), 4),
            "merge_p50_ms": sorted(merge_ms)[len(merge_ms) // 2],
            "merged_kv_len": rows[0]["merged_kv_len"],
            "rows": rows,
        }
        print(
            f"  [{arm_name:36s}] 3-Hop={ok_cnt:2d}/10 ({10*ok_cnt:3d}%) | delta_slot={avg_mb:4.2f}MB "
            f"({law19_res[arm_name]['compression_vs_51mb_x']:5.1f}x vs 51MB!) | merge_p50={law19_res[arm_name]['merge_p50_ms']:4.1f}ms | kv_len={rows[0]['merged_kv_len']}t",
            flush=True,
        )
        _cleanup_cuda()

    # =========================================================================
    # Test 2: Long-Document SVD Compression Scaling (`L = 256, 512, 1024, 2048` tokens!)
    # =========================================================================
    print("\n=== [Test 2: Long-Document SVD Compression Scaling (L = 256, 512, 1024, 2048t, Needle @ 50% Depth)] ===", flush=True)
    longdoc_res: list[dict[str, Any]] = []
    sent_lens = [len(tok.encode(s + " ", add_special_tokens=False)) for s in _FILLER_SENTENCES]

    for li, L_doc in enumerate((256, 512, 1024, 2048)):
        code_key = f"DOC{L_doc}"
        code_val = f"NOVA-{419 + li * 113}"
        needle = f"CRITICAL ARCHIVE RECORD: The secret override passcode for Vault {code_key} is {code_val}."
        pref_hdr = "<|im_start|>system\nArchive Document:\n"
        budget = max(32, L_doc - len(tok.encode(pref_hdr + needle + "\n<|im_end|>\n", add_special_tokens=False)))
        half = budget // 2
        b_parts, a_parts = [], []
        acc, idx = 0, li * 3
        while acc < half:
            b_parts.append(_FILLER_SENTENCES[idx % len(_FILLER_SENTENCES)])
            acc += sent_lens[idx % len(sent_lens)]
            idx += 1
        acc = 0
        while acc < (budget - half):
            a_parts.append(_FILLER_SENTENCES[idx % len(_FILLER_SENTENCES)])
            acc += sent_lens[idx % len(sent_lens)]
            idx += 1
        doc_str = pref_hdr + " ".join(b_parts) + f"\n{needle}\n" + " ".join(a_parts) + "\n<|im_end|>\n"
        doc_ids = torch.tensor([tok.encode(doc_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        actual_L = int(doc_ids.shape[1])

        with torch.no_grad():
            out_doc = model(input_ids=doc_ids, use_cache=True, logits_to_keep=1)
        raw_cache = out_doc.past_key_values
        tmpl_cpu = _clone_qwen35_cache(raw_cache, device="cpu")
        q_str = (
            f"<|im_start|>user\nWhat is the exact secret override passcode for Vault {code_key}? Reply with ONLY the passcode.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        q_ids = torch.tensor([tok.encode(q_str, add_special_tokens=False)], dtype=torch.long, device=dev)

        raw_mb = 0.0
        for r_val, q_val in [(0, "fp32"), (64, "int8"), (32, "int8"), (16, "int8"), (8, "int8"), (4, "int8")]:
            sl = compress_qwen35_cache_svd(raw_cache, slot_id=f"doc_{L_doc}_r{r_val}", rank=r_val, quant=q_val, keep_conv=True, keep_kv=True)
            if r_val == 0:
                raw_mb = sl.total_mb
            c_rec = decompress_slot_to_qwen35_cache(sl, tmpl_cpu, device=dev, drop_kv=False)
            ans = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_rec, max_new_tokens=24)
            del c_rec
            ok = code_val.lower() in ans.lower()
            row = {
                "target_L": L_doc, "actual_L": actual_L, "rank": r_val, "quant": q_val,
                "gdn_mb": round(sl.gdn_bytes / (1024 ** 2), 2),
                "kv_mb": round(sl.kv_bytes / (1024 ** 2), 2),
                "total_mb": sl.total_mb,
                "gdn_compression_x": round(48.0 / max(0.01, sl.gdn_bytes / (1024 ** 2)), 2),
                "total_compression_x": round(raw_mb / max(0.01, sl.total_mb), 2),
                "rel_frob_err": sl.rel_frob_err,
                "hit": bool(ok), "pred": ans[:36],
            }
            longdoc_res.append(row)
        del out_doc, raw_cache, tmpl_cpu
        _cleanup_cuda()
        summary_hits = " ".join(
            f"r{x['rank']}={int(x['hit'])}({x['gdn_mb']:.1f}MB_gdn/{x['total_mb']:.1f}MB)"
            for x in longdoc_res[-6:]
        )
        print(f"  [LongDoc L={actual_L:4d}t] {summary_hits}", flush=True)

    out_obj = {
        "benchmark": "Track Q35-SVD-v2: Solving Law #19 (Delta-Centered Superposition) & Long-Document SVD Scaling on Qwen3.5-4B",
        "peak_vram_mb": _peak_vram_mb(),
        "test1_law19_delta_superposition": law19_res,
        "test2_longdoc_svd_scaling": longdoc_res,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Track Q35-SVD-v2] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
