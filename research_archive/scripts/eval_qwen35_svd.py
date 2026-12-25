"""Track Q35-SVD: Live RTX 4070 Evaluation of DeltaNet Low-Rank SVD Compression (Solving Law #17!)
& True `O(1)` Analytic Multi-Memory Superposition (`S_A + S_B + S_C`) on `Qwen3.5-4B`!

Tests:
  1. **Solving Law #17 (Rank & Quantization Sweep on `5` Unseen `NOVEL_DOMAINS` + `5` Overwrites):**
     Compresses `Qwen3.5-4B`'s `50.81 MB` Tier-1 hybrid slot (`49.50 MB` GDN + `1.31 MB` KV) down to:
       - `Exact FP32` (`50.81 MB`, `1.0x`)
       - `SVD r=32 BF16` (`~14.8 MB`, `3.4x`)
       - `SVD r=16 BF16` (`~8.8 MB`, `5.8x`)
       - `SVD r=16 INT8` (`~5.1 MB`, `10.0x`)
       - `SVD r=8  INT8` (`~3.6 MB`, `14.1x`)
       - `SVD r=4  INT8` (`~2.8 MB`, `18.1x`)
     Measures exact slot MB, Frobenius error, decompress latency, and exact `direct / app / overwrite`!
  2. **True `O(1)` Analytic DeltaNet Superposition (`S_A + S_B + S_C`) on `10` 3-Hop Compositional Tasks (`30` Atomic Slots!):**
     Compares:
       - `Arm A (gdn_only_zero_kv)`: **`0` KV tokens on all 8 Full-Attn layers** — tests PURE `24L` DeltaNet `S_A + S_B + S_C` linear associative superposition!
       - `Arm B (gdn_plus_rope_kv, SVD r=16 INT8)`: `O(1)` DeltaNet `S_A + S_B + S_C` + partial-RoPE-shifted `8L` KV from `~5 MB` compressed slots!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_qwen35_svd.py \\
      --out results/intelligence/qwen35_svd_superposition.json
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

from eval_fwem_f1 import HELD_OUT_UPDATE_EPISODES
from eval_grow_before_loop import NOVEL_DOMAINS, _check_exact_int_answer, _cleanup_cuda, _peak_vram_mb
from eval_multislot_fwkv_f3 import MULTISLOT_TRIPLES
from eval_qwen35_kvfree_cognitive import _greedy_gen_qwen35, _qwen35_device
from fast_qwen35_engine import load_fast_qwen35_marlin
from qwen35_deltanet_svd import (
    compress_qwen35_cache_svd,
    decompress_slot_to_qwen35_cache,
    superpose_qwen35_slots,
)


@torch.no_grad()
def _write_raw_q35_cache(model: Any, tok: Any, dev: torch.device, fact_text: str) -> Any:
    pref = (
        "<|im_start|>system\n"
        "Authoritative current episodic memory (report ONLY the latest state if updated):\n"
        f"{fact_text}\nAnswer concisely.<|im_end|>\n"
    )
    p_ids = torch.tensor([tok.encode(pref, add_special_tokens=False)], dtype=torch.long, device=dev)
    out = model(input_ids=p_ids, use_cache=True, logits_to_keep=1)
    return out.past_key_values


@torch.no_grad()
def _query_with_cache(model: Any, tok: Any, dev: torch.device, cache: Any, question: str, max_new: int = 96) -> str:
    q_str = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    q_ids = torch.tensor([tok.encode(q_str, add_special_tokens=False)], dtype=torch.long, device=dev)
    return _greedy_gen_qwen35(model, tok, q_ids, past_key_values=cache, max_new_tokens=max_new)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--out", default="results/intelligence/qwen35_svd_superposition.json")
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
    # Test 1: Law #17 SVD + INT8/BF16 Compression Sweep (`5` Domains + `5` Overwrites)
    # =========================================================================
    print("\n=== [Test 1: Solving Law #17 — DeltaNet Low-Rank SVD + INT8/BF16 Compression Sweep on Qwen3.5-4B] ===", flush=True)
    # Pre-write raw caches ONCE on GPU -> immediately compress into CPU slots per config!
    dom_facts = [(d["id"], d["train_qa"][1][1], d) for d in NOVEL_DOMAINS[:5]]
    upd_facts = [
        (ep["u_name"].lower(), f"Update: {ep['u_name']} left the {ep['u_old']} and went to the {ep['u_new']}.", ep)
        for ep in HELD_OUT_UPDATE_EPISODES[:5]
    ]

    # Grab one template cache structure on CPU
    template_cache = _write_raw_q35_cache(model, tok, dev, "Template.")
    for lyr in template_cache.layers:
        if hasattr(lyr, "keys") and isinstance(lyr.keys, torch.Tensor):
            lyr.keys = lyr.keys.cpu()
            lyr.values = lyr.values.cpu()
        if hasattr(lyr, "recurrent_states") and isinstance(lyr.recurrent_states, list):
            lyr.recurrent_states = [t.cpu() for t in lyr.recurrent_states]
            lyr.conv_states = [t.cpu() for t in lyr.conv_states]

    configs = [
        ("exact_fp32", 0, "fp32", True, True),
        ("svd_r32_bf16", 32, "bf16", True, True),
        ("svd_r16_bf16", 16, "bf16", True, True),
        ("svd_r16_int8", 16, "int8", True, True),
        ("svd_r8_int8", 8, "int8", True, True),
        ("svd_r4_int8", 4, "int8", True, True),
        ("gdn_only_r16_int8_ZERO_KV", 16, "int8", True, False),
    ]

    # Write each raw fact once, compress across all configs immediately!
    slots_by_cfg: dict[str, dict[str, Any]] = {c[0]: {} for c in configs}
    for sid, ftxt, _ in dom_facts + upd_facts:
        raw_c = _write_raw_q35_cache(model, tok, dev, ftxt)
        for cname, r_val, q_val, kc, kkv in configs:
            slots_by_cfg[cname][sid] = compress_qwen35_cache_svd(
                raw_c, slot_id=sid, rank=r_val, quant=q_val, keep_conv=kc, keep_kv=kkv
            )
        del raw_c
    _cleanup_cuda()

    sweep_res: list[dict[str, Any]] = []
    base_mb = 50.81
    for cname, r_val, q_val, kc, kkv in configs:
        d_ok = 0
        a_ok = 0
        u_ok = 0
        mbs: list[float] = []
        errs: list[float] = []
        dec_ms: list[float] = []

        for sid, _, dom in dom_facts:
            sl = slots_by_cfg[cname][sid]
            mbs.append(sl.total_mb)
            errs.append(sl.rel_frob_err)
            td0 = time.perf_counter()
            c_g = decompress_slot_to_qwen35_cache(sl, template_cache, device=dev, drop_kv=(not kkv))
            dec_ms.append((time.perf_counter() - td0) * 1000.0)
            d_txt = _query_with_cache(model, tok, dev, c_g, dom["direct_q"], max_new=48)
            del c_g
            c_g2 = decompress_slot_to_qwen35_cache(sl, template_cache, device=dev, drop_kv=(not kkv))
            a_txt = _query_with_cache(model, tok, dev, c_g2, dom["app_q"], max_new=140)
            del c_g2
            d_ok += int(_check_exact_int_answer(d_txt, dom["direct_ans"]))
            a_ok += int(_check_exact_int_answer(a_txt, dom["app_ans"]))

        for sid, _, ep in upd_facts:
            sl = slots_by_cfg[cname][sid]
            mbs.append(sl.total_mb)
            errs.append(sl.rel_frob_err)
            c_g = decompress_slot_to_qwen35_cache(sl, template_cache, device=dev, drop_kv=(not kkv))
            u_txt = _query_with_cache(model, tok, dev, c_g, f"Where is {ep['u_name']} now?", max_new=24).lower()
            del c_g
            u_ok += int((ep["u_new"] in u_txt) and (ep["u_old"] not in u_txt))

        avg_mb = round(sum(mbs) / len(mbs), 2)
        if cname == "exact_fp32":
            base_mb = avg_mb
        comp_x = round(base_mb / max(0.01, avg_mb), 2)
        row = {
            "config": cname, "rank": r_val, "quant": q_val, "keep_kv": kkv,
            "avg_slot_mb": avg_mb, "compression_x": comp_x,
            "avg_frob_err": round(sum(errs) / len(errs), 4),
            "decompress_ms": round(sum(dec_ms) / max(1, len(dec_ms)), 2),
            "direct": f"{d_ok}/5", "app": f"{a_ok}/5", "overwrite": f"{u_ok}/5",
            "total": f"{d_ok + a_ok + u_ok}/15",
        }
        sweep_res.append(row)
        print(
            f"  [{cname:26s}] slot={avg_mb:5.2f}MB ({comp_x:5.2f}x) err={row['avg_frob_err']:.4f} dec={row['decompress_ms']:4.1f}ms | "
            f"dir={d_ok}/5 app={a_ok}/5 upd={u_ok}/5 TOTAL={d_ok+a_ok+u_ok}/15",
            flush=True,
        )
        _cleanup_cuda()

    # =========================================================================
    # Test 2: True `O(1)` Analytic DeltaNet Superposition (`S_A + S_B + S_C`) on `10` 3-Hop Tasks!
    # =========================================================================
    print("\n=== [Test 2: True O(1) Analytic DeltaNet Superposition (S_A + S_B + S_C) on 10 3-Hop Tasks (30 Atomic Slots!)] ===", flush=True)
    # Write all 30 atomic slots independently and compress to SVD r=16 INT8 (~5 MB each!)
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
    hop_slots: list[list[Any]] = []
    for task in three_hop_tasks:
        t_sls = []
        for fi, ftxt in enumerate(task["facts"]):
            rc = _write_raw_q35_cache(model, tok, dev, ftxt)
            t_sls.append(compress_qwen35_cache_svd(rc, slot_id=f"{task['id']}_f{fi}", rank=16, quant="int8", keep_conv=False, keep_kv=True))
            del rc
        hop_slots.append(t_sls)
    _cleanup_cuda()

    sup_res: dict[str, Any] = {}
    for sup_mode in ("gdn_only_zero_kv", "gdn_plus_rope_kv"):
        ok_cnt = 0
        merge_ms_list: list[float] = []
        rows: list[dict[str, Any]] = []
        for task, t_sls in zip(three_hop_tasks, hop_slots):
            merged_c, mst = superpose_qwen35_slots(t_sls, template_cache, rot_emb, mode=sup_mode, device=dev)
            merge_ms_list.append(mst["merge_ms"])
            ans_txt = _query_with_cache(model, tok, dev, merged_c, task["question"], max_new=140)
            del merged_c
            ok = _check_exact_int_answer(ans_txt, task["answer"])
            ok_cnt += int(ok)
            rows.append({"id": task["id"], "gold": task["answer"], "ok": bool(ok), "merged_kv_len": mst["merged_kv_len"], "pred": ans_txt[:110]})
        sup_res[sup_mode] = {
            "exact_ok": f"{ok_cnt}/{len(three_hop_tasks)}",
            "acc": round(ok_cnt / len(three_hop_tasks), 4),
            "merge_p50_ms": sorted(merge_ms_list)[len(merge_ms_list) // 2],
            "merged_kv_len": rows[0]["merged_kv_len"],
            "rows": rows,
        }
        print(
            f"  [Superposition {sup_mode:18s}] 3-Hop Exact={ok_cnt}/{len(three_hop_tasks)} ({100*ok_cnt/len(three_hop_tasks):.1f}%) | "
            f"merge_p50={sup_res[sup_mode]['merge_p50_ms']}ms | merged_8L_kv_len={rows[0]['merged_kv_len']}t",
            flush=True,
        )
        _cleanup_cuda()

    out_obj = {
        "benchmark": "Track Q35-SVD: DeltaNet Low-Rank SVD Compression (Law #17) & True O(1) Analytic Superposition on Qwen3.5-4B",
        "peak_vram_mb": _peak_vram_mb(),
        "test1_law17_svd_sweep": sweep_res,
        "test2_3hop_analytic_superposition": sup_res,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Track Q35-SVD] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
