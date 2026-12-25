"""Paper A Peer-Review Controls (`eval_paper_a_reviewer_controls.py`) — All 4 MLSys/COLM Reviewer Controls!

Runs on `Qwen3.5-4B` (~6–8 min total GPU) and saves `results/intelligence/paper_a_reviewer_controls.json`:
  1. **Control 1 — Table 2 Full-Prefill Control + Paired McNemar + Error Analysis (`n = 100` exact probes):**
     Runs paired `full_prefill` (single-pass `[system+fact+user]`, zero slot offload/reload!), `exact_fp32`
     (slot reload), `svd_r2_int8` (`0.38 MB` GDN = `126x`), and `gdn_zeroed_8L_kv_only` (`0.00 MB` GDN)
     on the exact `_build_100_probes()` from `eval_qwen35_svd_pareto_n100.py`, computing exact paired
     McNemar `p`-values + saving per-item pass/fail & sample failure strings for error analysis!
  2. **Control 2 — Table 4 Sequential-Replay Baseline (`10` 3-hop `MULTISLOT_TRIPLES`):**
     Evaluates all 10 3-hop tasks on `Qwen3.5-4B` with all 3 facts concatenated sequentially in one
     single prompt (proving `Qwen3.5-4B` solves 3-hop cleanly when not superposed -> isolating Law #19b!).
  3. **Control 3 — Section 6 Prefill Latency Crossover (`L = 50, 256, 512, 1024, 2048` tokens):**
     Measures CUDA-synchronized median raw-text prefill latency vs `SVD r=2 / r=4 INT8` GPU decompress
     latency (`ms`) across sequence lengths!
  4. **Control 4 — Table 3 `gdn_zeroed` Control on the 4 Long Documents (`L = 256..2048`):**
     Tests `gdn_zeroed_8L_kv_only` on the exact same 4 long documents from `eval_qwen35_svd_v2.py`!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_paper_a_reviewer_controls.py \\
      --out results/intelligence/paper_a_reviewer_controls.json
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

from eval_grow_before_loop import _check_exact_int_answer, _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_multislot_fwkv_f3 import MULTISLOT_TRIPLES
from eval_qwen35_kvfree_cognitive import _clone_qwen35_cache, _greedy_gen_qwen35, _qwen35_device
from eval_qwen35_o1_window import _FILLER_SENTENCES
from eval_qwen35_svd_pareto_n100 import _build_100_probes, _grade_probe, _wilson_ci95, _zero_gdn_states_in_cache
from fast_qwen35_engine import load_fast_qwen35_marlin
from qwen35_deltanet_svd import compress_qwen35_cache_svd, decompress_slot_to_qwen35_cache


def _paired_mcnemar(per_a: list[bool], per_b: list[bool]) -> dict[str, Any]:
    """Paired McNemar comparing `A` over `B` (`wins`: A=1,B=0; `losses`: A=0,B=1)."""
    w = sum(1 for a, b in zip(per_a, per_b) if a and not b)
    l = sum(1 for a, b in zip(per_a, per_b) if b and not a)
    both1 = sum(1 for a, b in zip(per_a, per_b) if a and b)
    both0 = sum(1 for a, b in zip(per_a, per_b) if (not a) and (not b))
    return {
        "a_acc": round(sum(per_a) / max(1, len(per_a)), 4),
        "b_acc": round(sum(per_b) / max(1, len(per_b)), 4),
        "delta_pp": round(100.0 * (sum(per_a) - sum(per_b)) / max(1, len(per_a)), 2),
        "wins_a_over_b": w, "losses_a_vs_b": l, "both_ok": both1, "both_fail": both0,
        "mcnemar_p": round(_exact_mcnemar_p(w, l), 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--out", default="results/intelligence/paper_a_reviewer_controls.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    dev = _qwen35_device(model)

    # =========================================================================
    # Control 2: Table 4 Sequential-Replay Baseline (`10` 3-hop `MULTISLOT_TRIPLES`)
    # =========================================================================
    print("\n=== [Control 2: Table 4 Sequential-Replay Baseline (All 3 Facts Concatenated in One Prompt)] ===", flush=True)
    seq3_ok = 0
    seq3_rows: list[dict[str, Any]] = []
    for tr in MULTISLOT_TRIPLES:
        facts = [
            f"- {tr['a_ent']} slope multiplier is A = {tr['a_val']}.",
            f"- {tr['b_ent']} bias offset is B = {tr['b_val']}.",
            f"- {tr['c_ent']} composite formula is F(x) = ({tr['a_ent']}) * x + ({tr['b_ent']}).",
        ]
        q_txt = f"Using {tr['a_ent']}, {tr['b_ent']}, and {tr['c_ent']}, compute the exact integer value of F({tr['x']})."
        full_p = (
            "<|im_start|>system\nAuthoritative current episodic memory:\n"
            + "\n".join(facts)
            + "\nAnswer concisely using all authoritative memory lines above.<|im_end|>\n"
            + f"<|im_start|>user\n{q_txt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        ids = torch.tensor([tok.encode(full_p, add_special_tokens=False)], dtype=torch.long, device=dev)
        pred = _greedy_gen_qwen35(model, tok, ids, past_key_values=None, max_new_tokens=160)
        ok = _check_exact_int_answer(pred, tr["ans"])
        seq3_ok += int(ok)
        seq3_rows.append({"id": tr["id"], "gold": tr["ans"], "ok": bool(ok), "pred": pred[:120]})
    print(f"  [Control 2 Sequential-Replay 3-Hop] {seq3_ok}/10 ({10*seq3_ok}%)", flush=True)
    _cleanup_cuda()

    # =========================================================================
    # Control 3: Section 6 Prefill Latency Crossover (`L = 50, 256, 512, 1024, 2048` vs SVD Decompress)
    # =========================================================================
    print("\n=== [Control 3: Section 6 Raw-Text Prefill Latency vs GPU SVD-INT8 Decompress Latency] ===", flush=True)
    lat_rows: list[dict[str, Any]] = []
    for L in (50, 256, 512, 1024, 2048):
        dummy = torch.randint(100, 5000, (1, L), dtype=torch.long, device=dev)
        # Warmup
        for _ in range(2):
            with torch.no_grad():
                o = model(input_ids=dummy, use_cache=True, logits_to_keep=1)
            del o
        torch.cuda.synchronize()
        pf_ms: list[float] = []
        last_cache = None
        for it_i in range(7):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                o = model(input_ids=dummy, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            pf_ms.append((time.perf_counter() - t0) * 1000.0)
            if it_i == 6:
                last_cache = o.past_key_values
            else:
                del o
        pf_p50 = round(sorted(pf_ms)[len(pf_ms) // 2], 2)

        assert last_cache is not None
        tmpl = _clone_qwen35_cache(last_cache, device="cpu")
        sl_r2 = compress_qwen35_cache_svd(last_cache, slot_id=f"lat_r2_{L}", rank=2, quant="int8", keep_conv=True, keep_kv=True)
        sl_r4 = compress_qwen35_cache_svd(last_cache, slot_id=f"lat_r4_{L}", rank=4, quant="int8", keep_conv=True, keep_kv=True)
        del last_cache

        dec_r2_ms: list[float] = []
        dec_r4_ms: list[float] = []
        for _ in range(7):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c2 = decompress_slot_to_qwen35_cache(sl_r2, tmpl, device=dev, drop_kv=False)
            torch.cuda.synchronize()
            dec_r2_ms.append((time.perf_counter() - t0) * 1000.0)
            del c2

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c4 = decompress_slot_to_qwen35_cache(sl_r4, tmpl, device=dev, drop_kv=False)
            torch.cuda.synchronize()
            dec_r4_ms.append((time.perf_counter() - t0) * 1000.0)
            del c4

        d2_p50 = round(sorted(dec_r2_ms)[len(dec_r2_ms) // 2], 2)
        d4_p50 = round(sorted(dec_r4_ms)[len(dec_r4_ms) // 2], 2)
        lat_rows.append({
            "seq_len": L,
            "raw_prefill_p50_ms": pf_p50,
            "svd_r2_decompress_p50_ms": d2_p50,
            "svd_r4_decompress_p50_ms": d4_p50,
            "speedup_r2_vs_prefill_x": round(pf_p50 / max(0.1, d2_p50), 2),
            "speedup_r4_vs_prefill_x": round(pf_p50 / max(0.1, d4_p50), 2),
            "r2_slot_mb": sl_r2.total_mb, "r4_slot_mb": sl_r4.total_mb,
        })
        print(
            f"  [L={L:4d}t] raw_prefill={pf_p50:6.2f}ms | svd_r2_dec={d2_p50:5.2f}ms ({pf_p50/max(0.1,d2_p50):5.2f}x) | "
            f"svd_r4_dec={d4_p50:5.2f}ms ({pf_p50/max(0.1,d4_p50):5.2f}x)",
            flush=True,
        )
        del tmpl, sl_r2, sl_r4
        _cleanup_cuda()

    # =========================================================================
    # Control 4: Table 3 `gdn_zeroed` Control on the 4 Long Documents (`L = 267..1890`)
    # =========================================================================
    print("\n=== [Control 4: Table 3 gdn_zeroed_8L_kv_only Control on 4 Long Documents] ===", flush=True)
    sent_lens = [len(tok.encode(s + " ", add_special_tokens=False)) for s in _FILLER_SENTENCES]
    longdoc_gdn0_rows: list[dict[str, Any]] = []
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
            o_doc = model(input_ids=doc_ids, use_cache=True, logits_to_keep=1)
        c_gdn0 = _clone_qwen35_cache(o_doc.past_key_values, device=dev)
        _zero_gdn_states_in_cache(c_gdn0)
        q_str = (
            f"<|im_start|>user\nWhat is the exact secret override passcode for Vault {code_key}? Reply with ONLY the passcode.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        q_ids = torch.tensor([tok.encode(q_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        pred = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_gdn0, max_new_tokens=24)
        ok = code_val.lower() in pred.lower()
        longdoc_gdn0_rows.append({"target_L": L_doc, "actual_L": actual_L, "code": code_val, "gdn_zeroed_hit": bool(ok), "pred": pred[:36]})
        print(f"  [LongDoc gdn_zeroed L={actual_L:4d}t] hit={int(ok)} (pred={pred[:30]!r})", flush=True)
        del o_doc, c_gdn0
        _cleanup_cuda()

    # =========================================================================
    # Control 1: Table 2 Full-Prefill Control + Exact Paired McNemar + Error Analysis (`n = 100`)
    # =========================================================================
    print("\n=== [Control 1: Table 2 Full-Prefill Control + Paired McNemar + Error Analysis (n = 100)] ===", flush=True)
    probes = _build_100_probes()
    arms = ("full_prefill", "exact_fp32", "svd_r2_int8", "gdn_zeroed_8L_kv_only")
    per_arm_ok: dict[str, list[bool]] = {a: [] for a in arms}
    per_arm_app_ok: dict[str, list[bool]] = {a: [] for a in arms}
    per_item_rows: list[dict[str, Any]] = []

    for pi, pr in enumerate(probes, start=1):
        pref = (
            "<|im_start|>system\n"
            "Authoritative current episodic memory (report ONLY the latest state if updated):\n"
            f"{pr['fact']}\nAnswer concisely.<|im_end|>\n"
        )
        q_str = f"<|im_start|>user\n{pr['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        # 1a. Full single-pass prefill (NO slot offload/reload!)
        full_ids = torch.tensor([tok.encode(pref + q_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        pred_full = _greedy_gen_qwen35(model, tok, full_ids, past_key_values=None, max_new_tokens=int(pr["max_new"]))
        ok_full = _grade_probe(pr, pred_full)

        # 1b. Build slot cache once for exact_fp32, svd_r2_int8, gdn_zeroed
        p_ids = torch.tensor([tok.encode(pref, add_special_tokens=False)], dtype=torch.long, device=dev)
        q_ids = torch.tensor([tok.encode(q_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        with torch.no_grad():
            o_raw = model(input_ids=p_ids, use_cache=True, logits_to_keep=1)
        raw_c = o_raw.past_key_values
        tmpl_cpu = _clone_qwen35_cache(raw_c, device="cpu")

        # exact_fp32 reload
        sl_fp32 = compress_qwen35_cache_svd(raw_c, slot_id=f"{pr['id']}_fp32", rank=0, quant="fp32", keep_conv=True, keep_kv=True)
        c_fp32 = decompress_slot_to_qwen35_cache(sl_fp32, tmpl_cpu, device=dev, drop_kv=False)
        pred_fp32 = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_fp32, max_new_tokens=int(pr["max_new"]))
        ok_fp32 = _grade_probe(pr, pred_fp32)
        del c_fp32

        # svd_r2_int8
        sl_r2 = compress_qwen35_cache_svd(raw_c, slot_id=f"{pr['id']}_r2", rank=2, quant="int8", keep_conv=True, keep_kv=True)
        c_r2 = decompress_slot_to_qwen35_cache(sl_r2, tmpl_cpu, device=dev, drop_kv=False)
        pred_r2 = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_r2, max_new_tokens=int(pr["max_new"]))
        ok_r2 = _grade_probe(pr, pred_r2)
        del c_r2

        # gdn_zeroed_8L_kv_only
        c_g0 = _clone_qwen35_cache(tmpl_cpu, device=dev)
        _zero_gdn_states_in_cache(c_g0)
        pred_g0 = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_g0, max_new_tokens=int(pr["max_new"]))
        ok_g0 = _grade_probe(pr, pred_g0)
        del c_g0, o_raw, raw_c, tmpl_cpu

        for aname, ov in [("full_prefill", ok_full), ("exact_fp32", ok_fp32), ("svd_r2_int8", ok_r2), ("gdn_zeroed_8L_kv_only", ok_g0)]:
            per_arm_ok[aname].append(bool(ov))
            if pr["kind"] == "app":
                per_arm_app_ok[aname].append(bool(ov))

        row_item = {
            "id": pr["id"], "kind": pr["kind"], "gold": pr.get("gold", pr.get("new_room", "")),
            "full_prefill_ok": bool(ok_full), "exact_fp32_ok": bool(ok_fp32),
            "svd_r2_int8_ok": bool(ok_r2), "gdn_zeroed_ok": bool(ok_g0),
        }
        # Save sample predictions whenever arms disagree (gold for error analysis!)
        if len({bool(ok_full), bool(ok_fp32), bool(ok_r2), bool(ok_g0)}) > 1 or not ok_r2:
            row_item["preds"] = {
                "full_prefill": pred_full[:160],
                "exact_fp32": pred_fp32[:160],
                "svd_r2_int8": pred_r2[:160],
                "gdn_zeroed": pred_g0[:160],
            }
        per_item_rows.append(row_item)

        if pi % 25 == 0 or pi == 100:
            print(
                f"  [Control 1 {pi:3d}/100] full_prefill={sum(per_arm_ok['full_prefill'])}/{pi} | "
                f"exact_fp32={sum(per_arm_ok['exact_fp32'])}/{pi} | "
                f"svd_r2_int8={sum(per_arm_ok['svd_r2_int8'])}/{pi} | "
                f"gdn_zeroed={sum(per_arm_ok['gdn_zeroed_8L_kv_only'])}/{pi}",
                flush=True,
            )
            _cleanup_cuda()

    mcnemar_all = {
        "svd_r2_vs_full_prefill": _paired_mcnemar(per_arm_ok["svd_r2_int8"], per_arm_ok["full_prefill"]),
        "svd_r2_vs_exact_fp32": _paired_mcnemar(per_arm_ok["svd_r2_int8"], per_arm_ok["exact_fp32"]),
        "svd_r2_vs_gdn_zeroed": _paired_mcnemar(per_arm_ok["svd_r2_int8"], per_arm_ok["gdn_zeroed_8L_kv_only"]),
        "exact_fp32_vs_full_prefill": _paired_mcnemar(per_arm_ok["exact_fp32"], per_arm_ok["full_prefill"]),
    }
    mcnemar_app = {
        "svd_r2_vs_full_prefill_app30": _paired_mcnemar(per_arm_app_ok["svd_r2_int8"], per_arm_app_ok["full_prefill"]),
        "svd_r2_vs_exact_fp32_app30": _paired_mcnemar(per_arm_app_ok["svd_r2_int8"], per_arm_app_ok["exact_fp32"]),
        "svd_r2_vs_gdn_zeroed_app30": _paired_mcnemar(per_arm_app_ok["svd_r2_int8"], per_arm_app_ok["gdn_zeroed_8L_kv_only"]),
    }
    print("\n=== [Control 1 Paired McNemar Summary] ===", flush=True)
    for k, v in {**mcnemar_all, **mcnemar_app}.items():
        print(f"  {k:34s}: {100*v['b_acc']:.1f}% -> {100*v['a_acc']:.1f}% ({v['delta_pp']:+.1f} pp, +{v['wins_a_over_b']}/-{v['losses_a_vs_b']}, p={v['mcnemar_p']})", flush=True)

    out_obj = {
        "benchmark": "Paper A Reviewer Controls 1-4 (Full-Prefill McNemar, Sequential 3-Hop, Prefill Latency Crossover, Long-Doc gdn_zeroed)",
        "peak_vram_mb": _peak_vram_mb(),
        "control1_full_prefill_and_mcnemar": {
            "totals": {a: f"{sum(per_arm_ok[a])}/100" for a in arms},
            "app30_totals": {a: f"{sum(per_arm_app_ok[a])}/30" for a in arms},
            "wilson_95ci": {a: list(_wilson_ci95(sum(per_arm_ok[a]), 100)) for a in arms},
            "mcnemar_all100": mcnemar_all,
            "mcnemar_app30": mcnemar_app,
            "per_item_rows": per_item_rows,
        },
        "control2_sequential_replay_3hop": {
            "exact_ok": f"{seq3_ok}/10", "acc": round(seq3_ok / 10.0, 2), "rows": seq3_rows,
        },
        "control3_prefill_vs_svd_latency": lat_rows,
        "control4_longdoc_gdn_zeroed": {
            "hits": f"{sum(1 for r in longdoc_gdn0_rows if r['gdn_zeroed_hit'])}/{len(longdoc_gdn0_rows)}",
            "rows": longdoc_gdn0_rows,
        },
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Paper A Reviewer Controls] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
