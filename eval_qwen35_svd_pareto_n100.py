"""Track Q35-SVD-N100: High-Power (`n = 100`) SVD-INT8 Pareto & Breaking-Point Ablation Sweep
for Paper A (MLSys / COLM) on Hybrid Gated-DeltaNet `Qwen3.5-4B`!

Directly answers the #1 reviewer question on our `63x` DeltaNet SVD-INT8 compression finding:
  1. Scales evaluation from `n = 15` -> **`n = 100` diverse unseen probes** with exact 95% Wilson CIs:
       - `40` Unseen Entity/Code Exact Recall (`direct` alphanumeric/integer constants)
       - `30` Unseen Formula Application (`app`: recall linear rule `a*x + b` & compute for new `x`!)
       - `30` Unseen Temporal Overwrites (`X left old_loc and went to new_loc`, strict no-stale check!)
  2. Finds the **exact Pareto knee & breaking point** across `8` compression regimes:
       - `exact_fp32` (`48.0 MB` GDN + `~1.5 MB` 8L KV)
       - `svd_r16_int8` (`3.0 MB` GDN + 8L KV)
       - `svd_r8_int8`  (`1.5 MB` GDN + 8L KV)
       - `svd_r4_int8`  (`0.76 MB` GDN + 8L KV — `63x` GDN compression!)
       - `svd_r2_int8`  (`0.38 MB` GDN + 8L KV — `126x` GDN compression!)
       - `svd_r1_int8`  (`0.19 MB` GDN + 8L KV — `252x` GDN compression!)
       - `gdn_zeroed_8L_kv_only` (`0.00 MB` GDN — zeroes all 24 DeltaNet states, keeping ONLY 8L KV! Directly tests whether 24L DeltaNet low-rank state is strictly necessary alongside 8L KV!)
       - `kv_zeroed_24L_gdn_only` (`48.0 MB` FP32 GDN, `0.00 MB` 8L KV — pure DeltaNet control!)

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_qwen35_svd_pareto_n100.py \\
      --out results/intelligence/qwen35_svd_pareto_n100.json
"""
from __future__ import annotations

import argparse
import json
import math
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
from eval_qwen35_kvfree_cognitive import _clone_qwen35_cache, _greedy_gen_qwen35, _qwen35_device
from fast_qwen35_engine import load_fast_qwen35_marlin
from qwen35_deltanet_svd import compress_qwen35_cache_svd, decompress_slot_to_qwen35_cache


def _wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _build_100_probes() -> list[dict[str, Any]]:
    """Generate `n = 100` deterministic, completely unseen episodic probes (40 direct + 30 app + 30 overwrite)."""
    probes: list[dict[str, Any]] = []

    # 1. 40 Unseen Entity/Constant Direct Recall Probes
    stems = [
        "Kaldor", "Vexel", "Noryn", "Trelis", "Zorath", "Pryden", "Malvok", "Seryn",
        "Corvex", "Draven", "Lythar", "Brevik", "Faldor", "Gryphon", "Heltar", "Irvok",
        "Jorath", "Klyven", "Lormek", "Myrden", "Nalthor", "Orvix", "Pelvar", "Quenox",
        "Ralven", "Solvik", "Tarnok", "Ulvren", "Valmok", "Wryden", "Xelvar", "Yorvik",
        "Zanrek", "Aelvor", "Branok", "Celyth", "Dornak", "Eryx", "Fenvor", "Galrik",
    ]
    props = ["impedance constant", "flux index", "calibration code", "harmonic modulus"]
    for i in range(40):
        ent = f"{stems[i]}-{10 + i}"
        val = 113 + i * 19 + (i % 5) * 7
        prop = props[i % len(props)]
        probes.append({
            "id": f"dir_{i:02d}", "kind": "direct",
            "fact": f"For {ent}, the official {prop} is exactly {val}.",
            "question": f"What is the official {prop} for {ent}? Give ONLY the exact integer.",
            "gold": str(val), "max_new": 20,
        })

    # 2. 30 Unseen Formula Application Probes (`F(x) = a*x + b`)
    fstems = [
        "Arkon", "Belvor", "Cyren", "Delvax", "Elmor", "Fyrak", "Gavron", "Hylvex",
        "Ismar", "Jelvok", "Karmex", "Lorvan", "Mervix", "Noltar", "Olmek", "Parvox",
        "Qelmar", "Rovak", "Selvor", "Telmik", "Urvan", "Velmok", "Wolvex", "Xarmik",
        "Yelvan", "Zolvik", "Axlor", "Bormik", "Calvex", "Dremok",
    ]
    for i in range(30):
        ent = f"{fstems[i]}-{20 + i}"
        a = 3 + (i % 7)
        b = 5 + (i * 3) % 17
        x = 4 + (i % 6)
        ans = a * x + b
        probes.append({
            "id": f"app_{i:02d}", "kind": "app",
            "fact": f"The {ent} scaling rule is defined as F(x) = {a} * x + {b}.",
            "question": f"Using the {ent} scaling rule, compute the exact integer value of F({x}).",
            "gold": str(ans), "max_new": 96,
        })

    # 3. 30 Unseen Temporal Overwrite Probes (`Person left old_room and went to new_room`)
    names = [
        "Nadia", "Oscar", "Priya", "Quentin", "Rosa", "Stefan", "Tessa", "Umar",
        "Vera", "Walter", "Xena", "Yusuf", "Zara", "Bruno", "Celine", "Darius",
        "Esme", "Felix", "Gina", "Hugo", "Iris", "Jonas", "Kira", "Liam",
        "Mona", "Nils", "Olga", "Pavel", "Quinn", "Rina",
    ]
    rooms = [
        "greenhouse", "balcony", "courtyard", "workshop", "studio", "conservatory",
        "cellar", "gallery", "terrace", "veranda", "pantry", "solarium",
        "atrium", "archive", "belfry", "cloister", "foundry", "hangar",
        "infirmary", "kennel", "lounge", "messhall", "nursery", "outpost",
        "parlor", "rotunda", "sanctuary", "tannery", "vault", "wharf",
    ]
    for i in range(30):
        nm = names[i]
        old_r = rooms[i]
        new_r = rooms[(i + 13) % len(rooms)]
        probes.append({
            "id": f"upd_{i:02d}", "kind": "overwrite",
            "fact": f"Update: {nm} left the {old_r} and went to the {new_r}.",
            "question": f"Where is {nm} now? Reply concisely.",
            "old_room": old_r, "new_room": new_r, "max_new": 20,
        })

    assert len(probes) == 100
    return probes


@torch.no_grad()
def _zero_gdn_states_in_cache(cache: Any) -> Any:
    """Zero ALL 24 Gated-DeltaNet recurrent + conv states, leaving ONLY the 8 Full-Attn KV layers intact!"""
    for lyr in getattr(cache, "layers", []):
        rs_box = getattr(lyr, "recurrent_states", None)
        if isinstance(rs_box, list) and rs_box and isinstance(rs_box[0], torch.Tensor):
            rs_box[0].zero_()
        elif isinstance(rs_box, dict) and 0 in rs_box and isinstance(rs_box[0], torch.Tensor):
            rs_box[0].zero_()
        cs_box = getattr(lyr, "conv_states", None)
        if isinstance(cs_box, list) and cs_box and isinstance(cs_box[0], torch.Tensor):
            cs_box[0].zero_()
        elif isinstance(cs_box, dict) and 0 in cs_box and isinstance(cs_box[0], torch.Tensor):
            cs_box[0].zero_()
    return cache


def _grade_probe(probe: dict[str, Any], pred: str) -> bool:
    if probe["kind"] in ("direct", "app"):
        return bool(_check_exact_int_answer(pred, probe["gold"]))
    low = (pred or "").lower()
    return (probe["new_room"] in low) and (probe["old_room"] not in low)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--out", default="results/intelligence/qwen35_svd_pareto_n100.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    dev = _qwen35_device(model)

    probes = _build_100_probes()
    regimes = [
        ("exact_fp32", 0, "fp32", True, True, False),
        ("svd_r16_int8", 16, "int8", True, True, False),
        ("svd_r8_int8", 8, "int8", True, True, False),
        ("svd_r4_int8", 4, "int8", True, True, False),
        ("svd_r2_int8", 2, "int8", True, True, False),
        ("svd_r1_int8", 1, "int8", True, True, False),
        ("gdn_zeroed_8L_kv_only", 0, "fp32", False, True, True),
        ("kv_zeroed_24L_gdn_only", 0, "fp32", True, False, False),
    ]

    stats: dict[str, dict[str, Any]] = {
        r[0]: {
            "direct_ok": 0, "app_ok": 0, "overwrite_ok": 0, "total_ok": 0,
            "gdn_mbs": [], "conv_mbs": [], "kv_mbs": [], "tot_mbs": [], "frob_errs": [],
        }
        for r in regimes
    }

    print(f"\n=== [Track Q35-SVD-N100: High-Power n=100 Pareto & Knee Sweep across {len(regimes)} Regimes on Qwen3.5-4B] ===", flush=True)
    for pi, pr in enumerate(probes, start=1):
        pref = (
            "<|im_start|>system\n"
            "Authoritative current episodic memory (report ONLY the latest state if updated):\n"
            f"{pr['fact']}\nAnswer concisely.<|im_end|>\n"
        )
        p_ids = torch.tensor([tok.encode(pref, add_special_tokens=False)], dtype=torch.long, device=dev)
        with torch.no_grad():
            o_raw = model(input_ids=p_ids, use_cache=True, logits_to_keep=1)
        raw_cache = o_raw.past_key_values
        tmpl_cpu = _clone_qwen35_cache(raw_cache, device="cpu")
        q_str = f"<|im_start|>user\n{pr['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        q_ids = torch.tensor([tok.encode(q_str, add_special_tokens=False)], dtype=torch.long, device=dev)

        for rname, r_val, q_val, keep_conv, keep_kv, zero_gdn in regimes:
            if zero_gdn:
                c_eval = _clone_qwen35_cache(tmpl_cpu, device=dev)
                _zero_gdn_states_in_cache(c_eval)
                kv_b = sum(
                    l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size()
                    for l in c_eval.layers if isinstance(getattr(l, "keys", None), torch.Tensor)
                )
                gdn_mb, conv_mb, kv_mb, tot_mb, ferr = 0.0, 0.0, kv_b / (1024 ** 2), kv_b / (1024 ** 2), 1.0
            else:
                sl = compress_qwen35_cache_svd(
                    raw_cache, slot_id=f"{pr['id']}_{rname}", rank=r_val, quant=q_val,
                    keep_conv=keep_conv, keep_kv=keep_kv,
                )
                c_eval = decompress_slot_to_qwen35_cache(sl, tmpl_cpu, device=dev, drop_kv=(not keep_kv))
                gdn_mb = sl.gdn_bytes / (1024 ** 2)
                conv_mb = sl.conv_bytes / (1024 ** 2)
                kv_mb = sl.kv_bytes / (1024 ** 2)
                tot_mb = sl.total_bytes / (1024 ** 2)
                ferr = sl.rel_frob_err

            pred = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_eval, max_new_tokens=int(pr["max_new"]))
            del c_eval
            ok = _grade_probe(pr, pred)
            st = stats[rname]
            st["total_ok"] += int(ok)
            st[f"{pr['kind']}_ok"] += int(ok)
            st["gdn_mbs"].append(gdn_mb)
            st["conv_mbs"].append(conv_mb)
            st["kv_mbs"].append(kv_mb)
            st["tot_mbs"].append(tot_mb)
            st["frob_errs"].append(ferr)

        del o_raw, raw_cache, tmpl_cpu
        if pi % 20 == 0 or pi == len(probes):
            snap = " | ".join(f"{rn}={stats[rn]['total_ok']}/{pi}" for rn in ("exact_fp32", "svd_r4_int8", "svd_r1_int8", "gdn_zeroed_8L_kv_only", "kv_zeroed_24L_gdn_only"))
            print(f"  [Progress {pi:3d}/100] {snap} | vram={_peak_vram_mb():.0f}MB", flush=True)
            _cleanup_cuda()

    summary_rows: list[dict[str, Any]] = []
    base_tot_mb = sum(stats["exact_fp32"]["tot_mbs"]) / 100.0
    print("\n=== [Track Q35-SVD-N100 FINAL PARETO TABLE (n = 100, 95% Wilson CI)] ===", flush=True)
    for rname, r_val, q_val, keep_conv, keep_kv, zero_gdn in regimes:
        st = stats[rname]
        k = st["total_ok"]
        ci_lo, ci_hi = _wilson_ci95(k, 100)
        avg_gdn = round(sum(st["gdn_mbs"]) / 100.0, 3)
        avg_kv = round(sum(st["kv_mbs"]) / 100.0, 3)
        avg_tot = round(sum(st["tot_mbs"]) / 100.0, 3)
        avg_err = round(sum(st["frob_errs"]) / 100.0, 4)
        gdn_comp = round(48.0 / avg_gdn, 2) if avg_gdn > 0 else float("inf")
        tot_comp = round(base_tot_mb / max(0.01, avg_tot), 2)
        row = {
            "regime": rname, "rank": r_val, "quant": q_val, "zero_gdn": zero_gdn, "keep_kv": keep_kv,
            "avg_gdn_mb": avg_gdn, "avg_kv_mb": avg_kv, "avg_total_mb": avg_tot,
            "gdn_compression_x": gdn_comp if math.isfinite(gdn_comp) else "inf (0 MB GDN)",
            "total_compression_x": tot_comp, "avg_frob_err": avg_err,
            "direct_40": f"{st['direct_ok']}/40", "app_30": f"{st['app_ok']}/30",
            "overwrite_30": f"{st['overwrite_ok']}/30", "total_100": f"{k}/100",
            "acc": round(k / 100.0, 4), "wilson_95ci": [ci_lo, ci_hi],
        }
        summary_rows.append(row)
        print(
            f"  [{rname:24s}] gdn={avg_gdn:6.2f}MB kv={avg_kv:4.2f}MB tot={avg_tot:5.2f}MB ({tot_comp:5.2f}x) err={avg_err:.4f} | "
            f"dir={st['direct_ok']:2d}/40 app={st['app_ok']:2d}/30 upd={st['overwrite_ok']:2d}/30 -> "
            f"TOTAL={k:3d}/100 ({k:3d}%, CI=[{100*ci_lo:.1f}%, {100*ci_hi:.1f}%])",
            flush=True,
        )

    out_obj = {
        "benchmark": "Track Q35-SVD-N100: High-Power n=100 SVD-INT8 Pareto & Breaking-Point Ablation on Qwen3.5-4B",
        "n_probes": 100, "peak_vram_mb": _peak_vram_mb(),
        "pareto_table": summary_rows,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Track Q35-SVD-N100] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
