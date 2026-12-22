"""Track S-2: Mechanistic Ablation of Law #20 (Low-Rank DeltaNet Spectral Denoising on `Qwen3.5-4B`)!

Disentangles THREE exact mechanistic questions on `app30` (`30` multi-step formula probes from `Q35-SVD-N100`):
  1. **Low-Rank Truncation vs INT8 Quantization:** Compare `svd_r2_fp32` (pure exact SVD rank-2, NO INT8!)
     vs `svd_r2_int8` vs `exact_fp32` vs `gdn_zeroed` — proving whether the `+30 pp` jump (`56.7% -> 86.7%`)
     comes from low-rank spectral projection itself or INT8 quantization noise!
  2. **Layer-Band Localization (`Early 0..7` vs `Mid 8..15` vs `Late 16..23` GDN layers):**
     Denoise ONLY 1/3 of the 24 Gated-DeltaNet layers to `r=2` while keeping the other 2/3 exact FP32,
     pinpointing WHICH depth of Gated-DeltaNet carries the `"Answer concisely."` over-steering mode!
  3. **Exact Singular-Value Spectrum (`σ_1..σ_32` & cumulative energy at `r=1, 2, 4, 8, 16`):**
     Records exact normalized singular-value energy curves across early/mid/late GDN layers for Paper A!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_law20_mechanistic_s2.py \\
      --out results/intelligence/law20_mechanistic_s2.json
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

from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_qwen35_kvfree_cognitive import _clone_qwen35_cache, _greedy_gen_qwen35, _qwen35_device
from eval_qwen35_svd_pareto_n100 import _build_100_probes, _grade_probe
from fast_qwen35_engine import load_fast_qwen35_marlin
from qwen35_deltanet_svd import compress_qwen35_cache_svd, decompress_slot_to_qwen35_cache


@torch.no_grad()
def _project_cache_band_svd(cache: Any, gdn_indices_to_project: set[int], rank: int) -> Any:
    """In-place exact FP32 top-`rank` SVD projection on ONLY selected GDN layer ordinal indices `[0..23]`."""
    gdn_ord = 0
    for lyr in getattr(cache, "layers", []):
        rs_box = getattr(lyr, "recurrent_states", None)
        rs = rs_box[0] if (isinstance(rs_box, list) and rs_box) else (rs_box.get(0) if isinstance(rs_box, dict) else None)
        if isinstance(rs, torch.Tensor):
            if gdn_ord in gdn_indices_to_project:
                sf = rs.detach().float()
                u, sig, vt = torch.linalg.svd(sf, full_matrices=False)
                r_eff = min(int(rank), int(sig.shape[-1]))
                rec = torch.matmul(u[..., :r_eff] * sig[..., :r_eff].unsqueeze(-2), vt[..., :r_eff, :])
                rs_box[0] = rec.to(rs.dtype)
            gdn_ord += 1
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--out", default="results/intelligence/law20_mechanistic_s2.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    dev = _qwen35_device(model)

    app_probes = [p for p in _build_100_probes() if p["kind"] == "app"]
    assert len(app_probes) == 30

    # Arms: exact_fp32, svd_r2_fp32 (pure SVD!), svd_r2_int8, early_0_7, mid_8_15, late_16_23
    arms = ("exact_fp32", "svd_r2_fp32", "svd_r2_int8", "r2_early_0_7", "r2_mid_8_15", "r2_late_16_23")
    per_ok: dict[str, list[bool]] = {a: [] for a in arms}
    per_toks: dict[str, list[int]] = {a: [] for a in arms}
    spec_energy_by_band: dict[str, list[list[float]]] = {"early_0_7": [], "mid_8_15": [], "late_16_23": []}

    print("\n=== [Track S-2: Mechanistic Ablation of Law #20 on app30 (FP32 vs INT8 + Layer-Band Localization)] ===", flush=True)
    for pi, pr in enumerate(app_probes, start=1):
        pref = (
            "<|im_start|>system\n"
            "Authoritative current episodic memory (report ONLY the latest state if updated):\n"
            f"{pr['fact']}\nAnswer concisely.<|im_end|>\n"
        )
        p_ids = torch.tensor([tok.encode(pref, add_special_tokens=False)], dtype=torch.long, device=dev)
        q_str = f"<|im_start|>user\n{pr['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        q_ids = torch.tensor([tok.encode(q_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        with torch.no_grad():
            o = model(input_ids=p_ids, use_cache=True, logits_to_keep=1)
        raw_c = o.past_key_values
        tmpl_cpu = _clone_qwen35_cache(raw_c, device="cpu")

        # Measure exact singular value energy spectrum on first 5 probes
        if pi <= 5:
            g_ord = 0
            for lyr in raw_c.layers:
                rs_box = getattr(lyr, "recurrent_states", None)
                rs = rs_box[0] if (isinstance(rs_box, list) and rs_box) else None
                if isinstance(rs, torch.Tensor):
                    sig = torch.linalg.svdvals(rs.detach().float())  # [1, 32, 128]
                    e2 = (sig ** 2)
                    cum = (e2.cumsum(dim=-1) / e2.sum(dim=-1, keepdim=True).clamp(min=1e-12)).mean(dim=(0, 1))
                    pts = [round(float(cum[k - 1].item()), 4) for k in (1, 2, 4, 8, 16, 32)]
                    band = "early_0_7" if g_ord < 8 else ("mid_8_15" if g_ord < 16 else "late_16_23")
                    spec_energy_by_band[band].append(pts)
                    g_ord += 1

        # 1. exact_fp32
        c0 = _clone_qwen35_cache(tmpl_cpu, device=dev)
        p0 = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c0, max_new_tokens=96)
        del c0

        # 2. svd_r2_fp32 (ALL 24 GDN layers exact FP32 rank-2 — ZERO INT8 quantization!)
        c_f = _project_cache_band_svd(_clone_qwen35_cache(tmpl_cpu, device=dev), set(range(24)), rank=2)
        p_f = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_f, max_new_tokens=96)
        del c_f

        # 3. svd_r2_int8
        sl_i8 = compress_qwen35_cache_svd(raw_c, slot_id=f"s2_{pi}", rank=2, quant="int8", keep_conv=True, keep_kv=True)
        c_i8 = decompress_slot_to_qwen35_cache(sl_i8, tmpl_cpu, device=dev, drop_kv=False)
        p_i8 = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_i8, max_new_tokens=96)
        del c_i8

        # 4–6. Band-specific exact FP32 rank-2 projection!
        c_e = _project_cache_band_svd(_clone_qwen35_cache(tmpl_cpu, device=dev), set(range(0, 8)), rank=2)
        p_e = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_e, max_new_tokens=96)
        del c_e

        c_m = _project_cache_band_svd(_clone_qwen35_cache(tmpl_cpu, device=dev), set(range(8, 16)), rank=2)
        p_m = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_m, max_new_tokens=96)
        del c_m

        c_l = _project_cache_band_svd(_clone_qwen35_cache(tmpl_cpu, device=dev), set(range(16, 24)), rank=2)
        p_l = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_l, max_new_tokens=96)
        del c_l, o, raw_c, tmpl_cpu

        for an, txt in [
            ("exact_fp32", p0), ("svd_r2_fp32", p_f), ("svd_r2_int8", p_i8),
            ("r2_early_0_7", p_e), ("r2_mid_8_15", p_m), ("r2_late_16_23", p_l),
        ]:
            per_ok[an].append(_grade_probe(pr, txt))
            per_toks[an].append(len(tok.encode(txt, add_special_tokens=False)))

        if pi % 10 == 0 or pi == 30:
            s_line = " | ".join(f"{a}={sum(per_ok[a])}/{pi}" for a in arms)
            print(f"  [Track S-2 {pi:2d}/30] {s_line}", flush=True)
            _cleanup_cuda()

    avg_spec = {
        band: [round(sum(x[i] for x in rows) / max(1, len(rows)), 4) for i in range(6)]
        for band, rows in spec_energy_by_band.items()
    }
    summary = {}
    base_ok = per_ok["exact_fp32"]
    for a in arms:
        w = sum(1 for x, y in zip(per_ok[a], base_ok) if x and not y)
        l = sum(1 for x, y in zip(per_ok[a], base_ok) if y and not x)
        summary[a] = {
            "ok": f"{sum(per_ok[a])}/30",
            "acc": round(sum(per_ok[a]) / 30.0, 4),
            "avg_out_toks": round(sum(per_toks[a]) / 30.0, 1),
            "vs_exact_fp32": {"wins": w, "losses": l, "mcnemar_p": round(_exact_mcnemar_p(w, l), 4)},
        }
        print(
            f"  ==> [{a:14s}] app30={summary[a]['ok']} ({100*summary[a]['acc']:.1f}%) | avg_toks={summary[a]['avg_out_toks']:4.1f} | "
            f"vs_fp32: +{w}/-{l} (p={summary[a]['vs_exact_fp32']['mcnemar_p']})",
            flush=True,
        )
    print(f"  [Cumulative SVD Energy @ r=(1,2,4,8,16,32)]: {avg_spec}", flush=True)

    out_obj = {
        "benchmark": "Track S-2: Mechanistic Ablation of Law #20 (Pure FP32 SVD vs INT8 + Layer-Band Localization + Spectrum)",
        "peak_vram_mb": _peak_vram_mb(),
        "arms": summary,
        "cumulative_svd_energy_r_1_2_4_8_16_32": avg_spec,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Track S-2] COMPLETE! Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
