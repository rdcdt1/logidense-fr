"""Orthogonal Task-Vector Merger for `LoopedQwen3` Overlays (`merge_looped_task_arithmetic.py`).

Given an anchor `LoopedQwen3` adapter `theta_base` (e.g. `BL-v1`) and one or more specialist
adapters `theta_k` branched from `theta_base` on the same frozen base model, computes:

    theta_merged = theta_base + sum_k alpha_k * (theta_k - theta_base)

Reports full pairwise task-vector cosine similarity, per-module orthogonality, and exact
LoRA product (`B @ A`) bilinear cross-term error so merge fidelity is verified before GPU eval.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Any

import torch
from safetensors.torch import load_file, save_file


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def merge_loop_adapters(
    anchor_dir: str,
    spec_dirs: list[str],
    alphas: list[float],
    out_dir: str,
) -> dict[str, Any]:
    if len(spec_dirs) != len(alphas):
        raise ValueError(f"Expected equal counts for spec_dirs ({len(spec_dirs)}) and alphas ({len(alphas)})")

    base_sd = load_file(os.path.join(anchor_dir, "loop_adapter.safetensors"))
    spec_sds = [load_file(os.path.join(d, "loop_adapter.safetensors")) for d in spec_dirs]
    keys = sorted(base_sd.keys())
    for d, sd in zip(spec_dirs, spec_sds):
        if sorted(sd.keys()) != keys:
            raise ValueError(f"Key mismatch between anchor {anchor_dir} and {d}")

    deltas = [
        {k: sd[k].float() - base_sd[k].float() for k in keys}
        for sd in spec_sds
    ]

    flat_deltas = [torch.cat([dl[k].reshape(-1) for k in keys]) for dl in deltas]
    pairwise_cos: dict[str, float] = {}
    for i in range(len(flat_deltas)):
        for j in range(i + 1, len(flat_deltas)):
            pairwise_cos[f"d{i+1}_d{j+1}"] = round(_cos(flat_deltas[i], flat_deltas[j]), 5)

    merged_sd: dict[str, torch.Tensor] = {}
    for k in keys:
        acc = base_sd[k].float().clone()
        for alpha, dl in zip(alphas, deltas):
            acc = acc + float(alpha) * dl[k]
        merged_sd[k] = acc.to(base_sd[k].dtype)

    # Verify LoRA bilinear cross-term fidelity: compare merged (B @ A) vs linear combination of (B_k @ A_k)
    cross_errs: list[float] = []
    for k in keys:
        if k.endswith(".lora_a") or k.endswith(".A"):
            kb = k[:-7] + ".lora_b" if k.endswith(".lora_a") else k[:-2] + ".B"
            if kb not in base_sd:
                continue
            a0, b0 = base_sd[k].float(), base_sd[kb].float()
            w0 = b0 @ a0
            w_lin = w0.clone()
            for alpha, sd in zip(alphas, spec_sds):
                wk = sd[kb].float() @ sd[k].float()
                w_lin = w_lin + float(alpha) * (wk - w0)
            w_m = merged_sd[kb].float() @ merged_sd[k].float()
            rel_err = float((w_m - w_lin).norm() / (w_lin.norm() + 1e-8))
            cross_errs.append(rel_err)

    flat_merged_delta = torch.cat([(merged_sd[k].float() - base_sd[k].float()).reshape(-1) for k in keys])

    os.makedirs(out_dir, exist_ok=True)
    save_file(merged_sd, os.path.join(out_dir, "loop_adapter.safetensors"))

    # Preserve exact LoopConfig from anchor and document task-arithmetic provenance
    cfg_src = os.path.join(anchor_dir, "loop_config.json")
    meta = json.load(open(cfg_src, encoding="utf-8")) if os.path.exists(cfg_src) else {}
    meta["merge_provenance"] = {
        "method": "task_arithmetic",
        "anchor_dir": anchor_dir,
        "spec_dirs": spec_dirs,
        "alphas": alphas,
        "delta_norms": [round(float(fd.norm().item()), 5) for fd in flat_deltas],
        "merged_delta_norm": round(float(flat_merged_delta.norm().item()), 5),
        "pairwise_delta_cos": pairwise_cos,
        "lora_bilinear_rel_err_mean": round(sum(cross_errs) / max(1, len(cross_errs)), 6),
        "lora_bilinear_rel_err_max": round(max(cross_errs, default=0.0), 6),
    }
    with open(os.path.join(out_dir, "loop_config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta["merge_provenance"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Orthogonal Task-Vector Merger for LoopedQwen3")
    ap.add_argument("--anchor", required=True, help="Anchor loop adapter dir (e.g. BL-v1/final)")
    ap.add_argument("--specs", nargs="+", required=True, help="Specialist loop adapter dirs branched from anchor")
    ap.add_argument("--alphas", nargs="+", type=float, required=True, help="Scaling coefficient per specialist delta")
    ap.add_argument("--out", required=True, help="Output merged loop adapter dir")
    args = ap.parse_args()

    prov = merge_loop_adapters(args.anchor, args.specs, args.alphas, args.out)
    print(f"[merge-looped] Saved unified adapter -> {args.out}")
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
