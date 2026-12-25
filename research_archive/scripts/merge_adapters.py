"""Merge two LoRA adapters into one (non-destructive).

Test whether combining separate domain adapters preserves the logic skill
(no catastrophic forgetting) while retaining math/coding gains. Both source
adapters are left untouched; only a new merged adapter is written.

Usage:
    python merge_adapters.py --method cat --out adapters/merged_logic_auth
"""
from __future__ import annotations

import argparse
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--a", default=os.path.join(ROOT, "adapters/diverse_5fam"))
    ap.add_argument("--b", default=os.path.join(ROOT, "adapters/authentic_mix"))
    ap.add_argument("--out", default=os.path.join(ROOT, "adapters/merged_logic_auth"))
    ap.add_argument("--method", default="cat",
                    help="cat/svd are precise; ties/dare_ties reduce interference")
    ap.add_argument("--svd-rank", type=int, default=16)
    ap.add_argument("--density", type=float, default=0.7)
    ap.add_argument("--wa", type=float, default=1.0)
    ap.add_argument("--wb", type=float, default=1.0)
    args = ap.parse_args()

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=bnb, device_map="auto",
        dtype=torch.bfloat16, max_memory={0: "7GiB"},
    )
    model.eval()
    pm = PeftModel.from_pretrained(model, args.a, adapter_name="a")
    pm.load_adapter(args.b, adapter_name="b")
    pm.base_model.add_weighted_adapter(
        ["a", "b"], [args.wa, args.wb], "merged",
        combination_type=args.method, svd_rank=args.svd_rank,
        density=args.density, svd_full_matrices=False,
    )
    pm.set_adapter("merged")
    pm.save_pretrained(args.out, selected_adapters=["merged"])
    print("saved merged adapter ->", args.out, flush=True)
    print(f"method={args.method} weights=[{args.wa},{args.wb}] "
          f"svd_rank={args.svd_rank} density={args.density}", flush=True)


if __name__ == "__main__":
    main()
