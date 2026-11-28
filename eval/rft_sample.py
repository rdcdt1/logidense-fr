"""Gate 3: RFT/STaR rejection sampling.

Sample candidate symbolic chains from the SFT model, keep only those that are
premise-faithful + Z3-valid + correct, and write them as an SFT-format dataset for
a further fine-tuning round. This directly rewards faithfulness (every step a real
premise) and validity, closing the residual hallucination gap.

Usage:
    python -m eval.rft_sample --adapter adapters/sft_extreme --out data/rft_verified.jsonl
"""
from __future__ import annotations

import argparse
import json

from .backends import HFBackend
from .datasets import make_logic_mc
from .prompts import build_messages
from .symbolic import parse_logic_mc, parse_symbolic_chain, verify_symbolic_chain


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--adapter", default="adapters/sft_extreme")
    p.add_argument("--n-problems", type=int, default=60)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--seed", type=int, default=456)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--out", default="data/rft_verified.jsonl")
    args = p.parse_args(argv)

    backend = HFBackend(
        args.model, quant="4bit", max_memory={0: "7GiB"}, adapter=args.adapter
    )
    items = make_logic_mc(
        args.n_problems, args.seed, max_depth=16, distractors=6, branching=8
    )
    kept = []
    total = 0
    for it in items:
        facts, start = parse_logic_mc(it["question"])
        target = it["choices"][it["valid"].index(it["gold"])]
        msgs = build_messages(it, "symbolic")
        for _ in range(args.samples):
            pred = backend.generate(
                msgs, max_new_tokens=args.max_new_tokens, temperature=args.temperature
            )
            total += 1
            steps, ans = parse_symbolic_chain(pred)
            if ans != it["gold"]:
                continue
            ok, _ = verify_symbolic_chain(facts, steps, start, target)
            if not ok:
                continue
            kept.append(
                {"id": it["id"], "messages": msgs + [{"role": "assistant", "content": pred}]}
            )
        if total % 20 == 0:
            print(f"sampled {total}, kept {len(kept)}", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for e in kept:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"done: sampled {total}, kept {len(kept)} verified -> {args.out}", flush=True)


if __name__ == "__main__":
    main()