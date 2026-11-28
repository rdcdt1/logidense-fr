"""Gate 2: verified symbolic-trace SFT dataset.

For each generated logic problem, compute the ground-truth forward-chain (every
edge a real premise, connected, Z3-entailed) and format it as an SFT example
whose assistant completion is the dense symbolic trace. These traces are
faithful + valid by construction, so SFT teaches the format with correct
reasoning. Used for SFT and as the gold reference for RFT/STaR.
"""
from __future__ import annotations

from .datasets import make_logic_mc
from .prompts import build_messages
from .symbolic import (
    gold_forward_chain,
    parse_logic_mc,
    parse_symbolic_chain,
    verify_symbolic_chain,
)


def gold_trace(item):
    """Return the faithful+valid dense forward-chain completion for an item."""
    facts, start = parse_logic_mc(item["question"])
    target = item["choices"][item["valid"].index(item["gold"])]
    path = gold_forward_chain(facts, start, target)
    if path is None:
        return None
    chain = "\n".join(f"{a} -> {b}" for a, b in path)
    return chain + f"\nAnswer: {item['gold']}"


def make_sft_dataset(n=200, seed=0, max_depth=16, distractors=6, branching=8):
    """Build SFT examples (chat messages) with verified gold-trace completions."""
    items = make_logic_mc(n, seed, max_depth=max_depth, distractors=distractors, branching=branching)
    examples = []
    for it in items:
        trace = gold_trace(it)
        if trace is None:
            continue
        facts, start = parse_logic_mc(it["question"])
        steps, _ = parse_symbolic_chain(trace)
        target = it["choices"][it["valid"].index(it["gold"])]
        ok, _ = verify_symbolic_chain(facts, steps, start, target)
        if not ok:
            continue
        messages = build_messages(it, "symbolic") + [
            {"role": "assistant", "content": trace}
        ]
        examples.append({"id": it["id"], "messages": messages})
    return examples