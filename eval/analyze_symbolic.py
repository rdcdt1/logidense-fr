"""Post-hoc analysis of symbolic-CoT pilot results: accuracy + chain validity.

Regenerates the extreme MC-endpoint items (deterministic seed), matches them to
the pilot results by id, then parses each symbolic forward-chain and verifies it
with Z3 (faithfulness: every step is a real premise; validity: connected chain to
the entailed endpoint). Reports accuracy, validity rate, and failure reasons.
"""
from __future__ import annotations

import argparse
import json

from .datasets import make_logic_mc
from .symbolic import parse_logic_mc, parse_symbolic_chain, verify_symbolic_chain


_MC_PARAMS = {
    "extreme": dict(max_depth=16, distractors=6, branching=8),
    "ultra": dict(max_depth=24, distractors=10, branching=12),
    "ultra2": dict(max_depth=32, distractors=14, branching=16),
}


def analyze(results_path, limit=60, seed=0, difficulty="extreme"):
    params = _MC_PARAMS.get(difficulty, _MC_PARAMS["extreme"])
    items = {it["id"]: it for it in make_logic_mc(limit, seed, **params)}
    n = correct = valid = 0
    reasons: dict = {}
    with open(results_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("mode") != "symbolic":
                continue
            it = items.get(r["id"])
            if it is None:
                continue
            n += 1
            correct += int(bool(r["correct"]))
            facts, start = parse_logic_mc(it["question"])
            steps, ans = parse_symbolic_chain(r["pred"])
            answer_term = None
            if ans and ans in it["valid"]:
                answer_term = it["choices"][it["valid"].index(ans)]
            if answer_term is None:
                ok, reason = False, "no answer letter"
            else:
                ok, reason = verify_symbolic_chain(facts, steps, start, answer_term)
            valid += int(ok)
            reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "n": n,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "validity": round(valid / n, 4) if n else 0.0,
        "reasons": reasons,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Analyze symbolic-CoT pilot results")
    p.add_argument("results")
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--difficulty", default="extreme", choices=["extreme", "ultra", "ultra2"])
    a = p.parse_args(argv)
    print(json.dumps(analyze(a.results, a.limit, a.seed, a.difficulty), indent=2))


if __name__ == "__main__":
    main()