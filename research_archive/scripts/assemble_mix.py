"""Assemble the authentic + verified reasoning mix for SFT.

Sources (provenance tracked per item):
  data/authentic_math.jsonl    open-r1/OpenR1-Math-220k (olympiads/contests, verified)
  data/authentic_code.jsonl    open-r1/codeforces editorials (rating>=2100)
  data/authentic_science.jsonl multimodal-reasoning-lab/Physics (text-only)
  data/verified_logic.jsonl    synthetic Z3-verified symbolic families

Filters each example to fit --max-len tokens (no answer truncation), shuffles,
and writes data/authentic_mix.jsonl + a provenance manifest.
"""
import argparse
import json
import os
import random
from collections import Counter

from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
SOURCES = ["authentic_math", "authentic_code", "authentic_science", "verified_logic"]


def load(name):
    p = os.path.join(DATA, name + ".jsonl")
    if not os.path.exists(p):
        print("MISSING:", p)
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(DATA, "authentic_mix.jsonl"))
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    kept, dropped = [], Counter()
    per_src = Counter()
    lens = []
    for name in SOURCES:
        for e in load(name):
            full = tok.apply_chat_template(e["messages"], tokenize=False)
            n = len(tok(full, add_special_tokens=False)["input_ids"])
            if n > args.max_len:
                dropped[name + ":too_long"] += 1
                continue
            if n < 40:
                dropped[name + ":too_short"] += 1
                continue
            e.setdefault("meta", {})["source_file"] = name
            e["meta"]["token_len"] = n
            kept.append(e)
            per_src[name] += 1
            lens.append(n)
    print("max_len:", args.max_len)
    print("kept per source:", dict(per_src))
    print("dropped:", dict(dropped))
    if lens:
        lens.sort()
        print(f"token len: min={lens[0]} med={lens[len(lens)//2]} "
              f"p90={lens[int(len(lens)*0.9)]} max={lens[-1]} total={sum(lens)}")

    rng = random.Random(args.seed)
    rng.shuffle(kept)
    with open(args.out, "w", encoding="utf-8") as f:
        for e in kept:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    manifest = {"total": len(kept), "max_len": args.max_len,
                "per_source": dict(per_src), "dropped": dict(dropped),
                "total_tokens": sum(lens)}
    with open(args.out + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("saved", args.out, len(kept))


if __name__ == "__main__":
    main()
