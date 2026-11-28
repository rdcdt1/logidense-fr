"""Gate 0 evaluation runner.

Example (local 4-bit baselines):
    python -m eval.run_eval --backend hf --model Qwen/Qwen3-4B-Instruct-2507 \
        --quant 4bit --categories math,logic,general --limit 60 \
        --modes direct,cot --out results/baseline.jsonl

Hardened go/no-go benchmark for Gate 1 (deeper logic, random math, balanced MMLU):
    python -m eval.run_eval ... --difficulty hard --out results/baseline_hard.jsonl

Resume an interrupted run (skips already-computed (id, mode) pairs, appends):
    python -m eval.run_eval ... --out results/baseline.jsonl --resume
"""
from __future__ import annotations

import argparse
import json
import os
import time

from . import datasets as D
from .backends import make_backend
from .prompts import build_messages
from .score import score_item


def load_done_keys(path):
    """Return the set of (id, mode) pairs already present in a results JSONL."""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in r and "mode" in r:
                done.add((r["id"], r["mode"]))
    return done


def _keep_awake():
    """Prevent system sleep while the process runs (Windows, process-scoped)."""
    if os.name == "nt":
        import ctypes

        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED; cleared automatically on exit.
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def main(argv=None):
    p = argparse.ArgumentParser(description="LogiDense-FR Gate 0 eval runner")
    p.add_argument("--backend", default="hf", choices=["hf", "api"])
    p.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--adapter", default=None, help="LoRA adapter path to load")
    p.add_argument("--quant", default=None, choices=[None, "4bit"])
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--max-memory", default=None, help="e.g. 7GiB for GPU 0")
    p.add_argument("--categories", default="math,logic,general")
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--modes", default="direct,cot")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=1,
                   help="prompts per generate call (HF backend); >1 speeds up eval")
    p.add_argument(
        "--difficulty",
        default="standard",
        choices=["standard", "hard", "veryhard", "extreme", "ultra", "ultra2"],
    )
    p.add_argument("--out", default="results/baseline.jsonl")
    p.add_argument(
        "--resume",
        action="store_true",
        help="skip already-computed (id, mode) pairs and append to --out",
    )
    p.add_argument(
        "--keep-awake",
        action="store_true",
        help="prevent system sleep during the run (Windows only)",
    )
    args = p.parse_args(argv)

    if args.keep_awake:
        _keep_awake()

    spec = {
        "backend": args.backend,
        "model": args.model,
        "quant": args.quant,
        "dtype": args.dtype,
        "base_url": args.base_url,
        "api_key": args.api_key,
        "adapter": args.adapter,
    }
    if args.max_memory:
        spec["max_memory"] = {0: args.max_memory}
    backend = make_backend(spec)

    cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    items = []
    for c in cats:
        items.extend(
            D.load_category(
                c, limit=args.limit, seed=args.seed, difficulty=args.difficulty
            )
        )
    print(
        f"loaded {len(items)} items; modes={modes}; difficulty={args.difficulty}",
        flush=True,
    )

    done = load_done_keys(args.out) if args.resume else set()
    if done:
        print(f"resume: {len(done)} records already done", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open_mode = "a" if args.resume else "w"
    n = 0
    skipped = 0
    t0 = time.time()

    tasks = []
    for item in items:
        for mode in modes:
            if (item["id"], mode) in done:
                skipped += 1
                continue
            tasks.append((item, mode))

    bs = max(1, args.batch_size)
    use_batch = bs > 1 and hasattr(backend, "batch_generate")
    step = bs if use_batch else 1
    with open(args.out, open_mode, encoding="utf-8") as f:
        for start in range(0, len(tasks), step):
            chunk = tasks[start:start + step]
            if use_batch:
                preds = backend.batch_generate(
                    [build_messages(it, md) for it, md in chunk],
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                )
            else:
                preds = [
                    backend.generate(
                        build_messages(it, md),
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                    )
                    for it, md in chunk
                ]
            for (item, mode), pred in zip(chunk, preds):
                correct = score_item(item, pred)
                rec = {
                    "id": item["id"],
                    "category": item["category"],
                    "mode": mode,
                    "gold": item["gold"],
                    "pred": pred,
                    "correct": correct,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n += 1
                if n % 10 == 0:
                    print(
                        f"{n} gens ({skipped} skipped), {time.time() - t0:.0f}s",
                        flush=True,
                    )
    print(
        f"done: {n} new generations ({skipped} skipped) -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()