"""Paired native halting eval — the GO/NO-GO metric (LOCAL_H1_PLAN.md §7.1 Eval 2b).

pass@1 vs loop@T (blind + gold-free verifier), ECE/Brier, C->W, premature-halt,
degeneration — on the SAME seed-999 rlvr_val hard+extreme items for H0 and H1.

  python eval_halting_pair.py --adapter adapters/native_mg_halt_stage_h0/stage_h0 --label h0_pair
  python eval_halting_pair.py --adapter adapters/native_mg_halt_local_v1/final --label h1_pair
"""
import argparse
import json
import os
import random
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from train_native_rlvr import load_native_model
from train_halting import resolve_halting_tokens, evaluate_halting


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--tasks", default=os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--label", required=True)
    ap.add_argument("--max-len", type=int, default=1280)
    args = ap.parse_args()

    tasks = [json.loads(l) for l in open(args.tasks, encoding="utf-8")]
    val_he = [t for t in tasks if t["split"] == "rlvr_val"
              and t["difficulty"] in ("hard", "extreme")]
    rng = random.Random(999)
    val = rng.sample(val_he, min(args.n, len(val_he)))
    print(f"evaluating {len(val)} hard/extreme val items (seed 999)", flush=True)

    import torch
    model, tok = load_native_model("Qwen/Qwen3-4B-Instruct-2507",
                                   adapter_dir=args.adapter, lora_r=16, load_in_4bit=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    htoks = resolve_halting_tokens(tok)
    ev = SimpleNamespace(tmax=4, round1_max_new=384, round1_max_new_long=512,
                         rev_max_new=224, nl_max_new=48, max_len=args.max_len, tau_halt=0.65,
                         rollout_bs=8)

    out = {}
    for verif in (False, True):
        t0 = time.time()
        r = evaluate_halting(model, tok, htoks, val, ev, use_verifier=verif)
        r["secs"] = round(time.time() - t0)
        out["verif" if verif else "blind"] = r
        print(f"[{args.label}] {'verif' if verif else 'blind'}: {json.dumps(r)}", flush=True)
    path = os.path.join(ROOT, "results", f"{args.label}_halting_pair.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
