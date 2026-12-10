"""Track #4: Native-Vocab Symbolic Compression + Coda-Driven Ping-Pong (`math_l5 n=50 @ 2048t`).

Tests combining Day-1's winning Native-Vocab ASCII Symbolic Compression (`->`, `=>`, `:=`, `!=`,
zero new special tokens, zero prose filler) directly with our #1 Reverse-Flow Champion
`coda_pingpong_rlvr_v1/final` (`T=3, omega=0.15`, WSL2 Marlin INT4 `--bs 4`) on virgin `math_l5 (n=50)`.

Directly measures whether compressing derivations rescues the `38%` `2048t` truncation ceiling of
`coda_pingpong_rlvr_v1` (`62.0%, 1444.9 avg toks`) at zero KL drift!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_frontier_hard import _format_chat
from eval_lockbox_v2 import grade_item_v2, load_sealed_lockbox_v2
from looped_qwen3 import load_raw_4bit_base
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter


NATIVE_SYMBOLIC_MATH_SYS = (
    "You are an expert competition mathematician using ultra-compact native symbolic notation. "
    "Rules: (1) NO verbose English prose, NO greetings, NO re-copying the problem, NO multi-line display $$...$$. "
    "(2) Compress every algebraic step onto dense 1-line symbolic chains using `:=`, `->`, `=>`, `;`, `!=`. "
    "(3) Verify key arithmetic concisely inline, then immediately finish with your exact simplified answer inside \\boxed{...}."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--suite", default="math_l5")
    ap.add_argument("--n-per-suite", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--out-prefix", default="results/todo4_symbolic_pp/coda_pp_native_sym_math50_2048")
    args = ap.parse_args()

    items = load_sealed_lockbox_v2()[args.suite][: args.n_per_suite]
    base_m, tok = load_raw_4bit_base(args.base_model)
    model = wrap_with_pingpong_adapter(base_m, args.loop_adapter, num_passes=args.num_passes, loop_cd_omega=args.omega)
    model.eval()
    dev = next(model.workspace_entry.parameters()).device
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    p_strs = [
        _format_chat(tok, [{"role": "system", "content": NATIVE_SYMBOLIC_MATH_SYS}, {"role": "user", "content": it["question"]}])
        for it in items
    ]
    order = sorted(range(len(items)), key=lambda i: len(p_strs[i]))

    rows: list[dict[str, Any]] = [{} for _ in items]
    t0 = time.time()
    n_done = 0
    for b0 in range(0, len(order), args.bs):
        idxs = order[b0 : b0 + args.bs]
        enc = tok([p_strs[i] for i in idxs], return_tensors="pt", padding=True, truncation=True, max_length=3072, add_special_tokens=False).to(dev)
        in_len = int(enc["input_ids"].shape[1])
        tb = time.time()
        with torch.no_grad():
            out_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=args.max_new,
                num_passes=args.num_passes,
                loop_cd_omega=args.omega,
                temperature=0.0,
                eos_token_id=tok.eos_token_id,
                pad_token_id=pad_id,
            )
        dt = time.time() - tb
        btoks = 0
        for r_i, orig_i in enumerate(idxs):
            gen_ids = out_ids[r_i, in_len:].tolist()
            # Strip trailing pad/eos
            while gen_ids and gen_ids[-1] == pad_id:
                gen_ids.pop()
            n_t = len(gen_ids)
            btoks += n_t
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            ok, pred_ext = grade_item_v2(items[orig_i], args.suite, txt)
            rows[orig_i] = {
                "id": str(items[orig_i]["id"]),
                "ok": bool(ok),
                "pred": pred_ext,
                "n_tokens": n_t,
                "truncated": n_t >= args.max_new - 2,
                "text_tail": txt[-400:],
            }
        n_done += len(idxs)
        ok_so_far = sum(1 for r in rows if r and r.get("ok"))
        print(
            f"  [todo4-sym] {n_done}/{len(items)} (+{btoks}t in {dt:.1f}s = {btoks/max(1e-3,dt):.1f} tok/s) "
            f"cum_ok={ok_so_far}/{n_done} ({100*ok_so_far/n_done:.1f}%)",
            flush=True,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_prefix)), exist_ok=True)
    jsonl_p = f"{args.out_prefix}.jsonl"
    with open(jsonl_p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows)
    n_ok = sum(1 for r in rows if r["ok"])
    avg_toks = sum(r["n_tokens"] for r in rows) / max(1, n)
    trunc_rate = 100.0 * sum(1 for r in rows if r["truncated"]) / max(1, n)
    summary = {
        "task": "todo4_native_symbolic_compression_pingpong",
        "suite": args.suite,
        "n": n,
        "n_ok": n_ok,
        "pass_at_1": round(100.0 * n_ok / max(1, n), 2),
        "trunc_rate": round(trunc_rate, 2),
        "avg_tokens": round(avg_toks, 1),
        "token_reduction_vs_1445_pct": round(100.0 * (1.0 - avg_toks / 1444.9), 2),
        "wall_min": round((time.time() - t0) / 60.0, 2),
    }
    sum_p = f"{args.out_prefix}_summary.json"
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== TRACK #4 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
