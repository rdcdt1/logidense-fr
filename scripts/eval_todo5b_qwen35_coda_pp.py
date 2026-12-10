"""Track #5B Evaluation: `Qwen3.5-4B` `Coda-Driven Ping-Pong` (`T=3, omega=0.15`) vs Stock Base (`55.0%`, `11/20`).

100% matched `math_l5 (n=20 @ 2048t)` head-to-head comparison on WSL2 Marlin INT4 + FLA Triton kernels!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_frontier_hard import _format_chat
from eval_lockbox_v2 import grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from pingpong_looped_qwen3 import PingPongConfig
from qwen35_pingpong import Qwen35PingPongLooped, load_qwen35_marlin_text_base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--loop-adapter", default="adapters/qwen35_coda_pp_rlvr_v1/final")
    ap.add_argument("--n-math", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--out", default="results/todo5_qwen35/qwen35_coda_pp_rlvr_v1_math20_summary.json")
    args = ap.parse_args()

    base_m, tok = load_qwen35_marlin_text_base(args.model_dir, group_size=64, dtype=torch.bfloat16, device="cuda")
    cfg_p = os.path.join(args.loop_adapter, "loop_config.json")
    meta = json.load(open(cfg_p, encoding="utf-8"))
    lc = meta.get("loop_config", meta)
    valid = {f.name for f in PingPongConfig.__dataclass_fields__.values()}
    cfg = PingPongConfig(**{k: v for k, v in lc.items() if k in valid})
    model = Qwen35PingPongLooped(base_m, cfg)
    model.load_loop_adapter(args.loop_adapter)
    model.eval()
    dev = next(model.workspace_entry.parameters()).device

    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    items = load_sealed_lockbox_v2()["math_l5"][: args.n_math]
    p_strs = []
    for it in items:
        msgs = item_messages_v2(it, "math_l5")
        try:
            p_strs.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        except Exception:
            p_strs.append(_format_chat(tok, msgs))

    rows: list[dict] = [{} for _ in items]
    t0 = time.time()
    n_done = 0
    for b0 in range(0, len(items), args.bs):
        idxs = list(range(b0, min(b0 + args.bs, len(items))))
        enc = tok([p_strs[i] for i in idxs], return_tensors="pt", padding=True, truncation=True, max_length=3072, add_special_tokens=False).to(dev)
        in_len = int(enc["input_ids"].shape[1])
        tb = time.time()
        with torch.no_grad():
            out_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=args.max_new,
                num_passes=3,
                loop_cd_omega=args.omega,
                temperature=0.0,
                eos_token_id=tok.eos_token_id,
                pad_token_id=pad_id,
            )
        dt = time.time() - tb
        btoks = 0
        for ri, oi in enumerate(idxs):
            gen = out_ids[ri, in_len:].tolist()
            while gen and gen[-1] == pad_id:
                gen.pop()
            btoks += len(gen)
            txt = tok.decode(gen, skip_special_tokens=True).strip()
            ok, pred = grade_item_v2(items[oi], "math_l5", txt)
            rows[oi] = {
                "id": str(items[oi]["id"]),
                "ok": bool(ok),
                "pred": pred,
                "n_tokens": len(gen),
                "truncated": len(gen) >= args.max_new - 2,
            }
        n_done += len(idxs)
        cur_ok = sum(1 for r in rows if r and r.get("ok"))
        print(
            f"  [qwen35-coda-pp] {n_done}/{len(items)} (+{btoks}t in {dt:.1f}s = {btoks/max(1e-3,dt):.1f} tok/s) "
            f"cum={cur_ok}/{n_done} ({100*cur_ok/n_done:.1f}%)",
            flush=True,
        )

    # Compare paired vs Stock Qwen3.5-4B Base (`results/todo5_qwen35/qwen35_marlin_pingpong_bench.json`)
    base_p = os.path.join(ROOT, "results", "todo5_qwen35", "qwen35_marlin_pingpong_bench.json")
    paired = {}
    if os.path.exists(base_p):
        brows = {r["id"]: bool(r["ok"]) for r in json.load(open(base_p, encoding="utf-8")).get("rows", [])}
        wins = [r["id"] for r in rows if r["ok"] and not brows.get(r["id"], False)]
        losses = [r["id"] for r in rows if (not r["ok"]) and brows.get(r["id"], False)]
        paired = {"base_ok": sum(brows.get(r["id"], False) for r in rows), "wins": wins, "losses": losses}

    n_ok = sum(1 for r in rows if r["ok"])
    summary = {
        "model": args.model_dir,
        "loop_adapter": args.loop_adapter,
        "omega": args.omega,
        "n": len(rows),
        "n_ok": n_ok,
        "pass_at_1": round(100.0 * n_ok / max(1, len(rows)), 2),
        "trunc_rate": round(100.0 * sum(1 for r in rows if r["truncated"]) / max(1, len(rows)), 2),
        "avg_tokens": round(sum(r["n_tokens"] for r in rows) / max(1, len(rows)), 1),
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "paired_vs_qwen35_base": paired,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== TRACK #5B QWEN3.5-4B CODA-PP SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
