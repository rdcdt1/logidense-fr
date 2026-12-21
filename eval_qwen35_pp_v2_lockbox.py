"""Track Q35-PP-v2: Full Sealed Lockbox V2 Paired Showdown (`n=50 math_l5` + `n=50 mmlu_pro_stem`, `1,536t`):
Stock Frozen `Qwen3.5-4B (T=1)` vs `Qwen3.5-4B + Coda-PP-v2 (T=3, omega=0.15)`!

Uses left-padded `bs=4` batched decoding (`~4.0 GB` VRAM on RTX 4070 thanks to `Qwen3.5-4B`'s `4.50x`
smaller KV cache!) with `enable_thinking=False` (`disable_thinking=True` concise CoT), reporting exact
paired McNemar p-values, truncation rates, finished precision, and direct comparison vs `Qwen3-4B`
champions (`Coda-PP-v1`: `62.0% math_l5 / 58.0% mmlu_pro_stem`; `Coda-PP-v4`: `52.0% / 66.0%`).

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_qwen35_pp_v2_lockbox.py \\
      --adapter adapters/qwen35_coda_pp_rlvr_v2/final --n 50 --max-new 1536 --bs 4 \\
      --out results/intelligence/qwen35_pp_v2_lockbox_n50.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from eval_qwen35_kvfree_cognitive import _qwen35_device
from fast_qwen35_engine import load_fast_qwen35_marlin
from pingpong_looped_qwen3 import PingPongConfig
from qwen35_pingpong import Qwen35PingPongLooped


def _build_q35_prompt(tok: Any, it: dict[str, Any], suite: str) -> str:
    if suite == "math_l5":
        msgs = [
            {"role": "system", "content": "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}."},
            {"role": "user", "content": str(it["question"])},
        ]
    else:
        msgs = item_messages_v2(it, suite)
    return _format_chat(tok, msgs, disable_thinking=True)


@torch.no_grad()
def _eval_batched_suite(
    model_or_pp: Any,
    tok: Any,
    dev: torch.device,
    items: list[dict[str, Any]],
    suite: str,
    *,
    label: str,
    is_looped: bool,
    num_passes: int = 3,
    omega: float = 0.15,
    max_new: int = 1536,
    bs: int = 4,
) -> dict[str, Any]:
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos_raw = tok.eos_token_id
    eos_list = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_list:
        eos_list.append(im_end)

    prompts = [_build_q35_prompt(tok, it, suite) for it in items]
    ok_n = 0
    trunc_n = 0
    fin_n = 0
    fin_ok = 0
    toks_sum = 0
    per_id: dict[str, bool] = {}
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for s0 in range(0, len(items), int(bs)):
        batch_items = items[s0 : s0 + int(bs)]
        batch_pr = prompts[s0 : s0 + int(bs)]
        enc = tok(batch_pr, return_tensors="pt", padding=True, add_special_tokens=False)
        inp = enc["input_ids"].to(dev)
        amask = enc["attention_mask"].to(dev)
        in_len = int(inp.shape[1])

        if is_looped:
            out_ids = model_or_pp.generate(
                input_ids=inp, attention_mask=amask, max_new_tokens=int(max_new),
                num_passes=int(num_passes), loop_cd_omega=float(omega), temperature=0.0,
                eos_token_id=eos_list, pad_token_id=int(tok.pad_token_id),
            )
        else:
            out_ids = model_or_pp.generate(
                input_ids=inp, attention_mask=amask, max_new_tokens=int(max_new),
                do_sample=False, eos_token_id=eos_list, pad_token_id=int(tok.pad_token_id),
            )

        for bi, it in enumerate(batch_items):
            gen_ids = out_ids[bi, in_len:].tolist()
            # Trim at first EOS/pad
            trimmed: list[int] = []
            hit_eos = False
            for tid in gen_ids:
                if tid in eos_list or tid == int(tok.pad_token_id):
                    hit_eos = True
                    break
                trimmed.append(tid)
            txt = tok.decode(trimmed, skip_special_tokens=True).strip()
            nt = len(trimmed)
            tr = (not hit_eos) and (nt >= int(max_new) - 2)
            ok, ans = grade_item_v2(it, suite, txt)
            ok_n += int(ok)
            toks_sum += nt
            trunc_n += int(tr)
            if not tr:
                fin_n += 1
                fin_ok += int(ok)
            per_id[str(it["id"])] = bool(ok)
            rows.append({"id": it["id"], "ok": bool(ok), "ans": str(ans)[:36], "toks": nt, "trunc": tr})

        done = min(len(items), s0 + int(bs))
        if done % 10 == 0 or done == len(items) or done <= int(bs):
            el_m = (time.perf_counter() - t0) / 60.0
            print(
                f"  [{label:16s} {suite:13s} {done:2d}/{len(items)}] pass@1={ok_n}/{done} ({100*ok_n/done:.1f}%) | "
                f"trunc={trunc_n}/{done} | avg_t={toks_sum/done:.0f} | {el_m:.1f}m | vram={_peak_vram_mb():.0f}MB",
                flush=True,
            )
        _cleanup_cuda()

    el_min = round((time.perf_counter() - t0) / 60.0, 2)
    return {
        "n": len(items), "ok": ok_n, "pass1": round(ok_n / len(items), 4),
        "avg_toks": round(toks_sum / len(items), 1),
        "trunc_rate": round(trunc_n / len(items), 4),
        "finished_n": fin_n, "finished_prec": round(fin_ok / max(1, fin_n), 4),
        "elapsed_min": el_min, "per_id": per_id, "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--adapter", default="adapters/qwen35_coda_pp_rlvr_v2/final")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=1536)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--suites", default="math_l5,mmlu_pro_stem")
    ap.add_argument("--out", default="results/intelligence/qwen35_pp_v2_lockbox_n50.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    base_m, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    base_m.eval()
    dev = _qwen35_device(base_m)
    by_suite = load_sealed_lockbox_v2()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    # Arm 1: Stock Frozen Qwen3.5-4B (T=1)
    base_res: dict[str, Any] = {}
    for su in suites:
        base_res[su] = _eval_batched_suite(
            base_m, tok, dev, by_suite[su][: int(args.n)], su,
            label="Q35-Base-T1", is_looped=False, max_new=int(args.max_new), bs=int(args.bs),
        )

    # Arm 2: Qwen3.5-4B + Coda-PP-v2 (T=3, omega=0.15)
    with open(os.path.join(args.adapter, "loop_config.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    pp_model = Qwen35PingPongLooped(base_m, PingPongConfig.from_dict(meta["loop_config"]))
    pp_model.load_loop_adapter(args.adapter)
    pp_model.eval()

    pp_res: dict[str, Any] = {}
    comp: dict[str, Any] = {}
    for su in suites:
        pp_res[su] = _eval_batched_suite(
            pp_model, tok, dev, by_suite[su][: int(args.n)], su,
            label="Q35-CodaPP-v2-T3", is_looped=True, num_passes=3, omega=0.15,
            max_new=int(args.max_new), bs=int(args.bs),
        )
        p0 = base_res[su]["per_id"]
        p1 = pp_res[su]["per_id"]
        w = sum(1 for k in p0 if p1[k] and not p0[k])
        l = sum(1 for k in p0 if p0[k] and not p1[k])
        comp[su] = {
            "base_t1": base_res[su]["pass1"], "pp_v2_t3": pp_res[su]["pass1"],
            "delta_pp": round(100.0 * (pp_res[su]["pass1"] - base_res[su]["pass1"]), 2),
            "wins": w, "losses": l, "mcnemar_p": round(_exact_mcnemar_p(w, l), 4),
        }
        print(
            f"  [Q35 Lockbox V2 {su:13s}] Base T=1={100*comp[su]['base_t1']:.1f}% -> "
            f"Coda-PP-v2 T=3={100*comp[su]['pp_v2_t3']:.1f}% ({comp[su]['delta_pp']:+.1f} pp, +{w}/-{l}, p={comp[su]['mcnemar_p']})",
            flush=True,
        )

    out_obj = {
        "benchmark": "Track Q35-PP-v2: Sealed Lockbox V2 Paired Showdown (Qwen3.5-4B Base T=1 vs Coda-PP-v2 T=3)",
        "adapter": args.adapter, "n": int(args.n), "max_new": int(args.max_new),
        "peak_vram_mb": _peak_vram_mb(), "comparison": comp,
        "base_t1": base_res, "coda_pp_v2_t3": pp_res,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Track Q35-PP-v2 Eval] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
