"""Track I-11: Breaking the `Qwen3.5-4B` Intelligence Ceiling (`math_l5 n=50` + `AIME 24/25 n=20` @ `4,096t`)
Under STRICT `O(1)` `PromptSink + Win1024` Fixed KV (`~34 MB` FIXED KV — `17x` smaller than `Qwen3-4B` `576 MB`!)!

Key Discovery from Track Q35-PP-v2 (`qwen35_pp_v2_lockbox_n50.json`):
  - `Qwen3.5-4B` (`disable_thinking=True`) achieved **`28/29 = 96.55%` finished precision** on
    Sealed Lockbox V2 `math_l5 (n=50 @ 1,536t)` — 21/50 failures were purely budget-truncated!
  - Meanwhile, `<think>` mode truncated `5/5 (100%)` even at `4,096t`.
  - Track I-11 therefore runs `Qwen3.5-4B` (`disable_thinking=True`) at **`4,096t`** under **STRICT `O(1)`
    `PromptSink + Win1024` Fixed KV (`~34 MB` FIXED KV!)**:
      1. **Selective `4,096t` Landing on ALL `21` truncated `math_l5` items** (combining cleanly with the
         `29` already-finished `1,536t` items -> full paired `n = 50` Sealed Lockbox V2 score!) — comparing
         BOTH **`O(1)` `PromptSink+Win1024`** AND **`Full-KV O(L)`** on those exact 21 items!
      2. **Full `AIME 24/25` (`n = 20 @ 4,096t`)** under **`O(1)` `PromptSink+Win1024` Fixed KV**!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_qwen35_4096_o1_intelligence_i11.py \\
      --max-new 4096 --win 1024 --out results/intelligence/qwen35_4096_o1_intelligence_i11.json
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

from paper_a_utils import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, grade_item_v2, load_sealed_lockbox_v2
from eval_qwen35_o1_window import generate_qwen35_o1_window
from fast_qwen35_engine import load_fast_qwen35_marlin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("QWEN35_MODEL_DIR", "Qwen/Qwen3.5-4B"))
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--win", type=int, default=1024)
    ap.add_argument("--out", default="results/intelligence/qwen35_4096_o1_intelligence_i11.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    by_suite = load_sealed_lockbox_v2()

    # Load `1,536t` n=50 baseline rows so we only re-run the `21` truncated items at `4,096t` (0 wasted compute!)
    with open(os.path.join(ROOT, "results/intelligence/qwen35_pp_v2_lockbox_n50.json"), "r", encoding="utf-8") as f:
        b1536 = json.load(f)["base_t1"]["math_l5"]
    prev_rows_by_id = {str(r["id"]): r for r in b1536["rows"]}
    math_items = by_suite["math_l5"][:50]
    trunc_items = [it for it in math_items if prev_rows_by_id[str(it["id"])]["trunc"]]
    fin_ok_base = sum(1 for it in math_items if (not prev_rows_by_id[str(it["id"])]["trunc"]) and prev_rows_by_id[str(it["id"])]["ok"])
    fin_n_base = sum(1 for it in math_items if not prev_rows_by_id[str(it["id"])]["trunc"])
    print(f"\n[Track I-11] Loaded 1,536t n=50 base: {fin_ok_base}/{fin_n_base} finished ({100*fin_ok_base/fin_n_base:.1f}% prec), {len(trunc_items)} truncated to land at {args.max_new}t!", flush=True)

    # =========================================================================
    # Part 1: Selective 4,096t Landing on ALL 21 Truncated math_l5 (O(1) Win1024 vs Full-KV!)
    # =========================================================================
    math_arms_out: dict[str, Any] = {}
    for arm_name, use_o1 in [(f"o1_sink_win{args.win}", True), ("full_kv_OL", False)]:
        rescued_ok = 0
        still_trunc = 0
        max_kv = 0.0
        rows_tr: list[dict[str, Any]] = []
        per_id_50 = {str(it["id"]): bool(prev_rows_by_id[str(it["id"])]["ok"]) for it in math_items}
        t0 = time.perf_counter()
        print(f"\n=== [Part 1: Selective 4,096t Landing ({arm_name}) on {len(trunc_items)} Truncated math_l5 Items] ===", flush=True)
        for idx_i, it in enumerate(trunc_items, start=1):
            msgs = [
                {"role": "system", "content": "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}."},
                {"role": "user", "content": str(it["question"])},
            ]
            pstr = _format_chat(tok, msgs, disable_thinking=True)
            ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)
            p_len = int(ids.shape[1])
            r = generate_qwen35_o1_window(
                model, tok, ids, max_new_tokens=int(args.max_new),
                sink_tokens=(p_len if use_o1 else None),
                window_tokens=(int(args.win) if use_o1 else None),
                prefill_chunk=512,
            )
            ok, ans = grade_item_v2(it, "math_l5", r["text"])
            tr = r["n_tokens"] >= int(args.max_new) - 2
            rescued_ok += int(ok)
            still_trunc += int(tr)
            max_kv = max(max_kv, r["final_kv_mb"])
            per_id_50[str(it["id"])] = bool(ok)
            rows_tr.append({
                "id": it["id"], "ok": bool(ok), "ans": str(ans)[:36], "toks": r["n_tokens"],
                "trunc": tr, "evictions": r["evictions"], "final_kv_mb": r["final_kv_mb"],
            })
            if idx_i % 5 == 0 or idx_i == len(trunc_items):
                tot50 = fin_ok_base + rescued_ok
                print(
                    f"  [I-11 {arm_name:16s} {idx_i:2d}/{len(trunc_items)}] rescued={rescued_ok}/{idx_i} -> "
                    f"math_l5_n50={tot50}/50 ({2*tot50:.1f}%) | still_trunc={still_trunc}/{idx_i} | "
                    f"last={r['n_tokens']:4d}t kv={r['final_kv_mb']:5.1f}MB | vram={_peak_vram_mb():.0f}MB",
                    flush=True,
                )
        tot_50_ok = sum(1 for v in per_id_50.values() if v)
        tot_50_fin = fin_n_base + (len(trunc_items) - still_trunc)
        math_arms_out[arm_name] = {
            "math_l5_n50_ok": tot_50_ok, "math_l5_n50_pass1": round(tot_50_ok / 50.0, 4),
            "delta_vs_1536t_pp": round(100.0 * (tot_50_ok / 50.0 - 0.56), 2),
            "rescued_of_21_trunc": f"{rescued_ok}/{len(trunc_items)}",
            "still_truncated_of_50": still_trunc,
            "finished_n_of_50": tot_50_fin,
            "finished_prec": round(tot_50_ok / max(1, tot_50_fin), 4),
            "max_kv_mb": round(max_kv, 2),
            "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
            "per_id_50": per_id_50, "truncated_rows": rows_tr,
        }
        _cleanup_cuda()

    # Paired McNemar between O(1) Win1024 and Full-KV at 4,096t!
    p_o1 = math_arms_out[f"o1_sink_win{args.win}"]["per_id_50"]
    p_fl = math_arms_out["full_kv_OL"]["per_id_50"]
    w_o1 = sum(1 for k in p_fl if p_o1[k] and not p_fl[k])
    l_o1 = sum(1 for k in p_fl if p_fl[k] and not p_o1[k])
    math_comp = {
        "o1_pass1": math_arms_out[f"o1_sink_win{args.win}"]["math_l5_n50_pass1"],
        "full_pass1": math_arms_out["full_kv_OL"]["math_l5_n50_pass1"],
        "wins_o1": w_o1, "losses_o1": l_o1, "mcnemar_p": round(_exact_mcnemar_p(w_o1, l_o1), 4),
        "kv_reduction_x": round(math_arms_out["full_kv_OL"]["max_kv_mb"] / max(0.01, math_arms_out[f"o1_sink_win{args.win}"]["max_kv_mb"]), 2),
    }
    print(
        f"  ==> [math_l5 n=50 @4096t O(1) vs Full-KV] O(1)={100*math_comp['o1_pass1']:.1f}% vs Full={100*math_comp['full_pass1']:.1f}% "
        f"(+{w_o1}/-{l_o1}, p={math_comp['mcnemar_p']}) | KV {math_comp['kv_reduction_x']:.2f}x smaller!",
        flush=True,
    )

    # =========================================================================
    # Part 2: Full AIME 24/25 (`n = 20 @ 4,096t`, `disable_thinking=True`) under O(1) PromptSink+Win1024!
    # =========================================================================
    aime_items = by_suite["aime_24_25"][:20]
    a_ok = 0
    a_trunc = 0
    a_fin = 0
    a_fin_ok = 0
    a_toks = 0
    a_max_kv = 0.0
    a_rows: list[dict[str, Any]] = []
    t_a = time.perf_counter()
    print(f"\n=== [Part 2: Full AIME 24/25 (n=20 @ {args.max_new}t, concise CoT) under O(1) PromptSink+Win{args.win}] ===", flush=True)
    for idx_i, it in enumerate(aime_items, start=1):
        msgs = [
            {"role": "system", "content": "Solve the AIME competition math problem step by step concisely and put your final integer answer in \\boxed{...}."},
            {"role": "user", "content": str(it["question"])},
        ]
        pstr = _format_chat(tok, msgs, disable_thinking=True)
        ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)
        p_len = int(ids.shape[1])
        r = generate_qwen35_o1_window(
            model, tok, ids, max_new_tokens=int(args.max_new),
            sink_tokens=p_len, window_tokens=int(args.win), prefill_chunk=512,
        )
        ok, ans = grade_item_v2(it, "aime_24_25", r["text"])
        tr = r["n_tokens"] >= int(args.max_new) - 2
        a_ok += int(ok)
        a_trunc += int(tr)
        if not tr:
            a_fin += 1
            a_fin_ok += int(ok)
        a_toks += r["n_tokens"]
        a_max_kv = max(a_max_kv, r["final_kv_mb"])
        a_rows.append({
            "id": it["id"], "ok": bool(ok), "ans": str(ans)[:36], "toks": r["n_tokens"],
            "trunc": tr, "evictions": r["evictions"], "final_kv_mb": r["final_kv_mb"],
        })
        if idx_i % 5 == 0 or idx_i == len(aime_items):
            print(
                f"  [I-11 AIME {idx_i:2d}/20] pass@1={a_ok}/{idx_i} ({100*a_ok/idx_i:.1f}%) | "
                f"fin_prec={a_fin_ok}/{max(1,a_fin)} | trunc={a_trunc}/{idx_i} | kv={r['final_kv_mb']:.1f}MB FIXED | vram={_peak_vram_mb():.0f}MB",
                flush=True,
            )
    aime_out = {
        "n": 20, "ok": a_ok, "pass1": round(a_ok / 20.0, 4),
        "finished_n": a_fin, "finished_prec": round(a_fin_ok / max(1, a_fin), 4),
        "trunc_rate": round(a_trunc / 20.0, 4), "avg_toks": round(a_toks / 20.0, 1),
        "max_fixed_kv_mb": round(a_max_kv, 2),
        "elapsed_min": round((time.perf_counter() - t_a) / 60.0, 2),
        "rows": a_rows,
    }

    out_obj = {
        "benchmark": f"Track I-11: Qwen3.5-4B Concise-CoT 4,096t Ceiling under O(1) PromptSink+Win{args.win} KV (math_l5 n=50 + AIME n=20)",
        "peak_vram_mb": _peak_vram_mb(),
        "math_l5_n50_4096t": math_arms_out,
        "math_l5_o1_vs_full_comparison": math_comp,
        "aime_24_25_n20_4096t_o1": aime_out,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Track I-11] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
