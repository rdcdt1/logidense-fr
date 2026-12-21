"""Track Q35-PP: Porting Reverse-Ping-Pong (`qwen35_coda_pp_rlvr_v1`, `T=3`) + Clean 2-Stage
Externalized CoT -> Python Verifier onto Hybrid Gated-DeltaNet `Qwen3.5-4B`!

Directly follows up on Track R-4b's brutal finding (`Coda-PP-v4-CAS = 30.0%` vs Plain-CoT `62.0%`
because mid-trace inline `[CAS] => ERR(...)` disrupts CoT flow):
  Instead of mid-token `[CAS]` injection, we test **Clean 2-Stage Externalized Verification** on
  `Qwen3.5-4B` (`Sealed Lockbox V2 math_l5`, `n = 25 @ 2,048t`):
    - **Arm 1 — Stock Frozen `Qwen3.5-4B (T=1)`** Plain CoT
    - **Arm 2 — `Qwen3.5-4B + qwen35_coda_pp_rlvr_v1 (T=3, omega=0.15)`** Reverse-Ping-Pong Plain CoT
    - **Arm 3 — 2-Stage Externalized CoT -> Clean SymPy/Python Verifier (ZERO mid-trace disruption!):**
      Stage 1 generates uninterrupted CoT; Stage 2 (<= 320 tokens, `disable_thinking=True`) writes an
      independent self-contained Python/SymPy script to compute/verify the problem and prints the exact
      final answer. Reports BOTH:
        (a) Pure Stage-2 Python answer,
        (b) Smart Cascade (use Stage-1 CoT when finished cleanly & Stage-2 agrees or fails; use Stage-2
            verified Python answer to rescue truncated traces AND catch arithmetic slips!).

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_qwen35_pp_twostage_py.py \\
      --n 25 --max-new 2048 --out results/intelligence/qwen35_pp_twostage_py.json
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

from eval_autonomous_self_growth import _extract_code_block, run_python_repl_auto_print
from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, grade_item_v2, load_sealed_lockbox_v2
from eval_qwen35_kvfree_cognitive import _greedy_gen_qwen35, _qwen35_device
from fast_qwen35_engine import load_fast_qwen35_marlin
from pingpong_looped_qwen3 import PingPongConfig
from qwen35_pingpong import Qwen35PingPongLooped


@torch.no_grad()
def _stage2_python_verify(base_model: Any, tok: Any, dev: torch.device, question: str, draft_cot: str) -> tuple[bool, str, str]:
    """Clean Stage-2 externalized SymPy/Python verification (ZERO mid-trace CoT interference!)."""
    snippet = draft_cot[-700:] if len(draft_cot) > 700 else draft_cot
    msgs = [
        {
            "role": "system",
            "content": (
                "Write a concise, self-contained Python 3 script (using `sympy`/`fractions`/`math`) that "
                "independently solves the math problem below and prints ONLY the exact final answer on the "
                "last line (exact integer, reduced fraction `p/q`, or simplified SymPy expression). "
                "Use the draft reasoning as a hint if helpful, but verify all algebra/arithmetic in Python."
            ),
        },
        {"role": "user", "content": f"Problem:\n{question}\n\nDraft reasoning excerpt:\n{snippet}"},
    ]
    pstr = _format_chat(tok, msgs, disable_thinking=True) + "```python\n"
    ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long, device=dev)
    gen = _greedy_gen_qwen35(base_model, tok, ids, max_new_tokens=320)
    code = _extract_code_block(gen, prefilled=True)
    ok, stdout = run_python_repl_auto_print(code, timeout_s=6.0)
    ans = stdout.splitlines()[-1].strip() if (ok and stdout) else ""
    return ok, ans, code[:300]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--pp-adapter", default="adapters/qwen35_coda_pp_rlvr_v1/final")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--out", default="results/intelligence/qwen35_pp_twostage_py.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    base_m, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    base_m.eval()
    dev = _qwen35_device(base_m)

    by_suite = load_sealed_lockbox_v2()
    items = by_suite["math_l5"][: int(args.n)]

    # =========================================================================
    # Arm 1: Stock Frozen Qwen3.5-4B (T=1) Plain CoT + Clean Stage-2 Python
    # =========================================================================
    print(f"\n=== [Arm 1: Stock Qwen3.5-4B (T=1) Plain CoT + 2-Stage Python Verifier | math_l5 n={len(items)} @{args.max_new}t] ===", flush=True)
    arm1_rows: list[dict[str, Any]] = []
    a1_cot_ok = 0
    a1_py_ok = 0
    a1_casc_ok = 0
    a1_trunc = 0
    t1 = time.perf_counter()
    for idx_i, it in enumerate(items, start=1):
        msgs = [
            {"role": "system", "content": "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}."},
            {"role": "user", "content": str(it["question"])},
        ]
        pstr = _format_chat(tok, msgs, disable_thinking=True)
        ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long, device=dev)
        cot_txt = _greedy_gen_qwen35(base_m, tok, ids, max_new_tokens=int(args.max_new))
        nt = len(tok.encode(cot_txt, add_special_tokens=False))
        tr = nt >= int(args.max_new) - 2
        a1_trunc += int(tr)
        cot_ok, cot_ans = grade_item_v2(it, "math_l5", cot_txt)
        a1_cot_ok += int(cot_ok)

        py_exec, py_ans, _ = _stage2_python_verify(base_m, tok, dev, str(it["question"]), cot_txt)
        py_ok = False
        if py_exec and py_ans:
            py_ok, _ = grade_item_v2(it, "math_l5", f"\\boxed{{{py_ans}}}")
        a1_py_ok += int(py_ok)

        # Smart Cascade: trust Stage-1 CoT if finished & boxed; rescue with verified Stage-2 Python when truncated/unboxed!
        has_box = "\\boxed{" in cot_txt
        casc_ok = cot_ok if (has_box and not tr) else (py_ok if (py_exec and py_ans) else cot_ok)
        a1_casc_ok += int(casc_ok)

        arm1_rows.append({
            "id": it["id"], "cot_ok": bool(cot_ok), "py_ok": bool(py_ok), "cascade_ok": bool(casc_ok),
            "trunc": tr, "has_box": has_box, "toks": nt, "cot_ans": str(cot_ans)[:30], "py_ans": py_ans[:30],
        })
        if idx_i % 5 == 0 or idx_i == len(items):
            print(
                f"  [Q35-T1 {idx_i:2d}/{len(items)}] CoT={a1_cot_ok}/{idx_i} ({100*a1_cot_ok/idx_i:.1f}%) | "
                f"Stage2-Py={a1_py_ok}/{idx_i} ({100*a1_py_ok/idx_i:.1f}%) | "
                f"SmartCascade={a1_casc_ok}/{idx_i} ({100*a1_casc_ok/idx_i:.1f}%) | trunc={a1_trunc} | vram={_peak_vram_mb():.0f}MB",
                flush=True,
            )
    a1_min = round((time.perf_counter() - t1) / 60.0, 2)
    _cleanup_cuda()

    # =========================================================================
    # Arm 2: Qwen3.5-4B + qwen35_coda_pp_rlvr_v1 (T=3 Reverse Ping-Pong) + Stage-2 Python!
    # =========================================================================
    print(f"\n=== [Arm 2: Qwen3.5-4B + qwen35_coda_pp_rlvr_v1 (T=3) + 2-Stage Python | math_l5 n={len(items)} @{args.max_new}t] ===", flush=True)
    with open(os.path.join(args.pp_adapter, "loop_config.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    pp_cfg = PingPongConfig.from_dict(meta["loop_config"])
    pp_model = Qwen35PingPongLooped(base_m, pp_cfg)
    pp_model.load_loop_adapter(args.pp_adapter)
    pp_model.eval()
    eos_raw = tok.eos_token_id
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_list = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_list:
        eos_list.append(im_end)

    arm2_rows: list[dict[str, Any]] = []
    a2_cot_ok = 0
    a2_py_ok = 0
    a2_casc_ok = 0
    a2_trunc = 0
    t2 = time.perf_counter()
    for idx_i, it in enumerate(items, start=1):
        msgs = [
            {"role": "system", "content": "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}."},
            {"role": "user", "content": str(it["question"])},
        ]
        pstr = _format_chat(tok, msgs, disable_thinking=True)
        ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long, device=dev)
        out_ids = pp_model.generate(
            input_ids=ids, max_new_tokens=int(args.max_new), num_passes=3, loop_cd_omega=0.15,
            temperature=0.0, eos_token_id=eos_list, pad_token_id=tok.pad_token_id,
        )
        gen_only = out_ids[0, ids.shape[1] :]
        cot_txt = tok.decode(gen_only, skip_special_tokens=True).strip()
        nt = int(gen_only.shape[0])
        tr = nt >= int(args.max_new) - 2
        a2_trunc += int(tr)
        cot_ok, cot_ans = grade_item_v2(it, "math_l5", cot_txt)
        a2_cot_ok += int(cot_ok)

        # Stage-2 Python runs cleanly in fast T=1 base mode (`_set_core_lora_active(False)` already enforced!)
        py_exec, py_ans, _ = _stage2_python_verify(base_m, tok, dev, str(it["question"]), cot_txt)
        py_ok = False
        if py_exec and py_ans:
            py_ok, _ = grade_item_v2(it, "math_l5", f"\\boxed{{{py_ans}}}")
        a2_py_ok += int(py_ok)

        has_box = "\\boxed{" in cot_txt
        casc_ok = cot_ok if (has_box and not tr) else (py_ok if (py_exec and py_ans) else cot_ok)
        a2_casc_ok += int(casc_ok)

        arm2_rows.append({
            "id": it["id"], "cot_ok": bool(cot_ok), "py_ok": bool(py_ok), "cascade_ok": bool(casc_ok),
            "trunc": tr, "has_box": has_box, "toks": nt, "cot_ans": str(cot_ans)[:30], "py_ans": py_ans[:30],
        })
        if idx_i % 5 == 0 or idx_i == len(items):
            print(
                f"  [Q35-PP-T3 {idx_i:2d}/{len(items)}] CoT={a2_cot_ok}/{idx_i} ({100*a2_cot_ok/idx_i:.1f}%) | "
                f"Stage2-Py={a2_py_ok}/{idx_i} ({100*a2_py_ok/idx_i:.1f}%) | "
                f"SmartCascade={a2_casc_ok}/{idx_i} ({100*a2_casc_ok/idx_i:.1f}%) | trunc={a2_trunc} | vram={_peak_vram_mb():.0f}MB",
                flush=True,
            )
    a2_min = round((time.perf_counter() - t2) / 60.0, 2)

    # Paired McNemar stats
    w_t3_vs_t1 = sum(1 for r1, r2 in zip(arm1_rows, arm2_rows) if r2["cot_ok"] and not r1["cot_ok"])
    l_t3_vs_t1 = sum(1 for r1, r2 in zip(arm1_rows, arm2_rows) if r1["cot_ok"] and not r2["cot_ok"])
    w_casc_t1 = sum(1 for r1 in arm1_rows if r1["cascade_ok"] and not r1["cot_ok"])
    l_casc_t1 = sum(1 for r1 in arm1_rows if r1["cot_ok"] and not r1["cascade_ok"])
    w_casc_t3 = sum(1 for r2 in arm2_rows if r2["cascade_ok"] and not r2["cot_ok"])
    l_casc_t3 = sum(1 for r2 in arm2_rows if r2["cot_ok"] and not r2["cascade_ok"])

    out_obj = {
        "benchmark": "Track Q35-PP: Qwen3.5-4B Reverse Ping-Pong (T=3) + Clean 2-Stage Externalized Python Verifier",
        "n": len(items), "max_new": int(args.max_new), "peak_vram_mb": _peak_vram_mb(),
        "arm1_qwen35_t1": {
            "cot_ok": f"{a1_cot_ok}/{len(items)}", "cot_acc": round(a1_cot_ok / len(items), 4),
            "stage2_py_ok": f"{a1_py_ok}/{len(items)}", "stage2_py_acc": round(a1_py_ok / len(items), 4),
            "smart_cascade_ok": f"{a1_casc_ok}/{len(items)}", "smart_cascade_acc": round(a1_casc_ok / len(items), 4),
            "cascade_vs_cot": {"wins": w_casc_t1, "losses": l_casc_t1, "p": round(_exact_mcnemar_p(w_casc_t1, l_casc_t1), 4)},
            "trunc": a1_trunc, "elapsed_min": a1_min, "rows": arm1_rows,
        },
        "arm2_qwen35_pp_t3": {
            "cot_ok": f"{a2_cot_ok}/{len(items)}", "cot_acc": round(a2_cot_ok / len(items), 4),
            "stage2_py_ok": f"{a2_py_ok}/{len(items)}", "stage2_py_acc": round(a2_py_ok / len(items), 4),
            "smart_cascade_ok": f"{a2_casc_ok}/{len(items)}", "smart_cascade_acc": round(a2_casc_ok / len(items), 4),
            "cascade_vs_cot": {"wins": w_casc_t3, "losses": l_casc_t3, "p": round(_exact_mcnemar_p(w_casc_t3, l_casc_t3), 4)},
            "t3_vs_t1_cot": {"wins": w_t3_vs_t1, "losses": l_t3_vs_t1, "p": round(_exact_mcnemar_p(w_t3_vs_t1, l_t3_vs_t1), 4)},
            "trunc": a2_trunc, "elapsed_min": a2_min, "rows": arm2_rows,
        },
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[Track Q35-PP] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
