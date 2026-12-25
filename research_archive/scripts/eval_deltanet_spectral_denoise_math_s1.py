"""Track S-1: Zero-Training DeltaNet Spectral Denoising on REAL Sealed Lockbox V2 `math_l5`!

Directly tests whether Law #20's `+30.0 pp` spectral denoising gain on `app30` (`p = 0.0225`)
transfers to REAL competition math (`Sealed Lockbox V2 math_l5`, `n = 25 @ 1,536t`) on `Qwen3.5-4B`!

Compares 4 paired arms (`enable_thinking=False`, exact same 25 problems, paired McNemar):
  - `baseline_fp32`: Unmodified `Qwen3.5-4B` (full-rank FP32 DeltaNet states)
  - `post_prefill_r4`: Exact top-`4` SVD projection on all 24 DeltaNet matrices ONCE right after
    prompt prefill (strips chat-template/system boilerplate singular modes before token 1!)
  - `periodic_256_r8`: Top-`8` SVD projection right after prefill AND every `256` generated tokens
    (sweeps accumulated DeltaNet interference mid-proof!)
  - `periodic_256_r4`: Aggressive top-`4` SVD projection right after prefill AND every `256` tokens!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_deltanet_spectral_denoise_math_s1.py \\
      --n 25 --max-new 1536 --out results/intelligence/deltanet_spectral_denoise_math_s1.json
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
from eval_law20_mechanistic_s2 import _project_cache_band_svd
from eval_lockbox_v2 import _format_chat, grade_item_v2, load_sealed_lockbox_v2
from eval_qwen35_kvfree_cognitive import _qwen35_device
from fast_qwen35_engine import load_fast_qwen35_marlin


@torch.no_grad()
def _generate_with_spectral_denoise(
    model: Any,
    tok: Any,
    dev: torch.device,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 1536,
    denoise_rank: int = 0,          # 0 = off (exact FP32 baseline)
    periodic_every: int = 0,        # 0 = post-prefill ONLY; >0 = also every K generated tokens
    layer_band: set[int] | None = None,
) -> dict[str, Any]:
    eos_raw = tok.eos_token_id
    eos_ids = {int(eos_raw)} if isinstance(eos_raw, int) else {int(e) for e in (eos_raw or [])}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    target_layers = set(range(24)) if layer_band is None else set(layer_band)
    t0 = time.perf_counter()
    out = model(input_ids=input_ids.to(dev), use_cache=True, logits_to_keep=1)
    pkv = out.past_key_values
    denoise_calls = 0
    if denoise_rank > 0:
        _project_cache_band_svd(pkv, target_layers, rank=denoise_rank)
        denoise_calls += 1

    nxt = int(out.logits[0, -1, :].argmax().item())
    gen: list[int] = []
    for step_i in range(int(max_new_tokens)):
        if nxt in eos_ids:
            break
        gen.append(nxt)
        if denoise_rank > 0 and periodic_every > 0 and (step_i + 1) % periodic_every == 0:
            _project_cache_band_svd(pkv, target_layers, rank=denoise_rank)
            denoise_calls += 1
        step_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        out = model(input_ids=step_t, past_key_values=pkv, use_cache=True, logits_to_keep=1)
        pkv = out.past_key_values
        nxt = int(out.logits[0, -1, :].argmax().item())

    del pkv
    return {
        "text": tok.decode(gen, skip_special_tokens=True).strip(),
        "n_tokens": len(gen),
        "denoise_calls": denoise_calls,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--max-new", type=int, default=1536)
    ap.add_argument("--out", default="results/intelligence/deltanet_spectral_denoise_math_s1.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    dev = _qwen35_device(model)

    items = load_sealed_lockbox_v2()["math_l5"][: int(args.n)]
    arm_specs = [
        ("baseline_fp32", 0, 0, None),
        ("post_prefill_earlymid_r4", 4, 0, set(range(0, 16))),
        ("post_prefill_all24_r4", 4, 0, set(range(0, 24))),
        ("periodic_256_earlymid_r8", 8, 256, set(range(0, 16))),
    ]

    arms_res: dict[str, Any] = {}
    print(f"\n=== [Track S-1: Zero-Training DeltaNet Spectral Denoising on Sealed Lockbox V2 math_l5 (n={len(items)} @{args.max_new}t)] ===", flush=True)
    for aname, rank_v, per_v, band_v in arm_specs:
        ok_n = 0
        trunc_n = 0
        toks_sum = 0
        per_id: dict[str, bool] = {}
        rows: list[dict[str, Any]] = []
        t_a = time.perf_counter()
        for idx_i, it in enumerate(items, start=1):
            msgs = [
                {"role": "system", "content": "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}."},
                {"role": "user", "content": str(it["question"])},
            ]
            pstr = _format_chat(tok, msgs, disable_thinking=True)
            ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)
            r = _generate_with_spectral_denoise(
                model, tok, dev, ids, max_new_tokens=int(args.max_new),
                denoise_rank=rank_v, periodic_every=per_v, layer_band=band_v,
            )
            ok, ans = grade_item_v2(it, "math_l5", r["text"])
            tr = r["n_tokens"] >= int(args.max_new) - 2
            ok_n += int(ok)
            trunc_n += int(tr)
            toks_sum += r["n_tokens"]
            per_id[str(it["id"])] = bool(ok)
            rows.append({"id": it["id"], "ok": bool(ok), "ans": str(ans)[:30], "toks": r["n_tokens"], "trunc": tr, "denoise_calls": r["denoise_calls"]})
            if idx_i % 5 == 0 or idx_i == len(items):
                print(
                    f"  [{aname:16s} {idx_i:2d}/{len(items)}] pass@1={ok_n}/{idx_i} ({100*ok_n/idx_i:.1f}%) | "
                    f"trunc={trunc_n}/{idx_i} avg_t={toks_sum/idx_i:.0f} | vram={_peak_vram_mb():.0f}MB",
                    flush=True,
                )
        arms_res[aname] = {
            "n": len(items), "ok": ok_n, "pass1": round(ok_n / len(items), 4),
            "avg_toks": round(toks_sum / len(items), 1), "trunc_rate": round(trunc_n / len(items), 4),
            "elapsed_min": round((time.perf_counter() - t_a) / 60.0, 2),
            "per_id": per_id, "rows": rows,
        }
        _cleanup_cuda()

    base_p = arms_res["baseline_fp32"]["per_id"]
    comp: dict[str, Any] = {}
    for aname, _, _, _ in arm_specs[1:]:
        ap_id = arms_res[aname]["per_id"]
        w = sum(1 for k in base_p if ap_id[k] and not base_p[k])
        l = sum(1 for k in base_p if base_p[k] and not ap_id[k])
        comp[aname] = {
            "base_pass1": arms_res["baseline_fp32"]["pass1"],
            "arm_pass1": arms_res[aname]["pass1"],
            "delta_pp": round(100.0 * (arms_res[aname]["pass1"] - arms_res["baseline_fp32"]["pass1"]), 2),
            "wins": w, "losses": l, "mcnemar_p": round(_exact_mcnemar_p(w, l), 4),
        }
        print(
            f"  ==> [S-1 {aname:16s} vs Base] {100*comp[aname]['base_pass1']:.1f}% -> {100*comp[aname]['arm_pass1']:.1f}% "
            f"({comp[aname]['delta_pp']:+.1f} pp, +{w}/-{l}, p={comp[aname]['mcnemar_p']})",
            flush=True,
        )

    out_obj = {
        "benchmark": "Track S-1: Zero-Training DeltaNet Spectral Denoising on Sealed Lockbox V2 math_l5",
        "peak_vram_mb": _peak_vram_mb(),
        "comparison_vs_baseline": comp,
        "arms": arms_res,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Track S-1] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
