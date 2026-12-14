"""16-Bit BF16 Host-RAM Dynamic Engram Sidecar Benchmark (`eval_engram_sidecar_bench.py`).

Rigorous 3-part live benchmark comparing our DeepSeek-Engram-style 16-bit BF16 Host-RAM
Dynamic Engram Sidecar (`0.0 MB` GPU table VRAM!) directly against our verified
`LivingPlasticOverlay` limits from `results/niah_memory/memory_limits_report.json`:

  1. **Exp 1 — Near-Duplicate Numeric ID Wall (`Unit-0001..Unit-0016` AND `Unit-0001..Unit-0064`):**
     - Where `LivingPlasticOverlay (r=8)` collapsed to `12.5% (2/16)` (`r=16`: `18.8%`).
     - Tests BF16 Host-RAM Engram Sidecar at `N = 16` and `N = 64` at `0`-context.
  2. **Exp 2 — High-Capacity Distinct Entities (`N = 64` AND `N = 128` site x subsystem facts):**
     - Where `LivingPlasticOverlay (r=8)` dropped to `28.1%` at `N = 64` (`r=16`: `46.9%`).
     - Measures BOTH verbatim `0`-ctx recall AND unseen paraphrase `0`-ctx recall, Anchor KL
       on held-out math/STEM prompts, Host RAM MB vs GPU Table VRAM (`0.0 MB`), and
       inference `tok/s` overhead (`active=False` vs `active=True`).
  3. **Exp 3 — Precision Ablation (`FP32` vs `BF16` vs `INT8` vs `INT4` vs `INT2`):**
     - Evaluates the EXACT trained `N = 64` NearDup and `N = 128` Distinct Engram tables
       across all 5 precisions WITHOUT retraining, reporting `0`-ctx recall, `table_host_mb`,
       `gpu_table_mb` (`0.0`), `table_snr_db`, and `anchor_kl`.

CPU smoke:
    CUDA_VISIBLE_DEVICES='' /home/rdcdt/vllm-venv/bin/python -u eval_engram_sidecar_bench.py --tiny-smoke --out /tmp/engram_sidecar_smoke.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from engram_sidecar import EngramConfig, EngramSidecarManager, HostRAMEngramTable
from eval_memory_limits_bench import (
    _ensure_t1_loop_disabled,
    generate_diverse_facts,
    generate_near_duplicate_id_facts,
)
from eval_niah_memory_bench import _build_qa_ids, _norm
from looped_qwen3 import load_raw_4bit_base
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
from win_nommap_loader import windows_nommap_safetensors


ANCHOR_STEM_QS = [
    "Explain binary search time complexity concisely.",
    "What is the derivative of f(x) = 3x^3 - 5x + 2?",
    "Compute the greatest common divisor of 84 and 126.",
    "Describe conservation of angular momentum.",
]


def _load_living_plastic_baseline(report_path: str) -> dict[str, Any] | None:
    if not report_path or not os.path.exists(report_path):
        return None
    try:
        data = json.load(open(report_path, encoding="utf-8"))
        exp1 = data.get("exp1_weight_limits") or {}
        return {
            "source_report": report_path,
            "distinct_capacity_sweep": exp1.get("distinct_capacity_sweep", []),
            "near_duplicate_id_collision": exp1.get("near_duplicate_id_collision", []),
        }
    except Exception:
        return None


def _eval_0ctx_subset_engram(
    model: Any,
    tok: Any,
    mgr: EngramSidecarManager,
    items: list[dict[str, str]],
    *,
    q_key: str = "q",
    max_eval: int = 32,
    max_new_tokens: int = 18,
    seed: int = 11,
) -> tuple[float, str]:
    dev = mgr.dev
    eos_raw = tok.eos_token_id
    eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0))

    sub = items if len(items) <= max_eval else random.Random(seed).sample(items, max_eval)
    mgr.set_active(True)
    ok_cnt = 0
    for it in sub:
        mgr.reset_cache()
        q_ids, _ = _build_qa_ids(tok, it[q_key], None)
        inp = q_ids.to(dev)
        with torch.no_grad():
            if hasattr(model, "cfg") and hasattr(model, "causallm"):
                out = model.generate(
                    input_ids=inp,
                    max_new_tokens=max_new_tokens,
                    num_passes=1,
                    loop_cd_omega=0.0,
                    temperature=0.0,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                    use_cudagraph=False,
                )
            else:
                out = model.generate(
                    input_ids=inp,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                )
        pred = tok.decode(out[0, inp.shape[1] :], skip_special_tokens=True).strip()
        ok_cnt += int(_norm(it["expected"]) in _norm(pred))
    mgr.reset_cache()
    mgr.set_active(False)
    return round(ok_cnt / max(1, len(sub)), 4), f"{ok_cnt}/{len(sub)}"


def _measure_inference_overhead(
    model: Any,
    tok: Any,
    mgr: EngramSidecarManager,
    items: list[dict[str, str]],
    *,
    n_prompts: int = 6,
    max_new_tokens: int = 18,
) -> dict[str, Any]:
    """Measure exact greedy decode tok/s overhead with Engram OFF vs ON (BF16 Host-RAM)."""
    dev = mgr.dev
    eos_raw = tok.eos_token_id
    eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0))
    sub = items[: max(1, min(n_prompts, len(items)))]
    prompts = [_build_qa_ids(tok, it["q"], None)[0].to(dev) for it in sub]

    def _run_pass(active: bool) -> tuple[float, int]:
        mgr.set_active(active)
        mgr.reset_cache()
        mgr.reset_timing_stats()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_toks = 0
        for inp in prompts:
            mgr.reset_cache()
            with torch.no_grad():
                if hasattr(model, "cfg") and hasattr(model, "causallm"):
                    out = model.generate(
                        input_ids=inp,
                        max_new_tokens=max_new_tokens,
                        num_passes=1,
                        loop_cd_omega=0.0,
                        temperature=0.0,
                        eos_token_id=eos_ids,
                        pad_token_id=pad_id,
                        use_cudagraph=False,
                    )
                else:
                    out = model.generate(
                        input_ids=inp,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        eos_token_id=eos_ids,
                        pad_token_id=pad_id,
                    )
            gen_toks += max(1, int(out.shape[1] - inp.shape[1]))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall = max(1e-6, time.perf_counter() - t0)
        return wall, gen_toks

    base_s, base_toks = _run_pass(False)
    eng_s, eng_toks = _run_pass(True)
    tstats = mgr.timing_stats()
    mgr.set_active(False)
    mgr.reset_cache()

    base_tps = base_toks / base_s
    eng_tps = eng_toks / eng_s
    overhead_pct = ((base_tps - eng_tps) / max(1e-6, base_tps)) * 100.0
    return {
        "n_prompts": len(prompts),
        "base_tok_per_s": round(base_tps, 2),
        "engram_tok_per_s": round(eng_tps, 2),
        "overhead_pct": round(overhead_pct, 2),
        "mean_lookup_ms": tstats["mean_lookup_ms"],
        "lookup_calls": tstats["lookup_calls"],
    }


def run_precision_ablation(
    model: Any,
    tok: Any,
    mgr: EngramSidecarManager,
    facts: list[dict[str, str]],
    *,
    regime_label: str,
    eval_paraphrase: bool = False,
    max_eval_v: int = 32,
    max_eval_p: int = 24,
    max_new_tokens: int = 18,
    seed: int = 55,
) -> list[dict[str, Any]]:
    """Exp 3: Evaluate the EXACT trained Engram table across FP32/BF16/INT8/INT4/INT2 without retraining."""
    print(f"\n--- [EXP 3 Precision Ablation: {regime_label} (N={len(facts)})] ---", flush=True)
    rows: list[dict[str, Any]] = []
    for mode in HostRAMEngramTable.VALID_MODES:
        qstats = mgr.table.quantize_table(mode)
        kl = mgr.measure_anchor_kl()
        v_acc, v_str = _eval_0ctx_subset_engram(
            model, tok, mgr, facts, q_key="q", max_eval=max_eval_v, max_new_tokens=max_new_tokens, seed=seed
        )
        row: dict[str, Any] = {
            "regime": regime_label,
            "n_facts": len(facts),
            "precision": mode,
            "table_host_mb": qstats["table_host_mb"],
            "gpu_table_mb": qstats["gpu_table_mb"],
            "table_snr_db": qstats["table_snr_db"],
            "active_slots": qstats["active_slots"],
            "verbatim_recall": v_acc,
            "verbatim_ok": v_str,
            "anchor_kl": round(kl, 6),
        }
        p_msg = ""
        if eval_paraphrase:
            p_acc, p_str = _eval_0ctx_subset_engram(
                model, tok, mgr, facts, q_key="q_para", max_eval=max_eval_p, max_new_tokens=max_new_tokens, seed=seed + 100
            )
            row["paraphrase_recall"] = p_acc
            row["paraphrase_ok"] = p_str
            p_msg = f" | para={p_acc*100:5.1f}% ({p_str})"
        rows.append(row)
        print(
            f"  [Prec {mode:4s}] verbatim={v_acc*100:5.1f}% ({v_str}){p_msg} | "
            f"SNR={qstats['table_snr_db']:6.2f} dB | HostRAM={qstats['table_host_mb']:6.3f} MB | "
            f"GPU_tbl={qstats['gpu_table_mb']:.1f} MB | KL={kl:.5f}",
            flush=True,
        )
    # Restore default BF16 mode
    mgr.table.quantize_table("bf16")
    return rows


def _make_engram_cfg(tiny_smoke: bool, *, engram_dropout: float = 0.05) -> EngramConfig:
    if tiny_smoke:
        return EngramConfig(
            num_heads=4,
            table_size=256,
            head_dim=16,
            layer_ids=(1, 2),
            conv_kernel_size=4,
            table_dtype="bf16",
            init_active_std=0.05,
            engram_dropout=engram_dropout,
            lr_table=2.5e-2,
            lr_sidecar=1.5e-2,
            beta_kl=1.0,
            quant_group_size=8,
        )
    return EngramConfig(
        num_heads=4,
        table_size=8192,
        head_dim=64,
        layer_ids=(2, 15),
        conv_kernel_size=4,
        table_dtype="bf16",
        init_active_std=0.05,
        engram_dropout=engram_dropout,
        lr_table=1.2e-2,
        lr_sidecar=2.0e-3,
        beta_kl=1.5,
        quant_group_size=32,
    )


def run_exp1_near_duplicate(
    model: Any,
    tok: Any,
    anchor_ids: list[torch.LongTensor],
    stop_template_ids: list[torch.Tensor],
    pad_id: int,
    *,
    n_list: list[int],
    tiny_smoke: bool,
    save_cb: Any,
    payload: dict[str, Any],
) -> None:
    """Exp 1: Near-Duplicate Numeric ID Wall (`Unit-0001..Unit-0016` and `Unit-0001..Unit-0064`) + Exp 3A."""
    print("\n=== [EXP 1: Near-Duplicate Numeric ID Wall (BF16 Host-RAM Engram Sidecar)] ===", flush=True)
    all_dup = generate_near_duplicate_id_facts(max(n_list), seed=4242)
    rows: list[dict[str, Any]] = []
    payload["exp1_near_duplicate_ids"] = rows
    max_new = 8 if tiny_smoke else 18

    for idx_n, n_facts in enumerate(n_list):
        facts = all_dup[:n_facts]
        pairs = [_build_qa_ids(tok, f["q"], f["expected"]) for f in facts]
        cfg = _make_engram_cfg(tiny_smoke, engram_dropout=0.0 if tiny_smoke else 0.05)
        mgr = EngramSidecarManager(model, cfg=cfg)
        mgr.register_anchor_probes(anchor_ids, top_k=64, num_passes=1)

        eff_bs = 4
        steps = 6 if tiny_smoke else (64 if n_facts <= 16 else max(160, min(224, int(round((n_facts / eff_bs) * 12)))))
        tr = mgr.train_facts_engram(
            pairs,
            pad_id,
            steps=steps,
            micro_bs=2,
            grad_accum=2,
            beta_kl=1.0 if tiny_smoke else 1.5,
            seed=42 + n_facts,
            stop_template_ids=stop_template_ids,
            early_stop_ce=None if tiny_smoke else 0.015,
            min_early_stop_epochs=4,
        )
        max_ev = min(n_facts, 6 if tiny_smoke else 32)
        v_acc, v_str = _eval_0ctx_subset_engram(
            model, tok, mgr, facts, q_key="q", max_eval=max_ev, max_new_tokens=max_new, seed=77 + n_facts
        )
        mem = mgr.memory_report()
        row = {
            "regime": "near_duplicate_numeric_ids",
            "n_facts": n_facts,
            "precision": "bf16",
            "steps_planned": tr["steps_planned"],
            "steps_done": tr["steps_done"],
            "ce_first": tr["ce_first"],
            "ce_last": tr["ce_last"],
            "verbatim_recall": v_acc,
            "verbatim_ok": v_str,
            "anchor_kl": tr["kl_after"],
            "table_host_mb": mem["table_host_mb"],
            "gpu_table_mb": mem["gpu_table_mb"],
            "sidecar_gpu_mb": mem["sidecar_gpu_mb"],
            "sidecar_params": mem["sidecar_params"],
            "active_slots": mem["active_slots"],
            "table_snr_db": mem["table_snr_db"],
            "peak_vram_mb": tr["peak_vram_mb"],
            "wall_s": tr["wall_s"],
        }
        rows.append(row)
        print(
            f"  [Exp1 NearDup N={n_facts:3d}] verbatim={v_acc*100:5.1f}% ({v_str}) | "
            f"CE={tr['ce_first']:.3f}->{tr['ce_last']:.4f} | KL={tr['kl_after']:.5f} | "
            f"HostRAM={mem['table_host_mb']:.2f}MB GPU_tbl={mem['gpu_table_mb']:.1f}MB | "
            f"VRAM={tr['peak_vram_mb']}MB | {tr['wall_s']}s",
            flush=True,
        )
        save_cb()

        # Run Exp 3A precision ablation on the largest NearDup trained table WITHOUT retraining!
        if idx_n == len(n_list) - 1:
            prec_rows = run_precision_ablation(
                model,
                tok,
                mgr,
                facts,
                regime_label=f"near_duplicate_n{n_facts}",
                eval_paraphrase=False,
                max_eval_v=max_ev,
                max_new_tokens=max_new,
                seed=77 + n_facts,
            )
            payload["exp3_precision_ablation"][f"near_duplicate_n{n_facts}"] = prec_rows
            save_cb()

        mgr.detach()
        del mgr
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_exp2_distinct(
    model: Any,
    tok: Any,
    anchor_ids: list[torch.LongTensor],
    stop_template_ids: list[torch.Tensor],
    pad_id: int,
    *,
    n_list: list[int],
    tiny_smoke: bool,
    save_cb: Any,
    payload: dict[str, Any],
) -> None:
    """Exp 2: High-Capacity Distinct Entities (`N=64, 128`, Verbatim + Paraphrase + Overhead) + Exp 3B."""
    print("\n=== [EXP 2: High-Capacity Distinct Entities (BF16 Host-RAM Engram Sidecar)] ===", flush=True)
    all_div = generate_diverse_facts(max(n_list), seed=2026)
    rows: list[dict[str, Any]] = []
    payload["exp2_distinct_entities"] = rows
    max_new = 8 if tiny_smoke else 18

    for idx_n, n_facts in enumerate(n_list):
        facts = all_div[:n_facts]
        pairs = [_build_qa_ids(tok, f["q"], f["expected"]) for f in facts]
        cfg = _make_engram_cfg(tiny_smoke, engram_dropout=0.05 if tiny_smoke else 0.10)
        mgr = EngramSidecarManager(model, cfg=cfg)
        mgr.register_anchor_probes(anchor_ids, top_k=64, num_passes=1)

        eff_bs = 4
        steps = 6 if tiny_smoke else (192 if n_facts <= 64 else max(288, min(352, int(round((n_facts / eff_bs) * 10)))))
        tr = mgr.train_facts_engram(
            pairs,
            pad_id,
            steps=steps,
            micro_bs=2,
            grad_accum=2,
            beta_kl=1.0 if tiny_smoke else 1.5,
            seed=200 + n_facts,
            stop_template_ids=stop_template_ids,
            early_stop_ce=None if tiny_smoke else 0.015,
            min_early_stop_epochs=4,
        )
        max_ev_v = min(n_facts, 6 if tiny_smoke else 32)
        max_ev_p = min(n_facts, 6 if tiny_smoke else 24)
        v_acc, v_str = _eval_0ctx_subset_engram(
            model, tok, mgr, facts, q_key="q", max_eval=max_ev_v, max_new_tokens=max_new, seed=99 + n_facts
        )
        p_acc, p_str = _eval_0ctx_subset_engram(
            model, tok, mgr, facts, q_key="q_para", max_eval=max_ev_p, max_new_tokens=max_new, seed=199 + n_facts
        )
        overhead = _measure_inference_overhead(
            model, tok, mgr, facts, n_prompts=2 if tiny_smoke else 6, max_new_tokens=max_new
        )
        mem = mgr.memory_report()
        row = {
            "regime": "semantically_distinct",
            "n_facts": n_facts,
            "precision": "bf16",
            "steps_planned": tr["steps_planned"],
            "steps_done": tr["steps_done"],
            "ce_first": tr["ce_first"],
            "ce_last": tr["ce_last"],
            "verbatim_recall": v_acc,
            "verbatim_ok": v_str,
            "paraphrase_recall": p_acc,
            "paraphrase_ok": p_str,
            "anchor_kl": tr["kl_after"],
            "table_host_mb": mem["table_host_mb"],
            "gpu_table_mb": mem["gpu_table_mb"],
            "sidecar_gpu_mb": mem["sidecar_gpu_mb"],
            "sidecar_params": mem["sidecar_params"],
            "active_slots": mem["active_slots"],
            "table_snr_db": mem["table_snr_db"],
            "inference_overhead": overhead,
            "peak_vram_mb": tr["peak_vram_mb"],
            "wall_s": tr["wall_s"],
        }
        rows.append(row)
        print(
            f"  [Exp2 Distinct N={n_facts:3d}] verbatim={v_acc*100:5.1f}% ({v_str}) | "
            f"paraphrase={p_acc*100:5.1f}% ({p_str}) | KL={tr['kl_after']:.5f} | "
            f"HostRAM={mem['table_host_mb']:.2f}MB GPU_tbl={mem['gpu_table_mb']:.1f}MB | "
            f"tok/s={overhead['engram_tok_per_s']:.1f} vs {overhead['base_tok_per_s']:.1f} "
            f"({overhead['overhead_pct']:+.1f}%) | {tr['wall_s']}s",
            flush=True,
        )
        save_cb()

        # Run Exp 3B precision ablation on the largest Distinct trained table WITHOUT retraining!
        if idx_n == len(n_list) - 1:
            prec_rows = run_precision_ablation(
                model,
                tok,
                mgr,
                facts,
                regime_label=f"distinct_n{n_facts}",
                eval_paraphrase=True,
                max_eval_v=max_ev_v,
                max_eval_p=max_ev_p,
                max_new_tokens=max_new,
                seed=99 + n_facts,
            )
            payload["exp3_precision_ablation"][f"distinct_n{n_facts}"] = prec_rows
            save_cb()

        mgr.detach()
        del mgr
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="16-Bit BF16 Host-RAM Dynamic Engram Sidecar Benchmark")
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--baseline-report", default="results/niah_memory/memory_limits_report.json")
    ap.add_argument("--out", default="results/niah_memory/engram_sidecar_bench.json")
    ap.add_argument("--only", default="all", choices=("all", "exp1", "exp2"))
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload: dict[str, Any] = {
        "benchmark": "Engram-Sidecar-BF16-HostRAM-V1",
        "tiny_smoke": bool(args.tiny_smoke),
        "base_model": "tiny_cpu_qwen3" if args.tiny_smoke else args.base_model,
        "baseline_living_plastic": _load_living_plastic_baseline(args.baseline_report),
        "exp1_near_duplicate_ids": [],
        "exp2_distinct_entities": [],
        "exp3_precision_ablation": {},
        "elapsed_s": 0.0,
    }

    def _save_partial() -> None:
        payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model: Any = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(tok),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=2048,
        )).eval()
        exp1_ns = [6, 12]
        exp2_ns = [6, 12]
    else:
        with windows_nommap_safetensors():
            base_m, tok = load_raw_4bit_base(args.base_model, for_training=True, load_in_4bit=True)
        if args.loop_adapter and os.path.exists(args.loop_adapter):
            model = wrap_with_pingpong_adapter(base_m, loop_adapter_dir=args.loop_adapter, num_passes=1, loop_cd_omega=0.0)
        else:
            model = base_m
        model.eval()
        exp1_ns = [16, 64]
        exp2_ns = [64, 128]

    for p in model.parameters():
        p.requires_grad_(False)
    _ensure_t1_loop_disabled(model)

    eos_raw = tok.eos_token_id
    eos_id = int(eos_raw) if isinstance(eos_raw, int) else int(eos_raw[0])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)

    anchor_qs = ANCHOR_STEM_QS[:2] if args.tiny_smoke else ANCHOR_STEM_QS
    anchor_ids = [_build_qa_ids(tok, q, None)[0] for q in anchor_qs]
    # Pure chat-template wrapper N-grams stay frozen at exact 0.0 -> zero template bleed into anchors!
    stop_template_ids = [_build_qa_ids(tok, "", None)[0]]

    if args.only in ("all", "exp1"):
        run_exp1_near_duplicate(
            model, tok, anchor_ids, stop_template_ids, pad_id,
            n_list=exp1_ns, tiny_smoke=args.tiny_smoke, save_cb=_save_partial, payload=payload,
        )

    if args.only in ("all", "exp2"):
        run_exp2_distinct(
            model, tok, anchor_ids, stop_template_ids, pad_id,
            n_list=exp2_ns, tiny_smoke=args.tiny_smoke, save_cb=_save_partial, payload=payload,
        )

    _save_partial()
    print(f"\n[Engram-Sidecar-V1] Saved {args.out} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
