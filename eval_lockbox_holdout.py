"""Strictly Disjoint Lockbox Holdout Evaluator (`eval_lockbox_holdout.py`, `seed=99999`).

Designed specifically to test for validation/benchmark overfitting ("benchmarked model" check):
  - Explicitly computes the full-text SHA-256 hash of EVERY item in our `dev_2026` (`n=30, seed=2026`)
    slice across all 6 Frontier-Hard suites (`frontier_v2`, `math_l5`, `mmlu_pro_stem`, `physics_hard`,
    `code_live`, `code_hard`).
  - Excludes 100% of `dev_2026` items and samples a strictly disjoint Lockbox slice (`seed=99999`,
    default `n=25/suite`, automatically capped to `21` on `physics_hard` -> `146` never-peeked tasks).
  - Hard-asserts `len(dev_hashes & lock_hashes) == 0` on every single suite before running.
  - Runs paired `Qwen3-4B Base` vs `Super-V4` (or any adapter) in Plain-CoT (`K=1`, ALU OFF, Mode-2 OFF),
    with per-suite `--resume`, and compiles `LOCKBOX_AUDIT_REPORT.md` showing `Dev (seed=2026)` vs
    `Lockbox (seed=99999)` deltas side-by-side!

Usage:
  python -u eval_lockbox_holdout.py --tiny-smoke
  python -u eval_lockbox_holdout.py --adapter adapters/native_mg_halt_v4_super/final --n 25 --resume
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from eval_frontier_hard import ALL_SUITES, evaluate_suite, load_suite_items
from train_halting import load_tiny_smoke_model, resolve_halting_tokens
from train_native_rlvr import load_native_model
from win_nommap_loader import windows_nommap_safetensors

from stopper_lab.run_post_phase2_enhancements import PromptXAttnEnsemble
from stopper_lab.stopper_v2 import InlineBatchedExtractor
from stopper_lab.train_stopper_v2 import StopperV2Ensemble


def _qhash(item: dict[str, Any]) -> str:
    txt = (item.get("prompt") or item.get("question") or "").strip()
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def load_strictly_disjoint_lockbox(
    suite: str,
    limit: int = 25,
    dev_limit: int = 30,
    dev_seed: int = 2026,
    lock_seed: int = 99999,
) -> list[dict[str, Any]]:
    """Load up to `limit` items strictly disjoint (SHA-256 = 0 overlap) from `dev_seed`."""
    dev_items = load_suite_items(suite, limit=dev_limit, seed=dev_seed)
    dev_hashes = {_qhash(x) for x in dev_items}
    pool = load_suite_items(suite, limit=max(600, dev_limit + limit * 6), seed=lock_seed)
    disjoint = [x for x in pool if _qhash(x) not in dev_hashes]
    picked = disjoint[: min(limit, len(disjoint))]
    lock_hashes = {_qhash(x) for x in picked}
    assert len(dev_hashes & lock_hashes) == 0, f"Lockbox leakage detected on {suite}!"
    assert len(picked) > 0, f"Empty lockbox for {suite}!"
    return picked


def compile_lockbox_audit_md(out_dir: str) -> str:
    """Compare Dev (`seed=2026`) vs Lockbox (`seed=99999`) for Base vs Candidate."""
    fh = os.path.join(ROOT, "results", "frontier_hard")
    fh4 = os.path.join(ROOT, "results", "frontier_hard_v4")

    def _load(p: str) -> dict[str, Any] | None:
        return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None

    dev_base = _load(os.path.join(fh, "qwen3_4b_base_all6_cot_k1_summary.json"))
    dev_v4 = _load(os.path.join(fh4, "all6_cot_k1", "qwen3_4b_v4_super_all6_cot_k1_summary.json"))
    lock_base = _load(os.path.join(out_dir, "lockbox_base_k1_summary.json"))
    lock_v4 = _load(os.path.join(out_dir, "lockbox_v4_super_k1_summary.json"))

    def _g(j: dict | None, s: str) -> float | None:
        if not j or s not in j.get("suites", {}):
            return None
        return float(j["suites"][s]["pass1"])

    def _p(v: float | None) -> str:
        return "—" if v is None else f"{100.0 * v:.1f}%"

    def _d(a: float | None, b: float | None) -> str:
        if a is None or b is None:
            return "—"
        x = 100.0 * (b - a)
        return f"**{'+' if x >= 0 else ''}{x:.1f} pp**"

    lines = [
        "# Strictly Disjoint Lockbox Anti-Overfitting Audit (`seed=99999`, 0 Overlap with `seed=2026`)",
        "",
        "Plain-English CoT (`K=1`, Mode-2 OFF, ALU OFF). Every problem verified SHA-256 disjoint from `dev_2026`.",
        "",
        "| Suite | Lockbox n | Dev Base (`2026`) | Dev Super-V4 (`2026`) | Dev Δ | **Lockbox Base (`99999`)** | **Lockbox Super-V4 (`99999`)** | **Lockbox Δ** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    acc: dict[str, list[float]] = {k: [] for k in ("db", "dv", "lb", "lv")}
    for s in ALL_SUITES:
        db, dv, lb, lv = _g(dev_base, s), _g(dev_v4, s), _g(lock_base, s), _g(lock_v4, s)
        n_l = lock_v4["suites"][s]["n"] if (lock_v4 and s in lock_v4.get("suites", {})) else (
            lock_base["suites"][s]["n"] if (lock_base and s in lock_base.get("suites", {})) else "—"
        )
        for k, v in (("db", db), ("dv", dv), ("lb", lb), ("lv", lv)):
            if v is not None:
                acc[k].append(v)
        lines.append(f"| `{s}` | {n_l} | {_p(db)} | {_p(dv)} | {_d(db, dv)} | **{_p(lb)}** | **{_p(lv)}** | {_d(lb, lv)} |")

    def _m(xs: list[float]) -> float | None:
        return (sum(xs) / len(xs)) if len(xs) == len(ALL_SUITES) else None

    mdb, mdv, mlb, mlv = _m(acc["db"]), _m(acc["dv"]), _m(acc["lb"]), _m(acc["lv"])
    lines.append(
        f"| **6-Suite Macro Mean** | **146** | **{_p(mdb)}** | **{_p(mdv)}** | {_d(mdb, mdv)} | "
        f"**{_p(mlb)}** | **{_p(mlv)}** | {_d(mlb, mlv)} |"
    )

    out_md = os.path.join(out_dir, "LOCKBOX_AUDIT_REPORT.md")
    text = "\n".join(lines) + "\n"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[lockbox] Wrote {out_md}")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description="Strictly Disjoint Lockbox Anti-Overfitting Evaluator")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=None, help="Omit for Base; pass adapter path for Super-V4")
    ap.add_argument("--suites", default=",".join(ALL_SUITES))
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "lockbox_99999"))
    ap.add_argument("--label", default="lockbox_v4_super_k1")
    ap.add_argument("--stopper-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v4_super"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    out_json = os.path.join(args.out_dir, f"{args.label}_summary.json")

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
        args.n = 2
        args.bs = 2
        args.max_new = 24
        step_ens = px_ens = None
        alpha_px = 0.5
    else:
        tm = "all-linear" if ("3.5" in args.base_model or "3_5" in args.base_model) else None
        with windows_nommap_safetensors():
            model, tok = load_native_model(
                args.base_model, adapter_dir=args.adapter, lora_r=16, load_in_4bit=True, target_modules=tm
            )
        dev = next(model.parameters()).device
        st_p = os.path.join(args.stopper_dir, "stopper_v4_step_ensemble.pt")
        px_p = os.path.join(args.stopper_dir, "stopper_v4_prompt_xattn.pt")
        step_ens = StopperV2Ensemble(st_p, dev) if (args.stopper_dir and os.path.exists(st_p)) else None
        px_ens = PromptXAttnEnsemble(px_p, dev) if (args.stopper_dir and os.path.exists(px_p)) else None
        alpha_px = 0.5

    model.eval()
    htoks = resolve_halting_tokens(tok)
    inl_ext = InlineBatchedExtractor(model, tok)

    results: dict[str, Any] = {
        "label": args.label,
        "base_model": "tiny_smoke" if args.tiny_smoke else args.base_model,
        "adapter": args.adapter,
        "lock_seed": 99999,
        "dev_seed_excluded": 2026,
        "suites": {},
    }
    if args.resume and os.path.exists(out_json):
        results["suites"].update(json.load(open(out_json, encoding="utf-8")).get("suites", {}))

    for suite in suites:
        if args.resume and suite in results["suites"]:
            print(f"[lockbox] Skipping completed suite: {suite}", flush=True)
            continue
        items = load_strictly_disjoint_lockbox(suite, limit=args.n, dev_limit=30, dev_seed=2026, lock_seed=99999)
        rep = evaluate_suite(
            suite=suite, items=items, tok=tok, htoks=htoks, inl_ext=inl_ext,
            step_ens=step_ens, px_ens=px_ens, alpha_px=alpha_px,
            K=1, temp=0.0, bs=args.bs, max_new=args.max_new,
            use_alu=False, mode2_symbolic=False, disable_thinking=False,
        )
        results["suites"][suite] = rep
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[lockbox] {suite:16s} (n={rep['n']}, 0-overlap): pass@1={100*rep['pass1']:.1f}% auroc={rep['auroc_hyb']} ({rep['elapsed_min']}m)", flush=True)

    compile_lockbox_audit_md(args.out_dir)


if __name__ == "__main__":
    main()
