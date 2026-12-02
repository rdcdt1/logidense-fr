"""Sunday K=4 Fresh-KV Listwise v4 + Stopper v4 + BlindCodeAudit Frontier-Hard Evaluator.

Upgrades `eval_frontier_hard.py` for K=4 Fresh-KV test-time scaling with:
  1. Stopper v4 (or v3 fallback) Hybrid6 (`StepTx + PromptXAttn`)
  2. Neural Listwise v4 (or v3.5 fallback) Cross-Candidate Reranker (`ListwiseRerankerEnsemble`)
  3. Zero-gold `BlindCodeAudit` (`audit_super_draft_blind`: Python AST syntax/stub/unclosed-fence
     penalty on `code_live` & `code_hard`, SSA/CHAIN/SPLIT audit on `frontier_v2`)
  4. Per-suite incremental `--resume`, lazy `eval.*` imports (zero Windows 0xC0000005), and
     `HF_DEACTIVATE_ASYNC_LOAD=1`.

Compares on the EXACT same K=4 Fresh-KV candidate pool per suite:
  - `pass@1` (greedy k=1)
  - `MV@K` (unweighted consensus)
  - `Hyb wMV2@K` (Stopper Hybrid6 quadratic consensus)
  - `Hyb+LW+Audit wMV2@K` (Stopper Hybrid + Listwise + BlindCodeAudit quadratic consensus)
  - `Oracle@K` (upper bound)
  + `Hyb AUROC`, `Listwise AUROC`, `Within-Prompt Pairwise`, and `code_syntax_vetoes`!

Usage:
  python -u stopper_lab/eval_v4_frontier_k4.py --tiny-smoke
  python -u stopper_lab/eval_v4_frontier_k4.py --adapter adapters/native_mg_halt_v4_super/final --stopper-dir stopper_lab/outputs/v4_super --n 30 --K 4 --plain-frontier --resume
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from eval_frontier_hard import (
    ALL_SUITES,
    _format_chat,
    _grade_suite_item,
    _item_messages,
    load_suite_items,
)
from eval_lockbox_holdout import load_strictly_disjoint_lockbox
from train_halting import load_tiny_smoke_model, resolve_halting_tokens
from train_native_rlvr import is_degenerate, load_native_model
from win_nommap_loader import windows_nommap_safetensors

from stopper_lab.blind_code_audit import audit_super_draft_blind, blind_audit_penalty_weight
from stopper_lab.listwise_reranker import ListwiseRerankerEnsemble
from stopper_lab.run_post_phase2_enhancements import PromptXAttnEnsemble
from stopper_lab.stopper_v2 import InlineBatchedExtractor
from stopper_lab.train_eval_stoppers import compute_auroc, compute_within_prompt_pairwise
from stopper_lab.train_stopper_v2 import StopperV2Ensemble

CODE_COT_SUITES = frozenset({"code_live", "code_hard"})


def _load_stopper_bundle(stopper_dir: str, device: torch.device) -> dict[str, Any]:
    """Auto-load Stopper v4 or v3 StepTx + PromptXAttn + Listwise ensembles from `stopper_dir`."""
    step_ens = px_ens = lw_ens = None
    alpha_px = 0.5
    if not stopper_dir or not os.path.isdir(stopper_dir):
        return {"step": None, "px": None, "lw": None, "alpha_px": 0.5}

    for nm in ("stopper_v4_step_ensemble.pt", "stopper_v3_step_ensemble.pt", "stopper_v2_ensemble.pt"):
        p = os.path.join(stopper_dir, nm)
        if os.path.exists(p):
            step_ens = StopperV2Ensemble(p, device)
            break
    for nm in ("stopper_v4_prompt_xattn.pt", "stopper_v3_prompt_xattn.pt", "stopper_v2_prompt_xattn.pt"):
        p = os.path.join(stopper_dir, nm)
        if os.path.exists(p):
            px_ens = PromptXAttnEnsemble(p, device)
            break
    for rel in (
        os.path.join("listwise", "stopper_v4_listwise_ensemble.pt"),
        os.path.join("listwise", "stopper_v35_listwise_ensemble.pt"),
    ):
        p = os.path.join(stopper_dir, rel)
        if os.path.exists(p):
            lw_ens = ListwiseRerankerEnsemble(p, torch.device("cpu"))
            break
    for nm in ("stopper_v4_hybrid_meta.json", "stopper_v3_hybrid_meta.json"):
        p = os.path.join(stopper_dir, nm)
        if os.path.exists(p):
            try:
                raw_a = float(json.load(open(p, encoding="utf-8")).get("alpha_px", 0.5))
                # Keep balanced StepTx+PromptXAttn ensemble on OOD Plain-CoT suites
                alpha_px = max(0.35, min(0.65, raw_a))
            except Exception:
                pass
            break
    return {"step": step_ens, "px": px_ens, "lw": lw_ens, "alpha_px": alpha_px}


def _select_mv(cands: list[dict[str, Any]], score_key: str) -> dict[str, Any]:
    cnt = collections.Counter(c["ans_key"] for c in cands if c.get("ans_key"))
    if cnt:
        top = max(cnt.items(), key=lambda kv: (kv[1], max(float(c[score_key]) for c in cands if c.get("ans_key") == kv[0])))[0]
        return max([c for c in cands if c.get("ans_key") == top], key=lambda x: float(x[score_key]))
    return max(cands, key=lambda x: float(x[score_key]))


def _select_wmv2(cands: list[dict[str, Any]], score_key: str, use_audit: bool = False) -> dict[str, Any]:
    def _eff(c: dict[str, Any]) -> float:
        return float(c[score_key]) * (float(c["audit_w"]) if use_audit else 1.0)

    by_k: dict[str, float] = collections.defaultdict(float)
    for c in cands:
        ak = c.get("ans_key", "")
        if ak:
            by_k[ak] += max(1e-5, _eff(c)) ** 2.0
    if by_k:
        top = max(by_k.items(), key=lambda kv: kv[1])[0]
        return max([c for c in cands if c.get("ans_key", "") == top], key=_eff)
    return max(cands, key=_eff)


@torch.no_grad()
def evaluate_suite_k4(
    suite: str,
    items: list[dict[str, Any]],
    tok,
    htoks: dict[str, Any],
    inl_ext: InlineBatchedExtractor,
    bundle: dict[str, Any],
    alpha_lw: float,
    K: int,
    temp: float,
    bs: int,
    max_new: int,
    use_alu: bool,
    mode2_symbolic: bool,
    disable_thinking: bool,
    num_passes: int | None = None,
    loop_cd_omega: float | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    p_strs = [_format_chat(tok, _item_messages(it, suite, mode2_symbolic), disable_thinking=disable_thinking) for it in items]
    raw_ps = [it.get("prompt", it.get("question", "")) for it in items]
    order = sorted(range(len(items)), key=lambda i: len(p_strs[i]))
    use_alu_here = bool(use_alu and suite == "frontier_v2" and mode2_symbolic)

    step_ens = bundle["step"]
    px_ens = bundle["px"]
    lw_ens = bundle["lw"]
    alpha_px = float(bundle["alpha_px"])

    groups: list[list[dict[str, Any]]] = [[] for _ in items]
    cached_ph: list[torch.Tensor | None] = [None] * len(items)
    alu_hits_tot = 0
    audit_vetoes = 0

    def _audit_draft(raw_text: str, clean_draft: str) -> tuple[float, int]:
        if suite in CODE_COT_SUITES:
            aud = audit_super_draft_blind(raw_text, mode="code_cot")
            return blind_audit_penalty_weight(aud), int(aud["n_violations"])
        if suite == "frontier_v2" and mode2_symbolic:
            aud = audit_super_draft_blind(clean_draft, mode="mode2")
            return blind_audit_penalty_weight(aud), int(aud["n_violations"])
        return 1.0, 0

    def _score_single(feats: dict[str, Any], fam: str, h1_q: float, degen: bool) -> tuple[float, float, float]:
        if degen:
            return 0.0, 0.0, 0.0
        if step_ens is None and px_ens is None:
            return 0.5, 0.5, 0.5
        s = step_ens.score_feats(feats, fam, h1_q, feats["prompt_h"])["p_ans_noq"] if step_ens else 0.5
        p = px_ens.score_feats(feats, fam, h1_q)["p_ans_noq"] if px_ens else s
        return float(s), float(p), float(alpha_px * p + (1.0 - alpha_px) * s)

    def _record(idx: int, k: int, r: dict[str, Any]) -> None:
        nonlocal alu_hits_tot, audit_vetoes
        it = items[idx]
        degen = bool(is_degenerate(r["raw_text"]))
        ok, ak = _grade_suite_item(it, suite, r["raw_text"])
        s, p, h = _score_single(r["feats"], it.get("family", suite), r["h1_q_t"], degen)
        aw, av = _audit_draft(r["raw_text"], r["clean_draft"])
        if aw < 0.99:
            audit_vetoes += 1
        ah = int(r.get("alu_hits", 0))
        alu_hits_tot += ah
        groups[idx].append({
            "task_id": str(it["id"]),
            "k": k,
            "ok": bool(ok),
            "ans_key": ak,
            "p_st": round(s, 5),
            "p_px": round(p, 5),
            "p_hyb": round(h, 5),
            "audit_w": aw,
            "audit_viols": av,
            "alu_hits": ah,
            "n_gen_toks": int(r["n_gen_toks"]),
            "feats": r["feats"],
        })

    # Pass 1: Greedy k=1
    for bi in range(0, len(order), max(1, bs)):
        idxs = order[bi : bi + max(1, bs)]
        res_b = inl_ext.generate_fresh_batch_with_features(
            [p_strs[i] for i in idxs], [raw_ps[i] for i in idxs], [max_new] * len(idxs),
            htoks, temp=0.0, use_alu=use_alu_here,
            num_passes=num_passes, loop_cd_omega=loop_cd_omega,
        )
        for idx, r in zip(idxs, res_b):
            cached_ph[idx] = r["feats"]["prompt_h"]
            _record(idx, 1, r)
        if ((bi // max(1, bs)) + 1) % 4 == 0 or bi + max(1, bs) >= len(order):
            done_r1 = min(len(order), bi + max(1, bs))
            ok_r1 = sum(int(groups[i][0]["ok"]) for i in order[:done_r1] if groups[i])
            print(f"  [v4-k4:{suite}] R1 {done_r1}/{len(order)} p@1={100*ok_r1/max(1,done_r1):.1f}% vetoes={audit_vetoes} ({(time.time()-t0)/60:.1f}m)", flush=True)

    # Pass 2: K-1 Fresh-KV samples
    if K > 1:
        jobs = [(idx, k) for idx in order for k in range(2, K + 1)]
        for bi in range(0, len(jobs), max(1, bs)):
            ch = jobs[bi : bi + max(1, bs)]
            res_b = inl_ext.generate_fresh_batch_with_features(
                [p_strs[i] for i, _ in ch], [raw_ps[i] for i, _ in ch], [max_new] * len(ch),
                htoks, temp=temp, cached_prompt_h=[cached_ph[i] for i, _ in ch], use_alu=use_alu_here,
                num_passes=num_passes, loop_cd_omega=loop_cd_omega,
            )
            for (idx, k), r in zip(ch, res_b):
                _record(idx, k, r)
            if ((bi // max(1, bs)) + 1) % 8 == 0 or bi + max(1, bs) >= len(jobs):
                done_p2 = min(len(jobs), bi + max(1, bs))
                print(f"  [v4-k4:{suite}] K-samples {done_p2}/{len(jobs)} vetoes={audit_vetoes} ({(time.time()-t0)/60:.1f}m)", flush=True)

    # Pass 3: Joint Listwise reranking across K candidates
    flat_recs, sc_hyb, sc_lw, sc_blend = [], [], [], []
    for grp in groups:
        if lw_ens is not None and len(grp) > 1:
            lw_out = lw_ens.score_candidate_group([c["feats"] for c in grp], [c["alu_hits"] for c in grp])
            lw_ps = [float(d["p_lw_ans"]) for d in lw_out]
        else:
            lw_ps = [c["p_hyb"] for c in grp]
        for c, plw in zip(grp, lw_ps):
            c["p_lw"] = round(plw, 5)
            c["p_blend"] = round((1.0 - alpha_lw) * c["p_hyb"] + alpha_lw * plw, 5)
            flat_recs.append({"task_id": c["task_id"], "round_valid": int(c["ok"])})
            sc_hyb.append(c["p_hyb"])
            sc_lw.append(c["p_lw"])
            sc_blend.append(c["p_blend"])
            c.pop("feats", None)

    n = max(1, len(groups))
    y_all = np.array([r["round_valid"] for r in flat_recs], dtype=np.int64)
    au_hyb = compute_auroc(y_all, np.array(sc_hyb))
    au_lw = compute_auroc(y_all, np.array(sc_lw))
    pw_hyb, _ = compute_within_prompt_pairwise(flat_recs, np.array(sc_hyb))
    pw_lw, _ = compute_within_prompt_pairwise(flat_recs, np.array(sc_lw))

    return {
        "suite": suite,
        "n": len(groups),
        "K": K,
        "pass1": round(sum(int(g[0]["ok"]) for g in groups) / n, 4),
        "mv_k": round(sum(int(_select_mv(g, "p_hyb")["ok"]) for g in groups) / n, 4),
        "hyb_wmv2": round(sum(int(_select_wmv2(g, "p_hyb", use_audit=False)["ok"]) for g in groups) / n, 4),
        "lw_audit_wmv2": round(sum(int(_select_wmv2(g, "p_blend", use_audit=True)["ok"]) for g in groups) / n, 4),
        "oracle": round(sum(int(any(c["ok"] for c in g)) for g in groups) / n, 4),
        "auroc_hyb": None if math.isnan(au_hyb) else round(float(au_hyb), 4),
        "auroc_lw": None if math.isnan(au_lw) else round(float(au_lw), 4),
        "pair_hyb": None if math.isnan(pw_hyb) else round(float(pw_hyb), 4),
        "pair_lw": None if math.isnan(pw_lw) else round(float(pw_lw), 4),
        "audit_vetoes": audit_vetoes,
        "alu_hits_total": alu_hits_tot,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "_groups": groups,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="K=4 Listwise + BlindCodeAudit Frontier-Hard Evaluator")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "native_mg_halt_v4_super", "final"))
    ap.add_argument("--loop-adapter", default=None, help="Optional LoopedQwen3 adapter dir (e.g. adapters/looped_qwen3_v2_rlvr/final)")
    ap.add_argument("--num-passes", type=int, default=1, help="Recurrent passes T when --loop-adapter is set (1=bit-exact base)")
    ap.add_argument("--loop-cd-omega", default="0.0", help="LoopCD-Hidden omega float or 'auto' (0.0 code / 0.15 non-code)")
    ap.add_argument("--stopper-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v4_super"))
    ap.add_argument("--suites", default=",".join(ALL_SUITES))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.60)
    ap.add_argument("--alpha-lw", type=float, default=0.40)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--lockbox", action="store_true", help="Use SHA-256 zero-overlap Lockbox excluding seed=2026 (n=30)")
    ap.add_argument("--use-alu", action="store_true")
    ap.add_argument("--plain-frontier", action="store_true")
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "frontier_hard_v4", "k4_listwise"))
    ap.add_argument("--label", default="v4_super_k4_listwise")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, f"{args.label}_summary.json")
    out_md = os.path.join(args.out_dir, f"{args.label}_REPORT.md")
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    use_loop = bool(args.loop_adapter) or (args.tiny_smoke and args.num_passes > 1)

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
        if use_loop:
            from transformers import Qwen3Config, Qwen3ForCausalLM
            from looped_qwen3 import LoopConfig, LoopedQwen3

            qcfg = Qwen3Config(
                vocab_size=len(tok),
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=6,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
            )
            tiny_q = Qwen3ForCausalLM(qcfg).eval()
            lcfg = LoopConfig(core_start=2, core_end=4, coda_lora_layers=1, entry_rank=4, mixer_rank=4, lora_rank=4, coda_lora_rank=4, num_passes=args.num_passes)
            model = LoopedQwen3(tiny_q, cfg=lcfg)
        args.n = 2
        args.K = 2
        args.bs = 2
        args.max_new = 24
        bundle = {"step": None, "px": None, "lw": None, "alpha_px": 0.5}
    else:
        tm = "all-linear" if ("3.5" in args.base_model or "3_5" in args.base_model) else None
        with windows_nommap_safetensors():
            model, tok = load_native_model(
                args.base_model, adapter_dir=args.adapter, lora_r=16, load_in_4bit=True, target_modules=tm
            )
        if use_loop:
            from looped_qwen3 import resolve_loop_cd_omega, wrap_with_loop_adapter

            model = wrap_with_loop_adapter(
                model,
                loop_adapter_dir=args.loop_adapter,
                num_passes=args.num_passes,
                loop_cd_omega=resolve_loop_cd_omega(args.loop_cd_omega, is_code=False),
            )
            print(f"[v4-k4] Wrapped LoopedQwen3 ({args.loop_adapter}, T={args.num_passes}, omega={args.loop_cd_omega})", flush=True)
        dev = next(model.parameters()).device
        sdir = args.stopper_dir if os.path.isdir(args.stopper_dir) else os.path.join(ROOT, "stopper_lab", "outputs", "v3_alu")
        bundle = _load_stopper_bundle(sdir, dev)

    model.eval()
    htoks = resolve_halting_tokens(tok)
    inl_ext = InlineBatchedExtractor(
        model, tok,
        num_passes=args.num_passes if use_loop else None,
        loop_cd_omega=0.0 if use_loop else None,
    )

    results: dict[str, Any] = {
        "label": args.label,
        "base_model": "tiny_smoke" if args.tiny_smoke else args.base_model,
        "adapter": args.adapter,
        "loop_adapter": args.loop_adapter,
        "num_passes": args.num_passes if use_loop else 1,
        "loop_cd_omega": str(args.loop_cd_omega) if use_loop else "0.0",
        "stopper_dir": args.stopper_dir,
        "seed": args.seed,
        "lockbox": bool(args.lockbox),
        "K": args.K,
        "alpha_lw": args.alpha_lw,
        "suites": {},
    }
    if args.resume and os.path.exists(out_json):
        results["suites"].update(json.load(open(out_json, encoding="utf-8")).get("suites", {}))

    def _flush() -> None:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        loop_hdr = f" | **Loop:** `{args.loop_adapter}` (`T={args.num_passes}`, `omega={args.loop_cd_omega}`)" if use_loop else ""
        lines = [
            f"# K={args.K} Listwise + BlindCodeAudit Frontier-Hard Report: `{args.label}`",
            "",
            f"- **Adapter:** `{args.adapter}`{loop_hdr} | **Stopper Dir:** `{args.stopper_dir}` | **K:** `{args.K}` | **α_lw:** `{args.alpha_lw}`",
            "",
            "| Suite | n | pass@1 | MV@K | Hyb wMV2@K | **Hyb+LW+Audit wMV2@K** | Oracle@K | Hyb AUROC | LW AUROC | Pair LW | Audit Vetoes | Min |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for sname, r in results["suites"].items():
            lines.append(
                f"| `{sname}` | {r['n']} | {100*r['pass1']:.1f}% | {100*r['mv_k']:.1f}% | "
                f"{100*r['hyb_wmv2']:.1f}% | **{100*r['lw_audit_wmv2']:.1f}%** | {100*r['oracle']:.1f}% | "
                f"{r['auroc_hyb']} | {r['auroc_lw']} | {r['pair_lw']} | {r['audit_vetoes']} | {r['elapsed_min']} |"
            )
        with open(out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    for suite in suites:
        if args.resume and suite in results["suites"]:
            print(f"[v4-k4] Skipping completed suite: {suite}", flush=True)
            continue
        if args.lockbox:
            items = load_strictly_disjoint_lockbox(
                suite, limit=args.n, dev_limit=30, dev_seed=2026, lock_seed=args.seed
            )
        else:
            items = load_suite_items(suite, limit=args.n, seed=args.seed)
        suite_omega = None
        if use_loop:
            from looped_qwen3 import resolve_loop_cd_omega

            suite_omega = resolve_loop_cd_omega(args.loop_cd_omega, is_code=(suite in CODE_COT_SUITES))
        rep = evaluate_suite_k4(
            suite=suite, items=items, tok=tok, htoks=htoks, inl_ext=inl_ext,
            bundle=bundle, alpha_lw=args.alpha_lw, K=args.K, temp=args.temp,
            bs=args.bs, max_new=args.max_new, use_alu=args.use_alu,
            mode2_symbolic=(not args.plain_frontier), disable_thinking=args.disable_thinking,
            num_passes=args.num_passes if use_loop else None,
            loop_cd_omega=suite_omega,
        )
        groups_saved = rep.pop("_groups", [])
        with open(os.path.join(args.out_dir, f"{args.label}_{suite}_cands.json"), "w", encoding="utf-8") as f:
            json.dump(groups_saved, f, indent=2)
        results["suites"][suite] = rep
        _flush()
        print(f"[v4-k4] {suite:16s}: {json.dumps(rep)}", flush=True)

    _flush()
    print(f"[v4-k4] Saved {out_md} and {out_json}")


if __name__ == "__main__":
    main()
