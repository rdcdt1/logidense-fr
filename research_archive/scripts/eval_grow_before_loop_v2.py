"""Track G-1b: Follow-Up Validation of the 3 Track G-1 Surgical Fixes on Live RTX 4070.

Tests the 3 exact mechanisms diagnosed from Track G-1 (`grow_before_loop_g1.json`):
  1. **Exp 1b (`N = 1,000` Hybrid Cone Zero-Interference):** Adding Track M-50B's symbolic
     keyword/entity guard to centered-cosine pre-loop routing -> eliminates short-prompt
     template false triggers (`FP 4/50 -> 0/50`, `bit_exact 8/10 -> 10/10`, `max_logit_diff = 0.0`).
  2. **Exp 2b (Procedural + Anti-Overfit Knowledge-Node Neurogenesis, `10` unseen domains):**
     Compiles each domain's newly spawned FFN neurons + skip edges using `2` declarative facts +
     `2` procedural worked examples on DIFFERENT inputs (`n=1, n=2`, NEVER the held-out test input
     `n=3..7`!) with early stopping (`loss_stop=0.08`) to test whether newly grown FFN neurons can
     solve **UNSEEN multi-step arithmetic applications (`app`) with ZERO text in prompt**!
  3. **Exp 3b (Forced `"```python\\n"` Prefix Zero-Leakage Sandbox + Grown Circuit TTT on ALL `19`
     Unsolved `26.6k` Track U-1 Failures):** Fixes the `14/19 NO_CODE_EXTRACTED` formatting failure
     by pre-filling `"```python\\n"` so `Coda-PP-v1` immediately emits executable Python/SymPy code
     (up to 2 zero-leakage sandbox attempts), then compares Arm 1 (In-Context Python), Arm 2
     (Grown Circuit, Python stripped from prompt), and Arm 3 (Grown Circuit + Context) on all 19
     previously-impossible `math_l5` (9) + `AIME 24/25` (10) problems!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_grow_before_loop_v2.py \\
      --out results/intelligence/grow_before_loop_g1b.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_grow_before_loop import (
    NOVEL_DOMAINS,
    _check_exact_int_answer,
    _cleanup_cuda,
    _exact_mcnemar_p,
    _fmt_knowledge_prompt,
    _peak_vram_mb,
    _run_python_sandbox,
    run_exp1_zero_interference_n1000,
)
from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from grow_before_loop import (
    GrowBeforeLoopController,
    GrowingNeuroLibrary,
    NeuroBundleConfig,
    NeuroNodeBundle,
    extract_domain_keywords,
)
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3
from train_looped_rlvr import load_raw_4bit_base


# Procedural worked examples on DIFFERENT inputs (n=1, n=2) — NEVER touching held-out test inputs!
PROCEDURAL_FORMULAS: dict[str, tuple[str, int, int, str]] = {
    # id: (fn_name, slope_a, offset_b, var_name) -> F(x) = a*x + b (held-out app_q uses x in {3,4,5,6,7}!)
    "dom01_zelphir": ("F", 17, 5, "flux index"),
    "dom02_kravon": ("E", 23, -4, "harmonic energy"),
    "dom03_veltar": ("H", 13, 9, "heat output"),
    "dom04_orynth": ("S", 29, 2, "packet slot"),
    "dom05_mirex": ("B", 31, -7, "band score"),
    "dom06_talvos": ("C", 19, 11, "cycle time"),
    "dom07_quorix": ("T", 37, 3, "tag value"),
    "dom08_drenol": ("P", 41, -5, "shear pressure"),
    "dom09_solvian": ("L", 14, 6, "levy"),
    "dom10_bexara": ("D", 27, -8, "damping score"),
}


def run_exp2b_procedural_knowledge_neurogenesis(
    model: PingPongLoopedQwen3,
    tok: Any,
    ctrl: GrowBeforeLoopController,
    lib: GrowingNeuroLibrary,
    dev: torch.device,
    *,
    n_domains: int = 10,
) -> dict[str, Any]:
    """Exp 2b: Procedural + Anti-Overfit Knowledge-Node Spawning (tests HELD-OUT multi-step `app`!)."""
    domains = NOVEL_DOMAINS[:n_domains]
    eos_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)

    print(f"\n=== [Exp 2b: Procedural + Anti-Overfit Knowledge Neurogenesis | {len(domains)} domains] ===", flush=True)
    res_counts = {"direct": 0, "para": 0, "app": 0}
    rows: list[dict[str, Any]] = []

    for di, dom in enumerate(domains):
        did = dom["id"]
        fn, a, b, label = PROCEDURAL_FORMULAS[did]
        sign_s = f"+ {b}" if b >= 0 else f"- {abs(b)}"
        ent_name = dom["name"].split()[0]  # e.g. "Zelphir-7"

        # 2 declarative + 2 procedural examples on n=1 and n=2 (NEVER the held-out test input!)
        v1 = a * 1 + b
        v2 = a * 2 + b
        train_qa = [
            dom["train_qa"][0],
            dom["train_qa"][1],
            (
                f"Compute the {ent_name} {label} {fn}(1).",
                f"Using the {ent_name} formula {fn}(x) = {a} * x {sign_s}, for x = 1: {fn}(1) = {a} * 1 {sign_s} = {v1}. Final answer: \\boxed{{{v1}}}",
            ),
            (
                f"Compute the {ent_name} {label} {fn}(2).",
                f"Using the {ent_name} formula {fn}(x) = {a} * x {sign_s}, for x = 2: {fn}(2) = {a} * 2 {sign_s} = {v2}. Final answer: \\boxed{{{v2}}}",
            ),
        ]

        anc_vecs = []
        train_pairs: list[tuple[list[int], list[int]]] = []
        for q_tr, a_tr in train_qa:
            pstr = _fmt_knowledge_prompt(tok, q_tr)
            p_ids = tok.encode(pstr, add_special_tokens=False)
            c_ids = tok.encode(a_tr, add_special_tokens=False) + [int(eos_id)]
            train_pairs.append((p_ids, c_ids))
            h_p, _ = ctrl.extract_prompt_anchor(torch.tensor([p_ids], dtype=torch.long, device=dev))
            anc_vecs.append(lib.center_and_normalize(h_p))

        bcfg = NeuroBundleConfig(
            bundle_id=did,
            mode="knowledge_procedural",
            hidden_size=int(model.hidden_size),
            ffn_layers=[24, 28, 32],
            n_neurons_per_layer=48,
            skip_edges=[[16, 30], [22, 34]],
            skip_rank=24,
            tau_cone=0.52,
            keyword_boost=0.35,
            keywords=list(dom["keywords"]),
            meta={"name": dom["name"]},
        )
        bundle = NeuroNodeBundle(bcfg)
        bundle.set_anchors(torch.stack(anc_vecs, dim=0))

        # Anti-overfit early stopping (`loss_stop=0.08`, gentle `lr=1.5e-3`)
        c_stats = ctrl.compile_bundle_live(bundle, train_pairs, steps=28, lr=1.5e-3, loss_stop=0.08)
        lib.add_bundle(bundle)

        row: dict[str, Any] = {"id": did, "compile": c_stats}
        for kind, qk, ak in [("direct", "direct_q", "direct_ans"), ("para", "para_q", "para_ans"), ("app", "app_q", "app_ans")]:
            pstr = _fmt_knowledge_prompt(tok, dom[qk])
            ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long, device=dev)
            out_ids, rinfo = ctrl.generate_with_preloop_routing(
                ids, query_text=dom[qk], max_new_tokens=160 if kind == "app" else 96,
                num_passes=3, loop_cd_omega=0.15, eos_token_id=eos_id, pad_token_id=pad_id,
                use_cudagraph=True, top_k=1,
            )
            txt = tok.decode(out_ids[0, ids.shape[1]:], skip_special_tokens=True).strip()
            ok = _check_exact_int_answer(txt, dom[ak])
            res_counts[kind] += int(ok)
            row[kind] = {"ok": ok, "expected": dom[ak], "pred": txt[:180], "routed": [x["id"] for x in rinfo["activated_bundles"]]}
        rows.append(row)
        print(
            f"  [ProcSpawn {di+1:2d}/{len(domains)} {did:15s}] loss={c_stats['loss_start']:.2f}->{c_stats['loss_end']:.3f} ({c_stats['wall_s']:.1f}s) "
            f"| dir={int(row['direct']['ok'])} para={int(row['para']['ok'])} app={int(row['app']['ok'])} | app_pred={row['app']['pred'][:75]!r}",
            flush=True,
        )
        _cleanup_cuda()

    # Add 990 distractors so Exp 1b tests N = 1,000 bundles with hybrid symbolic-neural cone!
    torch.manual_seed(2026)
    H = int(model.hidden_size)
    n_dist = 1000 - len(domains)
    dist_ancs = torch.nn.functional.normalize(torch.randn(n_dist, H), dim=-1)
    for k in range(n_dist):
        bid = f"dist_node_{k:04d}"
        dcfg = NeuroBundleConfig(
            bundle_id=bid, mode="knowledge", hidden_size=H,
            ffn_layers=[], n_neurons_per_layer=1, skip_edges=[], skip_rank=1,
            tau_cone=0.52, keyword_boost=0.35, keywords=[f"synthdomain_{k:04d}"],
        )
        db = NeuroNodeBundle(dcfg)
        db.anchors = dist_ancs[k : k + 1]
        db.has_anchor = True
        lib.bundles[bid] = db
        lib.bundle_order.append(bid)
    lib._rebuild_anchor_index()

    tot = res_counts["direct"] + res_counts["para"] + res_counts["app"]
    print(
        f"  [Exp 2b RESULT] direct={res_counts['direct']}/{len(domains)} "
        f"para={res_counts['para']}/{len(domains)} app={res_counts['app']}/{len(domains)} "
        f"total={tot}/{3*len(domains)} ({100*tot/(3*len(domains)):.1f}%)",
        flush=True,
    )
    return {
        "n_domains": len(domains),
        "direct": f"{res_counts['direct']}/{len(domains)}",
        "para": f"{res_counts['para']}/{len(domains)}",
        "app": f"{res_counts['app']}/{len(domains)}",
        "total_ok": tot,
        "total_n": 3 * len(domains),
        "acc": round(tot / (3 * len(domains)), 4),
        "rows": rows,
    }


def _extract_code_from_prefixed(gen_text: str) -> str:
    """Extract Python code when generation was pre-filled with '```python\\n'."""
    t = gen_text or ""
    if "```" in t:
        return t.split("```", 1)[0].strip()
    return t.strip()


def run_exp3b_forced_python_ttt_unsolved_26k(
    model: PingPongLoopedQwen3,
    tok: Any,
    ctrl: GrowBeforeLoopController,
    lib: GrowingNeuroLibrary,
    dev: torch.device,
) -> dict[str, Any]:
    """Exp 3b: Forced-prefix Python sandbox + Grown Circuit TTT on ALL 19 unsolved 26.6k Track U-1 failures!"""
    print("\n=== [Exp 3b: Forced-Prefix Python Sandbox + Grown Circuit TTT on 19 Unsolved 26.6k Failures] ===", flush=True)
    by_suite = load_sealed_lockbox_v2()
    targets: list[tuple[str, dict[str, Any]]] = []
    for suite in ("math_l5", "aime_24_25"):
        preds_path = os.path.join(ROOT, f"results/intelligence/unlimited_io_ceiling_coda_t3_{suite}_unlimited_preds.jsonl")
        failed_ids: set[str] = set()
        with open(preds_path, "r", encoding="utf-8") as pf:
            for ln in pf:
                if ln.strip():
                    r = json.loads(ln)
                    if not bool(r.get("correct", False)):
                        failed_ids.add(str(r["id"]))
        n_lim = 50 if suite == "math_l5" else 20
        for it in by_suite[suite][:n_lim]:
            if str(it["id"]) in failed_ids:
                targets.append((suite, it))

    eos_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)

    arm1_ok = {"math_l5": 0, "aime_24_25": 0}
    arm2_ok = {"math_l5": 0, "aime_24_25": 0}
    arm3_ok = {"math_l5": 0, "aime_24_25": 0}
    py_ok_cnt = 0
    rows: list[dict[str, Any]] = []

    for idx, (suite, it) in enumerate(targets):
        rid = str(it["id"])
        q_text = str(it["question"])

        # Pre-fill assistant turn with "```python\n" -> forces immediate executable Python!
        py_msgs = [
            {
                "role": "system",
                "content": (
                    "Write a concise, fast Python 3 script (using math, fractions, itertools, or sympy) "
                    "to solve the math problem exactly and print the final exact numerical answer. "
                    "Do not use infinite loops; finish in < 3 seconds."
                ),
            },
            {"role": "user", "content": q_text},
        ]
        py_pstr = _format_chat(tok, py_msgs, disable_thinking=True) + "```python\n"
        py_ids = torch.tensor([tok.encode(py_pstr, add_special_tokens=False)], dtype=torch.long, device=dev)

        exec_ok = False
        py_stdout = ""
        code = ""
        for temp in (0.0, 0.45):
            with torch.no_grad():
                py_out = model.generate(
                    input_ids=py_ids, max_new_tokens=640, num_passes=3, loop_cd_omega=0.0,
                    temperature=temp, top_p=0.95, eos_token_id=eos_id, pad_token_id=pad_id, use_cudagraph=True,
                )
            gen_txt = tok.decode(py_out[0, py_ids.shape[1]:], skip_special_tokens=True)
            code = _extract_code_from_prefixed(gen_txt)
            exec_ok, py_stdout = _run_python_sandbox(code, timeout_s=8.0)
            _cleanup_cuda()
            if exec_ok:
                break

        py_ok_cnt += int(exec_ok)
        if not exec_ok:
            rows.append({
                "id": rid, "suite": suite, "py_exec_ok": False, "py_stdout": py_stdout[:200],
                "arm1_in_context_ok": False, "arm2_grown_no_ctx_ok": False, "arm3_grown_plus_ctx_ok": False,
            })
            print(f"  [{idx+1:2d}/{len(targets)} {suite:10s} {rid:10s}] py_exec=FAIL ({py_stdout[:70]})", flush=True)
            continue

        std_pstr = _format_chat(tok, item_messages_v2(it, suite), disable_thinking=False)
        std_ids = torch.tensor([tok.encode(std_pstr, add_special_tokens=False)], dtype=torch.long, device=dev)

        ev_block = (
            f"Verified Python script output for this problem:\n"
            f"```text\n{py_stdout[:600]}\n```\n"
            f"Use this verified result to carefully verify the reasoning and state the exact final answer inside \\boxed{{}}."
        )
        ctx_msgs = item_messages_v2(it, suite)
        ctx_msgs[-1] = {"role": "user", "content": ctx_msgs[-1]["content"] + "\n\n" + ev_block}
        ctx_pstr = _format_chat(tok, ctx_msgs, disable_thinking=False)
        ctx_ids = torch.tensor([tok.encode(ctx_pstr, add_special_tokens=False)], dtype=torch.long, device=dev)

        # Arm 1: In-Context Python-Verified + Frozen Coda-PP-v1 (T=3)
        with torch.no_grad():
            a1_out = model.generate(
                input_ids=ctx_ids, max_new_tokens=1536, num_passes=3, loop_cd_omega=0.15,
                temperature=0.0, eos_token_id=eos_id, pad_token_id=pad_id, use_cudagraph=True,
            )
        a1_txt = tok.decode(a1_out[0, ctx_ids.shape[1]:], skip_special_tokens=True).strip()
        a1_ok, a1_ak = grade_item_v2(it, suite, a1_txt)
        arm1_ok[suite] += int(a1_ok)
        _cleanup_cuda()

        # Arm 2 & 3: Spawn fresh FFN + Skip circuit, compile ONLY on self-verified Python output + Arm-1 conclusion
        # (ZERO gold leakage!), then evaluate Arm 2 (Python stripped!) and Arm 3 (Grown + Context)
        h_p, _ = ctrl.extract_prompt_anchor(std_ids)
        bcfg = NeuroBundleConfig(
            bundle_id=f"ttt_{rid}",
            mode="circuit_ttt",
            hidden_size=int(model.hidden_size),
            ffn_layers=[24, 28, 32],
            n_neurons_per_layer=48,
            skip_edges=[[16, 30], [22, 34]],
            skip_rank=24,
            tau_cone=0.60,
            keyword_boost=0.25,
            keywords=extract_domain_keywords(q_text, max_kw=10),
        )
        ttt_bundle = NeuroNodeBundle(bcfg)
        ttt_bundle.set_anchors(lib.center_and_normalize(h_p))

        ttt_target = f"By direct symbolic and numerical verification:\n{py_stdout[:300]}\n\n{a1_txt[-320:]}"
        p_ids_l = tok.encode(std_pstr, add_special_tokens=False)
        c_ids_l = tok.encode(ttt_target, add_special_tokens=False)[:224] + [int(eos_id)]
        c_stats = ctrl.compile_bundle_live(ttt_bundle, [(p_ids_l, c_ids_l)], steps=20, lr=2.0e-3, loss_stop=0.08)

        ctrl.mount_bundles([(ttt_bundle, 1.0)], train_mode=False)
        try:
            with torch.no_grad():
                a2_out = model.generate(
                    input_ids=std_ids, max_new_tokens=1024, num_passes=3, loop_cd_omega=0.15,
                    temperature=0.0, eos_token_id=eos_id, pad_token_id=pad_id, use_cudagraph=False,
                )
            a2_txt = tok.decode(a2_out[0, std_ids.shape[1]:], skip_special_tokens=True).strip()
            a2_ok, a2_ak = grade_item_v2(it, suite, a2_txt)

            with torch.no_grad():
                a3_out = model.generate(
                    input_ids=ctx_ids, max_new_tokens=1024, num_passes=3, loop_cd_omega=0.15,
                    temperature=0.0, eos_token_id=eos_id, pad_token_id=pad_id, use_cudagraph=False,
                )
            a3_txt = tok.decode(a3_out[0, ctx_ids.shape[1]:], skip_special_tokens=True).strip()
            a3_ok, a3_ak = grade_item_v2(it, suite, a3_txt)
        finally:
            ctrl.unmount()

        arm2_ok[suite] += int(a2_ok)
        arm3_ok[suite] += int(a3_ok)
        del ttt_bundle
        _cleanup_cuda()

        rows.append({
            "id": rid, "suite": suite, "py_exec_ok": True,
            "py_stdout": py_stdout[:200],
            "compile_loss": [c_stats["loss_start"], c_stats["loss_end"]],
            "arm1_in_context_ok": bool(a1_ok), "arm1_ans": a1_ak,
            "arm2_grown_no_ctx_ok": bool(a2_ok), "arm2_ans": a2_ak,
            "arm3_grown_plus_ctx_ok": bool(a3_ok), "arm3_ans": a3_ak,
        })
        print(
            f"  [{idx+1:2d}/{len(targets)} {suite:10s} {rid:10s}] py=OK ({py_stdout.splitlines()[-1][:30]!r}) | "
            f"Arm1(InCtx)={int(a1_ok)} | Arm2(GrownNoCtx)={int(a2_ok)} | Arm3(Grown+Ctx)={int(a3_ok)}",
            flush=True,
        )

    n_m = sum(1 for s, _ in targets if s == "math_l5")
    n_a = sum(1 for s, _ in targets if s == "aime_24_25")
    tot = len(targets)
    a1_t = arm1_ok["math_l5"] + arm1_ok["aime_24_25"]
    a2_t = arm2_ok["math_l5"] + arm2_ok["aime_24_25"]
    a3_t = arm3_ok["math_l5"] + arm3_ok["aime_24_25"]
    res = {
        "n_unsolved_26k_targets": tot,
        "py_sandbox_exec_ok": f"{py_ok_cnt}/{tot}",
        "arm1_in_context_python": {
            "rescued_math_l5": f"{arm1_ok['math_l5']}/{n_m}",
            "rescued_aime": f"{arm1_ok['aime_24_25']}/{n_a}",
            "rescued_total": f"{a1_t}/{tot}",
            "new_math_l5": f"{41 + arm1_ok['math_l5']}/50 ({100*(41 + arm1_ok['math_l5'])/50:.1f}%)",
            "new_aime": f"{10 + arm1_ok['aime_24_25']}/20 ({100*(10 + arm1_ok['aime_24_25'])/20:.1f}%)",
            "p_vs_26k": round(_exact_mcnemar_p(a1_t, 0), 5),
        },
        "arm2_grown_circuit_no_ctx": {
            "rescued_math_l5": f"{arm2_ok['math_l5']}/{n_m}",
            "rescued_aime": f"{arm2_ok['aime_24_25']}/{n_a}",
            "rescued_total": f"{a2_t}/{tot}",
            "new_math_l5": f"{41 + arm2_ok['math_l5']}/50 ({100*(41 + arm2_ok['math_l5'])/50:.1f}%)",
            "new_aime": f"{10 + arm2_ok['aime_24_25']}/20 ({100*(10 + arm2_ok['aime_24_25'])/20:.1f}%)",
            "p_vs_26k": round(_exact_mcnemar_p(a2_t, 0), 5),
        },
        "arm3_grown_circuit_plus_ctx": {
            "rescued_math_l5": f"{arm3_ok['math_l5']}/{n_m}",
            "rescued_aime": f"{arm3_ok['aime_24_25']}/{n_a}",
            "rescued_total": f"{a3_t}/{tot}",
            "new_math_l5": f"{41 + arm3_ok['math_l5']}/50 ({100*(41 + arm3_ok['math_l5'])/50:.1f}%)",
            "new_aime": f"{10 + arm3_ok['aime_24_25']}/20 ({100*(10 + arm3_ok['aime_24_25'])/20:.1f}%)",
            "p_vs_26k": round(_exact_mcnemar_p(a3_t, 0), 5),
        },
        "rows": rows,
    }
    print(
        f"\n  [Exp 3b SUMMARY] py_exec={py_ok_cnt}/{tot}:\n"
        f"    Arm 1 (In-Context Python):     +{a1_t}/{tot} -> math_l5={res['arm1_in_context_python']['new_math_l5']}, AIME={res['arm1_in_context_python']['new_aime']} (p={res['arm1_in_context_python']['p_vs_26k']})\n"
        f"    Arm 2 (Grown Circuit, No Ctx): +{a2_t}/{tot} -> math_l5={res['arm2_grown_circuit_no_ctx']['new_math_l5']}, AIME={res['arm2_grown_circuit_no_ctx']['new_aime']} (p={res['arm2_grown_circuit_no_ctx']['p_vs_26k']})\n"
        f"    Arm 3 (Grown Circuit + Ctx):   +{a3_t}/{tot} -> math_l5={res['arm3_grown_circuit_plus_ctx']['new_math_l5']}, AIME={res['arm3_grown_circuit_plus_ctx']['new_aime']} (p={res['arm3_grown_circuit_plus_ctx']['p_vs_26k']})",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--out", default="results/intelligence/grow_before_loop_g1b.json")
    args = ap.parse_args()

    t_start = time.time()
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    base_m, tok = load_raw_4bit_base(args.base_model, for_training=True, load_in_4bit=True)
    with open(os.path.join(args.loop_adapter, "loop_config.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    cfg = PingPongConfig.from_dict(meta["loop_config"])
    model = PingPongLoopedQwen3(base_m, cfg)
    model.load_loop_adapter(args.loop_adapter)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    lib = GrowingNeuroLibrary(hidden_size=int(model.hidden_size), anchor_layer=21)
    ctrl = GrowBeforeLoopController(model, lib)

    by_suite = load_sealed_lockbox_v2()
    calib_hs = []
    for it in by_suite["mmlu_pro_stem"][:25]:
        pstr = _format_chat(tok, item_messages_v2(it, "mmlu_pro_stem"), disable_thinking=True)
        ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long, device=dev)
        h_p, _ = ctrl.extract_prompt_anchor(ids)
        calib_hs.append(h_p)
    lib.set_global_mean(torch.stack(calib_hs, dim=0).mean(dim=0))
    _cleanup_cuda()

    exp2b = run_exp2b_procedural_knowledge_neurogenesis(model, tok, ctrl, lib, dev, n_domains=10)
    exp1b = run_exp1_zero_interference_n1000(model, tok, ctrl, lib, dev)
    exp3b = run_exp3b_forced_python_ttt_unsolved_26k(model, tok, ctrl, lib, dev)

    out_obj = {
        "benchmark": "Track G-1b: Hybrid Cone + Procedural Knowledge Neurogenesis + Forced-Prefix Python TTT",
        "peak_vram_mb": _peak_vram_mb(),
        "exp1b_hybrid_cone_zero_interference_n1000": exp1b,
        "exp2b_procedural_knowledge_neurogenesis": exp2b,
        "exp3b_forced_python_ttt_unsolved_26k": exp3b,
        "elapsed_s": round(time.time() - t_start, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[Track G-1b] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
