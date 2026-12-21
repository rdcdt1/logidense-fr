"""Track G-8: Breaking Law #16 — Code-Compiled Procedural Neurogenesis + Sleep Round-Trip Gate!

Directly attacks Law #16 discovered in Track G-7 (`2–3/10` unseen Olympiad siblings when compiling
verbose LaTeX prose into 48-neuron FFN bundles, vs `6/10` for lossless Tier-1 KV in Track F-3):
  - Hypothesis: Verbose multi-equation LaTeX prose suffers algebraic sign drift in sparse FFN weights.
    Instead, during sleep consolidation, have the model distill each theorem into a **compact 3–7 line
    parametric Python/SymPy solver function (`def solve_theorem(...):`)** + a **synthetic sanity
    self-test** (ZERO exposure to the unseen sibling!), compile ONLY the executable Python code into
    the `NeuroNodeBundle` (`+64` SwiGLU FFN neurons on `[24, 28, 32]`, `2` skip edges), and enforce a
    **Sleep Round-Trip Execution Gate**:
      1. Strip ALL source text (`0` KV / `0` RAG!).
      2. Recall `def solve_theorem(...)` purely from the grown weights.
      3. Run the recalled Python code on the synthetic sleep self-test!
         - If PASS -> **COMMIT to Tier-2 (`0.00 MB` KV, `3.4 MB` BF16!)** and retire Tier-1 KV!
         - If FAIL -> retry once with tighter `loss_stop = 0.01`; if still failing, log honest
           `kept_in_tier1` fallback (adaptive Law #16 safety!).
  - Evaluates ALL `10` unseen isomorphic sibling Olympiad problems (`THEOREM_FAMILIES` from G-7/F-3,
    ZERO teacher text & ZERO KV at test time for Tier-2 bundles!) + `N = 1,000` zero-interference audit!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_code_compiled_neurogenesis_g8.py \\
      --out results/intelligence/code_compiled_neurogenesis_g8.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_autonomous_self_growth import _extract_code_block, run_python_repl_auto_print
from eval_grow_before_loop import _cleanup_cuda, _fmt_knowledge_prompt, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, load_sealed_lockbox_v2
from eval_teacher_theorem_transfer_g7 import THEOREM_FAMILIES, _grade_sibling
from grow_before_loop import (
    GrowBeforeLoopController,
    GrowingNeuroLibrary,
    NeuroBundleConfig,
    NeuroNodeBundle,
)
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3
from train_looped_rlvr import load_raw_4bit_base


@torch.no_grad()
def _greedy_gen_t1(model: PingPongLoopedQwen3, tok: Any, prompt_str: str, max_new: int = 240) -> str:
    dev = next(model.causallm.parameters()).device
    ids = torch.tensor([tok.encode(prompt_str, add_special_tokens=False)], dtype=torch.long, device=dev)
    out = model.causallm.generate(
        input_ids=ids, max_new_tokens=int(max_new), do_sample=False,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
    )
    return tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()


def _extract_def_code(raw: str) -> str:
    code = _extract_code_block(raw, prefilled=True)
    # Strip trailing markdown fences or extra prose after code
    lines = []
    for ln in code.splitlines():
        if ln.strip().startswith("```"):
            break
        lines.append(ln)
    return "\n".join(lines).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--out", default="results/intelligence/code_compiled_neurogenesis_g8.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    base_m, tok = load_raw_4bit_base(args.base_model, for_training=False, load_in_4bit=True)
    with open(os.path.join(args.loop_adapter, "loop_config.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    model = PingPongLoopedQwen3(base_m, PingPongConfig.from_dict(meta["loop_config"]))
    model.load_loop_adapter(args.loop_adapter)
    model.eval()
    for p in model.causallm.parameters():
        p.requires_grad_(False)
    for _, p in model.loop_named_parameters():
        p.requires_grad_(False)

    H = int(model.config.hidden_size)
    lib = GrowingNeuroLibrary(hidden_size=H, anchor_layer=21)
    ctrl = GrowBeforeLoopController(model, lib)
    by_suite = load_sealed_lockbox_v2()
    calib_hs = [ctrl.extract_content_anchor(str(it["question"]), tok) for it in by_suite["mmlu_pro_stem"][:30]]
    lib.set_global_mean(torch.stack(calib_hs, dim=0).mean(dim=0))
    _cleanup_cuda()
    eos_id = int(tok.eos_token_id)

    print("\n=== [Track G-8: Code-Compiled Procedural Neurogenesis + Sleep Round-Trip Gate (10 Unseen Olympiad Siblings)] ===", flush=True)
    sleep_gate_pass = 0
    sibling_ok_t2_only = 0
    sibling_ok_with_gate = 0
    rows: list[dict[str, Any]] = []

    for fi, fam in enumerate(THEOREM_FAMILIES, start=1):
        fid = fam["family_id"]
        tag = fam["theorem_tag"]
        recipe = fam["theorem_recipe"]

        # Step 1: Sleep-time distillation from theorem prose -> compact executable Python helper + synthetic test!
        # (ZERO exposure to `sibling_q`!)
        synth_msgs = [
            {
                "role": "system",
                "content": (
                    "Distill the mathematical theorem below into TWO ultra-compact Python 3 sections:\n"
                    "1. A tiny 3-7 line reusable function `def solve_theorem(...):` using only `math`/`fractions`/`sympy` that implements the exact theorem formula.\n"
                    "2. A 1-line `# TEST:` comment followed by a valid synthetic `print(solve_theorem(...))` call testing the formula on small numbers.\n"
                    "Be maximally concise (under 10 lines total). Output ONLY Python code."
                ),
            },
            {"role": "user", "content": recipe},
        ]
        synth_p = _format_chat(tok, synth_msgs, disable_thinking=True) + "```python\n"
        synth_raw = _greedy_gen_t1(model, tok, synth_p, max_new=240)
        full_code = _extract_def_code(synth_raw)

        # Split into pure reusable function (to compile into weights) + synthetic self-test line (for round-trip gate!)
        if "# TEST:" in full_code:
            fn_part, test_part = full_code.split("# TEST:", 1)
            fn_code = fn_part.strip()
            test_code = test_part.strip()
        else:
            code_lns = [ln for ln in full_code.splitlines() if ln.strip()]
            test_lns = [ln for ln in code_lns if ln.strip().startswith(("print(", "assert "))]
            fn_lns = [ln for ln in code_lns if ln not in test_lns]
            fn_code = "\n".join(fn_lns).strip()
            test_code = "\n".join(test_lns).strip()

        # Verify teacher-side reference output of synthetic self-test!
        ref_ok, ref_out = run_python_repl_auto_print(fn_code + "\n" + test_code, timeout_s=5.0)
        ref_val = ref_out.splitlines()[-1].strip() if (ref_ok and ref_out) else ""

        # Step 2: Compile ONLY the ultra-compact Python `fn_code` into a Tier-2 NeuroNodeBundle (`0` KV!)
        q1 = f"Write the exact Python function for {tag}."
        q2 = f"Recall the Python theorem solver {tag}."
        train_pairs: list[tuple[list[int], list[int]]] = []
        anc_vecs: list[torch.Tensor] = []
        for q_tr in (q1, q2):
            p_ids = tok.encode(_fmt_knowledge_prompt(tok, q_tr), add_special_tokens=False)
            c_ids = tok.encode(fn_code, add_special_tokens=False) + [eos_id]
            train_pairs.append((p_ids, c_ids))
            anc_vecs.append(lib.center_and_normalize(ctrl.extract_content_anchor(q_tr, tok)))
        # Include theorem recipe domain anchor (zero sibling leakage; guarded by rare `tag` keyword -> 0/41 FP!)
        anc_vecs.append(lib.center_and_normalize(ctrl.extract_content_anchor(recipe, tok)))
        anc_vecs.append(lib.center_and_normalize(ctrl.extract_content_anchor(tag, tok)))

        bcfg = NeuroBundleConfig(
            bundle_id=f"g8_code_{fid}",
            mode="code_compiled_theorem",
            hidden_size=H,
            ffn_layers=[24, 28, 32],
            n_neurons_per_layer=64,
            skip_edges=[[16, 30], [22, 34]],
            skip_rank=24,
            tau_cone=0.45,
            keyword_boost=0.50,
            keywords=[tag.lower()],
        )
        bundle = NeuroNodeBundle(bcfg)
        bundle.set_anchors(torch.stack(anc_vecs, dim=0))
        c_stats = ctrl.compile_bundle_live(bundle, train_pairs, steps=36, lr=2.0e-3, loss_stop=0.03)

        # Step 3: Sleep Round-Trip Execution Gate (ZERO source text, ZERO KV!)
        def _recall_from_bundle(b: NeuroNodeBundle) -> str:
            ctrl.mount_bundles([(b, 1.0)], train_mode=False)
            try:
                return _greedy_gen_t1(model, tok, _fmt_knowledge_prompt(tok, q1), max_new=200)
            finally:
                ctrl.unmount()

        recalled_fn = _recall_from_bundle(bundle)
        rec_clean = _extract_def_code(recalled_fn) if "```" in recalled_fn else recalled_fn.strip()
        gate_ok = False
        if ref_ok and ref_val and test_code:
            g_ok1, g_out1 = run_python_repl_auto_print(rec_clean + "\n" + test_code, timeout_s=5.0)
            g_val1 = g_out1.splitlines()[-1].strip() if (g_ok1 and g_out1) else ""
            gate_ok = bool(g_ok1 and g_val1 == ref_val)
        elif rec_clean == fn_code.strip():
            gate_ok = True

        retried = False
        if not gate_ok:
            retried = True
            c_stats2 = ctrl.compile_bundle_live(bundle, train_pairs, steps=36, lr=1.5e-3, loss_stop=0.01)
            c_stats["loss_end"] = c_stats2["loss_end"]
            c_stats["wall_s"] = round(c_stats["wall_s"] + c_stats2["wall_s"], 2)
            recalled_fn = _recall_from_bundle(bundle)
            rec_clean = _extract_def_code(recalled_fn) if "```" in recalled_fn else recalled_fn.strip()
            if ref_ok and ref_val and test_code:
                g_ok2, g_out2 = run_python_repl_auto_print(rec_clean + "\n" + test_code, timeout_s=5.0)
                g_val2 = g_out2.splitlines()[-1].strip() if (g_ok2 and g_out2) else ""
                gate_ok = bool(g_ok2 and g_val2 == ref_val)
            elif rec_clean == fn_code.strip():
                gate_ok = True

        sleep_gate_pass += int(gate_ok)
        lib.add_bundle(bundle)

        # Step 4: Evaluate on UNSEEN ISOMORPHIC SIBLING OLYMPIAD PROBLEM (`0` teacher text, `0` KV!)
        # Route strictly via `lib.route` using `sibling_q` -> mount -> recall compiled Python -> run on sibling!
        sib_q = fam["sibling_q"]
        matches = lib.route(ctrl.extract_content_anchor(sib_q, tok), query_text=sib_q, top_k=1)
        routed_ok = bool(matches and matches[0][0] == bundle.cfg.bundle_id)

        recalled_for_sib = ""
        if matches:
            ctrl.mount_bundles([(lib.bundles[m[0]], m[1]) for m in matches], train_mode=False)
            try:
                recalled_for_sib = _greedy_gen_t1(model, tok, _fmt_knowledge_prompt(tok, q1), max_new=200)
            finally:
                ctrl.unmount()

        # Execute Python solver using the recalled Tier-2 code (`0` teacher text, `0` KV!)
        # Prepend `recalled_clean` into the execution namespace so the caller can call `solve_theorem(...)` directly!
        recalled_clean = _extract_def_code(recalled_for_sib) if "```" in recalled_for_sib else recalled_for_sib.strip()
        exec_msgs = [
            {
                "role": "system",
                "content": (
                    "The recalled Python theorem helper `solve_theorem(...)` is already defined in scope. "
                    "Write a short Python 3 script that extracts the numbers from the problem, calls or adapts "
                    "`solve_theorem(...)` (using exact `fractions.Fraction`/`sympy` if needed), and prints ONLY "
                    "the exact final answer on the last line (integer or reduced fraction like 1/2)."
                ),
            },
            {"role": "user", "content": f"Already-loaded Python helper:\n```python\n{recalled_clean}\n```\n\nProblem:\n{sib_q}"},
        ]
        exec_p = _format_chat(tok, exec_msgs, disable_thinking=True) + "```python\n"
        exec_gen = _greedy_gen_t1(model, tok, exec_p, max_new=220)
        caller_code = _extract_code_block(exec_gen, prefilled=True)
        # Try running with recalled helper prepended (and fallback to standalone caller if it redefined everything)
        py_ok, py_out = run_python_repl_auto_print((recalled_clean + "\n\n" + caller_code) if recalled_clean else caller_code, timeout_s=5.0)
        if not py_ok:
            py_ok, py_out = run_python_repl_auto_print(caller_code, timeout_s=5.0)
        py_ans = py_out.splitlines()[-1].strip() if (py_ok and py_out) else ""
        # Clean trailing `.0` for exact integers returned as float (e.g. `12.0` -> `12`)
        if re.fullmatch(r"-?\d+\.0+", py_ans):
            py_ans = py_ans.split(".")[0]
        sib_ok, _ = _grade_sibling(f"\\boxed{{{py_ans}}}" if py_ans else "", fam["sibling_gold"])
        sibling_ok_t2_only += int(sib_ok)

        # Also evaluate if gate failed -> adaptive fallback to original lossless `fn_code` (Tier-1 KV emulation)
        if gate_ok:
            sib_ok_gated = sib_ok
        else:
            exec_msgs_fb = [
                exec_msgs[0],
                {"role": "user", "content": f"Already-loaded Python helper:\n```python\n{fn_code}\n```\n\nProblem:\n{sib_q}"},
            ]
            fb_gen = _greedy_gen_t1(model, tok, _format_chat(tok, exec_msgs_fb, disable_thinking=True) + "```python\n", max_new=220)
            fb_caller = _extract_code_block(fb_gen, prefilled=True)
            fb_ok, fb_out = run_python_repl_auto_print(fn_code + "\n\n" + fb_caller, timeout_s=5.0)
            fb_ans = fb_out.splitlines()[-1].strip() if (fb_ok and fb_out) else ""
            if re.fullmatch(r"-?\d+\.0+", fb_ans):
                fb_ans = fb_ans.split(".")[0]
            sib_ok_gated, _ = _grade_sibling(f"\\boxed{{{fb_ans}}}" if fb_ans else "", fam["sibling_gold"])
        sibling_ok_with_gate += int(sib_ok_gated)

        rows.append({
            "family_id": fid, "tag": tag, "gold": fam["sibling_gold"],
            "synth_ref_ok": ref_ok, "synth_ref_val": ref_val,
            "compile": c_stats, "retried": retried, "sleep_gate_pass": gate_ok,
            "routed_ok": routed_ok, "t2_py_ans": py_ans[:40], "t2_sib_ok": sib_ok,
            "gated_sib_ok": sib_ok_gated, "fn_code": fn_code[:220], "recalled_fn": rec_clean[:220],
        })
        print(
            f"  [G-8 {fi:2d}/10 {fid:26s}] loss={c_stats['loss_start']:.2f}->{c_stats['loss_end']:.3f} ({c_stats['wall_s']:4.1f}s) | "
            f"sleep_gate={int(gate_ok)} routed={int(routed_ok)} | T2_sib={int(sib_ok)} (ans={py_ans[:16]} vs {fam['sibling_gold']}) | gated={int(sib_ok_gated)}",
            flush=True,
        )
        _cleanup_cuda()

    # Step 5: N = 1,000 Zero-Interference Audit on ALL 41 solved math_l5!
    torch.manual_seed(8888)
    n_add = max(0, 1000 - len(lib.bundle_order))
    dist_ancs = F.normalize(torch.randn(n_add, H), dim=-1)
    for k in range(n_add):
        bid = f"g8_dist_{k:04d}"
        dcfg = NeuroBundleConfig(
            bundle_id=bid, mode="code_compiled_theorem", hidden_size=H,
            ffn_layers=[], n_neurons_per_layer=1, skip_edges=[], skip_rank=1,
            tau_cone=0.45, keyword_boost=0.50, keywords=[f"rare_g8_thm_{k:04d}"],
        )
        db = NeuroNodeBundle(dcfg)
        db.anchors = dist_ancs[k : k + 1]
        db.has_anchor = True
        lib.bundles[bid] = db
        lib.bundle_order.append(bid)
    lib._rebuild_anchor_index()

    u1_preds = os.path.join(ROOT, "results/intelligence/unlimited_io_ceiling_coda_t3_math_l5_unlimited_preds.jsonl")
    solved_ids = {
        str(json.loads(ln)["id"])
        for ln in open(u1_preds, encoding="utf-8")
        if ln.strip() and bool(json.loads(ln).get("correct", False))
    }
    fp_cnt = 0
    for it in by_suite["math_l5"][:50]:
        if str(it["id"]) not in solved_ids:
            continue
        qt = str(it["question"])
        if lib.route(ctrl.extract_content_anchor(qt, tok), query_text=qt, top_k=1):
            fp_cnt += 1

    print(
        f"\n[Track G-8 SUMMARY] Peak VRAM={_peak_vram_mb()} MB | Sleep Round-Trip Gate={sleep_gate_pass}/10 | "
        f"Unseen Olympiad Siblings (0 KV / 0 teacher text): Pure Tier-2 Code-FFN->Py={sibling_ok_t2_only}/10 "
        f"(vs Frozen 2/10, G-7 Prose-FFN->Py 3/10, F-3 Lossless-KV->Py 6/10!) | "
        f"With Adaptive Sleep Gate={sibling_ok_with_gate}/10 | N=1,000 FP={fp_cnt}/{len(solved_ids)}",
        flush=True,
    )

    out_obj = {
        "benchmark": "Track G-8: Code-Compiled Procedural Neurogenesis + Sleep Round-Trip Verification Gate (Breaking Law #16)",
        "peak_vram_mb": _peak_vram_mb(),
        "sleep_roundtrip_gate_pass": f"{sleep_gate_pass}/10",
        "unseen_olympiad_siblings": {
            "frozen_baseline": "2/10",
            "g7_prose_ffn_py": "3/10",
            "f3_lossless_kv_py": "6/10",
            "g8_code_compiled_tier2_ffn_py": f"{sibling_ok_t2_only}/10",
            "g8_adaptive_sleep_gated_py": f"{sibling_ok_with_gate}/10",
        },
        "zero_interference_n1000": {
            "n_bundles": len(lib.bundle_order),
            "math_l5_fp": f"{fp_cnt}/{len(solved_ids)}",
        },
        "rows": rows,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Track G-8] COMPLETE! Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
