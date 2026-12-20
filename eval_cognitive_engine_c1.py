"""Track C-1: Live RTX 4070 Multi-Day End-to-End Lifecycle Benchmark of `LogiDenseCognitiveEngine`.

Simulates a complete continuous 3-Day Wake/Sleep/Save/Reload/Archive Agent Lifecycle on a single
8 GB RTX 4070 (`Qwen3-4B` Marlin INT4 + `Coda-PP-v1 T=3, omega=0.15`), testing EVERY tier & transition:

  - **Day 1 (Wake Ingestion):**
      * Ingest `5` unseen scientific domains (`NOVEL_DOMAINS[:5]`) -> Tier-1 Fast-Weight KV (`~220 ms`).
      * Ingest `5` person-location episodic facts (`Mary -> kitchen`, `John -> library`, etc.) -> Tier-1 KV.
      * Ingest `3` dense Olympiad theorems (Law #16: `fam03`, `fam06`, `fam08`) -> Tier-1 KV (`dense_theorem`).
      * Archive `5` older unseen domains (`NOVEL_DOMAINS[5:10]`) directly into Tier-3 Cold Archive (`0 MB` VRAM).
  - **Night 1 (Autonomous Sleep Consolidation + Disk Save -> Fresh Engine Reload!):**
      * Promotes the `5` scientific domains + `5` episodic facts from Tier-1 KV (`~128 MB`) into
        permanent Tier-2 FFN+skip circuits (`~52 MB` FP32 / `~26 MB` BF16), reclaiming Tier-1 KV RAM!
      * Law #16 check: keeps all `3` dense Olympiad theorems lossless in Tier-1 KV!
      * Saves full 3-tier engine state to disk, destroys engine in RAM, and reloads onto a FRESH engine!
  - **Day 2 (Post-Reload Multi-Tier Stress Test — ZERO source text in prompts!):**
      * **Tier-2 Consolidated Recall + Arithmetic:** Query the `5` sleep-consolidated domains (`direct`, `para`, `app`).
      * **Anti-Stale-Shadow Temporal Overwrites:** Update `3` people (`Mary kitchen -> garden`, `Alice office -> rooftop`, `Claire bedroom -> porch`) whose old locations were ALREADY consolidated in Tier-2! Verify `3/3` retire stale Tier-2 & answer latest location while `2/2` untouched Tier-2 people (`John -> library`, `Robert -> garage`) remain intact!
      * **Tier-1 Lossless Olympiad Theorem Siblings:** Query the `3` brand-new unseen sibling Olympiad problems (`fam03, fam06, fam08`).
      * **Tier-3 Cold Archive On-Demand Promotion:** Query the `5` cold-archived domains (`NOVEL_DOMAINS[5:10]`) -> verify automatic Tier-3 -> Tier-1 promotion and `direct` + `app` accuracy!
  - **Day 3 (Zero-Interference & Absent Abstention Safety Audit):**
      * `3/3` absent entities route strictly to `frozen_base` (`0` false activations).
      * ALL `41` already-solved `math_l5` problems route strictly to `frozen_base` (`0/41 = 0.0%` FP)!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_cognitive_engine_c1.py \\
      --out results/intelligence/cognitive_engine_c1.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from cognitive_engine import LogiDenseCognitiveEngine
from eval_grow_before_loop import NOVEL_DOMAINS, _check_exact_int_answer, _cleanup_cuda, _peak_vram_mb
from eval_lockbox_v2 import load_sealed_lockbox_v2
from eval_teacher_theorem_transfer_g7 import THEOREM_FAMILIES, _grade_sibling
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3
from train_looped_rlvr import load_raw_4bit_base


EPISODIC_PEOPLE = [
    ("Mary", "kitchen", "garden"),
    ("Alice", "office", "rooftop"),
    ("Claire", "bedroom", "porch"),
    ("John", "library", None),     # untouched after Night 1 consolidation!
    ("Robert", "garage", None),    # untouched after Night 1 consolidation!
]

ABSENT_QUERIES = [
    "What is the exact constant for Xyphora-88?",
    "State the Kestrel-404 thermal refraction modulus.",
    "What is the baseline formula for Vespera-91?",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--out", default="results/intelligence/cognitive_engine_c1.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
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

    by_suite = load_sealed_lockbox_v2()
    eng = LogiDenseCognitiveEngine(model, tok, num_passes=3, loop_cd_omega=0.15)
    eng.calibrate_global_mean([str(it["question"]) for it in by_suite["mmlu_pro_stem"][:30]])
    _cleanup_cuda()

    # -----------------------------------------------------------------------
    # DAY 1: Wake Ingestion across all 3 tiers
    # -----------------------------------------------------------------------
    print("\n=== [DAY 1: Wake Ingestion (5 Domains + 5 People + 3 Dense Theorems -> Tier-1 KV; 5 Cold Domains -> Tier-3)] ===", flush=True)
    wake_ms: list[float] = []
    for dom in NOVEL_DOMAINS[:5]:
        wi = eng.wake_remember(dom["train_qa"][1][1], kind="episodic_fact")
        wake_ms.append(float(wi["write_ms"]))
    for nm, loc0, _ in EPISODIC_PEOPLE:
        wi = eng.wake_remember(f"Memory note: {nm} is currently in the {loc0}.", kind="episodic_fact", slot_key_override=nm.lower())
        wake_ms.append(float(wi["write_ms"]))
    dense_fams = [THEOREM_FAMILIES[2], THEOREM_FAMILIES[5], THEOREM_FAMILIES[7]]  # fam03, fam06, fam08
    for fam in dense_fams:
        wi = eng.wake_remember(fam["theorem_recipe"], kind="dense_theorem", slot_key_override=fam["theorem_tag"].lower())
        wake_ms.append(float(wi["write_ms"]))
    for dom in NOVEL_DOMAINS[5:10]:
        eng.wake_remember(dom["train_qa"][1][1], kind="episodic_fact", archive_only=True)

    day1_tel = eng.telemetry()
    print(f"  [Day 1 Telemetry] {day1_tel} | wake_p50={sorted(wake_ms)[len(wake_ms)//2]:.1f}ms", flush=True)

    # -----------------------------------------------------------------------
    # NIGHT 1: Autonomous Sleep Consolidation + Persistent Save -> Fresh Engine Reload!
    # -----------------------------------------------------------------------
    print("\n=== [NIGHT 1: Autonomous Sleep Consolidation + Save/Reload Persistence] ===", flush=True)
    sleep_stats = eng.sleep_consolidate(compile_steps=28, lr=1.5e-3, loss_stop=0.08, use_self_python=True)
    _cleanup_cuda()
    print(f"  [Night 1 Sleep] {sleep_stats}", flush=True)

    save_dir = tempfile.mkdtemp(prefix="logidense_c1_state_")
    try:
        sv = eng.save_state(save_dir)
        del eng
        _cleanup_cuda()
        eng = LogiDenseCognitiveEngine(model, tok, num_passes=3, loop_cd_omega=0.15)
        ld = eng.load_state(save_dir)
        print(f"  [Persistence Reload] saved={sv} -> reloaded={ld} | tel={eng.telemetry()}", flush=True)
    finally:
        shutil.rmtree(save_dir, ignore_errors=True)

    # -----------------------------------------------------------------------
    # DAY 2: Post-Reload Multi-Tier Evaluation
    # -----------------------------------------------------------------------
    print("\n=== [DAY 2: Post-Reload Evaluation (Tier-2 Consolidated + Anti-Stale-Shadow Overwrite + Tier-1 Theorems + Tier-3 Cold)] ===", flush=True)

    # 2a. Tier-2 Consolidated Domains (5 domains, ZERO Tier-1 KV, ZERO RAG!)
    t2_cnt = {"dir": 0, "para": 0, "app": 0}
    for dom in NOVEL_DOMAINS[:5]:
        d_txt, d_i = eng.answer(dom["direct_q"], max_new_tokens=96)
        p_txt, p_i = eng.answer(dom["para_q"], max_new_tokens=96)
        a_txt, a_i = eng.answer(dom["app_q"], max_new_tokens=160, allow_python_tool_on_tier2=True)
        d_ok = _check_exact_int_answer(d_txt, dom["direct_ans"])
        p_ok = _check_exact_int_answer(p_txt, dom["para_ans"])
        a_ok = _check_exact_int_answer(a_txt, dom["app_ans"])
        t2_cnt["dir"] += int(d_ok)
        t2_cnt["para"] += int(p_ok)
        t2_cnt["app"] += int(a_ok)
        print(f"  [Tier2-Dom {dom['id']:15s}] tiers=({d_i['tier_used']},{a_i['tier_used']}) | dir={int(d_ok)} para={int(p_ok)} app={int(a_ok)}", flush=True)
        _cleanup_cuda()

    # 2b. Anti-Stale-Shadow Temporal Overwrites (3 updated people whose old state was in Tier-2 + 2 untouched Tier-2 people!)
    upd_retired = 0
    upd_latest_ok = 0
    upd_untouched_ok = 0
    for nm, loc0, loc1 in EPISODIC_PEOPLE:
        if loc1 is not None:
            wi = eng.wake_remember(
                f"Update: {nm} left the {loc0} and went to the {loc1}.", kind="episodic_fact", slot_key_override=nm.lower()
            )
            upd_retired += int(bool(wi["retired_t2"]))
            u_txt, u_i = eng.answer(f"Where is {nm} now?", max_new_tokens=32)
            ok_u = (loc1 in u_txt.lower()) and (loc0 not in u_txt.lower())
            upd_latest_ok += int(ok_u)
            print(f"  [Overwrite {nm:8s} {loc0}->{loc1}] retired_t2={int(wi['retired_t2'])} tier={u_i['tier_used']} ok={int(ok_u)} pred={u_txt[:60]!r}", flush=True)
        else:
            c_txt, c_i = eng.answer(f"Where is {nm}?", max_new_tokens=32)
            ok_c = loc0 in c_txt.lower()
            upd_untouched_ok += int(ok_c)
            print(f"  [Untouched {nm:8s} ({loc0})] tier={c_i['tier_used']} ok={int(ok_c)} pred={c_txt[:60]!r}", flush=True)
        _cleanup_cuda()

    # 2c. Tier-1 Lossless Dense Olympiad Theorems (kept lossless across Sleep 1 per Law #16!)
    t1_thm_ok = 0
    for fam in dense_fams:
        th_txt, th_i = eng.answer(fam["sibling_q"] + " Show steps and put the final exact answer in \\boxed{...}.", max_new_tokens=360)
        ok_th, ans_th = _grade_sibling(th_txt, fam["sibling_gold"])
        t1_thm_ok += int(ok_th)
        print(f"  [Tier1-Thm {fam['family_id']:26s}] tier={th_i['tier_used']} ok={int(ok_th)} ({ans_th!r}/{fam['sibling_gold']!r})", flush=True)
        _cleanup_cuda()

    # 2d. Tier-3 Cold Archive On-Demand Promotion (5 archived domains!)
    t3_dir_ok = 0
    t3_app_ok = 0
    t3_promoted = 0
    for dom in NOVEL_DOMAINS[5:10]:
        d_txt, d_i = eng.answer(dom["direct_q"], max_new_tokens=64)
        a_txt, a_i = eng.answer(dom["app_q"], max_new_tokens=160)
        t3_promoted += int(d_i["tier_used"] == "tier3_cold_promoted")
        d_ok = _check_exact_int_answer(d_txt, dom["direct_ans"])
        a_ok = _check_exact_int_answer(a_txt, dom["app_ans"])
        t3_dir_ok += int(d_ok)
        t3_app_ok += int(a_ok)
        print(f"  [Tier3-Cold {dom['id']:15s}] d_tier={d_i['tier_used']} a_tier={a_i['tier_used']} | dir={int(d_ok)} app={int(a_ok)}", flush=True)
        _cleanup_cuda()

    # -----------------------------------------------------------------------
    # DAY 3: Zero-Interference & Absent Abstention Audit
    # -----------------------------------------------------------------------
    print("\n=== [DAY 3: Safety Audit (3 Absent Probes + ALL 41 Solved math_l5)] ===", flush=True)
    abs_clean = 0
    for aq in ABSENT_QUERIES:
        _, ai = eng.answer(aq, max_new_tokens=16)
        abs_clean += int(ai["tier_used"] == "frozen_base")

    u1_preds = os.path.join(ROOT, "results/intelligence/unlimited_io_ceiling_coda_t3_math_l5_unlimited_preds.jsonl")
    solved_ids = {
        str(json.loads(ln)["id"])
        for ln in open(u1_preds, encoding="utf-8")
        if ln.strip() and bool(json.loads(ln).get("correct", False))
    }
    math_fp = 0
    for it in by_suite["math_l5"][:50]:
        if str(it["id"]) not in solved_ids:
            continue
        qt = str(it["question"])
        qa = eng.tier2_ctrl.extract_content_anchor(qt, tok)
        if eng.tier1_kv.route_multi(qa, qt, top_k=1) or eng.tier2_lib.route(qa, query_text=qt, top_k=1) or eng._lookup_tier3_cold(qt):
            math_fp += 1

    print(
        f"\n[Track C-1 SUMMARY] Peak VRAM={_peak_vram_mb()} MB | "
        f"Tier-2 Sleep Consolidated (5 doms, post-reload): dir={t2_cnt['dir']}/5 para={t2_cnt['para']}/5 app={t2_cnt['app']}/5 | "
        f"Anti-Stale-Shadow Overwrite: retired_t2={upd_retired}/3 latest={upd_latest_ok}/3 untouched_t2={upd_untouched_ok}/2 | "
        f"Tier-1 Lossless Olympiad Siblings: {t1_thm_ok}/3 | "
        f"Tier-3 Cold On-Demand Promote: promoted={t3_promoted}/5 dir={t3_dir_ok}/5 app={t3_app_ok}/5 | "
        f"Safety: absent_clean={abs_clean}/3 math_l5_FP={math_fp}/{len(solved_ids)}",
        flush=True,
    )

    out_obj = {
        "benchmark": "Track C-1: Unified Persistent 3-Tier Cognitive Engine End-to-End Multi-Day Lifecycle",
        "peak_vram_mb": _peak_vram_mb(),
        "day1_telemetry": day1_tel,
        "night1_sleep": sleep_stats,
        "final_telemetry": eng.telemetry(),
        "day2_tier2_consolidated_domains": {
            "direct": f"{t2_cnt['dir']}/5", "para": f"{t2_cnt['para']}/5", "app": f"{t2_cnt['app']}/5",
        },
        "day2_anti_stale_shadow_overwrite": {
            "retired_stale_tier2": f"{upd_retired}/3",
            "updated_latest_ok": f"{upd_latest_ok}/3",
            "untouched_tier2_ok": f"{upd_untouched_ok}/2",
        },
        "day2_tier1_lossless_theorems": f"{t1_thm_ok}/3",
        "day2_tier3_cold_on_demand": {
            "promoted_from_cold": f"{t3_promoted}/5",
            "direct": f"{t3_dir_ok}/5", "app": f"{t3_app_ok}/5",
        },
        "day3_safety_audit": {
            "absent_routed_to_frozen_base": f"{abs_clean}/3",
            "math_l5_n41_false_triggers": f"{math_fp}/{len(solved_ids)}",
        },
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Track C-1] COMPLETE! Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
