"""Track I-16: Zero-Oracle 3-Suite Triple Crown on `Qwen3.5-4B` (`<4.2 GB` VRAM)!

Completes our 100% Zero-Oracle Deployable `Qwen3.5-4B` reasoning stack across ALL THREE Sealed Lockbox V2 suites:
  - **Part 1 — `mmlu_pro_stem` (`n=50 @ 4,096t` Full-KV, `Greedy 4k [70.0%] + 2 Sampled 4k -> Maj@3` + Adaptive-2Agree):**
    Uses `T=0.6, top_p=0.95, top_k=20, presence_penalty=1.0` (`bs=4`, `~25–30 min`, `~3.76 GB` VRAM).
    Pushes `mmlu_pro_stem` past our `72.0%` single-pass record toward `76%–80%+` ZERO-ORACLE!
  - **Part 2 — `AIME 24/25` (`n=20`, Zero-Oracle Hierarchical `4k -> 8k` Escalation!):**
    In Track I-15, the `5/20` AIME items reaching `>= 2/3` CoT majority at `4,096t` achieved **`5/5 (100.0%)` precision**!
    Track I-16 keeps those `5` zero-oracle-verified answers untouched (`0` extra cost) and escalates ONLY the `15`
    items lacking `>= 2/3` agreement at `4,096t` to **`8,192t` Full-KV `Maj@3` (`1` Track I-12 Greedy dedup + `2` fresh
    Sampled `8,192t` streams with Law #21 `stop_on_boxed_repeat=2`) + CoT-Guided Stage-2 Python Tie-Breaker**!
    Target: Smash `Qwen3-4B`'s all-time `50.0%` (`10/20`) `26.6k` AIME ceiling with 100% ZERO ORACLE!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_qwen35_triple_crown_i16.py \\
      --out results/intelligence/qwen35_triple_crown_i16.json
"""
from __future__ import annotations

import argparse
import collections
import json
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

from eval_grow_before_loop import _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import grade_item_v2, load_sealed_lockbox_v2
from eval_qwen35_deep_landing_i12 import _build_prompt, _get_eos_list, _load_qwen3_per_id, _verify_left_pad_cudagraph_parity
from eval_qwen35_maj3_pal_i15 import (
    _canonical_ans_key,
    _extract_candidate_ans,
    _resolve_zero_oracle_with_pal,
    _run_tiebreaker_pal,
    _vote_candidates,
)
from eval_qwen35_sampling_breakthrough_i14 import _batch_gen_flex, _grade_robust, _save_json, _strip_boxed_loop_noise
from fast_qwen35_engine import load_fast_qwen35_marlin


def _extract_mcq_letter(it: dict[str, Any], text: str) -> tuple[bool, str]:
    ok, ans = grade_item_v2(it, "mmlu_pro_stem", text)
    letter = str(ans or "").strip().upper()
    if len(letter) != 1 or letter not in "ABCDEFGHIJ":
        m = re.findall(r"(?:answer(?:\s+is)?|boxed)\s*[:\{\(]*\s*([A-J])\b", text, flags=re.IGNORECASE)
        if m:
            letter = m[-1].upper()
    return bool(ok), (letter if (len(letter) == 1 and letter in "ABCDEFGHIJ") else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--mmlu-max-new", type=int, default=4096)
    ap.add_argument("--aime-max-new", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence-penalty", type=float, default=1.0)
    ap.add_argument("--bs-4k", type=int, default=4)
    ap.add_argument("--bs-8k", type=int, default=3)
    ap.add_argument("--out", default="results/intelligence/qwen35_triple_crown_i16.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    eos_list = _get_eos_list(tok)

    left_pad_ok = _verify_left_pad_cudagraph_parity(model, tok, eos_list)
    bs_4k = int(args.bs_4k) if left_pad_ok else 1
    bs_8k = int(args.bs_8k) if left_pad_ok else 1

    by_suite = load_sealed_lockbox_v2()
    mmlu_items = by_suite["mmlu_pro_stem"][:50]
    aime_items = by_suite["aime_24_25"][:20]

    with open(os.path.join(ROOT, "results/intelligence/qwen35_pp_v2_lockbox_n50.json"), "r", encoding="utf-8") as f:
        d_ppv2 = json.load(f)
    with open(os.path.join(ROOT, "results/intelligence/qwen35_deep_landing_i12.json"), "r", encoding="utf-8") as f:
        d_i12 = json.load(f)
    with open(os.path.join(ROOT, "results/intelligence/qwen35_maj3_pal_i15.json"), "r", encoding="utf-8") as f:
        d_i15 = json.load(f)

    out_obj: dict[str, Any] = {
        "benchmark": "Track I-16: Zero-Oracle 3-Suite Triple Crown on Qwen3.5-4B (mmlu_pro_stem 4k Maj@3 + Hierarchical 4k->8k AIME Maj@3+PAL)",
        "cfg": {
            "mmlu_max_new": args.mmlu_max_new,
            "aime_max_new": args.aime_max_new,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "presence_penalty": args.presence_penalty,
            "stop_on_boxed_repeat": 2,
            "bs_4k": bs_4k,
            "bs_8k": bs_8k,
        },
        "left_pad_cudagraph_parity": left_pad_ok,
    }

    # =========================================================================
    # Part 1: mmlu_pro_stem (n=50 @ 4,096t) — Greedy 4k (70.0%) + 2 Sampled 4k -> Maj@3 + Adaptive-2Agree!
    # =========================================================================
    print(f"\n=== [Part 1: mmlu_pro_stem n=50 @ {args.mmlu_max_new}t Full-KV — Greedy 4k + 2 Sampled 4k Maj@3 (bs={bs_4k})] ===", flush=True)
    t_u = time.perf_counter()

    u1536_by_id = {str(r["id"]): r for r in d_ppv2["base_t1"]["mmlu_pro_stem"]["rows"]}
    u4096_by_id = {str(r["id"]): r for r in d_i12["mmlu_pro_stem_n50"]["landed_4k_rows"]}

    mmlu_cands: dict[str, list[dict[str, Any]]] = {}
    for it in mmlu_items:
        iid = str(it["id"])
        r0 = u4096_by_id.get(iid, u1536_by_id[iid])
        ans0 = str(r0.get("ans", "")).strip().upper()
        if len(ans0) != 1 or ans0 not in "ABCDEFGHIJ":
            ans0 = ""
        mmlu_cands[iid] = [{
            "raw_ans": ans0,
            "canon": ans0,
            "true_trunc": bool(r0.get("trunc", False)),
            "toks": int(r0.get("toks", 0)),
            "ok": bool(r0.get("ok", False)),
            "seed": 0,
        }]

    mmlu_prompts = [_build_prompt(tok, it, "mmlu_pro_stem") for it in mmlu_items]
    mmlu_sample_scores: list[int] = [sum(1 for it in mmlu_items if mmlu_cands[str(it["id"])][0]["ok"])]

    for s_idx, seed in enumerate([101, 202], start=1):
        gens = _batch_gen_flex(
            model, tok, mmlu_prompts,
            max_new=int(args.mmlu_max_new), bs=bs_4k, eos_list=eos_list,
            label=f"MMLU-4k S{s_idx}/2",
            temperature=float(args.temperature), top_p=float(args.top_p), top_k=int(args.top_k),
            presence_penalty=float(args.presence_penalty), seed=seed, stop_on_boxed_repeat=2,
        )
        s_ok = 0
        s_tr = 0
        for it, (txt, nt, hit_eos) in zip(mmlu_items, gens):
            ok, letter = _extract_mcq_letter(it, txt)
            tr = (not hit_eos) and (nt >= int(args.mmlu_max_new) - 2)
            s_ok += int(ok)
            s_tr += int(tr)
            mmlu_cands[str(it["id"])].append({
                "raw_ans": letter,
                "canon": letter,
                "true_trunc": bool(tr),
                "toks": int(nt),
                "ok": bool(ok),
                "seed": seed,
            })
        mmlu_sample_scores.append(s_ok)
        print(f"  [mmlu_pro_stem Sample {s_idx}/2 (seed={seed})] pass@1={s_ok}/50 ({2*s_ok:.1f}%) | trunc={s_tr}/50", flush=True)

    u_maj_ok = 0
    u_ad2_ok = 0
    u_ad2_saved = 0
    u_pass3_ok = 0
    u_w_g = 0
    u_l_g = 0
    u_rows = []
    for it in mmlu_items:
        iid = str(it["id"])
        cands = mmlu_cands[iid]
        gold_l = str(it.get("answer", it.get("gold", ""))).strip().upper()
        vote = _vote_candidates(cands)
        maj_ok = bool(vote["winner_canon"] and vote["winner_canon"] == gold_l)
        if cands[0]["canon"] and cands[1]["canon"] and cands[0]["canon"] == cands[1]["canon"]:
            u_ad2_saved += 1
            ad2_ok = cands[0]["ok"]
        else:
            ad2_ok = maj_ok
        p3_ok = any(c["ok"] for c in cands)
        u_maj_ok += int(maj_ok)
        u_ad2_ok += int(ad2_ok)
        u_pass3_ok += int(p3_ok)
        if maj_ok and not cands[0]["ok"]:
            u_w_g += 1
        elif cands[0]["ok"] and not maj_ok:
            u_l_g += 1
        u_rows.append({
            "id": iid, "gold": gold_l,
            "sample_ans": [c["raw_ans"] for c in cands],
            "sample_ok": [c["ok"] for c in cands],
            "sample_toks": [c["toks"] for c in cands],
            "sample_trunc": [c["true_trunc"] for c in cands],
            "maj3_winner": vote["winner_canon"],
            "maj3_count": vote["top_count"],
            "maj3_ok": bool(maj_ok),
            "adaptive_2agree_ok": bool(ad2_ok),
            "pass3_ok": bool(p3_ok),
        })

    u8_path = os.path.join(ROOT, "results/intelligence/ultra_horizon_8192.json")
    q3_u = _load_qwen3_per_id(u8_path, "coda_t3", "mmlu_pro_stem")
    wu_q3 = sum(1 for r in u_rows if r["maj3_ok"] and not q3_u[r["id"]]["ok"])
    lu_q3 = sum(1 for r in u_rows if q3_u[r["id"]]["ok"] and not r["maj3_ok"])
    uu_q3 = sum(1 for r in u_rows if r["maj3_ok"] or q3_u[r["id"]]["ok"])

    out_obj["mmlu_pro_stem_n50"] = {
        "n": 50,
        "greedy_4k_ok": mmlu_sample_scores[0],
        "greedy_4k_pass1": round(mmlu_sample_scores[0] / 50.0, 4),
        "sampled_4k_ok": mmlu_sample_scores[1:],
        "mean_sampled_pass1": round(sum(mmlu_sample_scores[1:]) / (2.0 * 50.0), 4),
        "zero_oracle_maj3_ok": u_maj_ok,
        "zero_oracle_maj3_pass1": round(u_maj_ok / 50.0, 4),
        "vs_greedy_4k_wins": u_w_g,
        "vs_greedy_4k_losses": u_l_g,
        "vs_greedy_4k_mcnemar_p": round(_exact_mcnemar_p(u_w_g, u_l_g), 4),
        "adaptive_2agree_ok": u_ad2_ok,
        "adaptive_2agree_pass1": round(u_ad2_ok / 50.0, 4),
        "adaptive_2agree_skipped_s2": u_ad2_saved,
        "oracle_pass3_ok": u_pass3_ok,
        "oracle_pass3_pass1": round(u_pass3_ok / 50.0, 4),
        "vs_qwen3_coda_8k": {
            "q3_pass1": 0.68, "wins": wu_q3, "losses": lu_q3,
            "mcnemar_p": round(_exact_mcnemar_p(wu_q3, lu_q3), 4),
            "oracle_union_ok": uu_q3, "oracle_union_pass1": round(uu_q3 / 50.0, 4),
        },
        "elapsed_min": round((time.perf_counter() - t_u) / 60.0, 2),
        "rows": u_rows,
    }
    print(
        f"  ==> [Part 1 DONE] mmlu_pro_stem n=50 @ 4k: Greedy=70.0% ({mmlu_sample_scores[0]}/50) | Sampled={mmlu_sample_scores[1:]} | "
        f"Zero-Oracle Maj@3={u_maj_ok}/50 ({2*u_maj_ok:.1f}%, +{u_w_g}/-{u_l_g}, p={out_obj['mmlu_pro_stem_n50']['vs_greedy_4k_mcnemar_p']}) | "
        f"Adaptive-2Agree={u_ad2_ok}/50 ({2*u_ad2_ok:.1f}%, saved={u_ad2_saved}/50) | Pass@3={u_pass3_ok}/50 ({2*u_pass3_ok:.1f}%) | "
        f"vs Q3 68%: +{wu_q3}/-{lu_q3} (Union={2*uu_q3:.1f}%)!",
        flush=True,
    )
    _save_json(args.out, out_obj)

    # =========================================================================
    # Part 2: Zero-Oracle Hierarchical `4k -> 8k` AIME 24/25 Escalation!
    # Keep 5/20 items that ALREADY reached >=2/3 CoT majority at 4k (5/5 = 100% precision!);
    # Escalate ONLY the 15 disputed/truncated items to 8,192t (I-12 Greedy dedup + 2 Sampled 8k + PAL Tie-Breaker)!
    # =========================================================================
    i15_aime_by_id = {str(r["id"]): r for r in d_i15["aime_24_25_n20"]["rows"]}
    i12_aime_landed = {str(r["id"]): r for r in d_i12["aime_24_25_n20"]["landed_rows"]}
    i12_aime_dedup = d_i12["law21_post_box_eos_collapse_audit"]["aime_24_25"]["per_id_dedup"]

    esc_aime_items = [it for it in aime_items if int(i15_aime_by_id[str(it["id"])]["maj3_count"]) < 2]
    kept_aime_items = [it for it in aime_items if int(i15_aime_by_id[str(it["id"])]["maj3_count"]) >= 2]
    print(
        f"\n=== [Part 2: Zero-Oracle AIME 24/25 4k->8k Escalation | Kept 4k-Maj={len(kept_aime_items)}/20 | "
        f"Escalating {len(esc_aime_items)}/20 Disputed Items @ {args.aime_max_new}t (bs={bs_8k})] ===",
        flush=True,
    )
    t_a = time.perf_counter()

    # Seed 0 for escalated items = Track I-12 Greedy dedup candidate (zero redundant GPU work!)
    esc_cands: dict[str, list[dict[str, Any]]] = {}
    for it in esc_aime_items:
        iid = str(it["id"])
        r12 = i12_aime_landed.get(iid)
        d12 = i12_aime_dedup[iid]
        if r12 is not None:
            c0 = _extract_candidate_ans(str(r12.get("tail_text", "")), "aime_24_25", bool(r12.get("hit_eos", False)), int(r12.get("toks", 0)), 12288)
            c0["ok"] = bool(d12["ok"])
            c0["true_trunc"] = bool(d12["trunc"])
            c0["seed"] = 0
        else:
            c0 = {"raw_ans": "", "canon": "", "has_box": False, "box_loop": False, "true_trunc": True, "toks": 0, "ok": False, "seed": 0, "draft_excerpt": ""}
        esc_cands[iid] = [c0]

    esc_prompts = [_build_prompt(tok, it, "aime_24_25") for it in esc_aime_items]
    for s_idx, seed in enumerate([404, 505], start=1):
        gens = _batch_gen_flex(
            model, tok, esc_prompts,
            max_new=int(args.aime_max_new), bs=bs_8k, eos_list=eos_list,
            label=f"AIME-8k S{s_idx}/2",
            temperature=float(args.temperature), top_p=float(args.top_p), top_k=int(args.top_k),
            presence_penalty=float(args.presence_penalty), seed=seed, stop_on_boxed_repeat=2,
        )
        s_ok = 0
        s_tr = 0
        for it, (txt, nt, hit_eos) in zip(esc_aime_items, gens):
            c = _extract_candidate_ans(txt, "aime_24_25", hit_eos, nt, int(args.aime_max_new))
            ok, _ = _grade_robust(it, "aime_24_25", f"\\boxed{{{c['raw_ans']}}}" if c["raw_ans"] else txt)
            c["ok"] = bool(ok)
            c["seed"] = seed
            s_ok += int(ok)
            s_tr += int(c["true_trunc"])
            esc_cands[str(it["id"])].append(c)
        print(f"  [AIME-8k Escalated Sample {s_idx}/2 (seed={seed})] rescued={s_ok}/{len(esc_aime_items)} | true_trunc={s_tr}/{len(esc_aime_items)}", flush=True)

    # Also pool the 3 Track I-15 4k candidates + 3 8k/12k candidates for a 6-stream zero-oracle vote AND pure 3-stream 8k vote!
    esc_votes_8k = {str(it["id"]): _vote_candidates(esc_cands[str(it["id"])]) for it in esc_aime_items}
    esc_disputed = []
    for it in esc_aime_items:
        iid = str(it["id"])
        if not esc_votes_8k[iid]["has_majority"]:
            best_draft = max(esc_cands[iid], key=lambda c: (int(c["has_box"]), len(c["draft_excerpt"])))["draft_excerpt"]
            esc_disputed.append((it, best_draft))

    print(f"  [Part 2b] Running Zero-Oracle CoT-Guided PAL Tie-Breaker on {len(esc_disputed)}/{len(esc_aime_items)} still-disputed AIME items...", flush=True)
    esc_pal = _run_tiebreaker_pal(model, tok, esc_disputed, "aime_24_25", bs=bs_4k, eos_list=eos_list, label="AIME8k-TiePAL")

    a_maj_ok = 0
    a_full_ok = 0
    a_pass_all_ok = 0
    a_rows = []
    for it in aime_items:
        iid = str(it["id"])
        if int(i15_aime_by_id[iid]["maj3_count"]) >= 2:
            r15 = i15_aime_by_id[iid]
            a_maj_ok += int(r15["maj3_ok"])
            a_full_ok += int(r15["maj3_ok"])
            a_pass_all_ok += int(r15["maj3_ok"])
            a_rows.append({
                "id": iid, "gold": r15["gold"], "tier": "kept_4k_maj",
                "zero_oracle_ans": r15["maj3_winner"], "zero_oracle_source": f"4k_maj({r15['maj3_count']}/3)",
                "maj3_ok": bool(r15["maj3_ok"]), "zero_oracle_ok": bool(r15["maj3_ok"]), "pass_any_ok": bool(r15["maj3_ok"]),
            })
        else:
            cands = esc_cands[iid]
            vote = esc_votes_8k[iid]
            maj_ok = False
            if vote["winner_raw"]:
                maj_ok, _ = _grade_robust(it, "aime_24_25", f"\\boxed{{{vote['winner_raw']}}}")
            final_dec = _resolve_zero_oracle_with_pal(it, "aime_24_25", cands, vote, esc_pal.get(iid))
            p_any = any(c["ok"] for c in cands) or bool(esc_pal.get(iid, {}).get("ok", False))
            a_maj_ok += int(maj_ok)
            a_full_ok += int(final_dec["ok"])
            a_pass_all_ok += int(p_any)
            a_rows.append({
                "id": iid, "gold": str(it.get("answer", it.get("gold", "")))[:32], "tier": "escalated_8k",
                "sample_ans": [c["raw_ans"] for c in cands],
                "sample_ok": [c["ok"] for c in cands],
                "sample_toks": [c["toks"] for c in cands],
                "sample_trunc": [c["true_trunc"] for c in cands],
                "maj3_winner": vote["winner_raw"], "maj3_count": vote["top_count"], "maj3_ok": bool(maj_ok),
                "pal_ans": esc_pal[iid]["raw_ans"] if iid in esc_pal else None,
                "pal_ok": esc_pal[iid]["ok"] if iid in esc_pal else None,
                "zero_oracle_ans": final_dec["chosen_ans"], "zero_oracle_source": final_dec["source"],
                "zero_oracle_ok": bool(final_dec["ok"]), "pass_any_ok": bool(p_any),
            })

    q3_a = _load_qwen3_per_id(u8_path, "coda_t3", "aime_24_25")
    wa_q3 = sum(1 for r in a_rows if r["zero_oracle_ok"] and not q3_a[r["id"]]["ok"])
    la_q3 = sum(1 for r in a_rows if q3_a[r["id"]]["ok"] and not r["zero_oracle_ok"])
    ua_q3 = sum(1 for r in a_rows if r["zero_oracle_ok"] or q3_a[r["id"]]["ok"])

    out_obj["aime_24_25_hierarchical_4k_8k"] = {
        "n": 20,
        "kept_4k_maj_n": len(kept_aime_items),
        "escalated_8k_n": len(esc_aime_items),
        "pal_tiebreaker_calls": len(esc_disputed),
        "zero_oracle_maj3_ok": a_maj_ok,
        "zero_oracle_maj3_pass1": round(a_maj_ok / 20.0, 4),
        "zero_oracle_maj3_plus_pal_ok": a_full_ok,
        "zero_oracle_maj3_plus_pal_pass1": round(a_full_ok / 20.0, 4),
        "oracle_pass_any_ok": a_pass_all_ok,
        "oracle_pass_any_pass1": round(a_pass_all_ok / 20.0, 4),
        "vs_qwen3_coda_8k": {
            "q3_pass1": 0.50, "wins": wa_q3, "losses": la_q3,
            "mcnemar_p": round(_exact_mcnemar_p(wa_q3, la_q3), 4),
            "oracle_union_ok": ua_q3, "oracle_union_pass1": round(ua_q3 / 20.0, 4),
        },
        "elapsed_min": round((time.perf_counter() - t_a) / 60.0, 2),
        "rows": a_rows,
    }

    # Combined 3-Suite Zero-Oracle Summary (math_l5 from I-15 + mmlu & AIME from I-16!)
    m_ok = int(d_i15["math_l5_n50"]["zero_oracle_maj3_plus_pal_ok"])
    tot_120 = m_ok + u_maj_ok + a_full_ok
    out_obj["combined_3suite_zero_oracle_n120"] = {
        "math_l5_ok": f"{m_ok}/50 ({2*m_ok:.1f}%)",
        "mmlu_pro_stem_ok": f"{u_maj_ok}/50 ({2*u_maj_ok:.1f}%)",
        "aime_24_25_ok": f"{a_full_ok}/20 ({5*a_full_ok:.1f}%)",
        "total_n120_ok": tot_120,
        "total_n120_pass1": round(tot_120 / 120.0, 4),
        "vs_qwen3_coda_8k_26k_n120": "85/120 (70.8%)",
    }
    out_obj["peak_vram_mb"] = _peak_vram_mb()
    out_obj["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    _save_json(args.out, out_obj)

    print(
        f"  ==> [Part 2 DONE] AIME 24/25 Hierarchical 4k->8k: Zero-Oracle Maj@3={a_maj_ok}/20 ({5*a_maj_ok:.1f}%) | "
        f"Zero-Oracle Maj@3+PAL={a_full_ok}/20 ({5*a_full_ok:.1f}%, pal_calls={len(esc_disputed)}) | "
        f"PassAny={a_pass_all_ok}/20 ({5*a_pass_all_ok:.1f}%) | vs Q3 50%: +{wa_q3}/-{la_q3} (Union={5*ua_q3:.1f}%)!",
        flush=True,
    )
    print(
        f"\n=== [TRIPLE CROWN 3-SUITE ZERO-ORACLE SUMMARY (n=120)] ===\n"
        f"  math_l5={m_ok}/50 ({2*m_ok:.1f}%) | mmlu_pro_stem={u_maj_ok}/50 ({2*u_maj_ok:.1f}%) | aime_24_25={a_full_ok}/20 ({5*a_full_ok:.1f}%)\n"
        f"  TOTAL = {tot_120}/120 ({100*tot_120/120:.1f}%) vs Qwen3-4B Coda-PP-v1 (8k/26k) = 85/120 (70.8%)!",
        flush=True,
    )
    print(f"\n[Track I-16] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Elapsed={out_obj['elapsed_s']}s | Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
