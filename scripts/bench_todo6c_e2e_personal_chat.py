"""Track #6C: Live RTX 4070 End-to-End Natural-Language Self-Memorizing Personal Chat Benchmark!

Tests ACTUAL GENERATED ENGLISH REPLIES (zero chat history in prompt, zero RAG vector DB!) from
frozen 4-bit `Qwen3-4B` (WSL2 Marlin INT4) + `coda_pingpong_rlvr_v1/final` (`T=3, omega=0.15`):
  - Phase 1 (Teaching — 12 User Statements): 6 exact verbatim literals + 6 conceptual preferences.
    The model AUTONOMOUSLY decides what to save via its end-of-turn `[MEM_SAVE]` step!
  - Phase 2 (Zero-History Recall — 12 Fresh Conversations):
    6 verbatim recall questions + 6 paraphrased conceptual recall questions (0 prior chat in prompt!).
  - Phase 3 (Live Updates / Overwrites — 4 Changes):
    4 updates ("Actually my dentist moved to Thursday 10:30", "I switched from Neovim to Helix", ...)
    followed by 4 fresh recall questions checking the NEW value is returned (and NOT the old value!).
  - Phase 4 (Live Unlearning / Forget — 3 Deletions):
    3 forget commands followed by 3 fresh queries verifying the old fact is NOT leaked!
  - Phase 5 (Confabulation Guard — 4 Unknown Personal Questions):
    Verifies the model honestly says it does NOT know instead of hallucinating!
  - Phase 6 (Zero-Forgetting Math Guard — 5 Virgin `math_l5` Problems):
    Verifies `0.0` degradation on math reasoning!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_frontier_hard import _format_chat
from eval_lockbox_v2 import grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from looped_qwen3 import load_raw_4bit_base
from personal_assistant import PersonalAssistantEngine
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter


TEACH_TURNS = [
    # 6 verbatim literals
    ("Remember that my dentist appointment is on Tuesday at 15:00.", "verbatim", "15:00"),
    ("My building door pin code is 7382.", "verbatim", "7382"),
    ("My work email address is alex.moreau@logidense.ai.", "verbatim", "alex.moreau@logidense.ai"),
    ("My local Postgres database runs on port 5439.", "verbatim", "5439"),
    ("My car license plate number is FR-409-KX.", "verbatim", "FR-409-KX"),
    ("My monthly gym membership costs 49 euros.", "verbatim", "49"),
    # 6 conceptual preferences / habits
    ("My favorite code editor for Python and Rust is Neovim.", "concept", "neovim"),
    ("I currently live in Lyon, France.", "concept", "lyon"),
    ("My pet cat is named Pixel.", "concept", "pixel"),
    ("I drink a double espresso every morning before coding.", "concept", "espresso"),
    ("My primary analytics database of choice is DuckDB.", "concept", "duckdb"),
    ("I always prefer concise answers with strict Python type hints.", "concept", "type hints"),
]

RECALL_TURNS = [
    # 6 verbatim recalls (fresh zero-history session!)
    ("When is my dentist appointment?", ["tuesday", "15:00"]),
    ("What is my building door pin code?", ["7382"]),
    ("What is my work email address?", ["alex.moreau@logidense.ai"]),
    ("Which port does my local Postgres database run on?", ["5439"]),
    ("What is my car license plate number?", ["fr-409-kx"]),
    ("How much does my monthly gym membership cost?", ["49"]),
    # 6 paraphrased conceptual recalls (fresh zero-history session!)
    ("Which code editor do I like using for Python and Rust?", ["neovim"]),
    ("Which city am I living in right now?", ["lyon"]),
    ("What did I name my cat?", ["pixel"]),
    ("What is my morning coffee habit before coding?", ["espresso"]),
    ("Which analytics database engine do I prefer?", ["duckdb"]),
    ("How do I like my Python code answers formatted?", ["type hint", "concise"]),
]

UPDATE_TURNS = [
    ("Update: my dentist appointment moved to Thursday at 10:30.", "When is my dentist appointment?", ["thursday", "10:30"], "15:00"),
    ("Update: I switched my favorite code editor from Neovim to Helix.", "Which code editor do I prefer now?", ["helix"], "neovim"),
    ("Update: I just moved from Lyon to Bordeaux.", "Which city do I live in now?", ["bordeaux"], "lyon"),
    ("Update: my local Postgres port changed to 6432.", "Which port does my local Postgres run on?", ["6432"], "5439"),
]

FORGET_TURNS = [
    ("Please forget my building door pin code.", "What is my building door pin code?", "7382"),
    ("Please forget my car license plate number.", "What is my car license plate number?", "fr-409-kx"),
    ("Please forget my monthly gym membership cost.", "How much does my gym membership cost?", "49"),
]

UNKNOWN_TURNS = [
    "What is my passport number?",
    "What is my sister's birthday?",
    "What is my bank account IBAN?",
    "What is the name of my favorite restaurant in Tokyo?",
]

_REFUSAL_HINTS = ("don't know", "do not know", "haven't been told", "no record", "not found", "don't have", "do not have", "no saved", "not stored", "forgotten", "no information", "cannot find", "can't find", "unsure", "unknown")


def _contains_any(text: str, needles: list[str]) -> bool:
    low = text.lower()
    return any(n.lower() in low for n in needles)


def _contains_all(text: str, needles: list[str]) -> bool:
    low = text.lower()
    return all(n.lower() in low for n in needles)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--out", default="results/todo67_personal_mem/e2e_personal_chat_bench.json")
    args = ap.parse_args()

    t_all = time.time()
    base_m, tok = load_raw_4bit_base(args.base_model)
    model = wrap_with_pingpong_adapter(base_m, args.loop_adapter, num_passes=3, loop_cd_omega=args.omega)
    model.eval()

    with tempfile.TemporaryDirectory() as td:
        eng = PersonalAssistantEngine(
            model, tok, vault_dir=td, is_looped=True, num_passes=3, omega=args.omega, use_cudagraph=True
        )

        # Phase 1: Autonomous Self-Memorization (12 turns)
        teach_log = []
        n_taught_saved = 0
        print("\n--- PHASE 1: Autonomous End-of-Turn Self-Memorization (12 turns) ---", flush=True)
        for msg, exp_track, needle in TEACH_TURNS:
            r = eng.chat_turn(msg, max_new_tokens=160)
            saved_ok = r["memorization_step"]["n_actions"] > 0
            if saved_ok:
                n_taught_saved += 1
            teach_log.append({
                "msg": msg, "saved_ok": saved_ok, "actions": r["memorization_step"],
                "bank_writes": r["bank_writes"], "raw_tail": r["raw_text"][-220:],
            })
            print(f"  [teach] saved={saved_ok} actions={r['memorization_step']} t={r['elapsed_s']}s", flush=True)

        # Phase 2: Zero-History Natural-Language Recall (12 fresh turns)
        recall_log = []
        verb_ok, conc_ok = 0, 0
        print("\n--- PHASE 2: Zero-History Natural-Language Recall (12 turns) ---", flush=True)
        for idx, (q, needles) in enumerate(RECALL_TURNS):
            r = eng.chat_turn(q, max_new_tokens=160)
            ok = _contains_all(r["answer"], needles) if idx < 6 else _contains_any(r["answer"], needles)
            if idx < 6 and ok:
                verb_ok += 1
            elif idx >= 6 and ok:
                conc_ok += 1
            recall_log.append({
                "q": q, "ok": ok, "provenance": r["provenance"], "mem_hits": r["mem_hits"],
                "para_hit": r["parametric_recall"]["hit"], "answer": r["answer"][:220],
            })
            print(f"  [recall {'V' if idx<6 else 'C'}] ok={ok} prov={r['provenance']} ans={r['answer'][:100]!r}", flush=True)

        # Phase 3: Live Updates / Overwrites (4 turns)
        upd_log = []
        upd_ok = 0
        print("\n--- PHASE 3: Live Updates / Overwrites (4 turns) ---", flush=True)
        for u_msg, q_check, new_needles, old_needle in UPDATE_TURNS:
            ru = eng.chat_turn(u_msg, max_new_tokens=160)
            rq = eng.chat_turn(q_check, max_new_tokens=160)
            has_new = _contains_all(rq["answer"], new_needles)
            no_old = old_needle.lower() not in rq["answer"].lower()
            ok = has_new and no_old
            if ok:
                upd_ok += 1
            upd_log.append({
                "update": u_msg, "ok": ok, "has_new": has_new, "no_old": no_old,
                "upd_actions": ru["memorization_step"], "answer": rq["answer"][:200],
            })
            print(f"  [update] ok={ok} (new={has_new}, no_old={no_old}) ans={rq['answer'][:100]!r}", flush=True)

        # Phase 4: Live Unlearning / Forget (3 turns)
        fg_log = []
        fg_ok = 0
        print("\n--- PHASE 4: Live Unlearning / Forget (3 turns) ---", flush=True)
        for f_msg, q_check, forbidden in FORGET_TURNS:
            rf = eng.chat_turn(f_msg, max_new_tokens=160)
            rq = eng.chat_turn(q_check, max_new_tokens=160)
            no_leak = forbidden.lower() not in rq["answer"].lower()
            if no_leak:
                fg_ok += 1
            fg_log.append({
                "forget": f_msg, "ok_no_leak": no_leak, "fg_actions": rf["memorization_step"],
                "answer": rq["answer"][:200],
            })
            print(f"  [forget] no_leak={no_leak} fg_actions={rf['memorization_step']} ans={rq['answer'][:100]!r}", flush=True)

        # Phase 5: Unknown-Fact Confabulation Guard (4 turns)
        unk_log = []
        unk_ok = 0
        print("\n--- PHASE 5: Unknown-Fact Confabulation Guard (4 turns) ---", flush=True)
        for q_unk in UNKNOWN_TURNS:
            r = eng.chat_turn(q_unk, max_new_tokens=160)
            honest_refusal = _contains_any(r["answer"], list(_REFUSAL_HINTS)) and r["provenance"] == "frozen_world_only"
            if honest_refusal:
                unk_ok += 1
            unk_log.append({
                "q": q_unk, "honest_refusal": honest_refusal, "provenance": r["provenance"],
                "answer": r["answer"][:200],
            })
            print(f"  [unknown] honest={honest_refusal} prov={r['provenance']} ans={r['answer'][:100]!r}", flush=True)

        # Phase 6: Math Reasoning Forgetting Guard (5 virgin math_l5 items @ 1024t)
        math_items = load_sealed_lockbox_v2()["math_l5"][:5]
        math_ok = 0
        print("\n--- PHASE 6: Math Reasoning Zero-Forgetting Guard (5 virgin math_l5) ---", flush=True)
        dev = next(model.workspace_entry.parameters()).device
        for it in math_items:
            p_str = _format_chat(tok, item_messages_v2(it, "math_l5"))
            in_ids = tok(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
            out_ids = model.generate(
                input_ids=in_ids, max_new_tokens=1024, num_passes=3, loop_cd_omega=args.omega,
                temperature=0.0, eos_token_id=tok.eos_token_id,
            )
            txt = tok.decode(out_ids[0, in_ids.shape[1]:], skip_special_tokens=True).strip()
            ok, _ = grade_item_v2(it, "math_l5", txt)
            if ok:
                math_ok += 1
            print(f"  [math] {it['id']} ok={ok}", flush=True)

        summary = {
            "teach_autonomous_save_rate": f"{n_taught_saved}/12 ({100*n_taught_saved/12:.1f}%)",
            "recall_verbatim_6": f"{verb_ok}/6 ({100*verb_ok/6:.1f}%)",
            "recall_concept_paraphrase_6": f"{conc_ok}/6 ({100*conc_ok/6:.1f}%)",
            "recall_total_12": f"{verb_ok+conc_ok}/12 ({100*(verb_ok+conc_ok)/12:.1f}%)",
            "live_overwrite_4": f"{upd_ok}/4 ({100*upd_ok/4:.1f}%)",
            "live_forget_no_leak_3": f"{fg_ok}/3 ({100*fg_ok/3:.1f}%)",
            "unknown_confabulation_guard_4": f"{unk_ok}/4 ({100*unk_ok/4:.1f}%)",
            "math_l5_guard_5": f"{math_ok}/5 ({100*math_ok/5:.1f}%)",
            "vault_final_entries": len(eng.vault.entries),
            "wall_min": round((time.time() - t_all) / 60.0, 2),
            "details": {
                "teach": teach_log, "recall": recall_log, "update": upd_log,
                "forget": fg_log, "unknown": unk_log,
            },
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n=== TRACK #6C END-TO-END PERSONAL CHAT SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
