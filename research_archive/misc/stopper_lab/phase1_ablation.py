"""Phase-1 Inference Ablation: Fixed Stopper + De-Anchored Best-of-4 vs Scoped Reverse-Check.

Standalone, OOM-safe (batched prealloc KV + 256-tok chunked prefill, zero `max_split_size_mb:64`),
checkpoint-resumable runner comparing 3 strictly paired blind (zero-Z3) inference arms sharing the
exact same greedy Round-1 drafts and `step_tx_multimax` (Candidate A) stopper:

  - Baseline (Pass@1):   Greedy Round 1 from H1 Thinker (`adapters/native_mg_halt_local_v1/final`)
  - Arm A (Fixed Seq):   Bug-fixed sequential multi-round retry (`T_max=4`):
                           1) Fixes cross-round MultiMax/min_sl poisoning (scores current round only;
                              logs symmetric `r0`, `keep_r`, AND buggy `cum_hist` scores!)
                           2) Drops OOD noisy `step_k` and trailing `\\nSTEP:` -> clean `CONTRA: re-verify\\n`
                           3) Raises `rev_max` 224 -> 384 (512 for long subfamilies)
                           4) Disables destructive `ABSTAIN` (`tau_abstain = -1`)
  - Arm B (Best-of-4):   De-anchored Best-of-4: for any task not halted at R1, generates 3 fresh-KV
                         independent drafts (`T=0.6`, zero R1 anchoring) and selects `argmax_k score_k`.
                         Reports BOTH Adaptive Best-of-4 (early stop at `tau_stop`) AND Full Best-of-4,
                         plus Majority-Vote@4 and Oracle Pass@4!
  - Arm C (Scoped Rev):  Fresh-KV Reverse-Check R2-R4 scoped to `ordering` (clue back-check) and
                         `arithmetic` (inverse-op / modulo back-check), identical to Arm A on the
                         other 4 families. Directly tests Flavor (a) head-to-head against Arm A & Arm B.

Strict Disjointness Audit:
  Loads `stopper_lab/outputs/features/train_features.pt` and `val_features.pt` task IDs and reports
  every metric cleanly broken down across:
    1) `disjoint_all`  (n=140 rlvr_val tasks NEVER seen by H0, H1, or Stopper Lab train/val)
    2) `disjoint_he`   (n=80 strictly unseen hard/extreme rlvr_val tasks)
    3) `overlap_s999`  (n=60 seed-999 Stopper Lab val tasks — apples-to-apples bugfix delta!)
    4) `full_val`      (n=200 full rlvr_val)

Usage:
  python -u stopper_lab/phase1_ablation.py --tiny-smoke            # Fast CPU verification
  python -u stopper_lab/phase1_ablation.py --subset all_val        # Full n=200 (140 disjoint + 60 overlap)
  python -u stopper_lab/phase1_ablation.py --subset disjoint       # Strictly disjoint n=140 only
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from native_symbolic import (
    extract_round_text,
    opens_symbolic_native,
    score_native,
)
from train_halting import (
    LONG_SUBFAMILIES,
    _compact_kv_batch,
    _decode_batched_loop,
    _halting_messages,
    _ingest_chunks_batched,
    _make_prealloc_cache,
    _strip_chat_controls,
    _trim_stop_ids,
    load_tiny_smoke_model,
    resolve_halting_tokens,
)
from train_native_rlvr import is_degenerate, load_native_model, load_tasks, prompt_string

from stopper_lab.extract_rollouts import FAMILY_TO_ID, HookedFeatureExtractor
from stopper_lab.models import load_stopper_ckpt
from stopper_lab.step_parser import parse_round_steps, strip_post_check_footer
from stopper_lab.train_eval_stoppers import collate_stopper_batch

SCOPED_REV_FAMILIES = frozenset({"ordering", "arithmetic"})


# --------------------------------------------------------------------------- #
# Memory-safe batched chunked prefill (matches verified train_halting.py)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _prefill_batched_chunked(
    model,
    seqs: list[list[int]],
    pad_id: int,
    dev: torch.device,
    extra_cap: int = 560,
    chunk_size: int = 256,
):
    """Left-padded batched prefill in 256-tok chunks with preallocated KV & NaN-safe mask."""
    max_p = max(len(s) for s in seqs)
    p_ids = [[pad_id] * (max_p - len(s)) + s for s in seqs]
    p_mask = [[0] * (max_p - len(s)) + [1] * len(s) for s in seqs]
    full_p_ids = torch.tensor(p_ids, dtype=torch.long, device=dev)
    attn_mask = torch.tensor(p_mask, dtype=torch.long, device=dev)
    pos_ids = (attn_mask.cumsum(-1) - 1).clamp(min=0)
    next_pos = [len(s) for s in seqs]

    init_cap = max_p + extra_cap + 64
    past_kv = _make_prealloc_cache(model, init_cap=init_cap)
    next_logits = None
    for s in range(0, max_p, chunk_size):
        e = min(s + chunk_size, max_p)
        c_mask = attn_mask[:, :e]
        all_pad = c_mask.sum(dim=1) == 0
        if bool(all_pad.any().item()):
            c_mask = c_mask.clone()
            c_mask[all_pad, 0] = 1
        out = model(
            input_ids=full_p_ids[:, s:e],
            attention_mask=c_mask,
            position_ids=pos_ids[:, s:e],
            past_key_values=past_kv,
            use_cache=True,
            logits_to_keep=1,
        )
        past_kv = out.past_key_values
        next_logits = out.logits[:, -1, :].clone()
        del out
    if dev.type == "cuda" and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 600_000_000:
        torch.cuda.empty_cache()
    return past_kv, attn_mask, next_logits, next_pos


# --------------------------------------------------------------------------- #
# Bug-fixed Candidate A (`step_tx_multimax`) scoring
# --------------------------------------------------------------------------- #
@torch.no_grad()
def score_draft_cand_a(
    stopper_model,
    stopper_cfg: dict[str, Any],
    extractor: HookedFeatureExtractor,
    prompt_str: str,
    raw_prompt: str,
    clean_draft: str,
    prior_context: str,
    round_idx: int,
    family: str,
    prompt_cache: dict[str, Any] | None = None,
    cum_hist: list[dict[str, torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Extract current-round features and score with Candidate A under 3 modes:
      - `score_r0`      : current-round steps ONLY, `round_idx=0` (symmetric across R1..R4 & Best-of-4)
      - `score_keep_r`  : current-round steps ONLY, true `round_idx` (no cross-round MultiMax poisoning)
      - `score_buggy`   : legacy cum_hist concatenation (diagnostic only, reproduces Carbon Bug A)
    """
    t0 = time.time()
    steps = parse_round_steps(clean_draft, strip_footer=False)
    feats = extractor.extract_draft_features(
        prompt_str=prompt_str,
        raw_prompt=raw_prompt,
        clean_draft=clean_draft,
        steps=steps,
        prior_context=prior_context,
        round_idx=round_idx,
        prompt_cache=prompt_cache,
    )
    cur_h = feats["step_h"]
    cur_d = feats["step_dyn"]
    cur_t = feats["step_types"]
    cur_r = feats["step_rounds"]
    n_cur = int(cur_h.size(0))
    fam_id = FAMILY_TO_ID.get(family, FAMILY_TO_ID["other"])
    p_h = prompt_cache["prompt_h"] if prompt_cache is not None else feats["prompt_h"]
    temp_scale = max(0.1, float(stopper_cfg.get("temp_scale", 1.0)))
    dev = next(stopper_model.parameters()).device

    def _run_rec(sh, sd, st, sr, r_idx, off):
        rec = {
            "task_id": "__live__",
            "family": family,
            "family_id": fam_id,
            "round_idx": r_idx,
            "round_valid": 0,
            "action_label": 0,
            "n_draft_tokens": feats["n_draft_tokens"],
            "n_cur_steps": n_cur,
            "cur_round_offset": off,
            "step_h": sh,
            "step_dyn": sd,
            "step_types": st,
            "step_rounds": sr,
            "step_valid": torch.full((sh.size(0),), -1, dtype=torch.long),
            "win_h": feats["win_h"],
        }
        batch = collate_stopper_batch([rec], {"__live__": p_h}, device=dev)
        out = stopper_model(batch)
        lg = float(out["stop_logit"][0].item())
        prob = float(torch.sigmoid(torch.tensor(lg / temp_scale)).item())
        min_sp = prob
        if out.get("step_logits") is not None:
            all_sp = torch.sigmoid(out["step_logits"][0]).detach().cpu().tolist()
            cur_sp = all_sp[off : off + n_cur]
            if cur_sp:
                min_sp = float(min(cur_sp))
        return prob, lg, min_sp

    # 1. Symmetric current-round score (`round_idx=0`, zero prior-round poisoning or round_emb penalty)
    zero_r = torch.zeros_like(cur_r)
    score_r0, logit_r0, min_sp_r0 = _run_rec(cur_h, cur_d, cur_t, zero_r, 0, 0)

    # 2. Current-round score keeping true `round_idx`
    if round_idx == 0:
        score_keep_r, logit_keep_r = score_r0, logit_r0
    else:
        score_keep_r, logit_keep_r, _ = _run_rec(cur_h, cur_d, cur_t, cur_r, round_idx, 0)

    # 3. Diagnostic legacy buggy score (only when cum_hist is non-empty)
    if cum_hist:
        prev_h = torch.cat([x["step_h"] for x in cum_hist], dim=0)[-16:]
        prev_d = torch.cat([x["step_dyn"] for x in cum_hist], dim=0)[-16:]
        prev_t = torch.cat([x["step_types"] for x in cum_hist], dim=0)[-16:]
        prev_r = torch.cat([x["step_rounds"] for x in cum_hist], dim=0)[-16:]
        score_buggy, _, _ = _run_rec(
            torch.cat([prev_h, cur_h], dim=0),
            torch.cat([prev_d, cur_d], dim=0),
            torch.cat([prev_t, cur_t], dim=0),
            torch.cat([prev_r, cur_r], dim=0),
            round_idx,
            int(prev_h.size(0)),
        )
    else:
        score_buggy = score_r0

    return {
        "score_r0": round(score_r0, 5),
        "score_keep_r": round(score_keep_r, 5),
        "score_buggy": round(score_buggy, 5),
        "logit_r0": round(logit_r0, 4),
        "min_step_prob": round(min_sp_r0, 5),
        "n_steps": n_cur,
        "n_draft_tokens": int(feats["n_draft_tokens"]),
        "cur_feats": {"step_h": cur_h, "step_dyn": cur_d, "step_types": cur_t, "step_rounds": cur_r},
        "ms": round(1000.0 * (time.time() - t0), 2),
    }


# --------------------------------------------------------------------------- #
# Grading helpers
# --------------------------------------------------------------------------- #
_ANS_EXTRACT_RE = re.compile(r"ANS:\s*([^\r\n]+)")


def extract_sym_ans_key(round_text: str) -> str:
    """Normalized final symbolic answer token for Majority-Vote@4."""
    clean = extract_round_text(round_text or "")
    ms = _ANS_EXTRACT_RE.findall(clean)
    if not ms:
        return ""
    val = ms[-1].strip()
    val = re.sub(r"\s+QED\s*$", "", val).strip()
    val = re.sub(r"\s+", " ", val)
    return val.upper()


def grade_draft(task: dict[str, Any], round_text: str) -> dict[str, Any]:
    raw_prompt = task.get("prompt", "")
    clean_rt = extract_round_text(round_text or "")
    d = score_native(raw_prompt, clean_rt, task)
    ans_ok = bool(d.get("ans_correct", False))
    proc_valid = bool(ans_ok and float(d.get("process_score", 0.0)) >= 0.85 and float(d.get("hallucination_penalty", 0.0)) == 0.0)
    return {
        "ans_correct": ans_ok,
        "process_valid": proc_valid,
        "process_score": round(float(d.get("process_score", 0.0)), 4),
        "halluc": float(d.get("hallucination_penalty", 0.0)) > 0.0,
        "opens_sym": bool(opens_symbolic_native(clean_rt)),
        "ans_key": extract_sym_ans_key(round_text),
    }


def make_compact_draft_summary(clean_draft: str, max_chars: int = 240) -> str:
    """Compact tail summary of a candidate draft (final lines + ANS) without dumping full broken CoT."""
    lines = [ln.strip() for ln in (clean_draft or "").splitlines() if ln.strip()]
    if not lines:
        return "(no answer produced)"
    tail = "\n".join(lines[-3:])
    if len(tail) > max_chars:
        tail = tail[-max_chars:]
    return tail


def build_reverse_check_prompt(tok, task: dict[str, Any], prev_clean_draft: str) -> str:
    """Build fresh-KV reverse-verification repair prompt scoped to `ordering` and `arithmetic`."""
    raw_prompt = task.get("prompt", "")
    fam = task.get("family", "")
    summary = make_compact_draft_summary(prev_clean_draft)
    if fam == "ordering":
        instr = (
            f"{raw_prompt}\n\n"
            f"A previous draft proposed:\n{summary}\n\n"
            "Verify EVERY ordering clue in the problem backwards against that candidate ranking. "
            "If any clue is violated, repair the ranking and write the complete corrected symbolic "
            "derivation from GIVEN: through => ANS:."
        )
    elif fam == "arithmetic":
        instr = (
            f"{raw_prompt}\n\n"
            f"A previous draft proposed:\n{summary}\n\n"
            "Verify each calculation step backwards (using inverse operations and modulo/remainder checks) "
            "against the given numbers. Fix any arithmetic error and write the complete corrected symbolic "
            "derivation from GIVEN: through => ANS:."
        )
    else:
        instr = raw_prompt
    base_msgs = _halting_messages(task)
    sys_msg = base_msgs[0] if base_msgs and base_msgs[0].get("role") == "system" else {"role": "system", "content": ""}
    return prompt_string(tok, [sys_msg, {"role": "user", "content": instr}])


# --------------------------------------------------------------------------- #
# Shared Round 1 (Batched Greedy)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_shared_round1(
    model,
    tok,
    htoks: dict[str, Any],
    stopper_model,
    stopper_cfg: dict[str, Any],
    extractor: HookedFeatureExtractor,
    tasks: list[dict[str, Any]],
    r1_max: int = 384,
    r1_max_long: int = 512,
    rollout_bs: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate greedy Round 1 ONCE for all tasks (length-sorted batches) + score with Candidate A."""
    model.eval()
    if hasattr(model, "set_adapter") and "default" in getattr(model, "peft_config", {}):
        model.set_adapter("default")
    dev = next(model.parameters()).device
    final_ids = {htoks["final_sp"], htoks["final_raw"]}
    stop_ids = {htoks["eos"], htoks["pad"]}

    p_strs = [prompt_string(tok, _halting_messages(t)) for t in tasks]
    p_seqs = [tok(ps, add_special_tokens=False)["input_ids"] for ps in p_strs]

    # Sort by prompt length to minimize left-padding waste & VRAM spikes
    order = sorted(range(len(tasks)), key=lambda i: len(p_seqs[i]))
    r1_raw: list[dict[str, Any] | None] = [None] * len(tasks)
    t0 = time.time()
    total_toks = 0

    for bi in range(0, len(order), max(1, rollout_bs)):
        idxs = order[bi : bi + max(1, rollout_bs)]
        b_seqs = [p_seqs[i] for i in idxs]
        caps = [r1_max_long if tasks[i].get("subfamily") in LONG_SUBFAMILIES else r1_max for i in idxs]
        past_kv, attn_mask, next_logits, next_pos = _prefill_batched_chunked(
            model, b_seqs, htoks["pad"], dev, extra_cap=max(caps) + 16
        )
        out_ids, reasons, _, _, next_logits, _ = _decode_batched_loop(
            model, tok, past_kv, attn_mask, next_logits, next_pos,
            caps=caps, temp=0.0, eos_id=htoks["eos"], pad_id=htoks["pad"],
            stop_on_post_ans_check=True, check_last_id=htoks["check_last"], final_ids=final_ids,
        )
        for slot, idx in enumerate(idxs):
            trimmed = _trim_stop_ids(out_ids[slot], stop_ids)
            total_toks += len(out_ids[slot])
            r1_txt = _strip_chat_controls(tok.decode(trimmed, skip_special_tokens=False))
            lt = float(next_logits[slot, htoks["true_sp"]].float().item())
            lc = float(next_logits[slot, htoks["contra_0"]].float().item())
            q1 = float(torch.sigmoid(torch.tensor(lt - lc)).item())
            r1_raw[idx] = {
                "prompt_str": p_strs[idx],
                "r1_text": r1_txt,
                "r1_reason": reasons[slot],
                "h1_q1": round(q1, 5),
                "n_gen_toks": len(out_ids[slot]),
            }
        del past_kv, attn_mask, next_logits
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        done = min(bi + len(idxs), len(order))
        if done % max(rollout_bs * 3, 24) == 0 or done == len(order):
            dt = max(1e-3, time.time() - t0)
            print(f"[shared-R1] {done}/{len(order)} tasks | {total_toks} toks ({total_toks/dt:.1f} tok/s) | {dt:.1f}s", flush=True)

    # Score every R1 with Candidate A + grade with Z3
    t_sc = time.time()
    r1_results: list[dict[str, Any]] = []
    r1_feat_cache: list[dict[str, Any]] = []
    for i, task in enumerate(tasks):
        raw = r1_raw[i]
        assert raw is not None
        clean_draft, _ = strip_post_check_footer(raw["r1_text"])
        degen = bool(is_degenerate(raw["r1_text"]))
        p_cache = extractor.extract_prompt_features(raw["prompt_str"], task.get("prompt", ""))
        if degen:
            sc_info = {
                "score_r0": 0.0,
                "score_keep_r": 0.0,
                "score_buggy": 0.0,
                "logit_r0": -10.0,
                "min_step_prob": 0.0,
                "n_steps": 0,
                "n_draft_tokens": raw["n_gen_toks"],
                "cur_feats": None,
                "ms": 0.0,
            }
        else:
            sc_info = score_draft_cand_a(
                stopper_model, stopper_cfg, extractor,
                prompt_str=raw["prompt_str"],
                raw_prompt=task.get("prompt", ""),
                clean_draft=clean_draft,
                prior_context="",
                round_idx=0,
                family=task.get("family", "other"),
                prompt_cache=p_cache,
                cum_hist=None,
            )
        g = grade_draft(task, raw["r1_text"])
        r1_results.append({
            "task_id": task.get("id"),
            "family": task.get("family", "other"),
            "subfamily": task.get("subfamily", ""),
            "difficulty": task.get("difficulty", ""),
            "in_stopper_val": bool(task.get("_in_stopper_val", False)),
            "prompt_str": raw["prompt_str"],
            "r1_text": raw["r1_text"],
            "clean_draft": clean_draft,
            "r1_reason": raw["r1_reason"],
            "degen": degen,
            "h1_q1": raw["h1_q1"],
            "score_r0": sc_info["score_r0"],
            "score_keep_r": sc_info["score_keep_r"],
            "min_step_prob": sc_info["min_step_prob"],
            "n_gen_toks": raw["n_gen_toks"],
            "grade": g,
        })
        r1_feat_cache.append({
            "prompt_cache": p_cache,
            "cur_feats": sc_info["cur_feats"],
        })
        if (i + 1) % 50 == 0 or (i + 1) == len(tasks):
            print(f"[shared-R1-score] {i+1}/{len(tasks)} scored in {time.time() - t_sc:.1f}s", flush=True)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return r1_results, r1_feat_cache


# --------------------------------------------------------------------------- #
# Arm A: Bug-Fixed Batched Sequential Multi-Round Retry
# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_arm_a_fixed_seq(
    model,
    tok,
    htoks: dict[str, Any],
    stopper_model,
    stopper_cfg: dict[str, Any],
    extractor: HookedFeatureExtractor,
    tasks: list[dict[str, Any]],
    r1_results: list[dict[str, Any]],
    r1_feat_cache: list[dict[str, Any]],
    T_max: int = 4,
    rev_max: int = 384,
    rev_max_long: int = 512,
    max_len: int = 1600,
    tau_stop: float = 0.88,
    retry_temp: float = 0.45,
    batch_size: int = 6,
) -> list[dict[str, Any]]:
    """Run bug-fixed sequential multi-round loop on non-halted tasks in length-sorted batches."""
    model.eval()
    dev = next(model.parameters()).device
    final_ids = {htoks["final_sp"], htoks["final_raw"]}
    stop_ids = {htoks["eos"], htoks["pad"]}
    pad_id = htoks["pad"]

    arm_out: list[dict[str, Any] | None] = [None] * len(tasks)
    to_retry: list[int] = []

    for i, r1 in enumerate(r1_results):
        if r1["score_r0"] >= tau_stop or r1["degen"] or T_max <= 1:
            arm_out[i] = {
                "task_id": r1["task_id"],
                "family": r1["family"],
                "difficulty": r1["difficulty"],
                "in_stopper_val": r1["in_stopper_val"],
                "T": 1,
                "halted": bool(r1["score_r0"] >= tau_stop),
                "total_extra_toks": 0,
                "rounds": [{
                    "t": 1,
                    "score_r0": r1["score_r0"],
                    "score_keep_r": r1["score_keep_r"],
                    "score_buggy": r1["score_r0"],
                    "n_gen_toks": r1["n_gen_toks"],
                    "grade": r1["grade"],
                    "clean_draft": r1["clean_draft"],
                }],
            }
        else:
            to_retry.append(i)

    print(f"[Arm-A] halted@R1={len(tasks) - len(to_retry)}/{len(tasks)} | retrying={len(to_retry)} (bs={batch_size}, rev_max={rev_max}/{rev_max_long})", flush=True)

    # Prepare R1 + clean CONTRA: re-verify\n prefixes (NO step_k, NO \nSTEP:!)
    prefix_map: dict[int, tuple[str, list[int]]] = {}
    for idx in to_retry:
        r1 = r1_results[idx]
        fb1 = " CONTRA: re-verify\n" if r1["r1_reason"] == "check" else "\nCHECK: CONTRA: re-verify\n"
        prior_ctx = r1["r1_text"] + fb1
        p_ids = tok(r1["prompt_str"] + prior_ctx, add_special_tokens=False)["input_ids"]
        prefix_map[idx] = (prior_ctx, p_ids)

    to_retry.sort(key=lambda idx: len(prefix_map[idx][1]))
    t0 = time.time()
    extra_toks_total = 0

    for bi in range(0, len(to_retry), max(1, batch_size)):
        b_idxs = to_retry[bi : bi + max(1, batch_size)]
        states = []
        for idx in b_idxs:
            prior_ctx, p_ids = prefix_map[idx]
            r1 = r1_results[idx]
            is_long = tasks[idx].get("subfamily") in LONG_SUBFAMILIES
            cum_hist = [r1_feat_cache[idx]["cur_feats"]] if r1_feat_cache[idx]["cur_feats"] is not None else []
            states.append({
                "idx": idx,
                "task": tasks[idx],
                "r1": r1,
                "prior_ctx": prior_ctx,
                "p_ids": p_ids,
                "eff_rev_max": rev_max_long if is_long else rev_max,
                "cur_len": len(p_ids),
                "cum_hist": cum_hist,
                "halted": False,
                "extra_toks": 0,
                "rounds": [{
                    "t": 1,
                    "score_r0": r1["score_r0"],
                    "score_keep_r": r1["score_keep_r"],
                    "score_buggy": r1["score_r0"],
                    "n_gen_toks": r1["n_gen_toks"],
                    "grade": r1["grade"],
                }],
            })

        # Guard prompts already near max_len
        init_active = [s for s, st in enumerate(states) if st["cur_len"] < max_len - 32]
        if init_active:
            sub_seqs = [states[s]["p_ids"] for s in init_active]
            max_rem = max(max(32, max_len - len(sq)) for sq in sub_seqs)
            past_kv, attn_mask, next_logits, next_pos = _prefill_batched_chunked(
                model, sub_seqs, pad_id, dev, extra_cap=min(max_rem, (T_max - 1) * rev_max_long + 64)
            )
            active = list(init_active)

            for t in range(2, T_max + 1):
                if not active:
                    break
                keep_slots = [s for s, ep in enumerate(active) if max_len - states[ep]["cur_len"] > 24]
                past_kv, attn_mask, next_logits, next_pos, active = _compact_kv_batch(
                    past_kv, attn_mask, next_logits, next_pos, active, keep_slots
                )
                if not active:
                    break

                caps = [min(states[ep]["eff_rev_max"], max_len - states[ep]["cur_len"] - 8) for ep in active]
                r_ids_list, reasons, past_kv, attn_mask, next_logits, next_pos = _decode_batched_loop(
                    model, tok, past_kv, attn_mask, next_logits, next_pos,
                    caps=caps, temp=retry_temp, eos_id=htoks["eos"], pad_id=pad_id,
                    stop_on_post_ans_check=True, check_last_id=htoks["check_last"], final_ids=final_ids,
                )

                next_keep: list[int] = []
                fb_chunks: list[list[int]] = []
                for slot, ep in enumerate(active):
                    st = states[ep]
                    idx = st["idx"]
                    r_ids = r_ids_list[slot]
                    reason = reasons[slot]
                    st["cur_len"] += len(r_ids)
                    st["extra_toks"] += len(r_ids)
                    extra_toks_total += len(r_ids)
                    r_text = _strip_chat_controls(tok.decode(_trim_stop_ids(r_ids, stop_ids), skip_special_tokens=False))
                    clean_draft, _ = strip_post_check_footer(r_text)
                    degen = bool(is_degenerate(r_text))
                    g = grade_draft(st["task"], r_text)

                    if degen:
                        sc_r0 = sc_kr = sc_bug = 0.0
                    else:
                        sc_info = score_draft_cand_a(
                            stopper_model, stopper_cfg, extractor,
                            prompt_str=st["r1"]["prompt_str"],
                            raw_prompt=st["task"].get("prompt", ""),
                            clean_draft=clean_draft,
                            prior_context=st["prior_ctx"],
                            round_idx=t - 1,
                            family=st["task"].get("family", "other"),
                            prompt_cache=r1_feat_cache[idx]["prompt_cache"],
                            cum_hist=st["cum_hist"],
                        )
                        sc_r0 = sc_info["score_r0"]
                        sc_kr = sc_info["score_keep_r"]
                        sc_bug = sc_info["score_buggy"]
                        st["cum_hist"].append(sc_info["cur_feats"])

                    st["rounds"].append({
                        "t": t,
                        "score_r0": sc_r0,
                        "score_keep_r": sc_kr,
                        "score_buggy": sc_bug,
                        "n_gen_toks": len(r_ids),
                        "grade": g,
                        "clean_draft": clean_draft,
                    })

                    if sc_r0 >= tau_stop:
                        st["halted"] = True
                        continue
                    if degen or t >= T_max:
                        continue

                    fb = " CONTRA: re-verify\n" if reason == "check" else "\nCHECK: CONTRA: re-verify\n"
                    fb_ids = tok(fb, add_special_tokens=False)["input_ids"]
                    if st["cur_len"] + len(fb_ids) < max_len - 24:
                        st["prior_ctx"] += r_text + fb
                        st["cur_len"] += len(fb_ids)
                        next_keep.append(slot)
                        fb_chunks.append(fb_ids)

                if t < T_max and next_keep:
                    past_kv, attn_mask, next_logits, next_pos, active = _compact_kv_batch(
                        past_kv, attn_mask, next_logits, next_pos, active, next_keep
                    )
                    past_kv, attn_mask, next_logits, next_pos = _ingest_chunks_batched(
                        model, past_kv, attn_mask, next_logits, next_pos, fb_chunks, pad_id, dev
                    )
                else:
                    active = []

            del past_kv, attn_mask, next_logits
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        for st in states:
            r1 = st["r1"]
            arm_out[st["idx"]] = {
                "task_id": r1["task_id"],
                "family": r1["family"],
                "difficulty": r1["difficulty"],
                "in_stopper_val": r1["in_stopper_val"],
                "T": len(st["rounds"]),
                "halted": st["halted"],
                "total_extra_toks": st["extra_toks"],
                "rounds": st["rounds"],
            }

        done = min(bi + len(b_idxs), len(to_retry))
        dt = max(1e-3, time.time() - t0)
        print(f"[Arm-A] {done}/{len(to_retry)} retried | +{extra_toks_total} toks ({extra_toks_total/dt:.1f} tok/s) | {dt:.1f}s", flush=True)

    return [x for x in arm_out if x is not None]


# --------------------------------------------------------------------------- #
# Arm B: De-Anchored Best-of-4 (Fresh KV, K=3 extra drafts at T=0.6)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_arm_b_best_of_k(
    model,
    tok,
    htoks: dict[str, Any],
    stopper_model,
    stopper_cfg: dict[str, Any],
    extractor: HookedFeatureExtractor,
    tasks: list[dict[str, Any]],
    r1_results: list[dict[str, Any]],
    r1_feat_cache: list[dict[str, Any]],
    K: int = 4,
    r1_max: int = 384,
    r1_max_long: int = 512,
    tau_stop: float = 0.88,
    sample_temp: float = 0.60,
    rollout_bs: int = 8,
) -> list[dict[str, Any]]:
    """Generate (K-1) independent fresh-KV drafts at T=0.6 for every non-halted task & score with Candidate A."""
    model.eval()
    dev = next(model.parameters()).device
    final_ids = {htoks["final_sp"], htoks["final_raw"]}
    stop_ids = {htoks["eos"], htoks["pad"]}
    pad_id = htoks["pad"]

    arm_out: list[dict[str, Any]] = []
    jobs: list[tuple[int, int]] = []  # (task_idx, sample_k)
    for i, r1 in enumerate(r1_results):
        arm_out.append({
            "task_id": r1["task_id"],
            "family": r1["family"],
            "difficulty": r1["difficulty"],
            "in_stopper_val": r1["in_stopper_val"],
            "halted_r1": bool(r1["score_r0"] >= tau_stop),
            "total_extra_toks": 0,
            "candidates": [{
                "k": 1,
                "score_r0": r1["score_r0"],
                "n_gen_toks": r1["n_gen_toks"],
                "grade": r1["grade"],
            }],
        })
        if r1["score_r0"] < tau_stop:
            for k in range(2, K + 1):
                jobs.append((i, k))

    p_seq_cache = {
        i: tok(r1_results[i]["prompt_str"], add_special_tokens=False)["input_ids"]
        for i in {j[0] for j in jobs}
    }
    # Sort jobs by prompt length (puts identical prompts together in each batch -> near-zero padding!)
    jobs.sort(key=lambda j: (len(p_seq_cache[j[0]]), j[0], j[1]))
    print(f"[Arm-B] halted@R1={len(tasks) - len(p_seq_cache)}/{len(tasks)} | fresh-KV drafts={len(jobs)} (K={K}, T={sample_temp}, bs={rollout_bs})", flush=True)

    t0 = time.time()
    extra_toks_total = 0

    for bi in range(0, len(jobs), max(1, rollout_bs)):
        b_jobs = jobs[bi : bi + max(1, rollout_bs)]
        b_seqs = [p_seq_cache[idx] for idx, _ in b_jobs]
        caps = [r1_max_long if tasks[idx].get("subfamily") in LONG_SUBFAMILIES else r1_max for idx, _ in b_jobs]
        past_kv, attn_mask, next_logits, next_pos = _prefill_batched_chunked(
            model, b_seqs, pad_id, dev, extra_cap=max(caps) + 16
        )
        out_ids, _, _, _, _, _ = _decode_batched_loop(
            model, tok, past_kv, attn_mask, next_logits, next_pos,
            caps=caps, temp=sample_temp, eos_id=htoks["eos"], pad_id=pad_id,
            stop_on_post_ans_check=True, check_last_id=htoks["check_last"], final_ids=final_ids,
        )
        del past_kv, attn_mask, next_logits
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        for slot, (idx, k) in enumerate(b_jobs):
            r_ids = out_ids[slot]
            extra_toks_total += len(r_ids)
            arm_out[idx]["total_extra_toks"] += len(r_ids)
            r_text = _strip_chat_controls(tok.decode(_trim_stop_ids(r_ids, stop_ids), skip_special_tokens=False))
            clean_draft, _ = strip_post_check_footer(r_text)
            degen = bool(is_degenerate(r_text))
            g = grade_draft(tasks[idx], r_text)
            if degen:
                sc_r0 = 0.0
            else:
                sc_info = score_draft_cand_a(
                    stopper_model, stopper_cfg, extractor,
                    prompt_str=r1_results[idx]["prompt_str"],
                    raw_prompt=tasks[idx].get("prompt", ""),
                    clean_draft=clean_draft,
                    prior_context="",
                    round_idx=0,
                    family=tasks[idx].get("family", "other"),
                    prompt_cache=r1_feat_cache[idx]["prompt_cache"],
                    cum_hist=None,
                )
                sc_r0 = sc_info["score_r0"]
            arm_out[idx]["candidates"].append({
                "k": k,
                "score_r0": sc_r0,
                "n_gen_toks": len(r_ids),
                "grade": g,
                "clean_draft": clean_draft,
            })

        done = min(bi + len(b_jobs), len(jobs))
        if done % max(rollout_bs * 4, 32) == 0 or done == len(jobs):
            dt = max(1e-3, time.time() - t0)
            print(f"[Arm-B] {done}/{len(jobs)} drafts | +{extra_toks_total} toks ({extra_toks_total/dt:.1f} tok/s) | {dt:.1f}s", flush=True)

    # Sort each item's candidates by k=1..K so adaptive early-stop simulation is deterministic
    for item in arm_out:
        item["candidates"].sort(key=lambda c: c["k"])
    return arm_out


# --------------------------------------------------------------------------- #
# Arm C: Scoped Reverse-Check R2-R4 (`ordering` + `arithmetic`, fresh KV)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_arm_c_scoped_revcheck(
    model,
    tok,
    htoks: dict[str, Any],
    stopper_model,
    stopper_cfg: dict[str, Any],
    extractor: HookedFeatureExtractor,
    tasks: list[dict[str, Any]],
    r1_results: list[dict[str, Any]],
    r1_feat_cache: list[dict[str, Any]],
    arm_a_results: list[dict[str, Any]],
    T_max: int = 4,
    rev_max: int = 384,
    rev_max_long: int = 512,
    tau_stop: float = 0.88,
    retry_temp: float = 0.45,
    rollout_bs: int = 8,
) -> list[dict[str, Any]]:
    """Fresh-KV reverse-verification repair loop on non-halted `ordering` & `arithmetic` tasks.

    On all other 4 families (`logic`, `set`, `graph`, `disjunctive`), reuses Arm A directly.
    """
    model.eval()
    dev = next(model.parameters()).device
    final_ids = {htoks["final_sp"], htoks["final_raw"]}
    stop_ids = {htoks["eos"], htoks["pad"]}
    pad_id = htoks["pad"]

    arm_out: list[dict[str, Any]] = [json.loads(json.dumps(x)) for x in arm_a_results]
    active_idxs: list[int] = []
    prev_clean: dict[int, str] = {}

    for i, r1 in enumerate(r1_results):
        if r1["family"] in SCOPED_REV_FAMILIES and r1["score_r0"] < tau_stop and not r1["degen"] and T_max > 1:
            active_idxs.append(i)
            prev_clean[i] = r1["clean_draft"]
            arm_out[i] = {
                "task_id": r1["task_id"],
                "family": r1["family"],
                "difficulty": r1["difficulty"],
                "in_stopper_val": r1["in_stopper_val"],
                "T": 1,
                "halted": False,
                "total_extra_toks": 0,
                "rounds": [{
                    "t": 1,
                    "score_r0": r1["score_r0"],
                    "score_keep_r": r1["score_keep_r"],
                    "score_buggy": r1["score_r0"],
                    "n_gen_toks": r1["n_gen_toks"],
                    "grade": r1["grade"],
                }],
            }

    print(f"[Arm-C] scoped ordering+arithmetic retrying={len(active_idxs)} (T_max={T_max}, T={retry_temp}, bs={rollout_bs})", flush=True)
    t0 = time.time()
    extra_toks_total = 0

    for t in range(2, T_max + 1):
        if not active_idxs:
            break
        p_strs = {idx: build_reverse_check_prompt(tok, tasks[idx], prev_clean[idx]) for idx in active_idxs}
        p_seqs = {idx: tok(p_strs[idx], add_special_tokens=False)["input_ids"] for idx in active_idxs}
        ordered = sorted(active_idxs, key=lambda idx: len(p_seqs[idx]))
        next_active: list[int] = []

        for bi in range(0, len(ordered), max(1, rollout_bs)):
            b_idxs = ordered[bi : bi + max(1, rollout_bs)]
            b_seqs = [p_seqs[idx] for idx in b_idxs]
            caps = [rev_max_long if tasks[idx].get("subfamily") in LONG_SUBFAMILIES else rev_max for idx in b_idxs]
            past_kv, attn_mask, next_logits, next_pos = _prefill_batched_chunked(
                model, b_seqs, pad_id, dev, extra_cap=max(caps) + 16
            )
            out_ids, _, _, _, _, _ = _decode_batched_loop(
                model, tok, past_kv, attn_mask, next_logits, next_pos,
                caps=caps, temp=retry_temp, eos_id=htoks["eos"], pad_id=pad_id,
                stop_on_post_ans_check=True, check_last_id=htoks["check_last"], final_ids=final_ids,
            )
            del past_kv, attn_mask, next_logits
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            for slot, idx in enumerate(b_idxs):
                r_ids = out_ids[slot]
                extra_toks_total += len(r_ids)
                arm_out[idx]["total_extra_toks"] += len(r_ids)
                r_text = _strip_chat_controls(tok.decode(_trim_stop_ids(r_ids, stop_ids), skip_special_tokens=False))
                clean_draft, _ = strip_post_check_footer(r_text)
                degen = bool(is_degenerate(r_text))
                g = grade_draft(tasks[idx], r_text)
                if degen:
                    sc_r0 = 0.0
                else:
                    sc_info = score_draft_cand_a(
                        stopper_model, stopper_cfg, extractor,
                        prompt_str=p_strs[idx],
                        raw_prompt=tasks[idx].get("prompt", ""),
                        clean_draft=clean_draft,
                        prior_context="",
                        round_idx=0,
                        family=tasks[idx].get("family", "other"),
                        prompt_cache=r1_feat_cache[idx]["prompt_cache"],
                        cum_hist=None,
                    )
                    sc_r0 = sc_info["score_r0"]

                arm_out[idx]["rounds"].append({
                    "t": t,
                    "score_r0": sc_r0,
                    "score_keep_r": sc_r0,
                    "score_buggy": sc_r0,
                    "n_gen_toks": len(r_ids),
                    "grade": g,
                    "clean_draft": clean_draft,
                })
                arm_out[idx]["T"] = len(arm_out[idx]["rounds"])
                if sc_r0 >= tau_stop:
                    arm_out[idx]["halted"] = True
                elif not degen:
                    prev_clean[idx] = clean_draft
                    next_active.append(idx)

        dt = max(1e-3, time.time() - t0)
        print(f"[Arm-C] round {t} done | active_next={len(next_active)} | +{extra_toks_total} toks ({extra_toks_total/dt:.1f} tok/s) | {dt:.1f}s", flush=True)
        active_idxs = next_active

    return arm_out


# --------------------------------------------------------------------------- #
# Aggregation & Markdown Report
# --------------------------------------------------------------------------- #
def _summarize_seq_arm(items: list[dict[str, Any]], score_key: str = "score_r0") -> dict[str, Any]:
    n = max(1, len(items))
    p1_ok = lp_ok = lp_val = c2w = w2c = 0
    sum_T = 0
    sum_extra = 0
    opens_sym_r2_n = opens_sym_r2_ok = 0
    for it in items:
        rds = it["rounds"]
        g1 = rds[0]["grade"]
        best = max(rds, key=lambda r: r.get(score_key, 0.0))
        gf = best["grade"]
        c1, cf, vf = bool(g1["ans_correct"]), bool(gf["ans_correct"]), bool(gf["process_valid"])
        p1_ok += int(c1)
        lp_ok += int(cf)
        lp_val += int(vf)
        c2w += int(c1 and not cf)
        w2c += int((not c1) and cf)
        sum_T += len(rds)
        sum_extra += int(it.get("total_extra_toks", 0))
        for r in rds[1:]:
            opens_sym_r2_n += 1
            opens_sym_r2_ok += int(bool(r["grade"].get("opens_sym", False)))
    return {
        "n": len(items),
        "pass1": round(p1_ok / n, 4),
        "ans": round(lp_ok / n, 4),
        "delta_pp": round(100.0 * (lp_ok - p1_ok) / n, 2),
        "valid": round(lp_val / n, 4),
        "c_to_w": round(c2w / n, 4),
        "w_to_c": round(w2c / n, 4),
        "mean_T": round(sum_T / n, 2),
        "mean_extra_toks": round(sum_extra / n, 1),
        "r2_opens_sym": round(opens_sym_r2_ok / max(1, opens_sym_r2_n), 4) if opens_sym_r2_n else 1.0,
    }


def _summarize_arm_b(items: list[dict[str, Any]], mode: str = "full", tau_stop: float = 0.88) -> dict[str, Any]:
    """Summarize Arm B under `full` (all K), `adaptive` (early-stop >= tau_stop), `mv` (majority vote), or `oracle`."""
    n = max(1, len(items))
    p1_ok = lp_ok = lp_val = c2w = w2c = 0
    sum_T = 0
    sum_extra = 0
    for it in items:
        cands = it["candidates"]
        g1 = cands[0]["grade"]
        if mode == "adaptive":
            used = []
            chosen = None
            for c in cands:
                used.append(c)
                if c["score_r0"] >= tau_stop:
                    chosen = c
                    break
            if chosen is None:
                chosen = max(used, key=lambda c: c["score_r0"])
            sum_T += len(used)
            sum_extra += sum(int(c["n_gen_toks"]) for c in used[1:])
        elif mode == "full":
            chosen = max(cands, key=lambda c: c["score_r0"])
            sum_T += len(cands)
            sum_extra += sum(int(c["n_gen_toks"]) for c in cands[1:])
        elif mode == "mv":
            counts = collections.Counter(c["grade"]["ans_key"] for c in cands if c["grade"]["ans_key"])
            if counts:
                top_ans, _ = max(
                    counts.items(),
                    key=lambda kv: (kv[1], max(c["score_r0"] for c in cands if c["grade"]["ans_key"] == kv[0])),
                )
                matching = [c for c in cands if c["grade"]["ans_key"] == top_ans]
                chosen = max(matching, key=lambda c: c["score_r0"])
            else:
                chosen = max(cands, key=lambda c: c["score_r0"])
            sum_T += len(cands)
            sum_extra += sum(int(c["n_gen_toks"]) for c in cands[1:])
        elif mode == "oracle":
            chosen = max(cands, key=lambda c: (int(c["grade"]["ans_correct"]), int(c["grade"]["process_valid"]), c["score_r0"]))
            sum_T += len(cands)
            sum_extra += sum(int(c["n_gen_toks"]) for c in cands[1:])
        else:
            raise ValueError(mode)
        gf = chosen["grade"]
        c1, cf, vf = bool(g1["ans_correct"]), bool(gf["ans_correct"]), bool(gf["process_valid"])
        p1_ok += int(c1)
        lp_ok += int(cf)
        lp_val += int(vf)
        c2w += int(c1 and not cf)
        w2c += int((not c1) and cf)
    return {
        "n": len(items),
        "pass1": round(p1_ok / n, 4),
        "ans": round(lp_ok / n, 4),
        "delta_pp": round(100.0 * (lp_ok - p1_ok) / n, 2),
        "valid": round(lp_val / n, 4),
        "c_to_w": round(c2w / n, 4),
        "w_to_c": round(w2c / n, 4),
        "mean_T": round(sum_T / n, 2),
        "mean_extra_toks": round(sum_extra / n, 1),
    }


def build_report(
    arm_a: list[dict[str, Any]],
    arm_b: list[dict[str, Any]],
    arm_c: list[dict[str, Any]],
    tau_stop: float,
) -> tuple[dict[str, Any], str]:
    slices = [
        ("disjoint_all", lambda x: not x["in_stopper_val"]),
        ("disjoint_he", lambda x: (not x["in_stopper_val"]) and x["difficulty"] in ("hard", "extreme")),
        ("overlap_s999", lambda x: x["in_stopper_val"]),
        ("full_val", lambda x: True),
        ("scoped_disjoint_ord_arith", lambda x: (not x["in_stopper_val"]) and x["family"] in SCOPED_REV_FAMILIES),
        ("scoped_all_ord_arith", lambda x: x["family"] in SCOPED_REV_FAMILIES),
    ]
    summary: dict[str, Any] = {"tau_stop": tau_stop, "slices": {}, "per_family_disjoint": {}}
    md: list[str] = [
        "# Phase-1 Disjoint 3-Arm Inference Ablation Report",
        "",
        f"- **Stopper:** `step_tx_multimax` (Candidate A, `tau_stop={tau_stop}`)",
        "- **Fixes applied:** Current-round-only scoring (zero cross-round `MultiMax`/`min_sl` poisoning), clean `CONTRA: re-verify\\n` (no noisy `step_k` or `\\nSTEP:`), `rev_max=384/512`, `ABSTAIN` disabled.",
        "",
    ]

    for sname, pred in slices:
        sa = [x for x in arm_a if pred(x)]
        sb = [x for x in arm_b if pred(x)]
        sc = [x for x in arm_c if pred(x)]
        if not sa:
            continue
        rows = {
            "arm_a_seq_r0": _summarize_seq_arm(sa, "score_r0"),
            "arm_a_seq_keep_r": _summarize_seq_arm(sa, "score_keep_r"),
            "arm_a_seq_buggy_score": _summarize_seq_arm(sa, "score_buggy"),
            "arm_b_adaptive_bo4": _summarize_arm_b(sb, "adaptive", tau_stop),
            "arm_b_full_bo4": _summarize_arm_b(sb, "full", tau_stop),
            "arm_b_mv4": _summarize_arm_b(sb, "mv", tau_stop),
            "arm_b_oracle_pass4": _summarize_arm_b(sb, "oracle", tau_stop),
            "arm_c_scoped_revcheck": _summarize_seq_arm(sc, "score_r0"),
        }
        summary["slices"][sname] = rows
        md.append(f"## Slice: `{sname}` (`n={len(sa)}`)")
        md.append("")
        md.append("| Arm / Strategy | pass@1 | Final Ans | Δ (pp) | Valid | C→W | W→C | mean_T | Extra Toks |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rname, m in rows.items():
            md.append(
                f"| `{rname}` | {100*m['pass1']:.2f}% | **{100*m['ans']:.2f}%** | {m['delta_pp']:+.2f} | "
                f"{100*m['valid']:.2f}% | {100*m['c_to_w']:.2f}% | {100*m['w_to_c']:.2f}% | "
                f"{m['mean_T']:.2f} | {m['mean_extra_toks']:.0f} |"
            )
        md.append("")

    # Per-family breakdown on strictly disjoint rlvr_val
    fams = sorted({x["family"] for x in arm_a if not x["in_stopper_val"]})
    if fams:
        md.append("## Per-Family Breakdown (Strictly Disjoint `rlvr_val`)")
        md.append("")
        md.append("| Family | n | pass@1 | Arm A (Seq Fix) | Arm B (Adapt Bo4) | Arm B (Full Bo4) | Arm B (Oracle@4) | Arm C (RevCheck) |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for fam in fams:
            fa = [x for x in arm_a if (not x["in_stopper_val"]) and x["family"] == fam]
            fb = [x for x in arm_b if (not x["in_stopper_val"]) and x["family"] == fam]
            fc = [x for x in arm_c if (not x["in_stopper_val"]) and x["family"] == fam]
            ma = _summarize_seq_arm(fa, "score_r0")
            mba = _summarize_arm_b(fb, "adaptive", tau_stop)
            mbf = _summarize_arm_b(fb, "full", tau_stop)
            mbo = _summarize_arm_b(fb, "oracle", tau_stop)
            mc = _summarize_seq_arm(fc, "score_r0")
            summary["per_family_disjoint"][fam] = {
                "n": len(fa), "pass1": ma["pass1"], "arm_a": ma["ans"],
                "arm_b_adapt": mba["ans"], "arm_b_full": mbf["ans"],
                "arm_b_oracle": mbo["ans"], "arm_c": mc["ans"],
            }
            md.append(
                f"| `{fam}` | {len(fa)} | {100*ma['pass1']:.1f}% | "
                f"{100*ma['ans']:.1f}% ({ma['delta_pp']:+.1f}) | "
                f"{100*mba['ans']:.1f}% ({mba['delta_pp']:+.1f}) | "
                f"**{100*mbf['ans']:.1f}% ({mbf['delta_pp']:+.1f})** | "
                f"{100*mbo['ans']:.1f}% | "
                f"{100*mc['ans']:.1f}% ({mc['delta_pp']:+.1f}) |"
            )
        md.append("")

    return summary, "\n".join(md) + "\n"


# --------------------------------------------------------------------------- #
# CLI Entrypoint
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Phase-1 Disjoint 3-Arm Inference Ablation")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "native_mg_halt_local_v1", "final"))
    ap.add_argument("--tasks", default=os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"))
    ap.add_argument("--stopper-ckpt", default=os.path.join(ROOT, "stopper_lab", "outputs", "benchmark", "ckpts", "step_tx_multimax.pt"))
    ap.add_argument("--stopper-val-feat", default=os.path.join(ROOT, "stopper_lab", "outputs", "features", "val_features.pt"))
    ap.add_argument("--subset", choices=["all_val", "disjoint", "disjoint_he"], default="all_val")
    ap.add_argument("--limit", type=int, default=0, help="optional cap for quick sanity runs")
    ap.add_argument("--tmax", type=int, default=4)
    ap.add_argument("--r1-max", type=int, default=384)
    ap.add_argument("--r1-max-long", type=int, default=512)
    ap.add_argument("--rev-max", type=int, default=384)
    ap.add_argument("--rev-max-long", type=int, default=512)
    ap.add_argument("--max-len", type=int, default=1600)
    ap.add_argument("--tau-stop", type=float, default=-1.0, help="override stopper optimal_tau_stop if > 0")
    ap.add_argument("--retry-temp", type=float, default=0.45)
    ap.add_argument("--bo4-temp", type=float, default=0.60)
    ap.add_argument("--rollout-bs", type=int, default=8)
    ap.add_argument("--seq-bs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--tiny-smoke", action="store_true")
    ap.add_argument("--wait-for-stopper-lab", action="store_true", help="wait with 0 VRAM until STOPPER_REPORT.md exists and GPU < 2500 MiB")
    ap.add_argument("--poll-secs", type=int, default=60)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "phase1_ablation"))
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)

    if args.wait_for_stopper_lab and not args.tiny_smoke:
        import subprocess
        rep_marker = os.path.join(ROOT, "stopper_lab", "outputs", "STOPPER_REPORT.md")
        print(f"[phase1] Waiting quietly (0 MiB VRAM) for {rep_marker} and GPU < 2500 MiB...", flush=True)
        idle_streak = 0
        while True:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
                )
                vram = int(out.strip().splitlines()[0])
            except Exception:
                vram = 10**9
            done_rep = os.path.exists(rep_marker)
            idle_streak = (idle_streak + 1) if vram < 2500 else 0
            if (done_rep and vram < 2500) or idle_streak >= 4:
                print(f"[phase1] GPU clear ({vram} MiB, report_done={done_rep}) — starting Phase-1 ablation!", flush=True)
                break
            print(f"[phase1] still waiting (VRAM={vram} MiB, report_done={done_rep})", flush=True)
            time.sleep(args.poll_secs)

    torch.manual_seed(args.seed)

    # Identify exact Stopper Lab val_features task IDs for strict disjoint accounting
    stopper_val_ids: set[str] = set()
    if os.path.exists(args.stopper_val_feat) and not args.tiny_smoke:
        va = torch.load(args.stopper_val_feat, map_location="cpu", weights_only=False)
        stopper_val_ids = {str(r["task_id"]) for r in va.get("records", [])}
        del va

    all_tasks = load_tasks(args.tasks)
    val_tasks = [t for t in all_tasks if t.get("split") == "rlvr_val"]
    for t in val_tasks:
        t["_in_stopper_val"] = str(t.get("id")) in stopper_val_ids

    if args.subset == "disjoint":
        tasks = [t for t in val_tasks if not t["_in_stopper_val"]]
    elif args.subset == "disjoint_he":
        tasks = [t for t in val_tasks if (not t["_in_stopper_val"]) and t.get("difficulty") in ("hard", "extreme")]
    else:
        tasks = val_tasks

    if args.tiny_smoke:
        # Pick 6 tiny tasks covering all 6 families (incl. ordering & arithmetic)
        by_f: dict[str, dict] = {}
        for t in tasks:
            f = t.get("family", "other")
            if f not in by_f:
                by_f[f] = t
        tasks = list(by_f.values())[:6]
        for idx, t in enumerate(tasks):
            t["_in_stopper_val"] = (idx == 0)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
        from stopper_lab.models import build_stopper
        stopper_model = build_stopper("step_tx_multimax", d_lm=64, n_layers=4).eval()
        stopper_cfg = {"temp_scale": 1.0, "optimal_tau_stop": 0.99}  # force retries in tiny-smoke!
        args.r1_max = args.r1_max_long = args.rev_max = args.rev_max_long = 28
        args.tmax = 3
        args.rollout_bs = args.seq_bs = 2
    else:
        if args.limit > 0:
            tasks = tasks[: args.limit]
        model, tok = load_native_model(args.base_model, adapter_dir=args.adapter, lora_r=16, load_in_4bit=not args.no_4bit)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        dev = next(model.parameters()).device
        stopper_model, stopper_cfg = load_stopper_ckpt(args.stopper_ckpt, map_location=str(dev))
        stopper_model = stopper_model.to(dev).eval()

    tau_stop = args.tau_stop if args.tau_stop > 0 else max(0.50, min(0.88, float(stopper_cfg.get("optimal_tau_stop", 0.88))))
    if args.tiny_smoke:
        tau_stop = 0.99
    htoks = resolve_halting_tokens(tok)
    extractor = HookedFeatureExtractor(model, tok)

    n_disj = sum(not t["_in_stopper_val"] for t in tasks)
    n_ovlp = sum(t["_in_stopper_val"] for t in tasks)
    print(f"[phase1] tasks={len(tasks)} (disjoint={n_disj}, overlap_s999={n_ovlp}) | tau_stop={tau_stop} | T_max={args.tmax}", flush=True)

    t_all = time.time()
    r1_results, r1_feat_cache = run_shared_round1(
        model, tok, htoks, stopper_model, stopper_cfg, extractor, tasks,
        r1_max=args.r1_max, r1_max_long=args.r1_max_long, rollout_bs=args.rollout_bs,
    )
    with open(os.path.join(args.out_dir, "shared_r1.json"), "w", encoding="utf-8") as f:
        json.dump(r1_results, f, indent=2)

    arm_a = run_arm_a_fixed_seq(
        model, tok, htoks, stopper_model, stopper_cfg, extractor, tasks, r1_results, r1_feat_cache,
        T_max=args.tmax, rev_max=args.rev_max, rev_max_long=args.rev_max_long, max_len=args.max_len,
        tau_stop=tau_stop, retry_temp=args.retry_temp, batch_size=args.seq_bs,
    )
    with open(os.path.join(args.out_dir, "arm_a_fixed_seq.json"), "w", encoding="utf-8") as f:
        json.dump(arm_a, f, indent=2)

    arm_b = run_arm_b_best_of_k(
        model, tok, htoks, stopper_model, stopper_cfg, extractor, tasks, r1_results, r1_feat_cache,
        K=args.tmax, r1_max=args.r1_max, r1_max_long=args.r1_max_long,
        tau_stop=tau_stop, sample_temp=args.bo4_temp, rollout_bs=args.rollout_bs,
    )
    with open(os.path.join(args.out_dir, "arm_b_best_of_4.json"), "w", encoding="utf-8") as f:
        json.dump(arm_b, f, indent=2)

    arm_c = run_arm_c_scoped_revcheck(
        model, tok, htoks, stopper_model, stopper_cfg, extractor, tasks, r1_results, r1_feat_cache, arm_a,
        T_max=args.tmax, rev_max=args.rev_max, rev_max_long=args.rev_max_long,
        tau_stop=tau_stop, retry_temp=args.retry_temp, rollout_bs=args.rollout_bs,
    )
    with open(os.path.join(args.out_dir, "arm_c_scoped_revcheck.json"), "w", encoding="utf-8") as f:
        json.dump(arm_c, f, indent=2)

    summary, report_md = build_report(arm_a, arm_b, arm_c, tau_stop=tau_stop)
    summary["elapsed_secs"] = round(time.time() - t_all, 1)
    with open(os.path.join(args.out_dir, "phase1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    rep_path = os.path.join(args.out_dir, "PHASE1_REPORT.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"\n[phase1] DONE in {summary['elapsed_secs']:.1f}s -> {rep_path}", flush=True)
    print(report_md, flush=True)


if __name__ == "__main__":
    main()
