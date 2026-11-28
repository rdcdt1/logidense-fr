"""Live Thinker + Dedicated Inner Stopper inference loop (Zero Z3 / Blind & Hybrid).

Implements BOTH control paradigms requested in DESIGN.md:
  1. Draft-Level Stopper + Best-of-Rounds + Targeted CONTINUE:
       - Batched Round-1 greedy pre-generation (`rollout_bs=8`) shared across all
         draft-level modes so Qwen3-4B loads ONCE and Round 1 is strictly paired!
       - Stopper (H1 self-fork, Candidate A, Candidate B1, or Candidate B2 `lora_stopper`)
         scores Round 1; halts immediately on `score >= tau_stop`, else injects
         `CONTRA: recheck <suspect_step_hint>\nSTEP:` and runs revision rounds `2..T_max`.
       - On timeout, commits `argmax_t score_t` (Best-of-Rounds: kills C->W!) or
         ABSTAINs to frozen outer base (`disable_adapter()`).
  2. Pre-Answer Step-Level Continuation Gate (Candidate A / B1):
       - Intercepts right BEFORE `=> ANS:` enters the KV cache!
       - If `min_s P(step_s valid) < tau_pre_ans` -> suppresses `=> ANS:`, injects
         `CONTRA: recheck step k\nSTEP:`, keeping the thinking loop alive without
         ever anchoring the KV cache on a premature wrong answer!
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from native_symbolic import extract_round_text, score_native
from train_halting import (
    LONG_SUBFAMILIES,
    _decode_batched_loop,
    _halting_messages,
    _sample_next_token,
    _train_mode,
    decode_round_incremental,
    load_tiny_smoke_model,
    resolve_halting_tokens,
)
from train_native_rlvr import is_degenerate, load_native_model, load_tasks, prompt_string

from stopper_lab.extract_rollouts import FAMILY_TO_ID, HookedFeatureExtractor
from stopper_lab.models import (
    LoRAStopperAdapter,
    LoRAStopperHead,
    load_stopper_ckpt,
    resolve_adapter_dir,
)
from stopper_lab.step_parser import parse_round_steps, strip_post_check_footer
from stopper_lab.train_eval_stoppers import collate_stopper_batch


@torch.no_grad()
def _score_hidden_stopper_live(
    stopper_model,
    stopper_cfg: dict[str, Any],
    extractor: HookedFeatureExtractor,
    prompt_str: str,
    raw_prompt: str,
    clean_draft: str,
    prior_context: str,
    round_idx: int,
    family: str,
    prompt_cache: dict[str, Any],
    cum_hist: list[dict[str, torch.Tensor]],
) -> dict[str, Any]:
    """Score a live draft (or pre-ANS prefix) using Candidate A / B1 / MLP / MultiMax."""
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

    # Bugfix: score ONLY the current round's steps at symmetric round_idx=0 so prior
    # broken rounds never poison MultiMax / min_step_logit pooling in Best-of-Rounds.
    traj_h = cur_h
    traj_d = cur_d
    traj_t = cur_t
    traj_r = torch.zeros_like(cur_r)
    off = 0

    rec = {
        "task_id": "__live__",
        "family": family,
        "family_id": FAMILY_TO_ID.get(family, FAMILY_TO_ID["other"]),
        "round_idx": 0,
        "round_valid": 0,
        "action_label": 0,
        "n_draft_tokens": feats["n_draft_tokens"],
        "n_cur_steps": int(cur_h.size(0)),
        "cur_round_offset": off,
        "step_h": traj_h,
        "step_dyn": traj_d,
        "step_types": traj_t,
        "step_rounds": traj_r,
        "step_valid": torch.full((traj_h.size(0),), -1, dtype=torch.long),
        "win_h": feats["win_h"],
    }
    dev = next(stopper_model.parameters()).device
    batch = collate_stopper_batch([rec], {"__live__": prompt_cache["prompt_h"]}, device=dev)
    out = stopper_model(batch)
    temp_scale = float(stopper_cfg.get("temp_scale", 1.0))
    logit = float(out["stop_logit"][0].item())
    stop_prob = float(torch.sigmoid(torch.tensor(logit / max(0.1, temp_scale))).item())
    act_probs = F.softmax(out["action_logits"][0].float(), dim=-1).tolist()

    step_probs: list[float] = []
    suspect_step_idx = -1
    suspect_step_text = ""
    min_step_prob = stop_prob
    if out.get("step_logits") is not None:
        all_sp = torch.sigmoid(out["step_logits"][0]).detach().cpu().tolist()
        step_probs = all_sp[off : off + cur_h.size(0)]
        if step_probs:
            suspect_step_idx = int(min(range(len(step_probs)), key=lambda i: step_probs[i]))
            min_step_prob = float(step_probs[suspect_step_idx])
            if suspect_step_idx < len(steps):
                suspect_step_text = steps[suspect_step_idx]["text"][:48]

    return {
        "stop_prob": stop_prob,
        "stop_logit": logit,
        "min_step_prob": min_step_prob,
        "step_probs": step_probs,
        "suspect_step_idx": suspect_step_idx,
        "suspect_step_text": suspect_step_text,
        "action_probs": act_probs,
        "action": int(max(range(3), key=lambda i: act_probs[i])),
        "cur_feats": {"step_h": cur_h, "step_dyn": cur_d, "step_types": cur_t, "step_rounds": cur_r},
        "ms": round(1000.0 * (time.time() - t0), 2),
    }


@torch.no_grad()
def _decode_until_ans_or_check(
    model,
    tok,
    past_kv,
    next_logits: torch.Tensor,
    max_new: int,
    temp: float,
    eos_id: int,
    pad_id: int,
    stop_before_ans: bool = False,
) -> tuple[list[int], Any, torch.Tensor, str]:
    """Incremental KV decode stopping either before `=> ANS:` (pre-answer gate) or at post-ANS `CHECK:`."""
    dev = next_logits.device
    stop_ids = {eos_id, pad_id}
    ids: list[int] = []
    reason = "max_new"
    for _ in range(max_new):
        tid = _sample_next_token(next_logits[0], temp=temp)
        if tid in stop_ids:
            reason = "eos"
            break
        ids.append(tid)
        out = model(
            input_ids=torch.tensor([[tid]], dtype=torch.long, device=dev),
            past_key_values=past_kv,
            use_cache=True,
            logits_to_keep=1,
        )
        past_kv = out.past_key_values
        next_logits = out.logits[:, -1, :]

        piece = tok.decode([tid], skip_special_tokens=False)
        if stop_before_ans and (":" in piece or ">" in piece or "ANS" in piece):
            txt = tok.decode(ids, skip_special_tokens=False)
            if txt.rstrip().endswith("=>") or "=> ANS:" in txt or txt.rstrip().endswith("ANS:"):
                reason = "pre_ans"
                break
        if ":" in piece:
            txt = tok.decode(ids, skip_special_tokens=False)
            ans_pos = txt.rfind("ANS:")
            if ans_pos != -1 and "CHECK:" in txt[ans_pos:]:
                reason = "check"
                break
    return ids, past_kv, next_logits, reason


@torch.no_grad()
def _prefill_batched(model, seqs: list[list[int]], pad_id: int, dev: torch.device):
    """Left-padded batched prefill returning (past_kv, attn_mask, next_logits, next_pos)."""
    max_l = max(len(s) for s in seqs)
    ids, mask, pos, next_pos = [], [], [], []
    for s in seqs:
        pad_n = max_l - len(s)
        ids.append([pad_id] * pad_n + s)
        mask.append([0] * pad_n + [1] * len(s))
        pos.append([0] * pad_n + list(range(len(s))))
        next_pos.append(len(s))
    attn_mask = torch.tensor(mask, dtype=torch.long, device=dev)
    out = model(
        input_ids=torch.tensor(ids, dtype=torch.long, device=dev),
        attention_mask=attn_mask,
        position_ids=torch.tensor(pos, dtype=torch.long, device=dev),
        use_cache=True,
        logits_to_keep=1,
    )
    return out.past_key_values, attn_mask, out.logits[:, -1, :].clone(), next_pos


@torch.no_grad()
def precompute_round1_batched(
    model,
    tok,
    htoks: dict[str, Any],
    tasks: list[dict],
    r1_max: int = 384,
    r1_max_long: int = 512,
    rollout_bs: int = 8,
    logic_adapter_name: str = "default",
) -> list[dict[str, Any]]:
    """Run deterministic greedy Round-1 generation ONCE in batches (`rollout_bs=8`)
    for strictly paired comparison across all draft-level stoppers (4-6x faster!).
    """
    _train_mode(model, False)
    if hasattr(model, "set_adapter") and logic_adapter_name in getattr(model, "peft_config", {}):
        model.set_adapter(logic_adapter_name)

    dev = next(model.parameters()).device
    final_ids = {htoks["final_sp"], htoks["final_raw"]}
    cached: list[dict[str, Any]] = []

    for bi in range(0, len(tasks), max(1, rollout_bs)):
        bt = tasks[bi : bi + max(1, rollout_bs)]
        p_strs = [prompt_string(tok, _halting_messages(t)) for t in bt]
        p_seqs = [tok(ps, add_special_tokens=False)["input_ids"] for ps in p_strs]
        caps = [r1_max_long if t.get("subfamily") in LONG_SUBFAMILIES else r1_max for t in bt]

        past_kv, attn_mask, next_logits, next_pos = _prefill_batched(model, p_seqs, htoks["pad"], dev)
        out_ids, reasons, _, _, next_logits, _ = _decode_batched_loop(
            model, tok, past_kv, attn_mask, next_logits, next_pos,
            caps=caps, temp=0.0, eos_id=htoks["eos"], pad_id=htoks["pad"],
            stop_on_post_ans_check=True, check_last_id=htoks["check_last"], final_ids=final_ids,
        )
        for j, t in enumerate(bt):
            r1_txt = tok.decode(out_ids[j], skip_special_tokens=False)
            lt = float(next_logits[j, htoks["true_sp"]].float().item())
            lc = float(next_logits[j, htoks["contra_0"]].float().item())
            q1 = float(torch.sigmoid(torch.tensor(lt - lc)).item())
            cached.append({
                "prompt_str": p_strs[j],
                "r1_text": r1_txt,
                "r1_reason": reasons[j],
                "h1_q1": q1,
            })
        del past_kv, attn_mask, next_logits
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return cached


@torch.no_grad()
def run_stopper_guided_episode(
    model,
    tok,
    htoks: dict[str, Any],
    extractor: HookedFeatureExtractor,
    task: dict[str, Any],
    stopper_kind: str,
    stopper_obj: Any,
    stopper_cfg: dict[str, Any] | None = None,
    T_max: int = 4,
    r1_max: int = 384,
    r1_max_long: int = 512,
    rev_max: int = 384,
    tau_stop: float = 0.65,
    tau_pre_ans: float = 0.35,
    tau_abstain: float = -1.0,
    enable_pre_ans_gate: bool = False,
    retry_temp: float = 0.45,
    logic_adapter_name: str = "default",
    precomputed_r1: dict[str, Any] | None = None,
    prompt_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one complete blind (zero-Z3) episode controlled by a dedicated inner Stopper."""
    _train_mode(model, False)
    if hasattr(model, "set_adapter") and logic_adapter_name in getattr(model, "peft_config", {}):
        model.set_adapter(logic_adapter_name)

    dev = next(model.parameters()).device
    p_str = precomputed_r1["prompt_str"] if precomputed_r1 else prompt_string(tok, _halting_messages(task))
    raw_prompt = task.get("prompt", "")
    fam = task.get("family", "other")
    is_long = task.get("subfamily") in LONG_SUBFAMILIES
    if stopper_kind == "hidden" and prompt_cache is None:
        prompt_cache = extractor.extract_prompt_features(p_str, raw_prompt)

    past_kv = None
    next_logits = None

    rounds: list[str] = []
    scores: list[float] = []
    check_ms: list[float] = []
    cum_hist: list[dict[str, torch.Tensor]] = []
    prior_ctx = ""
    pre_ans_interventions = 0
    halted = False
    abstained = False

    def _ensure_kv_for_prefix(prefix_text: str):
        nonlocal past_kv, next_logits
        ids = tok(prefix_text, add_special_tokens=False)["input_ids"]
        out = model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=True, logits_to_keep=1)
        past_kv = out.past_key_values
        next_logits = out.logits[:, -1, :]

    for t in range(1, T_max + 1):
        cap = (r1_max_long if is_long else r1_max) if t == 1 else rev_max
        temp = 0.0 if t == 1 else retry_temp

        # Fast path: reuse batched greedy Round 1 for draft-level stoppers!
        if t == 1 and precomputed_r1 is not None and not enable_pre_ans_gate:
            r_text = precomputed_r1["r1_text"]
            stop_reason = precomputed_r1["r1_reason"]
            r1_q_override = precomputed_r1["h1_q1"]
        else:
            r1_q_override = None
            if past_kv is None:
                _ensure_kv_for_prefix(p_str + prior_ctx)

            if enable_pre_ans_gate and stopper_kind == "hidden" and t < T_max:
                r_ids, past_kv, next_logits, stop_reason = _decode_until_ans_or_check(
                    model, tok, past_kv, next_logits, max_new=cap, temp=temp,
                    eos_id=htoks["eos"], pad_id=htoks["pad"], stop_before_ans=True,
                )
                r_partial = tok.decode(r_ids, skip_special_tokens=False)
                if stop_reason == "pre_ans":
                    pre_txt = r_partial.rsplit("=>", 1)[0].rstrip() if "=>" in r_partial else r_partial.rstrip()
                    if pre_txt:
                        pre_res = _score_hidden_stopper_live(
                            stopper_obj, stopper_cfg or {}, extractor, p_str, raw_prompt,
                            pre_txt, prior_ctx, t - 1, fam, prompt_cache, cum_hist,
                        )
                        check_ms.append(pre_res["ms"])
                        if pre_res["min_step_prob"] < tau_pre_ans:
                            pre_ans_interventions += 1
                            hint = f"step_{pre_res['suspect_step_idx'] + 1}" if pre_res["suspect_step_idx"] >= 0 else "recheck"
                            cont_str = f"\nCHECK: CONTRA: {hint}\nSTEP:"
                            cont_ids = tok(cont_str, add_special_tokens=False)["input_ids"]
                            out = model(
                                input_ids=torch.tensor([cont_ids], dtype=torch.long, device=dev),
                                past_key_values=past_kv, use_cache=True, logits_to_keep=1,
                            )
                            past_kv, next_logits = out.past_key_values, out.logits[:, -1, :]
                            rounds.append(r_partial + cont_str)
                            scores.append(pre_res["stop_prob"] * 0.5)
                            cum_hist.append(pre_res["cur_feats"])
                            prior_ctx += r_partial + cont_str
                            continue
                    tail_ids, past_kv, next_logits, stop_reason = _decode_until_ans_or_check(
                        model, tok, past_kv, next_logits, max_new=48, temp=0.0,
                        eos_id=htoks["eos"], pad_id=htoks["pad"], stop_before_ans=False,
                    )
                    r_ids = r_ids + tail_ids
                r_text = tok.decode(r_ids, skip_special_tokens=False)
            else:
                r_ids, past_kv, next_logits, stop_reason = decode_round_incremental(
                    model, tok, past_kv, next_logits, max_new=cap, temp=temp,
                    stop_on_post_ans_check=True, eos_id=htoks["eos"], pad_id=htoks["pad"],
                    check_last_id=htoks["check_last"],
                    final_ids={htoks["final_sp"], htoks["final_raw"]},
                )
                r_text = tok.decode(r_ids, skip_special_tokens=False)

        clean_draft, _ = strip_post_check_footer(r_text)

        if is_degenerate(r_text):
            rounds.append(r_text)
            scores.append(0.0)
            break

        # Score draft with chosen Stopper
        suspect_hint = "recheck"
        if stopper_kind == "h1_self_fork":
            if r1_q_override is not None:
                sc = float(r1_q_override)
            else:
                lt = float(next_logits[0, htoks["true_sp"]].float().item())
                lc = float(next_logits[0, htoks["contra_0"]].float().item())
                sc = float(torch.sigmoid(torch.tensor(lt - lc)).item())
            check_ms.append(0.0)
        elif stopper_kind == "hidden":
            res = _score_hidden_stopper_live(
                stopper_obj, stopper_cfg or {}, extractor, p_str, raw_prompt,
                clean_draft, prior_ctx, t - 1, fam, prompt_cache, cum_hist,
            )
            sc = res["stop_prob"]
            check_ms.append(res["ms"])
            cum_hist.append(res["cur_feats"])
            if res["suspect_step_idx"] >= 0:
                suspect_hint = f"step_{res['suspect_step_idx'] + 1}"
        elif stopper_kind == "lora_stopper":
            assert isinstance(stopper_obj, LoRAStopperAdapter)
            ts = time.time()
            res = stopper_obj.score_draft(raw_prompt, clean_draft, restore_adapter=logic_adapter_name)
            sc = res["stop_prob"]
            check_ms.append(round(1000.0 * (time.time() - ts), 2))
        else:
            raise ValueError(f"Unknown stopper_kind: {stopper_kind!r}")

        rounds.append(r_text)
        scores.append(sc)

        if sc >= tau_stop:
            halted = True
            break

        if t < T_max:
            fb = " CONTRA: re-verify\n" if stop_reason == "check" else "\nCHECK: CONTRA: re-verify\n"
            prior_ctx += r_text + fb
            if past_kv is not None:
                fb_ids = tok(fb, add_special_tokens=False)["input_ids"]
                out = model(
                    input_ids=torch.tensor([fb_ids], dtype=torch.long, device=dev),
                    past_key_values=past_kv, use_cache=True, logits_to_keep=1,
                )
                past_kv, next_logits = out.past_key_values, out.logits[:, -1, :]
        else:
            prior_ctx += r_text

    # Monotonic Best-of-Rounds Selection: never let a worse round overwrite a better one!
    best_idx = int(max(range(len(scores)), key=lambda i: scores[i])) if scores else 0
    best_round = rounds[best_idx] if rounds else ""
    best_score = scores[best_idx] if scores else 0.0

    # Optional ABSTAIN fallback to frozen outer base if even the best round looks hopeless
    if (not halted) and best_score < tau_abstain and hasattr(model, "disable_adapter"):
        abstained = True
        with model.disable_adapter():
            bp = prompt_string(tok, [{"role": "user", "content": raw_prompt}])
            b_ids = tok(bp, return_tensors="pt").to(dev)
            b_out = model.generate(
                **b_ids, max_new_tokens=min(r1_max, 256), do_sample=False, pad_token_id=htoks["pad"]
            )
            best_round = tok.decode(b_out[0][b_ids["input_ids"].shape[1] :], skip_special_tokens=False)

    r1_text = rounds[0] if rounds else ""
    if fam in ("logic", "arithmetic", "set", "graph", "ordering", "disjunctive"):
        d1 = score_native(raw_prompt, extract_round_text(r1_text), task)
        df = score_native(raw_prompt, extract_round_text(best_round), task)
        c1, cf = bool(d1["ans_correct"]), bool(df["ans_correct"])
        vf = bool(cf and df["process_score"] >= 0.85 and df["hallucination_penalty"] == 0.0)
    else:
        from eval.score import score_item
        c1 = bool(score_item(task, r1_text))
        cf = bool(score_item(task, best_round))
        vf = cf

    return {
        "task_id": task.get("id"),
        "family": fam,
        "T": len(rounds),
        "best_round_idx": best_idx,
        "best_score": round(best_score, 4),
        "halted": halted,
        "abstained": abstained,
        "pre_ans_interventions": pre_ans_interventions,
        "pass1_correct": c1,
        "loop_correct": cf,
        "loop_valid": vf,
        "c_to_w": bool(c1 and not cf),
        "w_to_c": bool((not c1) and cf),
        "avg_check_ms": round(sum(check_ms) / max(1, len(check_ms)), 2),
        "round_scores": [round(s, 4) for s in scores],
    }


def evaluate_live_stopper_suite(
    model,
    tok,
    tasks: list[dict],
    stopper_kind: str,
    stopper_obj: Any,
    stopper_cfg: dict[str, Any] | None = None,
    T_max: int = 4,
    tau_stop: float = 0.65,
    enable_pre_ans_gate: bool = False,
    tiny_smoke: bool = False,
    precomputed_r1_list: list[dict[str, Any]] | None = None,
    prompt_cache_list: list[dict[str, Any]] | None = None,
    extractor: HookedFeatureExtractor | None = None,
) -> dict[str, Any]:
    htoks = resolve_halting_tokens(tok)
    extractor = extractor or HookedFeatureExtractor(model, tok)
    r1_max = 28 if tiny_smoke else 384
    r1_max_long = 28 if tiny_smoke else 512
    rev_max = 18 if tiny_smoke else 384

    items = []
    t0 = time.time()
    for i, t in enumerate(tasks):
        res = run_stopper_guided_episode(
            model, tok, htoks, extractor, t,
            stopper_kind=stopper_kind,
            stopper_obj=stopper_obj,
            stopper_cfg=stopper_cfg,
            T_max=T_max,
            r1_max=r1_max,
            r1_max_long=r1_max_long,
            rev_max=rev_max,
            tau_stop=tau_stop,
            enable_pre_ans_gate=enable_pre_ans_gate,
            precomputed_r1=precomputed_r1_list[i] if precomputed_r1_list else None,
            prompt_cache=prompt_cache_list[i] if prompt_cache_list else None,
        )
        items.append(res)

    n = max(1, len(items))
    return {
        "n": len(items),
        "pass1": round(sum(x["pass1_correct"] for x in items) / n, 4),
        "loop_ans": round(sum(x["loop_correct"] for x in items) / n, 4),
        "loop_valid": round(sum(x["loop_valid"] for x in items) / n, 4),
        "delta_pp": round(100.0 * (sum(x["loop_correct"] for x in items) - sum(x["pass1_correct"] for x in items)) / n, 2),
        "c_to_w": round(sum(x["c_to_w"] for x in items) / n, 4),
        "w_to_c": round(sum(x["w_to_c"] for x in items) / n, 4),
        "mean_T": round(sum(x["T"] for x in items) / n, 2),
        "pre_ans_interventions": sum(x["pre_ans_interventions"] for x in items),
        "abstain_rate": round(sum(x["abstained"] for x in items) / n, 4),
        "avg_check_ms": round(sum(x["avg_check_ms"] for x in items) / n, 2),
        "secs": round(time.time() - t0, 1),
        "items": items,
    }


def main():
    ap = argparse.ArgumentParser(description="Single-load multi-mode live blind loop benchmark")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "native_mg_halt_local_v1", "final"))
    ap.add_argument("--tasks", default=os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"))
    ap.add_argument("--ckpt-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "benchmark", "ckpts"))
    ap.add_argument(
        "--modes",
        default="h1_self_fork,cand_a_step_tx,cand_a_pre_ans,cand_b1_kv_xattn,cand_b2_lora_stopper",
        help="comma-separated list of modes to evaluate in a single backbone load",
    )
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--n-pre-ans", type=int, default=30, help="items for token-level pre-ANS gate mode")
    ap.add_argument("--tmax", type=int, default=4)
    ap.add_argument("--rollout-bs", type=int, default=8)
    ap.add_argument("--tau-stop", type=float, default=0.65)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--tiny-smoke", action="store_true")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "live"))
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.makedirs(args.out_dir, exist_ok=True)
    all_tasks = load_tasks(args.tasks)
    val_he = [t for t in all_tasks if t["split"] == "rlvr_val" and t.get("difficulty") in ("hard", "extreme")]
    val = random.Random(999).sample(val_he, min(args.n, len(val_he)))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
        r1_max = r1_max_long = 28
        args.rollout_bs = min(args.rollout_bs, 2)
    else:
        model, tok = load_native_model(args.base_model, adapter_dir=args.adapter, lora_r=16, load_in_4bit=not args.no_4bit)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        r1_max, r1_max_long = 384, 512

    dev = next(model.parameters()).device
    htoks = resolve_halting_tokens(tok)
    extractor = HookedFeatureExtractor(model, tok)

    # Precompute batched greedy Round 1 + prompt caches ONCE across all draft-level modes!
    t_r1 = time.time()
    pre_r1 = precompute_round1_batched(
        model, tok, htoks, val, r1_max=r1_max, r1_max_long=r1_max_long, rollout_bs=args.rollout_bs
    )
    prompt_caches = [
        extractor.extract_prompt_features(pre_r1[i]["prompt_str"], val[i]["prompt"])
        for i in range(len(val))
    ]
    print(f"[live] precomputed batched Round 1 ({len(val)} tasks) + prompt caches in {time.time() - t_r1:.1f}s", flush=True)

    # Load dedicated `lora_stopper` adapter ONCE alongside `"default"` Thinker if requested
    lora_stopper_obj = None
    if "cand_b2_lora_stopper" in modes:
        ldir = os.path.join(args.ckpt_dir, "lora_stopper")
        peft_dir = resolve_adapter_dir(ldir, adapter_name="stopper")
        model.load_adapter(peft_dir, adapter_name="stopper")
        blob = torch.load(os.path.join(ldir, "stopper_head.pt"), map_location=str(dev), weights_only=False)
        head = LoRAStopperHead(d_lm=int(blob["d_lm"])).to(dev)
        head.load_state_dict(blob["state_dict"])
        head.eval()
        lora_stopper_obj = LoRAStopperAdapter(
            model, tok, head, adapter_name="stopper",
            max_len=int(blob.get("max_len", 1280)),
            temp_scale=float(blob.get("temp_scale", 1.0)),
            optimal_tau_stop=float(blob.get("optimal_tau_stop", args.tau_stop)),
        )
        model.set_adapter("default")

    def _eff_tau(cfg_tau: float | None) -> float:
        if cfg_tau is None:
            return args.tau_stop
        return max(0.50, min(0.88, float(cfg_tau)))

    all_summaries: dict[str, Any] = {}
    for label in modes:
        if label == "h1_self_fork":
            s = evaluate_live_stopper_suite(
                model, tok, val, stopper_kind="h1_self_fork", stopper_obj=None,
                T_max=args.tmax, tau_stop=args.tau_stop, tiny_smoke=args.tiny_smoke,
                precomputed_r1_list=pre_r1, extractor=extractor,
            )
        elif label == "cand_a_step_tx":
            m, cfg = load_stopper_ckpt(os.path.join(args.ckpt_dir, "step_tx_multimax.pt"), map_location=str(dev))
            m = m.to(dev).eval()
            s = evaluate_live_stopper_suite(
                model, tok, val, stopper_kind="hidden", stopper_obj=m, stopper_cfg=cfg,
                T_max=args.tmax, tau_stop=_eff_tau(cfg.get("optimal_tau_stop")), tiny_smoke=args.tiny_smoke,
                precomputed_r1_list=pre_r1, prompt_cache_list=prompt_caches, extractor=extractor,
            )
        elif label == "cand_a_pre_ans":
            m, cfg = load_stopper_ckpt(os.path.join(args.ckpt_dir, "step_tx_multimax.pt"), map_location=str(dev))
            m = m.to(dev).eval()
            k_pre = min(len(val), args.n_pre_ans)
            s = evaluate_live_stopper_suite(
                model, tok, val[:k_pre], stopper_kind="hidden", stopper_obj=m, stopper_cfg=cfg,
                T_max=args.tmax, tau_stop=_eff_tau(cfg.get("optimal_tau_stop")), enable_pre_ans_gate=True,
                tiny_smoke=args.tiny_smoke, precomputed_r1_list=None,
                prompt_cache_list=prompt_caches[:k_pre], extractor=extractor,
            )
        elif label == "cand_b1_kv_xattn":
            m, cfg = load_stopper_ckpt(os.path.join(args.ckpt_dir, "kv_cross_attn.pt"), map_location=str(dev))
            m = m.to(dev).eval()
            s = evaluate_live_stopper_suite(
                model, tok, val, stopper_kind="hidden", stopper_obj=m, stopper_cfg=cfg,
                T_max=args.tmax, tau_stop=_eff_tau(cfg.get("optimal_tau_stop")), tiny_smoke=args.tiny_smoke,
                precomputed_r1_list=pre_r1, prompt_cache_list=prompt_caches, extractor=extractor,
            )
        elif label == "cand_b2_lora_stopper":
            assert lora_stopper_obj is not None
            s = evaluate_live_stopper_suite(
                model, tok, val, stopper_kind="lora_stopper", stopper_obj=lora_stopper_obj,
                T_max=args.tmax, tau_stop=_eff_tau(lora_stopper_obj.optimal_tau_stop), tiny_smoke=args.tiny_smoke,
                precomputed_r1_list=pre_r1, extractor=extractor,
            )
        else:
            raise ValueError(f"Unknown live mode: {label!r}")

        out_path = os.path.join(args.out_dir, f"{label}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2)
        brief = {k: v for k, v in s.items() if k != "items"}
        all_summaries[label] = brief
        print(f"[live:{label}] {json.dumps(brief)}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(os.path.join(args.out_dir, "all_live_summary.json"), "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)


if __name__ == "__main__":
    main()
