"""Overnight Stage N-6 (`eval_track_b4b_think_pingpong.py`):
`4,096t` Concise `<think>` Compression Tight-KL RLVR (`KL <= 0.003`)
+ Live Trained Hybrid Ping-Pong Reverse Loop (`L23 -> L15`, `T=2`, `0.95 MB` BF16) on `Qwen3.5-4B` (`< 4.0 GB` VRAM)!

Scientific Motivation (Law #22b + Reverse-Loop Reasoning):
  - Earlier tonight we confirmed Law #22b: `enable_thinking=True` at `2,048t` truncated `39/40` math traces
    inside `<think>` (`1/40` pass), because `Qwen3.5-4B`'s native `<think>` traces need `2,500-4,096t`
    to close `</think>` and emit `\\boxed{...}`.
  - Stage N-6 directly attacks TWO unsolved intelligence levers on `Qwen3.5-4B` (`< 4.0 GB` VRAM):
      1. **Part 6a — `4,096t` Concise `<think>` Compression Tight-KL RLVR (`KL <= 0.003`):**
         - Collect `K=3` sampled `enable_thinking=True` rollouts at `max_new=4,096t` (`temp=0.6, top_p=0.95,
           presence_penalty=1.0`, `bs=4` CUDAGraph) on `32` strictly Lockbox-disjoint `v7`/`v8` math/physics tasks.
         - Build strictly on-policy `(y_win, y_lose)` pairs where `y_win` is verified-correct, closed `</think>`,
           and concise (`len_win < 3,200t`), and `y_lose` is wrong, truncated at `4,096t`, unclosed `</think>`,
           or `> 1.25x` longer!
         - Train upper-stack LoRA (`rank=8`, layers `20..31`, `KLGuard(kl_cap=0.003)`) via `ChunkedSimPOKLLoss`
           from `qwen35_onpolicy_rlvr_pingpong.py`, saving `adapters/qwen35_think_concise_rlvr_b4b.pt`.
         - Evaluate **Paired Sealed Lockbox V2 (`enable_thinking=True @ 4,096t`)**: `math_l5 (n=30)` +
           `AIME 24/25 (n=20)` — measuring accuracy, truncation rate, `</think>` closure rate, mean `<think>`
           token length, exact McNemar `p`, and `verified_mean_kl <= 0.003`.
      2. **Part 6b — Live Trained Hybrid Ping-Pong Reverse Bridge (`Qwen35HybridPingPong`, `L23 -> L15`, `T=2`):**
         - Reuses `Qwen35HybridPingPong` (`ReverseResidualBridge`, `0.95 MB` BF16) on frozen `Qwen3.5-4B`
           (Part 6a LoRAs disabled so Part 6b cleanly isolates `T=2` Ping-Pong vs `T=1` Base!).
         - Trains ONLY the `0.95 MB` `ReverseResidualBridge` on verified on-policy `Qwen3.5-4B` winning solutions
           via exact 64-token chunked `lm_head` CE + Reverse-KL anchor (`KL <= 0.005`), saving
           `adapters/qwen35_hybrid_pingpong_trained_b4b.pt`.
         - Evaluates **Paired `T=1` Base vs `T=2` Hybrid Ping-Pong** on Sealed Lockbox V2
           `math_l5 (n=30 @ 2,048t)` + `olympiad_physics (n=20 @ 2,048t)`.

Checkpointed JSON (`results/intelligence/qwen35_track_b4b_think_pingpong.json`) after EVERY sub-stage:
  `part6a_rollouts` -> `part6a_train` -> `part6a_eval` -> `part6b_pingpong_train` -> `part6b_pingpong_eval` -> `summary`.

Usage:
  # 100% CPU-only smoke test (0 GPU touch):
  CUDA_VISIBLE_DEVICES='' python -u eval_track_b4b_think_pingpong.py --cpu-smoke

  # Live GPU run on RTX 4070:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python -u eval_track_b4b_think_pingpong.py \\
      --out results/intelligence/qwen35_track_b4b_think_pingpong.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
for p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from qwen35_onpolicy_rlvr_pingpong import (
    ChunkedSimPOKLLoss,
    HybridPingPongConfig,
    KLGuard,
    Qwen35HybridPingPong,
    UpperLoRALinear,
    _lm_head_logits_fp32,
    attach_upper_loras,
    forward_upper_h_norm,
    lora_param_stats,
    measure_exact_chunked_kl,
    save_upper_loras,
    set_loras_active,
)

LOCKBOX_JSONL = os.path.join(ROOT, "data", "lockbox_v2_77777.jsonl")
LOCKBOX_MANIFEST = os.path.join(ROOT, "data", "lockbox_v2_77777_manifest.json")


# =============================================================================
# Shared Utilities & Lockbox / Disjoint Task Loaders
# =============================================================================

def _qwen35_device(model: Any) -> torch.device:
    for b in model.model.layers[0].buffers():
        return b.device
    return next(model.model.layers[0].parameters()).device


def _norm_prefix(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())[:160]


def _save_merged(path: str, key: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    obj: dict[str, Any] = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except Exception:
            obj = {}
    obj[key] = payload
    obj["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _load_lockbox_v2() -> dict[str, list[dict[str, Any]]]:
    return load_sealed_lockbox_v2(jsonl_path=LOCKBOX_JSONL, manifest_path=LOCKBOX_MANIFEST)


def _strip_think_for_grading(text: str) -> str:
    """Extract post-</think> answer segment when closed; otherwise fall back to full text."""
    if "</think>" in text:
        after = text.split("</think>")[-1].strip()
        if after:
            return after
    return text


def _measure_think_metrics(tok: Any, text: str, n_tokens: int, max_new: int) -> dict[str, Any]:
    """Measure `</think>` closure, truncation, and `<think>` token length cleanly."""
    closed = "</think>" in text
    trunc = int(n_tokens) >= int(max_new) - 8
    if closed:
        think_part = text.split("</think>", 1)[0]
        if "<think>" in think_part:
            think_part = think_part.split("<think>", 1)[-1]
        think_toks = len(tok.encode(think_part, add_special_tokens=False)) if tok is not None else len(think_part.split())
    else:
        think_toks = int(n_tokens)
    return {
        "closed_think": bool(closed),
        "truncated": bool(trunc),
        "think_toks": int(think_toks),
        "total_toks": int(n_tokens),
    }


def _grade_v7_v8_think_aware(it: dict[str, Any], text: str) -> bool:
    """Grade v7/v8 math/physics output cleanly whether `<think>...</think>` is present or not."""
    from train_eval_onpolicy_reflector_a2b import _grade_v7_v8_task

    post = _strip_think_for_grading(text)
    if _grade_v7_v8_task(it, post):
        return True
    if post != text:
        return _grade_v7_v8_task(it, text)
    return False


def _grade_suite_think_aware(it: dict[str, Any], suite: str, text: str) -> tuple[bool, str]:
    """Grade Lockbox V2 `math_l5` / `aime_24_25` / `olympiad_physics` cleanly with `<think>` stripping."""
    post = _strip_think_for_grading(text)
    if suite in ("math_l5", "aime_24_25"):
        from eval_qwen35_sampling_breakthrough_i14 import _grade_robust

        ok, ans = _grade_robust(it, suite, post)
        if ok or post == text:
            return ok, ans
        return _grade_robust(it, suite, text)
    ok, ans = grade_item_v2(it, suite, post)
    if ok or post == text:
        return ok, str(ans)
    ok2, ans2 = grade_item_v2(it, suite, text)
    return ok2, str(ans2)


def _load_disjoint_math_tasks(*, n_math: int = 32, seed: int = 20266) -> list[dict[str, Any]]:
    """Load strictly Lockbox-V2-disjoint `v7`/`v8` competition math/physics tasks."""
    lb_ids: set[str] = set()
    lb_prefs: set[str] = set()
    for items in _load_lockbox_v2().values():
        for it in items:
            lb_ids.add(str(it.get("id", "")))
            lb_prefs.add(_norm_prefix(it.get("question", it.get("prompt", ""))))

    pool: list[dict[str, Any]] = []
    seen_prefs: set[str] = set()
    for fn in ("data/v8_olympiad_math_physics_tasks.jsonl", "data/v7_math_physics_tasks.jsonl"):
        p = os.path.join(ROOT, fn)
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                iid = str(r.get("id", ""))
                q = str(r.get("prompt", r.get("question", ""))).strip()
                g = str(r.get("gold", r.get("answer", ""))).strip()
                pref = _norm_prefix(q)
                if not q or not g or iid in lb_ids or pref in lb_prefs or pref in seen_prefs:
                    continue
                seen_prefs.add(pref)
                pool.append({"id": iid, "domain": "math_think_4k", "question": q, "gold": g, "source": fn})

    rng = random.Random(int(seed))
    rng.shuffle(pool)
    return pool[: int(n_math)]


# =============================================================================
# Part 6a: `4,096t` Concise `<think>` Compression Pair Builder & Tight-KL RLVR
# =============================================================================

def build_think_compression_pairs(
    task_rollouts: list[dict[str, Any]],
    *,
    max_budget: int = 4096,
    max_win_tokens: int = 3200,
    min_longer_ratio: float = 1.25,
    min_len_gap: int = 64,
) -> list[dict[str, Any]]:
    """Build strictly on-policy `(y_win, y_lose)` `<think>` compression preference pairs from `K` rollouts.

    Requirements:
      - `y_win` MUST be verified-correct, closed `</think>`, non-truncated, AND concise (`len_win < max_win_tokens`).
      - `y_lose` is either:
          (a) wrong, truncated at `max_budget`, or failed to close `</think>` (`verified_concise_vs_fail_or_trunc`), OR
          (b) verified-correct AND `len_lose > min_longer_ratio * len_win` (`concise_think_compression`).
    """
    if len(task_rollouts) < 2:
        return []

    wins = sorted(
        [
            r for r in task_rollouts
            if bool(r["correct"])
            and bool(r.get("closed_think", False))
            and not bool(r.get("truncated", False))
            and int(r["n_tokens"]) < int(max_win_tokens)
        ],
        key=lambda r: int(r["n_tokens"]),
    )
    if not wins:
        return []

    fails = sorted(
        [
            r for r in task_rollouts
            if (not bool(r["correct"]))
            or bool(r.get("truncated", False))
            or (not bool(r.get("closed_think", False)))
        ],
        key=lambda r: (
            -int(bool(r.get("truncated", False))),
            -int(not bool(r.get("closed_think", False))),
            -int(r["n_tokens"]),
        ),
    )

    pairs: list[dict[str, Any]] = []
    r_win = wins[0]
    lw = int(r_win["n_tokens"])

    # 1. Strongest RLVR signal: concise closed-`<think>` winner vs wrong/truncated/unclosed loser
    if fails:
        r_lose = fails[0]
        ll = int(r_lose["n_tokens"])
        bonus = 1.35 if bool(r_lose.get("truncated", False)) or (not bool(r_lose.get("closed_think", False))) else 1.15
        pairs.append({
            "win": r_win,
            "lose": r_lose,
            "pair_type": "verified_concise_vs_fail_or_trunc",
            "pair_weight": round(bonus, 4),
            "len_win": lw,
            "len_lose": ll,
        })

    # 2. Pure concise `<think>` compression: pair shortest concise winner vs any >1.25x longer correct rollout
    longer_correct = sorted(
        [
            r for r in task_rollouts
            if r is not r_win
            and bool(r["correct"])
            and int(r["n_tokens"]) >= max(lw + int(min_len_gap), int(math.ceil(float(min_longer_ratio) * lw)))
        ],
        key=lambda r: -int(r["n_tokens"]),
    )
    if longer_correct:
        r_long = longer_correct[0]
        ll = int(r_long["n_tokens"])
        ratio = ll / max(1, lw)
        weight = round(max(0.7, min(1.4, 0.5 + 0.5 * (ratio - 1.0))), 4)
        pairs.append({
            "win": r_win,
            "lose": r_long,
            "pair_type": "concise_think_compression",
            "pair_weight": weight,
            "len_win": lw,
            "len_lose": ll,
        })

    return pairs


def _think_prompt_for_task(tok: Any, question: str, suite: str = "math") -> str:
    if suite == "aime_24_25":
        sys_msg = (
            "You are an expert AIME competition mathematician. Think concisely inside <think>...</think>, "
            "close </think> promptly once you verify the solution, and put your exact integer answer (0 to 999) in \\boxed{...}."
        )
    else:
        sys_msg = (
            "You are an expert competition mathematician. Think concisely inside <think>...</think>, "
            "close </think> promptly once you verify the solution, and put your exact final answer in \\boxed{...}."
        )
    return _format_chat(
        tok,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": str(question)}],
        disable_thinking=False,
    )


@torch.no_grad()
def _batch_gen_cudagraph_with_fallback(
    model: Any,
    tok: Any,
    prompts: list[str],
    *,
    max_new: int,
    bs: int,
    eos_list: list[int],
    label: str,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 1.0,
    seed: int = 42,
    stop_on_boxed_repeat: int = 2,
) -> list[tuple[str, int, bool]]:
    """Run CUDAGraph `_batch_gen_flex` (works with LoRA ON & OFF!) with automatic eager fallback if needed."""
    from eval_qwen35_sampling_breakthrough_i14 import _batch_gen_flex

    try:
        return _batch_gen_flex(
            model,
            tok,
            prompts,
            max_new=int(max_new),
            bs=int(bs),
            eos_list=eos_list,
            label=label,
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            presence_penalty=float(presence_penalty),
            seed=int(seed),
            stop_on_boxed_repeat=int(stop_on_boxed_repeat),
        )
    except Exception as exc:
        print(f"  [WARN] CUDAGraph gen fallback to eager for {label}: {exc}", flush=True)
        dev = _qwen35_device(model)
        tok.padding_side = "left"
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out_map: dict[int, tuple[str, int, bool]] = {}
        for bi, s0 in enumerate(range(0, len(order), max(1, int(bs)))):
            idxs = order[s0 : s0 + max(1, int(bs))]
            enc = tok([prompts[i] for i in idxs], return_tensors="pt", padding=True, add_special_tokens=False)
            inp = enc["input_ids"].to(dev)
            amask = enc["attention_mask"].to(dev)
            in_len = int(inp.shape[1])
            torch.manual_seed(int(seed) + bi * 1009)
            gen_kw: dict[str, Any] = {
                "max_new_tokens": int(max_new),
                "eos_token_id": eos_list,
                "pad_token_id": pad_id,
            }
            if float(temperature) > 0.0:
                gen_kw.update({"do_sample": True, "temperature": float(temperature), "top_p": float(top_p), "top_k": int(top_k)})
            else:
                gen_kw["do_sample"] = False
            out_ids = model.generate(input_ids=inp, attention_mask=amask, **gen_kw)
            for ri, orig_i in enumerate(idxs):
                g_ids = out_ids[ri, in_len:].tolist()
                tr: list[int] = []
                hit_eos = False
                for tid in g_ids:
                    if tid in eos_list or tid == pad_id:
                        hit_eos = True
                        break
                    tr.append(tid)
                out_map[orig_i] = (tok.decode(tr, skip_special_tokens=True).strip(), len(tr), hit_eos)
            del out_ids, inp, amask
            _cleanup_cuda()
        return [out_map[i] for i in range(len(prompts))]


@torch.no_grad()
def _collect_part6a_think_rollouts(
    model: Any,
    tok: Any,
    math_tasks: list[dict[str, Any]],
    eos_list: list[int],
    *,
    k_rollouts: int = 3,
    bs: int = 4,
    max_new: int = 4096,
    max_win_tokens: int = 3200,
    max_seq_len: int = 3584,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Collect `K=3` sampled `enable_thinking=True @ 4,096t` rollouts (`temp=0.6, top_p=0.95, presence_penalty=1.0`)."""
    t0 = time.perf_counter()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id = int(im_end) if isinstance(im_end, int) and im_end >= 0 else int(tok.eos_token_id)

    prompts = [_think_prompt_for_task(tok, it["question"], suite="math") for it in math_tasks]
    print(
        f"\n=== [Part 6a.1: On-Policy K={k_rollouts} `<think>` Rollouts @ {max_new}t "
        f"(n={len(math_tasks)} disjoint v7/v8, temp=0.6, top_p=0.95, pp=1.0, bs={bs})] ===",
        flush=True,
    )

    by_task: list[list[dict[str, Any]]] = [[] for _ in range(len(math_tasks))]
    wave_summaries: list[dict[str, Any]] = []

    for w in range(int(k_rollouts)):
        gw = _batch_gen_cudagraph_with_fallback(
            model,
            tok,
            prompts,
            max_new=int(max_new),
            bs=int(bs),
            eos_list=eos_list,
            label=f"N6 Think4k K{w+1}/{k_rollouts}",
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            presence_penalty=1.0,
            seed=6101 + w * 419,
            stop_on_boxed_repeat=2,
        )
        w_ok = w_closed = w_trunc = w_concise_ok = 0
        w_toks: list[int] = []
        w_think_toks: list[int] = []
        for i, (txt, nt, _hit_eos) in enumerate(gw):
            ok = _grade_v7_v8_think_aware(math_tasks[i], txt)
            tm = _measure_think_metrics(tok, txt, nt, max_new)
            w_ok += int(ok)
            w_closed += int(tm["closed_think"])
            w_trunc += int(tm["truncated"])
            w_concise_ok += int(ok and tm["closed_think"] and (not tm["truncated"]) and int(nt) < int(max_win_tokens))
            w_toks.append(int(nt))
            w_think_toks.append(int(tm["think_toks"]))
            by_task[i].append({
                "task_id": math_tasks[i]["id"],
                "domain": "math_think_4k",
                "prompt": prompts[i],
                "text": txt,
                "n_tokens": int(nt),
                "think_toks": int(tm["think_toks"]),
                "closed_think": bool(tm["closed_think"]),
                "truncated": bool(tm["truncated"]),
                "correct": bool(ok),
            })
        wrec = {
            "wave": w + 1,
            "pass": w_ok,
            "concise_closed_pass": w_concise_ok,
            "closed_think": w_closed,
            "truncated": w_trunc,
            "total": len(math_tasks),
            "mean_toks": round(sum(w_toks) / max(1, len(w_toks)), 1),
            "mean_think_toks": round(sum(w_think_toks) / max(1, len(w_think_toks)), 1),
        }
        wave_summaries.append(wrec)
        print(
            f"  [Think4k Wave {w+1}/{k_rollouts}] pass={w_ok}/{len(math_tasks)} "
            f"(concise<{max_win_tokens}t={w_concise_ok}) | closed={w_closed}/{len(math_tasks)} | "
            f"trunc={w_trunc}/{len(math_tasks)} | avg={wrec['mean_toks']}t (think={wrec['mean_think_toks']}t)",
            flush=True,
        )

    def _tokenize_pair(pair: dict[str, Any]) -> dict[str, Any] | None:
        r_w = pair["win"]
        r_l = pair["lose"]
        p_ids = tok.encode(r_w["prompt"], add_special_tokens=False)
        w_ids = tok.encode(r_w["text"].strip(), add_special_tokens=False) + [eos_id]
        l_ids = tok.encode(r_l["text"].strip(), add_special_tokens=False) + [eos_id]
        max_ans = max(64, int(max_seq_len) - len(p_ids))
        w_ids = w_ids[:max_ans]
        l_ids = l_ids[:max_ans]
        if len(p_ids) < 16 or len(w_ids) < 16 or len(l_ids) < 16:
            return None
        return {
            "task_id": r_w["task_id"],
            "domain": r_w["domain"],
            "pair_type": pair["pair_type"],
            "pair_weight": float(pair["pair_weight"]),
            "prompt_len": len(p_ids),
            "win_ids": torch.tensor([p_ids + w_ids], dtype=torch.long),
            "lose_ids": torch.tensor([p_ids + l_ids], dtype=torch.long),
            "len_win": len(w_ids),
            "len_lose": len(l_ids),
            "raw_len_win": int(r_w["n_tokens"]),
            "raw_len_lose": int(r_l["n_tokens"]),
        }

    all_pairs: list[dict[str, Any]] = []
    verified_winners: list[dict[str, Any]] = []
    n_vs_fail = 0
    n_concise_cmp = 0

    for rlist in by_task:
        task_wins = sorted(
            [r for r in rlist if r["correct"] and r["closed_think"] and not r["truncated"]],
            key=lambda r: int(r["n_tokens"]),
        )
        if task_wins:
            verified_winners.append(task_wins[0])
        for pr in build_think_compression_pairs(
            rlist,
            max_budget=int(max_new),
            max_win_tokens=int(max_win_tokens),
            min_longer_ratio=1.25,
        ):
            tp = _tokenize_pair(pr)
            if tp is not None:
                all_pairs.append(tp)
                if tp["pair_type"] == "concise_think_compression":
                    n_concise_cmp += 1
                else:
                    n_vs_fail += 1

    random.Random(20266).shuffle(all_pairs)
    all_rollouts = [r for rl in by_task for r in rl]
    stats = {
        "n_math_tasks": len(math_tasks),
        "k_rollouts": int(k_rollouts),
        "max_new": int(max_new),
        "max_win_tokens": int(max_win_tokens),
        "waves": wave_summaries,
        "any_solved": sum(1 for rl in by_task if any(r["correct"] for r in rl)),
        "any_concise_solved": sum(
            1 for rl in by_task
            if any(r["correct"] and r["closed_think"] and not r["truncated"] and int(r["n_tokens"]) < int(max_win_tokens) for r in rl)
        ),
        "overall_closed_think_rate": round(sum(int(r["closed_think"]) for r in all_rollouts) / max(1, len(all_rollouts)), 4),
        "overall_trunc_rate": round(sum(int(r["truncated"]) for r in all_rollouts) / max(1, len(all_rollouts)), 4),
        "overall_mean_toks": round(sum(int(r["n_tokens"]) for r in all_rollouts) / max(1, len(all_rollouts)), 1),
        "overall_mean_think_toks": round(sum(int(r["think_toks"]) for r in all_rollouts) / max(1, len(all_rollouts)), 1),
        "total_pairs": len(all_pairs),
        "verified_vs_fail_or_trunc_pairs": n_vs_fail,
        "concise_think_compression_pairs": n_concise_cmp,
        "mean_pair_len_win": round(sum(p["raw_len_win"] for p in all_pairs) / max(1, len(all_pairs)), 1),
        "mean_pair_len_lose": round(sum(p["raw_len_lose"] for p in all_pairs) / max(1, len(all_pairs)), 1),
        "n_verified_winners": len(verified_winners),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    }
    print(f"  ==> [Part 6a.1 Pairs Built] total={len(all_pairs)} (vs_fail={n_vs_fail}, concise_cmp={n_concise_cmp}) | "
          f"avg_win={stats['mean_pair_len_win']}t vs avg_lose={stats['mean_pair_len_lose']}t", flush=True)
    return all_pairs, verified_winners, stats


def _capture_base_layer_and_norm(
    model: Any,
    ids: torch.Tensor,
    start_layer: int,
    prompt_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run frozen `model.model` (LoRA OFF) -> `(h_start [1, L, D], h_ref_ans [1, La, D], targets [1, La])`."""
    L = int(ids.shape[1])
    cap: list[torch.Tensor] = []

    def _hook(_mod: Any, args: tuple[Any, ...]) -> None:
        cap.append(args[0].detach())

    hh = model.model.layers[int(start_layer)].register_forward_pre_hook(_hook)
    try:
        out_base = model.model(input_ids=ids, use_cache=False)
    finally:
        hh.remove()
    h_start = cap[0]
    h_ref_ans = out_base.last_hidden_state[:, prompt_len - 1 : L - 1, :].detach()
    targets = ids[:, prompt_len:L]
    del out_base
    return h_start, h_ref_ans, targets


def _train_part6a_tightkl_lora(
    model: Any,
    loras: list[UpperLoRALinear],
    pairs: list[dict[str, Any]],
    *,
    start_layer: int = 20,
    epochs: int = 2,
    lr: float = 3.5e-5,
    beta_simpo: float = 2.0,
    gamma_margin: float = 0.5,
    beta_kl: float = 2.5,
    kl_cap: float = 0.003,
    grad_accum: int = 4,
    lm_chunk: int = 64,
) -> dict[str, Any]:
    """Train upper-stack LoRA (`20..31`, rank=8) with exact 64-tok chunked SimPO + Reverse-KL + `KLGuard <= 0.003`."""
    dev = _qwen35_device(model)
    params = [p for w in loras for p in (w.lora_a, w.lora_b)]
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=1e-3)
    criterion = ChunkedSimPOKLLoss(
        beta_simpo=beta_simpo,
        gamma_margin=gamma_margin,
        beta_kl=beta_kl,
        sft_nll_weight=0.0,
        chunk_size=lm_chunk,
    )
    kl_guard = KLGuard(kl_cap=kl_cap, beta_kl_init=beta_kl)

    if not pairs:
        return {"skipped": True, "reason": "no_preference_pairs", "verified_mean_kl": 0.0, "kl_guard_passed": True}

    t0 = time.perf_counter()
    rng = random.Random(20266)
    ep_logs = []
    opt_steps = 0
    hard_stopped = False

    for ep in range(1, int(epochs) + 1):
        if hard_stopped:
            break
        order = list(range(len(pairs)))
        rng.shuffle(order)
        opt.zero_grad()

        accum_kl_vals: list[float] = []
        ep_simpo = 0.0
        ep_kl = 0.0
        ep_acc = 0.0
        n_done = 0

        for step_i, idx in enumerate(order, start=1):
            pr = pairs[idx]
            p_len = int(pr["prompt_len"])
            w_ids = pr["win_ids"].to(dev)
            l_ids = pr["lose_ids"].to(dev)
            pw = torch.tensor([float(pr["pair_weight"])], device=dev, dtype=torch.float32)

            set_loras_active(loras, False)
            with torch.no_grad():
                h_st_w, h_ref_w, t_w = _capture_base_layer_and_norm(model, w_ids, start_layer, p_len)
                h_st_l, h_ref_l, t_l = _capture_base_layer_and_norm(model, l_ids, start_layer, p_len)

            set_loras_active(loras, True)
            pos_w = torch.arange(int(w_ids.shape[1]), device=dev, dtype=torch.long).unsqueeze(0)
            pos_l = torch.arange(int(l_ids.shape[1]), device=dev, dtype=torch.long).unsqueeze(0)
            h_cur_w = forward_upper_h_norm(model, h_st_w.requires_grad_(True), start_layer, pos_w)[:, p_len - 1 : -1, :]
            h_cur_l = forward_upper_h_norm(model, h_st_l.requires_grad_(True), start_layer, pos_l)[:, p_len - 1 : -1, :]

            loss, metrics = criterion(
                h_cur_w, t_w, h_ref_w,
                h_cur_l, t_l, h_ref_l,
                model.lm_head,
                pair_weights=pw,
            )
            (loss / float(grad_accum)).backward()

            accum_kl_vals.append(metrics["mean_kl"])
            ep_simpo += metrics["simpo_loss"]
            ep_kl += metrics["mean_kl"]
            ep_acc += metrics["reward_acc"]
            n_done += 1
            del w_ids, l_ids, h_st_w, h_st_l, h_ref_w, h_ref_l, h_cur_w, h_cur_l, loss

            if step_i % int(grad_accum) == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()
                opt_steps += 1

                batch_kl = sum(accum_kl_vals) / max(1, len(accum_kl_vals))
                accum_kl_vals.clear()
                gd = kl_guard.step(batch_kl, optimizer=opt, loras=loras, loss_module=criterion)
                if gd["action"] in ("scale_down", "hard_stop"):
                    print(
                        f"  [Part6a KLGuard {gd['action'].upper()}] kl={gd['mean_kl']:.5f} > {kl_cap} -> "
                        f"scale={gd['scale_factor']:.4f}, beta_kl={gd['beta_kl']:.2f}",
                        flush=True,
                    )
                if gd["should_stop"]:
                    hard_stopped = True
                    break

        rec = {
            "epoch": ep,
            "n_pairs": n_done,
            "mean_simpo_loss": round(ep_simpo / max(1, n_done), 4),
            "mean_train_kl": round(ep_kl / max(1, n_done), 6),
            "pair_reward_acc": round(ep_acc / max(1, n_done), 4),
            "opt_steps": opt_steps,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        ep_logs.append(rec)
        print(
            f"  [Part6a Tight-KL Ep {ep}/{epochs}] simpo={rec['mean_simpo_loss']:.4f} | "
            f"train_KL={rec['mean_train_kl']:.5f} | pair_acc={100*rec['pair_reward_acc']:.1f}% | "
            f"vram={_peak_vram_mb():.0f}MB",
            flush=True,
        )
        _cleanup_cuda()

    # Exact post-training chunked reverse-KL audit -> certify `verified_mean_kl <= 0.003`!
    calib = pairs[: min(10, len(pairs))]

    @torch.no_grad()
    def _audit_exact_kl() -> float:
        kls = []
        for pr in calib:
            p_len = int(pr["prompt_len"])
            w_ids = pr["win_ids"].to(dev)
            set_loras_active(loras, False)
            h_st_w, h_ref_w, _ = _capture_base_layer_and_norm(model, w_ids, start_layer, p_len)
            set_loras_active(loras, True)
            pos_w = torch.arange(int(w_ids.shape[1]), device=dev, dtype=torch.long).unsqueeze(0)
            h_cur_w = forward_upper_h_norm(model, h_st_w, start_layer, pos_w, use_checkpoint=False)[:, p_len - 1 : -1, :]
            kls.append(measure_exact_chunked_kl(h_cur_w, h_ref_w, model.lm_head, chunk_size=lm_chunk))
            del w_ids, h_st_w, h_ref_w, h_cur_w
        return sum(kls) / max(1, len(kls))

    verified_kl = _audit_exact_kl()
    post_scales = 0
    while verified_kl > kl_cap and post_scales < 4:
        gd = kl_guard.step(verified_kl, loras=loras)
        post_scales += 1
        verified_kl = _audit_exact_kl()
        print(
            f"  [Part6a Post-Train KLGuard Scale #{post_scales}] scale={gd['scale_factor']:.4f} -> "
            f"verified_KL={verified_kl:.6f}",
            flush=True,
        )

    set_loras_active(loras, True)
    return {
        "epochs": ep_logs,
        "opt_steps": opt_steps,
        "verified_mean_kl": round(verified_kl, 6),
        "kl_cap": kl_cap,
        "kl_guard_passed": bool(verified_kl <= kl_cap),
        "post_train_scales": post_scales,
        "kl_guard_summary": kl_guard.summary(),
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def _eval_part6a_think_showdown(
    model: Any,
    tok: Any,
    loras: list[UpperLoRALinear],
    by_suite: dict[str, list[dict[str, Any]]],
    eos_list: list[int],
    *,
    n_math: int = 30,
    n_aime: int = 20,
    max_new: int = 4096,
    bs: int = 4,
    verified_kl: float = 0.0,
) -> dict[str, Any]:
    """Paired Sealed Lockbox V2 (`enable_thinking=True @ 4,096t`): `math_l5 (n=30)` + `aime_24_25 (n=20)`."""
    results: dict[str, Any] = {
        "mode": "enable_thinking=True @ 4096t (T=0.6, top_p=0.95, top_k=20, presence_penalty=1.0)",
        "verified_mean_kl": round(float(verified_kl), 6),
        "kl_le_003": bool(float(verified_kl) <= 0.003),
    }

    suite_specs = [
        ("math_l5", by_suite["math_l5"][: int(n_math)], 7101),
        ("aime_24_25", by_suite["aime_24_25"][: int(n_aime)], 7601),
    ]

    for suite, items, seed_base in suite_specs:
        print(
            f"\n=== [Part 6a.3: Paired {suite} (n={len(items)}, enable_thinking=True @ {max_new}t)] ===",
            flush=True,
        )
        prompts = [_think_prompt_for_task(tok, str(it["question"]), suite=suite) for it in items]

        # Paired evaluation: identical sampling seed for Base (LoRA OFF) vs Concise-`<think>` LoRA (LoRA ON)!
        set_loras_active(loras, False)
        b_out = _batch_gen_cudagraph_with_fallback(
            model, tok, prompts,
            max_new=int(max_new), bs=int(bs), eos_list=eos_list,
            label=f"Base {suite} <think>",
            temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.0,
            seed=seed_base, stop_on_boxed_repeat=2,
        )
        _cleanup_cuda()

        set_loras_active(loras, True)
        t_out = _batch_gen_cudagraph_with_fallback(
            model, tok, prompts,
            max_new=int(max_new), bs=int(bs), eos_list=eos_list,
            label=f"B4b {suite} <think>",
            temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.0,
            seed=seed_base, stop_on_boxed_repeat=2,
        )
        _cleanup_cuda()

        b_ok = t_ok = wins = losses = 0
        b_trunc = t_trunc = b_closed = t_closed = 0
        b_toks: list[int] = []
        t_toks: list[int] = []
        b_think_toks: list[int] = []
        t_think_toks: list[int] = []
        rows = []

        for it, (bt, bl, _bh), (tt, tl, _th) in zip(items, b_out, t_out):
            ok_b, pred_b = _grade_suite_think_aware(it, suite, bt)
            ok_t, pred_t = _grade_suite_think_aware(it, suite, tt)
            bm = _measure_think_metrics(tok, bt, bl, max_new)
            tm = _measure_think_metrics(tok, tt, tl, max_new)
            b_ok += int(ok_b)
            t_ok += int(ok_t)
            wins += int(ok_t and not ok_b)
            losses += int(ok_b and not ok_t)
            b_trunc += int(bm["truncated"])
            t_trunc += int(tm["truncated"])
            b_closed += int(bm["closed_think"])
            t_closed += int(tm["closed_think"])
            b_toks.append(int(bl))
            t_toks.append(int(tl))
            b_think_toks.append(int(bm["think_toks"]))
            t_think_toks.append(int(tm["think_toks"]))
            rows.append({
                "id": str(it["id"]),
                "base_ok": bool(ok_b),
                "b4b_ok": bool(ok_t),
                "base_pred": str(pred_b)[:40],
                "b4b_pred": str(pred_t)[:40],
                "base_toks": int(bl),
                "b4b_toks": int(tl),
                "base_think_toks": int(bm["think_toks"]),
                "b4b_think_toks": int(tm["think_toks"]),
                "base_closed": bool(bm["closed_think"]),
                "b4b_closed": bool(tm["closed_think"]),
                "base_trunc": bool(bm["truncated"]),
                "b4b_trunc": bool(tm["truncated"]),
            })

        N = max(1, len(items))
        srec = {
            "n": len(items),
            "base_ok": b_ok,
            "base_pass1": round(b_ok / N, 4),
            "b4b_ok": t_ok,
            "b4b_pass1": round(t_ok / N, 4),
            "vs_base": {"wins": wins, "losses": losses, "mcnemar_p": round(_exact_mcnemar_p(wins, losses), 4)},
            "base_mean_toks": round(sum(b_toks) / N, 1),
            "b4b_mean_toks": round(sum(t_toks) / N, 1),
            "base_mean_think_toks": round(sum(b_think_toks) / N, 1),
            "b4b_mean_think_toks": round(sum(t_think_toks) / N, 1),
            "think_tok_delta": round((sum(t_think_toks) - sum(b_think_toks)) / N, 1),
            "base_closed_think_rate": round(b_closed / N, 4),
            "b4b_closed_think_rate": round(t_closed / N, 4),
            "base_trunc_rate": round(b_trunc / N, 4),
            "b4b_trunc_rate": round(t_trunc / N, 4),
            "rows": rows,
        }
        results[suite] = srec
        print(
            f"  ==> [Part 6a {suite}] Base={b_ok}/{len(items)} ({100*srec['base_pass1']:.1f}%, "
            f"think={srec['base_mean_think_toks']}t, trunc={100*srec['base_trunc_rate']:.1f}%) | "
            f"B4b={t_ok}/{len(items)} ({100*srec['b4b_pass1']:.1f}%, "
            f"think={srec['b4b_mean_think_toks']}t, trunc={100*srec['b4b_trunc_rate']:.1f}%) | "
            f"+{wins}/-{losses} (p={srec['vs_base']['mcnemar_p']:.4f})",
            flush=True,
        )

    return results


# =============================================================================
# Part 6b: Exact 64-Token Chunked `lm_head` CE + Reverse-KL Loss & Bridge Training
# =============================================================================

class _ChunkedCEKLFunction(torch.autograd.Function):
    """Exact two-pass 64-token chunked `lm_head` CE + Reverse-KL autograd Function (`< 180 MB` peak logits!).

    Computes `L = mean_CE(h_cur, targets) + beta_kl * mean_KL(pi_cur || pi_ref)` with mathematically
    bit-exact gradients vs naive full-sequence logits (`max_grad_err < 1e-6`).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h_cur: torch.Tensor,
        h_ref: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        lm_head: nn.Module,
        beta_kl: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = h_cur.shape
        dev = h_cur.device
        cs = max(1, int(chunk_size))
        cnt = mask.float().sum(dim=1).clamp(min=1.0)
        sum_ce = torch.zeros(B, device=dev, dtype=torch.float32)
        sum_kl = torch.zeros(B, device=dev, dtype=torch.float32)

        with torch.no_grad():
            for c0 in range(0, L, cs):
                c1 = min(L, c0 + cs)
                m_c = mask[:, c0:c1].float()
                if float(m_c.sum().item()) == 0.0:
                    continue
                t_c = targets[:, c0:c1].long()
                z_c = _lm_head_logits_fp32(lm_head, h_cur[:, c0:c1, :])
                z_ref_c = _lm_head_logits_fp32(lm_head, h_ref[:, c0:c1, :])
                logp = F.log_softmax(z_c, dim=-1)
                logp_ref = F.log_softmax(z_ref_c, dim=-1)
                p = logp.exp()
                tok_ce = -logp.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                tok_kl = (p * (logp - logp_ref)).sum(dim=-1)
                sum_ce = sum_ce + (tok_ce * m_c).sum(dim=1)
                sum_kl = sum_kl + (tok_kl * m_c).sum(dim=1)
                del z_c, z_ref_c, logp, logp_ref, p, tok_ce, tok_kl

            mean_ce = (sum_ce / cnt).mean()
            mean_kl = (sum_kl / cnt).mean()
            total_loss = mean_ce + float(beta_kl) * mean_kl
            ce_coef = torch.full((B,), 1.0 / float(B), device=dev) / cnt
            kl_coef = torch.full((B,), float(beta_kl) / float(B), device=dev) / cnt

        ctx.save_for_backward(h_cur.detach(), h_ref.detach(), targets, mask, ce_coef, kl_coef)
        ctx.lm_head = lm_head
        ctx.chunk_size = cs
        return total_loss, mean_ce, mean_kl

    @staticmethod
    def backward(ctx: Any, grad_total: torch.Tensor, *_unused: Any) -> tuple[Any, ...]:  # type: ignore[override]
        h_cur, h_ref, targets, mask, ce_coef, kl_coef = ctx.saved_tensors
        lm_head: nn.Module = ctx.lm_head
        cs: int = ctx.chunk_size
        if not ctx.needs_input_grad[0]:
            return (None,) * 7

        g_scale = grad_total.float()
        grad_h = torch.zeros_like(h_cur)
        L = int(h_cur.shape[1])

        for c0 in range(0, L, cs):
            c1 = min(L, c0 + cs)
            m_c = mask[:, c0:c1].float()
            if float(m_c.sum().item()) == 0.0:
                continue
            t_c = targets[:, c0:c1].long()
            with torch.no_grad():
                z_ref_c = _lm_head_logits_fp32(lm_head, h_ref[:, c0:c1, :])
                logp_ref_c = F.log_softmax(z_ref_c, dim=-1)
            with torch.enable_grad():
                hc = h_cur[:, c0:c1, :].detach().requires_grad_(True)
                z_c = _lm_head_logits_fp32(lm_head, hc)
                logp_c = F.log_softmax(z_c, dim=-1)
                p_c = logp_c.exp()
                tok_ce = -logp_c.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                tok_kl = (p_c * (logp_c - logp_ref_c)).sum(dim=-1)
                surr = ((ce_coef[:, None] * m_c * tok_ce).sum() + (kl_coef[:, None] * m_c * tok_kl).sum()) * g_scale
                g_c = torch.autograd.grad(surr, hc, only_inputs=True)[0]
            grad_h[:, c0:c1, :] = g_c.to(h_cur.dtype)
            del z_ref_c, logp_ref_c, hc, z_c, logp_c, p_c, tok_ce, tok_kl, surr, g_c

        return (grad_h, None, None, None, None, None, None)


class ChunkedCEKLLoss(nn.Module):
    """Exact 64-token chunked `lm_head` Cross-Entropy + Reverse-KL Anchor Loss."""

    def __init__(self, *, beta_kl: float = 4.0, chunk_size: int = 64) -> None:
        super().__init__()
        self.beta_kl = float(beta_kl)
        self.chunk_size = max(1, int(chunk_size))

    def forward(
        self,
        h_cur: torch.Tensor,
        targets: torch.Tensor,
        h_ref: torch.Tensor,
        lm_head: nn.Module,
        *,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, L, _ = h_cur.shape
        if mask is None:
            mask = torch.ones((B, L), device=h_cur.device, dtype=torch.float32)
        total, ce, kl = _ChunkedCEKLFunction.apply(
            h_cur, h_ref, targets, mask, lm_head, self.beta_kl, self.chunk_size
        )
        return total, {
            "total_loss": float(total.detach().item()),
            "ce_loss": float(ce.detach().item()),
            "mean_kl": max(0.0, float(kl.detach().item())),
            "beta_kl": float(self.beta_kl),
        }


def _pp_forward_t1_and_t2_train(
    pp: Qwen35HybridPingPong,
    ids: torch.Tensor,
    prompt_len: int,
    *,
    use_checkpoint: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memory-lean `T=1` (no_grad) + `T=2` (differentiable ONLY through `bridge` + checkpointed `15..31`!).

    Returns `(h_t2_ans [1, La, D], h_t1_ref_ans [1, La, D], targets [1, La])`.
    """
    inner = pp.base_model.model
    nl = len(inner.layers)
    dst_l = int(pp.cfg.dst_layer)
    src_l = int(pp.cfg.src_layer)
    target_dev = pp.bridge.alpha.device

    with torch.no_grad():
        emb_w = inner.embed_tokens.weight
        h = inner.embed_tokens(ids.to(emb_w.device)).to(target_dev)
        B, L, _ = h.shape
        pos_ids = torch.arange(L, device=target_dev, dtype=torch.long).unsqueeze(0).expand(B, -1)
        pos_emb = None
        if hasattr(inner, "rotary_emb") and inner.rotary_emb is not None:
            mrope_pos = pos_ids.unsqueeze(0).expand(3, -1, -1)
            pos_emb = inner.rotary_emb(h, mrope_pos)
        q_idx = torch.arange(L, device=target_dev).view(L, 1)
        k_idx = torch.arange(L, device=target_dev).view(1, L)
        full_mask = (k_idx <= q_idx).view(1, 1, L, L).expand(B, 1, L, L)

        # Stem: layers 0 .. dst_l - 1
        for lid in range(0, dst_l):
            h = pp._run_layer(lid, h, pos_emb, full_mask, pos_ids, use_checkpoint=False)
        h_dst_in = h.detach()

        # Pass 1: layers dst_l .. src_l
        h_src_1 = h_dst_in
        for lid in range(dst_l, src_l + 1):
            h_src_1 = pp._run_layer(lid, h_src_1, pos_emb, full_mask, pos_ids, use_checkpoint=False)
        h_src_1 = h_src_1.detach()

        # Reference T=1 Coda: layers src_l + 1 .. nl - 1 -> norm
        h_ref = h_src_1
        for lid in range(src_l + 1, nl):
            h_ref = pp._run_layer(lid, h_ref, pos_emb, full_mask, pos_ids, use_checkpoint=False)
        h_ref_ans = inner.norm(h_ref)[:, prompt_len - 1 : L - 1, :].detach()

    # Differentiable T=2 Reverse Bridge (`L23 -> L15`) + checkpointed Pass 2 (`15..23`) + Coda (`24..31`)
    h_cur = pp.bridge(h_dst_in, h_src_1)
    for lid in range(dst_l, src_l + 1):
        h_cur = pp._run_layer(lid, h_cur, pos_emb, full_mask, pos_ids, use_checkpoint=use_checkpoint)
    for lid in range(src_l + 1, nl):
        h_cur = pp._run_layer(lid, h_cur, pos_emb, full_mask, pos_ids, use_checkpoint=use_checkpoint)
    h_t2_ans = inner.norm(h_cur)[:, prompt_len - 1 : L - 1, :]
    targets = ids.to(target_dev)[:, prompt_len:L]
    return h_t2_ans, h_ref_ans, targets


@torch.no_grad()
def _collect_part6b_direct_winners(
    model: Any,
    tok: Any,
    math_tasks: list[dict[str, Any]],
    eos_list: list[int],
    *,
    k_rollouts: int = 2,
    bs: int = 4,
    max_new: int = 2048,
) -> list[dict[str, Any]]:
    """Collect verified on-policy `disable_thinking=True` `Qwen3.5-4B` winning solutions for Part 6b bridge training."""
    prompts = [
        _format_chat(
            tok,
            [
                {
                    "role": "system",
                    "content": "Solve the competition math/physics problem step by step concisely and put your exact final answer in \\boxed{...}.",
                },
                {"role": "user", "content": str(it["question"])},
            ],
            disable_thinking=True,
        )
        for it in math_tasks
    ]
    print(
        f"\n=== [Part 6b.0: Collecting On-Policy Direct Winners (K={k_rollouts}, n={len(math_tasks)} @ {max_new}t)] ===",
        flush=True,
    )
    best_by_task: dict[int, dict[str, Any]] = {}
    for w in range(int(k_rollouts)):
        gw = _batch_gen_cudagraph_with_fallback(
            model, tok, prompts,
            max_new=int(max_new), bs=int(bs), eos_list=eos_list,
            label=f"N6b Direct K{w+1}/{k_rollouts}",
            temperature=(0.0 if w == 0 else 0.6),
            top_p=0.95, top_k=20, presence_penalty=1.0,
            seed=9101 + w * 271, stop_on_boxed_repeat=2,
        )
        w_ok = 0
        for i, (txt, nt, _he) in enumerate(gw):
            ok = _grade_v7_v8_think_aware(math_tasks[i], txt)
            trunc = int(nt) >= int(max_new) - 8
            w_ok += int(ok)
            if ok and not trunc:
                prev = best_by_task.get(i)
                if prev is None or int(nt) < int(prev["n_tokens"]):
                    best_by_task[i] = {
                        "task_id": math_tasks[i]["id"],
                        "prompt": prompts[i],
                        "text": txt,
                        "n_tokens": int(nt),
                        "mode": "direct",
                    }
        print(f"  [Part6b Direct Wave {w+1}/{k_rollouts}] pass={w_ok}/{len(math_tasks)} | unique_winners={len(best_by_task)}", flush=True)
    return list(best_by_task.values())


def _train_part6b_hybrid_pingpong(
    pp: Qwen35HybridPingPong,
    tok: Any,
    winners: list[dict[str, Any]],
    *,
    epochs: int = 3,
    lr_bridge: float = 3.0e-4,
    lr_alpha: float = 5.0e-3,
    beta_kl: float = 4.0,
    kl_cap: float = 0.005,
    grad_accum: int = 4,
    lm_chunk: int = 64,
    max_seq_len: int = 1792,
) -> dict[str, Any]:
    """Train ONLY the `0.95 MB` `ReverseResidualBridge` (`L23 -> L15`) via chunked `lm_head` CE + KL (`<= 0.005`)."""
    im_end = tok.convert_tokens_to_ids("<|im_end|>") if tok is not None else 0
    eos_id = int(im_end) if isinstance(im_end, int) and im_end >= 0 else int(getattr(tok, "eos_token_id", 0) or 0)

    samples: list[dict[str, Any]] = []
    for r in winners:
        if "ids" in r and "prompt_len" in r:
            samples.append(r)
            continue
        p_ids = tok.encode(r["prompt"], add_special_tokens=False)
        a_ids = tok.encode(r["text"].strip(), add_special_tokens=False) + [eos_id]
        max_ans = max(64, int(max_seq_len) - len(p_ids))
        a_ids = a_ids[:max_ans]
        if len(p_ids) < 8 or len(a_ids) < 16:
            continue
        samples.append({
            "task_id": r.get("task_id", ""),
            "prompt_len": len(p_ids),
            "ids": torch.tensor([p_ids + a_ids], dtype=torch.long),
            "ans_len": len(a_ids),
        })

    if not samples:
        return {"skipped": True, "reason": "no_verified_winners", "verified_mean_kl": 0.0, "kl_guard_passed": True}

    alpha_params = [pp.bridge.alpha]
    other_params = [p for n, p in pp.bridge.named_parameters() if n != "alpha"]
    opt = torch.optim.AdamW(
        [
            {"params": alpha_params, "lr": float(lr_alpha), "weight_decay": 0.0},
            {"params": other_params, "lr": float(lr_bridge), "weight_decay": 1e-3},
        ]
    )
    criterion = ChunkedCEKLLoss(beta_kl=beta_kl, chunk_size=lm_chunk)
    kl_guard = KLGuard(kl_cap=kl_cap, beta_kl_init=beta_kl, max_consecutive_breaches=4)

    t0 = time.perf_counter()
    rng = random.Random(20266)
    ep_logs = []
    opt_steps = 0
    hard_stopped = False

    def _pullback_bridge_alpha(mean_kl: float) -> dict[str, Any]:
        gd = kl_guard.step(mean_kl, optimizer=opt, loras=None, loss_module=None)
        criterion.beta_kl = kl_guard.current_beta_kl
        if gd["scale_factor"] < 1.0:
            with torch.no_grad():
                pp.bridge.alpha.mul_(float(gd["scale_factor"]))
        return gd

    for ep in range(1, int(epochs) + 1):
        if hard_stopped:
            break
        order = list(range(len(samples)))
        rng.shuffle(order)
        opt.zero_grad()

        accum_kls: list[float] = []
        ep_ce = 0.0
        ep_kl = 0.0
        n_done = 0

        for step_i, idx in enumerate(order, start=1):
            sm = samples[idx]
            p_len = int(sm["prompt_len"])
            ids = sm["ids"]
            h_t2, h_ref, targets = _pp_forward_t1_and_t2_train(pp, ids, p_len, use_checkpoint=True)
            loss, metrics = criterion(h_t2, targets, h_ref, pp.base_model.lm_head)
            (loss / float(grad_accum)).backward()

            accum_kls.append(metrics["mean_kl"])
            ep_ce += metrics["ce_loss"]
            ep_kl += metrics["mean_kl"]
            n_done += 1
            del h_t2, h_ref, targets, loss

            if step_i % int(grad_accum) == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(pp.trainable_parameters(), 1.0)
                opt.step()
                # Clamp alpha cleanly to avoid sudden blow-ups while keeping full expressivity
                with torch.no_grad():
                    pp.bridge.alpha.clamp_(-0.5, 0.5)
                opt.zero_grad()
                opt_steps += 1

                batch_kl = sum(accum_kls) / max(1, len(accum_kls))
                accum_kls.clear()
                gd = _pullback_bridge_alpha(batch_kl)
                if gd["action"] in ("scale_down", "hard_stop"):
                    print(
                        f"  [Part6b KLGuard {gd['action'].upper()}] kl={gd['mean_kl']:.5f} > {kl_cap} -> "
                        f"alpha_scale={gd['scale_factor']:.4f}, alpha={float(pp.bridge.alpha.item()):.5f}, "
                        f"beta_kl={gd['beta_kl']:.2f}",
                        flush=True,
                    )
                if gd["should_stop"]:
                    hard_stopped = True
                    break

        rec = {
            "epoch": ep,
            "n_samples": n_done,
            "mean_ce_loss": round(ep_ce / max(1, n_done), 4),
            "mean_train_kl": round(ep_kl / max(1, n_done), 6),
            "alpha": round(float(pp.bridge.alpha.detach().item()), 6),
            "opt_steps": opt_steps,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        ep_logs.append(rec)
        print(
            f"  [Part6b PingPong Ep {ep}/{epochs}] ce={rec['mean_ce_loss']:.4f} | "
            f"train_KL={rec['mean_train_kl']:.5f} | alpha={rec['alpha']:.5f} | vram={_peak_vram_mb():.0f}MB",
            flush=True,
        )
        _cleanup_cuda()

    # Exact post-training chunked reverse-KL audit -> certify `verified_mean_kl <= kl_cap (0.005)`!
    calib = samples[: min(10, len(samples))]

    @torch.no_grad()
    def _audit_pp_kl() -> float:
        kls = []
        for sm in calib:
            h_t2, h_ref, _ = _pp_forward_t1_and_t2_train(pp, sm["ids"], int(sm["prompt_len"]), use_checkpoint=False)
            kls.append(measure_exact_chunked_kl(h_t2, h_ref, pp.base_model.lm_head, chunk_size=lm_chunk))
            del h_t2, h_ref
        return sum(kls) / max(1, len(kls))

    verified_kl = _audit_pp_kl()
    post_scales = 0
    while verified_kl > kl_cap and post_scales < 5:
        sf = kl_guard.compute_scale_factor(verified_kl)
        with torch.no_grad():
            pp.bridge.alpha.mul_(sf)
        post_scales += 1
        verified_kl = _audit_pp_kl()
        print(
            f"  [Part6b Post-Train Alpha Scale #{post_scales}] scale={sf:.4f} -> "
            f"alpha={float(pp.bridge.alpha.item()):.5f}, verified_KL={verified_kl:.6f}",
            flush=True,
        )

    return {
        "n_train_samples": len(samples),
        "epochs": ep_logs,
        "opt_steps": opt_steps,
        "trained_alpha": round(float(pp.bridge.alpha.detach().item()), 6),
        "verified_mean_kl": round(verified_kl, 6),
        "kl_cap": kl_cap,
        "kl_guard_passed": bool(verified_kl <= kl_cap),
        "post_train_scales": post_scales,
        "kl_guard_summary": kl_guard.summary(),
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
        **pp.footprint_mb(),
    }


# =============================================================================
# Part 6b: Dual-Cache Autoregressive Generator for `Qwen35HybridPingPong` (`T=1` & `T=2`)
# =============================================================================

def _make_hybrid_cache(model: Any, *, max_cache_len: int, loop_range: tuple[int, int] | None = None) -> tuple[Any, bool]:
    """Create a hybrid KV + GDN cache; returns `(cache, is_static_hybrid)`."""
    layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * len(model.model.layers)))
    lin_indices = [i for i, lt in enumerate(layer_types) if lt == "linear_attention"]
    if lin_indices:
        try:
            from transformers.cache_utils import StaticCache

            sc = StaticCache(config=model.config, max_cache_len=int(max_cache_len))
            if hasattr(sc, "layers") and len(sc.layers) > lin_indices[0]:
                lyr0 = sc.layers[lin_indices[0]]
                if hasattr(lyr0, "conv_states") or hasattr(lyr0, "recurrent_states"):
                    return sc, True
        except Exception:
            pass

    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache

        dc = Qwen3_5DynamicCache(config=model.config)
        if loop_range is not None:
            dst_l, src_l = loop_range
            sub_lin = [i for i in range(dst_l, src_l + 1) if layer_types[i] == "linear_attention"]
            sub_full = [i for i in range(dst_l, src_l + 1) if layer_types[i] == "full_attention"]
            if sub_lin:
                dc.last_linear_layer = sub_lin[-1]
            if sub_full:
                dc.transformer_layers = sub_full
        return dc, False
    except Exception:
        from transformers.cache_utils import DynamicCache

        return DynamicCache(config=model.config), False


def _run_layer_cached(
    dec: Any,
    ltype: str,
    h: torch.Tensor,
    pos_emb: Any,
    full_mask: torch.Tensor | None,
    lin_mask: torch.Tensor | None,
    pos_ids: torch.Tensor,
    cache: Any,
    cpos: torch.Tensor | None,
) -> torch.Tensor:
    amask = full_mask if ltype == "full_attention" else lin_mask
    kw: dict[str, Any] = {
        "attention_mask": amask,
        "position_ids": pos_ids,
        "past_key_values": cache,
        "use_cache": True,
    }
    if pos_emb is not None:
        kw["position_embeddings"] = pos_emb
    if cpos is not None:
        kw["cache_position"] = cpos
    out = dec(h, **kw)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def _create_pp_cudagraph_decode_step(
    pp: Qwen35HybridPingPong,
    sc_main: Any,
    sc_pass2: Any | None,
    *,
    num_passes: int,
    max_cache_len: int,
    batch_size: int,
    dtype: torch.dtype,
) -> Any:
    """Capture ALL layers of `Qwen35HybridPingPong` (`T=1` or `T=2` with isolated `sc_pass2`) into ONE CUDAGraph!"""
    model = pp.base_model
    dev = pp.bridge.alpha.device
    B = int(batch_size)
    H = int(model.config.hidden_size)
    max_len = int(max_cache_len)
    vocab_size = int(model.config.vocab_size)
    dst_l = int(pp.cfg.dst_layer)
    src_l = int(pp.cfg.src_layer)
    nl = len(model.model.layers)
    layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * nl))
    dec_layers = model.model.layers

    g_embeds = torch.zeros((B, 1, H), dtype=dtype, device=dev)
    g_text_pos = torch.zeros((B, 1), dtype=torch.long, device=dev)
    g_mrope_pos = torch.zeros((3, B, 1), dtype=torch.long, device=dev)
    scratch_slot = max(0, max_len - 1)
    g_cpos = torch.full((1,), scratch_slot, dtype=torch.long, device=dev)
    g_full_mask = torch.zeros((B, 1, 1, max_len), dtype=torch.bool, device=dev)
    g_full_mask[..., 0] = True
    kv_idx = torch.arange(max_len, device=dev, dtype=torch.long).view(1, 1, 1, -1)
    g_logits = torch.zeros((B, vocab_size), dtype=dtype, device=dev)

    caches = [sc_main] + ([sc_pass2] if sc_pass2 is not None else [])
    saved_full_cumlens: list[tuple[Any, torch.Tensor]] = []
    saved_gdn_states: list[tuple[Any, torch.Tensor, torch.Tensor]] = []
    for sc in caches:
        for layer in sc.layers:
            if hasattr(layer, "cumulative_length") and getattr(layer, "is_initialized", False):
                saved_full_cumlens.append((layer, layer.cumulative_length.clone()))
            if hasattr(layer, "conv_states") and isinstance(layer.conv_states, (list, dict)):
                cs = layer.conv_states[0] if (0 in layer.conv_states if isinstance(layer.conv_states, dict) else len(layer.conv_states) > 0) else None
                rs = layer.recurrent_states[0] if (0 in layer.recurrent_states if isinstance(layer.recurrent_states, dict) else len(layer.recurrent_states) > 0) else None
                if cs is not None and rs is not None:
                    saved_gdn_states.append((layer, cs.clone(), rs.clone()))

    def _restore_states() -> None:
        for layer, sv in saved_full_cumlens:
            layer.cumulative_length.copy_(sv)
        for layer, cs, rs in saved_gdn_states:
            layer.conv_states[0].copy_(cs)
            layer.recurrent_states[0].copy_(rs)

    def _reset_to_scratch() -> None:
        g_cpos.fill_(scratch_slot)
        for layer, _ in saved_full_cumlens:
            layer.cumulative_length.fill_(scratch_slot)

    def _body() -> None:
        pos_emb = model.model.rotary_emb(g_embeds, g_mrope_pos)
        h = g_embeds
        for lid in range(0, dst_l):
            h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, g_full_mask, None, g_text_pos, sc_main, g_cpos)
        h_dst_in = h
        for lid in range(dst_l, src_l + 1):
            h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, g_full_mask, None, g_text_pos, sc_main, g_cpos)
        if int(num_passes) >= 2 and sc_pass2 is not None:
            h = pp.bridge(h_dst_in, h)
            for lid in range(dst_l, src_l + 1):
                h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, g_full_mask, None, g_text_pos, sc_pass2, g_cpos)
        for lid in range(src_l + 1, nl):
            h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, g_full_mask, None, g_text_pos, sc_main, g_cpos)
        h = model.model.norm(h)
        lg = model.lm_head(h[:, -1:, :])[:, -1, :]
        g_logits.copy_(lg)

    for _ in range(3):
        _reset_to_scratch()
        _body()
    torch.cuda.synchronize()

    _reset_to_scratch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _body()
    torch.cuda.synchronize()
    _restore_states()

    _keepalive = (
        g_embeds, g_text_pos, g_mrope_pos, g_cpos, g_full_mask, kv_idx, g_logits,
        sc_main, sc_pass2, saved_full_cumlens, saved_gdn_states,
    )

    def _replay(
        tok_ids: torch.LongTensor,
        text_pos: torch.LongTensor,
        cpos_val: int,
        left_pad_lens: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        _ = _keepalive
        emb = model.model.embed_tokens(tok_ids)
        g_embeds.copy_(emb)
        g_text_pos.copy_(text_pos)
        g_mrope_pos.copy_(text_pos.unsqueeze(0).expand(3, -1, -1))
        g_cpos.fill_(int(cpos_val))
        if left_pad_lens is None:
            g_full_mask.copy_(kv_idx <= int(cpos_val))
        else:
            g_full_mask.copy_((kv_idx <= int(cpos_val)) & (kv_idx >= left_pad_lens.view(B, 1, 1, 1)))
        graph.replay()
        return g_logits

    return _replay


def _has_repeated_closed_boxed_safe(text: str, min_repeats: int = 2) -> bool:
    """Zero-oracle Law #21 detector (works cleanly with or without Triton/fast_qwen35_engine)."""
    boxes: list[str] = []
    i = 0
    while True:
        idx = text.find("\\boxed{", i)
        if idx == -1:
            break
        depth = 0
        j = idx + 7
        start = j
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                if depth == 0:
                    boxes.append(text[start:j].strip())
                    break
                depth -= 1
            j += 1
        i = idx + 7
    if len(boxes) < int(min_repeats):
        return False
    tail = boxes[-int(min_repeats) :]
    return bool(tail[0]) and len(set(tail)) == 1


@torch.no_grad()
def generate_hybrid_pingpong_cached(
    pp: Qwen35HybridPingPong,
    input_ids: torch.LongTensor,
    *,
    attention_mask: torch.LongTensor | None = None,
    num_passes: int = 2,
    max_new_tokens: int = 2048,
    eos_token_id: int | list[int] | None = None,
    pad_token_id: int = 0,
    use_cudagraph: bool = True,
    stop_on_boxed_repeat: int = 2,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Dual-cache greedy generator for `Qwen35HybridPingPong` (`T=1` or `T=2`), with `StaticCache` + CUDAGraph
    on CUDA and exact dual-`Qwen3_5DynamicCache` fallback on CPU/eager."""

    model = pp.base_model
    inner = model.model
    dev = pp.bridge.alpha.device
    nl = len(inner.layers)
    dst_l = int(pp.cfg.dst_layer)
    src_l = int(pp.cfg.src_layer)
    layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * nl))
    dec_layers = inner.layers

    B, L0 = int(input_ids.shape[0]), int(input_ids.shape[1])
    max_cache_len = L0 + int(max_new_tokens) + 24
    eos_set = (
        {int(eos_token_id)}
        if isinstance(eos_token_id, int)
        else ({int(e) for e in eos_token_id} if eos_token_id else set())
    )

    if attention_mask is None:
        am_2d = torch.ones((B, L0), dtype=torch.long, device=dev)
        left_pad_lens: torch.LongTensor | None = None
        pos_pre = torch.arange(L0, dtype=torch.long, device=dev).unsqueeze(0).expand(B, -1)
    else:
        am_2d = attention_mask.to(dev)
        left_pad_lens = (am_2d == 0).sum(dim=1).to(dtype=torch.long, device=dev)
        pos_pre = (am_2d.cumsum(dim=1) - 1).clamp(min=0)

    sc_main, is_static = _make_hybrid_cache(model, max_cache_len=max_cache_len, loop_range=None)
    sc_pass2 = None
    if int(num_passes) >= 2:
        sc_pass2, _ = _make_hybrid_cache(model, max_cache_len=max_cache_len, loop_range=(dst_l, src_l))

    # Prefill (`L0` tokens)
    t_pre0 = time.perf_counter()
    emb_w = inner.embed_tokens.weight
    h = inner.embed_tokens(input_ids.to(emb_w.device)).to(dev)
    pos_emb = None
    if hasattr(inner, "rotary_emb") and inner.rotary_emb is not None:
        mrope_pre = pos_pre.unsqueeze(0).expand(3, -1, -1)
        pos_emb = inner.rotary_emb(h, mrope_pre)

    kv_len_pre = max_cache_len if is_static else L0
    q_idx = torch.arange(L0, device=dev).view(1, 1, L0, 1)
    k_idx = torch.arange(kv_len_pre, device=dev).view(1, 1, 1, kv_len_pre)
    if left_pad_lens is None:
        full_mask_pre = (k_idx <= q_idx).expand(B, 1, L0, kv_len_pre)
        lin_mask_pre = None
    else:
        lp = left_pad_lens.view(B, 1, 1, 1)
        full_mask_pre = (k_idx <= q_idx) & ((k_idx >= lp) | (q_idx < lp))
        lin_mask_pre = am_2d
    cpos_pre = torch.arange(L0, dtype=torch.long, device=dev) if is_static else None

    for lid in range(0, dst_l):
        h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, full_mask_pre, lin_mask_pre, pos_pre, sc_main, cpos_pre)
    h_dst_in = h
    for lid in range(dst_l, src_l + 1):
        h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, full_mask_pre, lin_mask_pre, pos_pre, sc_main, cpos_pre)
    if int(num_passes) >= 2 and sc_pass2 is not None:
        h = pp.bridge(h_dst_in, h)
        for lid in range(dst_l, src_l + 1):
            h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, full_mask_pre, lin_mask_pre, pos_pre, sc_pass2, cpos_pre)
    for lid in range(src_l + 1, nl):
        h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, full_mask_pre, lin_mask_pre, pos_pre, sc_main, cpos_pre)

    h_norm = inner.norm(h)
    next_logits = model.lm_head(h_norm[:, -1:, :])[:, -1, :]
    if dev.type == "cuda":
        torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pre0

    cg_step = None
    if use_cudagraph and is_static and dev.type == "cuda":
        try:
            cg_step = _create_pp_cudagraph_decode_step(
                pp, sc_main, sc_pass2,
                num_passes=int(num_passes), max_cache_len=max_cache_len, batch_size=B, dtype=h.dtype,
            )
        except Exception as exc:
            print(f"  [WARN] PingPong CUDAGraph capture failed -> using eager dual-cache decode: {exc}", flush=True)
            cg_step = None

    t_dec0 = time.perf_counter()
    finished = torch.zeros(B, dtype=torch.bool, device=dev)
    cur_pos = pos_pre[:, -1:]
    cpos = L0
    gen_cols: list[torch.LongTensor] = []

    for step in range(int(max_new_tokens)):
        nxt = next_logits.argmax(dim=-1)
        nxt = torch.where(finished, torch.full_like(nxt, int(pad_token_id)), nxt)
        gen_cols.append(nxt)
        if eos_set:
            for e in eos_set:
                finished = finished | (nxt == e)
        if int(stop_on_boxed_repeat) > 0 and tokenizer is not None and (step + 1) % 32 == 0:
            tail_cols = torch.stack(gen_cols[-128:], dim=1).cpu()
            for bi in range(B):
                if not bool(finished[bi].item()):
                    tail_txt = tokenizer.decode(tail_cols[bi].tolist(), skip_special_tokens=True)
                    if _has_repeated_closed_boxed_safe(tail_txt, min_repeats=int(stop_on_boxed_repeat)):
                        finished[bi] = True
        if bool(finished.all().item()) or step == int(max_new_tokens) - 1:
            break

        cur_pos = cur_pos + 1
        if cg_step is not None:
            next_logits = cg_step(nxt.unsqueeze(1), cur_pos, cpos, left_pad_lens)
        else:
            step_ids = nxt.unsqueeze(1)
            hs = inner.embed_tokens(step_ids.to(emb_w.device)).to(dev)
            pe = None
            if hasattr(inner, "rotary_emb") and inner.rotary_emb is not None:
                pe = inner.rotary_emb(hs, cur_pos.unsqueeze(0).expand(3, -1, -1))
            kv_len_now = max_cache_len if is_static else (cpos + 1)
            kv_i = torch.arange(kv_len_now, device=dev).view(1, 1, 1, kv_len_now)
            if left_pad_lens is None:
                fm = (kv_i <= cpos).expand(B, 1, 1, kv_len_now)
            else:
                fm = (kv_i <= cpos) & (kv_i >= left_pad_lens.view(B, 1, 1, 1))
            cp_t = torch.tensor([cpos], dtype=torch.long, device=dev) if is_static else None

            for lid in range(0, dst_l):
                hs = _run_layer_cached(dec_layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, sc_main, cp_t)
            hs_dst_in = hs
            for lid in range(dst_l, src_l + 1):
                hs = _run_layer_cached(dec_layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, sc_main, cp_t)
            if int(num_passes) >= 2 and sc_pass2 is not None:
                hs = pp.bridge(hs_dst_in, hs)
                for lid in range(dst_l, src_l + 1):
                    hs = _run_layer_cached(dec_layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, sc_pass2, cp_t)
            for lid in range(src_l + 1, nl):
                hs = _run_layer_cached(dec_layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, sc_main, cp_t)
            next_logits = model.lm_head(inner.norm(hs)[:, -1:, :])[:, -1, :]
        cpos += 1

    if dev.type == "cuda":
        torch.cuda.synchronize()
    decode_s = time.perf_counter() - t_dec0
    gen_mat = torch.stack(gen_cols, dim=1) if gen_cols else torch.empty((B, 0), dtype=torch.long, device=dev)
    n_active = int((gen_mat != int(pad_token_id)).sum().item()) if B > 1 else int(gen_mat.shape[1])
    return {
        "sequences": torch.cat([input_ids.to(dev), gen_mat], dim=1),
        "n_generated_total": n_active,
        "prefill_s": round(prefill_s, 4),
        "decode_s": round(decode_s, 4),
        "decode_tok_s": round(n_active / max(1e-6, decode_s), 2),
        "used_cudagraph": bool(cg_step is not None),
    }


@torch.no_grad()
def _batch_gen_hybrid_pingpong(
    pp: Qwen35HybridPingPong,
    tok: Any,
    prompts: list[str],
    *,
    num_passes: int,
    max_new: int,
    bs: int,
    eos_list: list[int],
    label: str,
) -> list[tuple[str, int, bool]]:
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out_map: dict[int, tuple[str, int, bool]] = {}
    t0 = time.perf_counter()
    done = 0

    for s0 in range(0, len(order), max(1, int(bs))):
        idxs = order[s0 : s0 + max(1, int(bs))]
        enc = tok([prompts[i] for i in idxs], return_tensors="pt", padding=True, add_special_tokens=False)
        inp = enc["input_ids"]
        amask = enc["attention_mask"] if len(idxs) > 1 else None
        in_len = int(inp.shape[1])

        r = generate_hybrid_pingpong_cached(
            pp,
            inp,
            attention_mask=amask,
            num_passes=int(num_passes),
            max_new_tokens=int(max_new),
            eos_token_id=eos_list,
            pad_token_id=pad_id,
            use_cudagraph=True,
            stop_on_boxed_repeat=2,
            tokenizer=tok,
        )
        seqs = r["sequences"].cpu()
        spd = float(r["decode_tok_s"])
        dec_s = float(r["decode_s"])
        cg_tag = "CG" if r["used_cudagraph"] else "eager"
        del r
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for bi, orig_i in enumerate(idxs):
            gen_ids = seqs[bi, in_len:].tolist()
            tr: list[int] = []
            hit_eos = False
            for tid in gen_ids:
                if tid in eos_list or tid == pad_id:
                    hit_eos = True
                    break
                tr.append(tid)
            out_map[orig_i] = (tok.decode(tr, skip_special_tokens=True).strip(), len(tr), hit_eos)
            done += 1

        print(
            f"  [{label:24s} ({cg_tag}) {done:2d}/{len(prompts)}] spd={spd:5.1f} tok/s ({dec_s:5.1f}s) | "
            f"el={(time.perf_counter()-t0)/60:.1f}m | vram={_peak_vram_mb():.0f}MB",
            flush=True,
        )

    return [out_map[i] for i in range(len(prompts))]


@torch.no_grad()
def _eval_part6b_pingpong_showdown(
    pp: Qwen35HybridPingPong,
    tok: Any,
    by_suite: dict[str, list[dict[str, Any]]],
    eos_list: list[int],
    *,
    n_math: int = 30,
    n_phys: int = 20,
    max_new: int = 2048,
    bs: int = 4,
    train_info: dict[str, Any],
) -> dict[str, Any]:
    """Paired `T=1` Base vs `T=2` Hybrid Ping-Pong on Sealed Lockbox V2 `math_l5 (n=30)` + `olympiad_physics (n=20)`."""
    results: dict[str, Any] = {
        "config": pp.cfg.to_dict(),
        "trained_alpha": train_info.get("trained_alpha", 0.0),
        "verified_mean_kl": train_info.get("verified_mean_kl", 0.0),
        "kl_le_005": bool(float(train_info.get("verified_mean_kl", 0.0)) <= 0.005),
        "bridge_bf16_mb": train_info.get("bf16_equiv_mb", 0.95),
    }

    suite_specs = [
        ("math_l5", by_suite["math_l5"][: int(n_math)]),
        ("olympiad_physics", by_suite["olympiad_physics"][: int(n_phys)]),
    ]

    for suite, items in suite_specs:
        print(
            f"\n=== [Part 6b.2: Paired T=1 Base vs T=2 Hybrid Ping-Pong — {suite} (n={len(items)} @ {max_new}t)] ===",
            flush=True,
        )
        if suite == "math_l5":
            prompts = [
                _format_chat(
                    tok,
                    [
                        {
                            "role": "system",
                            "content": "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}.",
                        },
                        {"role": "user", "content": str(it["question"])},
                    ],
                    disable_thinking=True,
                )
                for it in items
            ]
        else:
            prompts = [_format_chat(tok, item_messages_v2(it, "olympiad_physics"), disable_thinking=True) for it in items]

        t1_out = _batch_gen_hybrid_pingpong(
            pp, tok, prompts, num_passes=1, max_new=int(max_new), bs=int(bs), eos_list=eos_list, label=f"T1-Base {suite}"
        )
        t2_out = _batch_gen_hybrid_pingpong(
            pp, tok, prompts, num_passes=2, max_new=int(max_new), bs=int(bs), eos_list=eos_list, label=f"T2-PP   {suite}"
        )

        t1_ok = t2_ok = wins = losses = t1_trunc = t2_trunc = 0
        t1_lens: list[int] = []
        t2_lens: list[int] = []
        rows = []

        for it, (s1, l1, _h1), (s2, l2, _h2) in zip(items, t1_out, t2_out):
            ok1, p1 = _grade_suite_think_aware(it, suite, s1)
            ok2, p2 = _grade_suite_think_aware(it, suite, s2)
            t1_ok += int(ok1)
            t2_ok += int(ok2)
            wins += int(ok2 and not ok1)
            losses += int(ok1 and not ok2)
            t1_trunc += int(l1 >= int(max_new) - 8)
            t2_trunc += int(l2 >= int(max_new) - 8)
            t1_lens.append(int(l1))
            t2_lens.append(int(l2))
            rows.append({
                "id": str(it["id"]),
                "t1_ok": bool(ok1),
                "t2_ok": bool(ok2),
                "t1_pred": str(p1)[:40],
                "t2_pred": str(p2)[:40],
                "t1_toks": int(l1),
                "t2_toks": int(l2),
            })

        N = max(1, len(items))
        srec = {
            "n": len(items),
            "t1_base_ok": t1_ok,
            "t1_base_pass1": round(t1_ok / N, 4),
            "t2_pp_ok": t2_ok,
            "t2_pp_pass1": round(t2_ok / N, 4),
            "vs_t1": {"wins": wins, "losses": losses, "mcnemar_p": round(_exact_mcnemar_p(wins, losses), 4)},
            "t1_mean_toks": round(sum(t1_lens) / N, 1),
            "t2_mean_toks": round(sum(t2_lens) / N, 1),
            "t1_trunc_rate": round(t1_trunc / N, 4),
            "t2_trunc_rate": round(t2_trunc / N, 4),
            "rows": rows,
        }
        results[suite] = srec
        print(
            f"  ==> [Part 6b {suite}] T=1 Base={t1_ok}/{len(items)} ({100*srec['t1_base_pass1']:.1f}%) | "
            f"T=2 PingPong={t2_ok}/{len(items)} ({100*srec['t2_pp_pass1']:.1f}%) | "
            f"+{wins}/-{losses} (p={srec['vs_t1']['mcnemar_p']:.4f})",
            flush=True,
        )

    return results


# =============================================================================
# 100% CPU-Only Smoke Test (`--cpu-smoke`, zero CUDA touch!)
# =============================================================================

def run_cpu_smoke_test() -> None:
    """Verify all imports, Lockbox V2 SHA-256 loading, pair builder, ChunkedCEKLLoss parity, & PingPong on CPU."""
    print("=== [Stage N-6 CPU-Only Smoke Test] ===", flush=True)
    # 1. Verify Lockbox V2 loading (`math_l5`, `aime_24_25`, `olympiad_physics`)
    by_suite = _load_lockbox_v2()
    for s in ("math_l5", "aime_24_25", "olympiad_physics"):
        assert s in by_suite and len(by_suite[s]) > 0, f"Missing suite {s}"
    print(
        f"[PASS] Lockbox V2 SHA-256 verified: math_l5={len(by_suite['math_l5'])}, "
        f"aime_24_25={len(by_suite['aime_24_25'])}, olympiad_physics={len(by_suite['olympiad_physics'])}",
        flush=True,
    )

    # 2. Verify Lockbox-disjoint `v7`/`v8` math/physics pool loading
    disjoint = _load_disjoint_math_tasks(n_math=32, seed=20266)
    assert len(disjoint) == 32, f"Expected 32 disjoint tasks, got {len(disjoint)}"
    print(f"[PASS] Disjoint v7/v8 math/physics tasks loaded: n={len(disjoint)} (sample id={disjoint[0]['id']})", flush=True)

    # 3. Verify `<think>` compression pair builder (concise <3200t + closed </think> + >1.25x longer)
    pairs_mix = build_think_compression_pairs(
        [
            {"text": "<think>a</think> \\boxed{7}", "n_tokens": 1800, "closed_think": True, "truncated": False, "correct": True},
            {"text": "<think>long</think> \\boxed{7}", "n_tokens": 2700, "closed_think": True, "truncated": False, "correct": True},
            {"text": "<think>stuck...", "n_tokens": 4096, "closed_think": False, "truncated": True, "correct": False},
        ],
        max_budget=4096,
        max_win_tokens=3200,
        min_longer_ratio=1.25,
    )
    ptypes = {p["pair_type"] for p in pairs_mix}
    assert "verified_concise_vs_fail_or_trunc" in ptypes and "concise_think_compression" in ptypes
    # Reject winner >= 3200t
    pairs_too_long = build_think_compression_pairs(
        [
            {"text": "<think>long</think> \\boxed{7}", "n_tokens": 3400, "closed_think": True, "truncated": False, "correct": True},
            {"text": "wrong", "n_tokens": 4096, "closed_think": False, "truncated": True, "correct": False},
        ],
        max_budget=4096,
        max_win_tokens=3200,
    )
    assert len(pairs_too_long) == 0
    print(f"[PASS] Part 6a `<think>` compression pair builder verified: {sorted(ptypes)}", flush=True)

    # 4. Verify `ChunkedCEKLLoss` exact gradient parity vs naive full-sequence CE + Reverse-KL
    torch.manual_seed(20266)
    B, L, D, V = 1, 96, 64, 128
    lm_head = nn.Linear(D, V, bias=False)
    for p in lm_head.parameters():
        p.requires_grad_(False)
    h_base = torch.randn(B, L, D)
    h_ref = h_base + 0.05 * torch.randn(B, L, D)
    tgt = torch.randint(0, V, (B, L))

    h_c = h_base.clone().requires_grad_(True)
    crit = ChunkedCEKLLoss(beta_kl=4.0, chunk_size=37)
    loss_c, m_c = crit(h_c, tgt, h_ref, lm_head)
    loss_c.backward()

    h_n = h_base.clone().requires_grad_(True)
    zc = lm_head(h_n).float()
    zr = lm_head(h_ref).float().detach()
    lp = F.log_softmax(zc, dim=-1)
    lpr = F.log_softmax(zr, dim=-1)
    ce_n = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean()
    kl_n = (lp.exp() * (lp - lpr)).sum(dim=-1).mean()
    loss_n = ce_n + 4.0 * kl_n
    loss_n.backward()

    l_err = abs(float(loss_c.item()) - float(loss_n.item()))
    g_err = float((h_c.grad - h_n.grad).abs().max().item())
    assert l_err < 1e-5 and g_err < 1e-5, f"ChunkedCEKL mismatch: loss={l_err}, grad={g_err}"
    print(f"[PASS] ChunkedCEKLLoss exact parity: loss_err={l_err:.2e}, max_grad_err={g_err:.2e}", flush=True)

    # 5. Verify `Qwen35HybridPingPong` + dual-cache T=1/T=2 parity + Part 6b bridge training on a REAL tiny Qwen3_5ForCausalLM (CPU!)
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    tcfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2,
    )
    torch.manual_seed(20266)
    tiny_m = Qwen3_5ForCausalLM(tcfg).eval()
    for p in tiny_m.parameters():
        p.requires_grad_(False)

    # 5a. Part 6a UpperLoRA + ChunkedSimPOKLLoss sanity check on real Qwen3_5ForCausalLM
    loras = attach_upper_loras(tiny_m, start_layer=4, rank=4, alpha=8.0, lora_dtype=torch.float32)
    lstats = lora_param_stats(loras)
    assert lstats["num_modules"] > 0
    set_loras_active(loras, False)

    # 5b. Part 6b Hybrid Ping-Pong (`L7 -> L3`): exact zero-init identity + dual-cache T=1 vs T=2 parity (B=1 & left-padded B=2)!
    pp = Qwen35HybridPingPong(
        tiny_m,
        cfg=HybridPingPongConfig(hidden_size=64, src_layer=7, dst_layer=3, bridge_rank=16, num_passes=2, init_alpha=0.0),
    )
    probe = torch.randint(1, 128, (1, 14))
    with torch.no_grad():
        zero_err = float((pp(probe, num_passes=1) - pp(probe, num_passes=2)).abs().max().item())
        assert zero_err == 0.0, f"Zero-init mismatch: {zero_err}"
        g_t1 = generate_hybrid_pingpong_cached(
            pp, probe, num_passes=1, max_new_tokens=6, use_cudagraph=False, stop_on_boxed_repeat=0
        )["sequences"]
        g_t2 = generate_hybrid_pingpong_cached(
            pp, probe, num_passes=2, max_new_tokens=6, use_cudagraph=False, stop_on_boxed_repeat=0
        )["sequences"]
        assert torch.equal(g_t1, g_t2), f"Zero-init cached T=1 vs T=2 mismatch: {g_t1} vs {g_t2}"
        # Verify B=2 left-padded batch matches B=1 unpadded row exactly!
        pad_probe = torch.cat([torch.zeros((1, 4), dtype=torch.long), probe], dim=1)
        b2_ids = torch.cat([pad_probe, torch.randint(1, 128, (1, 18))], dim=0)
        b2_mask = torch.ones((2, 18), dtype=torch.long)
        b2_mask[0, :4] = 0
        g_b2 = generate_hybrid_pingpong_cached(
            pp, b2_ids, attention_mask=b2_mask, num_passes=2, max_new_tokens=6, use_cudagraph=False, stop_on_boxed_repeat=0
        )["sequences"]
        assert torch.equal(g_b2[0, 18:], g_t1[0, 14:]), f"Left-pad B=2 mismatch: {g_b2[0, 18:]} vs {g_t1[0, 14:]}"

    # 5c. Part 6b Bridge Training + KL <= 0.005 guard on real Qwen3_5ForCausalLM
    fake_winners = [{"task_id": f"w{i}", "prompt_len": 8, "ids": torch.randint(1, 128, (1, 24))} for i in range(4)]
    tr_res = _train_part6b_hybrid_pingpong(
        pp, None, fake_winners, epochs=2, lr_bridge=3e-4, lr_alpha=5e-3, beta_kl=4.0, kl_cap=0.005, grad_accum=2, lm_chunk=16
    )
    assert tr_res["kl_guard_passed"] and tr_res["verified_mean_kl"] <= 0.005
    assert abs(tr_res["trained_alpha"]) > 0.0
    print(
        f"[PASS] Real Qwen3_5ForCausalLM CPU E2E: lora_mods={lstats['num_modules']} | zero_init_err={zero_err:.1f} | "
        f"dual_cache_T1==T2==leftpad_B2=EXACT | trained_alpha={tr_res['trained_alpha']:.5f} | "
        f"verified_KL={tr_res['verified_mean_kl']:.6f} (<=0.005)",
        flush=True,
    )
    print("\nALL STAGE N-6 CPU-ONLY SMOKE CHECKS PASSED!", flush=True)


# =============================================================================
# Main Live GPU Pipeline (Stage N-6)
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-smoke", action="store_true", help="Run 100% CPU-only verification smoke test and exit.")
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--lora-ckpt", default="adapters/qwen35_think_concise_rlvr_b4b.pt")
    ap.add_argument("--pingpong-ckpt", default="adapters/qwen35_hybrid_pingpong_trained_b4b.pt")
    ap.add_argument("--n-rollout-tasks", type=int, default=32)
    ap.add_argument("--k-rollouts", type=int, default=3)
    ap.add_argument("--think-max-new", type=int, default=4096)
    ap.add_argument("--max-win-tokens", type=int, default=3200)
    ap.add_argument("--epochs-6a", type=int, default=2)
    ap.add_argument("--kl-cap-6a", type=float, default=0.003)
    ap.add_argument("--n-math-eval-6a", type=int, default=30)
    ap.add_argument("--n-aime-eval-6a", type=int, default=20)
    ap.add_argument("--epochs-6b", type=int, default=3)
    ap.add_argument("--kl-cap-6b", type=float, default=0.005)
    ap.add_argument("--n-math-eval-6b", type=int, default=30)
    ap.add_argument("--n-phys-eval-6b", type=int, default=20)
    ap.add_argument("--max-new-6b", type=int, default=2048)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--out", default="results/intelligence/qwen35_track_b4b_think_pingpong.json")
    args = ap.parse_args()

    if args.cpu_smoke:
        run_cpu_smoke_test()
        return

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    from eval_qwen35_deep_landing_i12 import _get_eos_list, _verify_left_pad_cudagraph_parity
    from fast_qwen35_engine import load_fast_qwen35_marlin

    # Load W4 Marlin Qwen3.5-4B with BF16 lm_head + CPU embed_tokens (< 4.0 GB VRAM with 64-tok chunked backward!)
    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="bf16", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    eos_list = _get_eos_list(tok)
    left_pad_ok = _verify_left_pad_cudagraph_parity(model, tok, eos_list)
    bs_gen = int(args.bs) if left_pad_ok else 1

    by_suite = _load_lockbox_v2()
    math_tasks = _load_disjoint_math_tasks(n_math=int(args.n_rollout_tasks), seed=20266)

    # =========================================================================
    # PART 6a.1: `4,096t` Concise `<think>` On-Policy Rollouts (`K=3`, `n=32`)
    # =========================================================================
    pairs_6a, think_winners, roll_stats_6a = _collect_part6a_think_rollouts(
        model,
        tok,
        math_tasks,
        eos_list,
        k_rollouts=int(args.k_rollouts),
        bs=bs_gen,
        max_new=int(args.think_max_new),
        max_win_tokens=int(args.max_win_tokens),
        max_seq_len=3584,
    )
    _save_merged(args.out, "part6a_rollouts", roll_stats_6a)
    _cleanup_cuda()

    # =========================================================================
    # PART 6a.2: Train Tight-KL (`KL <= 0.003`) Concise-`<think>` Upper LoRA
    # =========================================================================
    print(
        "\n=== [Part 6a.2: Training Tight-KL Concise-<think> Upper LoRA (layers 20..31, rank=8, KL <= 0.003)] ===",
        flush=True,
    )
    loras = attach_upper_loras(model, start_layer=20, rank=8, alpha=16.0, lora_dtype=torch.bfloat16)
    l_stats = lora_param_stats(loras)
    print(f"  [Part 6a Upper LoRA] {l_stats}", flush=True)

    train_6a = _train_part6a_tightkl_lora(
        model,
        loras,
        pairs_6a,
        start_layer=20,
        epochs=int(args.epochs_6a),
        lr=3.5e-5,
        beta_simpo=2.0,
        gamma_margin=0.5,
        beta_kl=2.5,
        kl_cap=float(args.kl_cap_6a),
        grad_accum=4,
        lm_chunk=64,
    )
    save_upper_loras(
        loras,
        args.lora_ckpt,
        {"start_layer": 20, "rank": 8, "alpha": 16.0, "lora_stats": l_stats, "train_info": train_6a},
    )
    _save_merged(
        args.out,
        "part6a_train",
        {"lora_ckpt": args.lora_ckpt, "lora_stats": l_stats, "training": train_6a},
    )
    print(
        f"  ==> [Part 6a.2 Complete] Saved -> {args.lora_ckpt} | verified_KL={train_6a['verified_mean_kl']:.6f} "
        f"(cap={args.kl_cap_6a}, passed={train_6a.get('kl_guard_passed')})",
        flush=True,
    )
    _cleanup_cuda()

    # =========================================================================
    # PART 6a.3: Paired Sealed Lockbox V2 (`enable_thinking=True @ 4,096t`)
    # =========================================================================
    eval_6a = _eval_part6a_think_showdown(
        model,
        tok,
        loras,
        by_suite,
        eos_list,
        n_math=int(args.n_math_eval_6a),
        n_aime=int(args.n_aime_eval_6a),
        max_new=int(args.think_max_new),
        bs=bs_gen,
        verified_kl=float(train_6a["verified_mean_kl"]),
    )
    _save_merged(args.out, "part6a_eval", eval_6a)
    _cleanup_cuda()

    # =========================================================================
    # PART 6b.1: Train `0.95 MB` Hybrid Ping-Pong Reverse Bridge (`L23 -> L15`)
    #   Disable Part 6a LoRAs cleanly so Part 6b isolates frozen Base + PingPong!
    # =========================================================================
    set_loras_active(loras, False)
    direct_winners = _collect_part6b_direct_winners(
        model, tok, math_tasks, eos_list, k_rollouts=2, bs=bs_gen, max_new=int(args.max_new_6b)
    )
    # Combine direct verified winners (matches Part 6b eval distribution) + concise `<think>` winners
    pp_winners = direct_winners + think_winners[:12]

    print(
        f"\n=== [Part 6b.1: Training Hybrid Ping-Pong Reverse Bridge (L23 -> L15, 0.95 MB BF16, "
        f"n_winners={len(pp_winners)}, KL <= {args.kl_cap_6b})] ===",
        flush=True,
    )
    pp_cfg = HybridPingPongConfig(
        hidden_size=int(model.config.hidden_size),
        src_layer=23,
        dst_layer=15,
        bridge_rank=64,
        num_passes=2,
        init_alpha=0.0,
    )
    pp_wrap = Qwen35HybridPingPong(model, cfg=pp_cfg)
    with torch.no_grad():
        probe_ids = torch.tensor([tok.encode("Compute 19 * 23.", add_special_tokens=False)], dtype=torch.long)
        zero_err = float((pp_wrap(probe_ids, num_passes=1, return_hidden=True) - pp_wrap(probe_ids, num_passes=2, return_hidden=True)).abs().max().item())
    print(f"  [Part 6b Zero-Init Identity] max_err={zero_err:.1e} | {pp_wrap.footprint_mb()}", flush=True)

    train_6b = _train_part6b_hybrid_pingpong(
        pp_wrap,
        tok,
        pp_winners,
        epochs=int(args.epochs_6b),
        lr_bridge=3.0e-4,
        lr_alpha=5.0e-3,
        beta_kl=4.0,
        kl_cap=float(args.kl_cap_6b),
        grad_accum=4,
        lm_chunk=64,
        max_seq_len=1792,
    )
    train_6b["zero_init_max_err"] = zero_err
    train_6b["n_direct_winners"] = len(direct_winners)
    train_6b["n_think_winners"] = min(12, len(think_winners))
    pp_wrap.save(args.pingpong_ckpt, extra_meta=train_6b)
    _save_merged(
        args.out,
        "part6b_pingpong_train",
        {"pingpong_ckpt": args.pingpong_ckpt, "training": train_6b},
    )
    print(
        f"  ==> [Part 6b.1 Complete] Saved -> {args.pingpong_ckpt} | alpha={train_6b.get('trained_alpha')} | "
        f"verified_KL={train_6b.get('verified_mean_kl', 0.0):.6f} (cap={args.kl_cap_6b})",
        flush=True,
    )
    _cleanup_cuda()

    # =========================================================================
    # PART 6b.2: Paired `T=1` Base vs `T=2` Hybrid Ping-Pong Showdown
    # =========================================================================
    eval_6b = _eval_part6b_pingpong_showdown(
        pp_wrap,
        tok,
        by_suite,
        eos_list,
        n_math=int(args.n_math_eval_6b),
        n_phys=int(args.n_phys_eval_6b),
        max_new=int(args.max_new_6b),
        bs=bs_gen,
        train_info=train_6b,
    )
    _save_merged(args.out, "part6b_pingpong_eval", eval_6b)

    summary = {
        "benchmark": "Stage N-6: 4,096t Concise <think> Tight-KL RLVR (KL<=0.003) + Trained Hybrid Ping-Pong (L23->L15, T=2)",
        "part6a_verified_kl": train_6a.get("verified_mean_kl", 0.0),
        "part6a_kl_passed": train_6a.get("kl_guard_passed", False),
        "part6a_math_l5": {
            "base": f"{eval_6a['math_l5']['base_ok']}/{eval_6a['math_l5']['n']}",
            "b4b": f"{eval_6a['math_l5']['b4b_ok']}/{eval_6a['math_l5']['n']}",
            "think_toks": f"{eval_6a['math_l5']['base_mean_think_toks']} -> {eval_6a['math_l5']['b4b_mean_think_toks']}",
            "trunc_rate": f"{eval_6a['math_l5']['base_trunc_rate']} -> {eval_6a['math_l5']['b4b_trunc_rate']}",
            "vs_base": eval_6a["math_l5"]["vs_base"],
        },
        "part6a_aime_24_25": {
            "base": f"{eval_6a['aime_24_25']['base_ok']}/{eval_6a['aime_24_25']['n']}",
            "b4b": f"{eval_6a['aime_24_25']['b4b_ok']}/{eval_6a['aime_24_25']['n']}",
            "think_toks": f"{eval_6a['aime_24_25']['base_mean_think_toks']} -> {eval_6a['aime_24_25']['b4b_mean_think_toks']}",
            "trunc_rate": f"{eval_6a['aime_24_25']['base_trunc_rate']} -> {eval_6a['aime_24_25']['b4b_trunc_rate']}",
            "vs_base": eval_6a["aime_24_25"]["vs_base"],
        },
        "part6b_verified_kl": train_6b.get("verified_mean_kl", 0.0),
        "part6b_trained_alpha": train_6b.get("trained_alpha", 0.0),
        "part6b_bridge_bf16_mb": train_6b.get("bf16_equiv_mb", 0.95),
        "part6b_math_l5": {
            "t1_base": f"{eval_6b['math_l5']['t1_base_ok']}/{eval_6b['math_l5']['n']}",
            "t2_pp": f"{eval_6b['math_l5']['t2_pp_ok']}/{eval_6b['math_l5']['n']}",
            "vs_t1": eval_6b["math_l5"]["vs_t1"],
        },
        "part6b_olympiad_physics": {
            "t1_base": f"{eval_6b['olympiad_physics']['t1_base_ok']}/{eval_6b['olympiad_physics']['n']}",
            "t2_pp": f"{eval_6b['olympiad_physics']['t2_pp_ok']}/{eval_6b['olympiad_physics']['n']}",
            "vs_t1": eval_6b["olympiad_physics"]["vs_t1"],
        },
        "peak_vram_mb": _peak_vram_mb(),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    _save_merged(args.out, "summary", summary)
    print(f"\n[Stage N-6] COMPLETE! Peak VRAM={_peak_vram_mb():.0f}MB | Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
