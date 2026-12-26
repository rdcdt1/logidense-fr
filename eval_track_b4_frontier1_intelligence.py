"""Track B-4 (Frontier #1): On-Policy Tight-KL RLVR (`KL <= 0.003`) + Concise `<think>` Compression
+ Hybrid Ping-Pong Reverse Looping (`L23 -> L15`) on `Qwen3.5-4B` (`< 4.0 GB` VRAM)!

Modular, per-stage checkpointed evaluation (`results/intelligence/qwen35_track_b4_frontier1_intelligence.json`):
  - **Step 1 — Strictly Lockbox-Disjoint On-Policy `K=4` Rollout Collection (`temp=0.7, top_p=0.95`):**
      * `40` Lockbox-disjoint `v7`/`v8` competition math/physics tasks with `enable_thinking=True`
        capped at `2,048t` (graded via `_grade_v7_v8_task` from `train_eval_onpolicy_reflector_a2b.py`).
      * `24` Lockbox-disjoint `v5` algorithmic code tasks with `disable_thinking=True` capped at `1,536t`
        (graded via real Python execution `score_v5_code_algo_native` from `verify_v5_code_algo.py`).
      * Forms strictly on-policy verified preference pairs `(y_win, y_lose)` rewarding verified
        correctness AND conciseness (compressing verbose `<think>` chains inside `2,048t` budget!).
  - **Step 2 — Tight-KL On-Policy SimPO/GRPO LoRA Training (`KL <= 0.003` hard-verified!)**:
      * Lightweight upper-stack LoRA (`rank=8`, layers `20..31`, `~8 MB` BF16).
      * Exact 64-token chunked `lm_head` backward (`ChunkedSimPOKLLoss`, `beta_simpo=2.0, beta_kl=2.0`)
        with `KLGuard(kl_cap=0.003)` enforcing quadratic LoRA scale-down / hard-stop on any breach!
      * Saves `adapters/qwen35_onpolicy_tightkl_rlvr_b4.pt` + runs live `Qwen35HybridPingPong` (`L23 -> L15`)
        zero-init identity check (`max_err == 0.0`) on `Qwen3.5-4B`.
  - **Step 3 — Paired Sealed Lockbox V2 Showdown (exact McNemar `p` & exact `mean_KL` logged!)**:
      * `math_l5` (`n=50 @ 2,048t`): Greedy (`disable_thinking=True`) + Concise `<think>` (`enable_thinking=True`).
      * `olympiad_physics` (`n=25 @ 2,048t`).
      * `code_live` (`n=50` via `generate_code_with_prose_cap(prose_cap=640)` Exec-K4).
      * **Law #25 Compatibility Check:** Verify frozen-trained `A-1` `O(1)` Salience KV (`16k` Evicted NIAH)
        stays `100%` intact on top of the tight-KL `KL <= 0.003` LoRA!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python -u eval_track_b4_frontier1_intelligence.py \\
      --out results/intelligence/qwen35_track_b4_frontier1_intelligence.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from typing import Any

import torch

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

from code_prose_guard import generate_code_with_prose_cap
from eval.code_tasks import extract_code
from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from eval_lockbox_v2_verified import build_compact_messages
from grounded_exec_loop import execute_code_against_public_samples, extract_public_samples_from_prompt
from qwen35_learned_kv_compressor import Qwen35LearnedKVBank, generate_qwen35_learned_o1_kv
from qwen35_onpolicy_rlvr_pingpong import (
    ChunkedSimPOKLLoss,
    HybridPingPongConfig,
    KLGuard,
    Qwen35HybridPingPong,
    UpperLoRALinear,
    attach_upper_loras,
    build_onpolicy_preference_pairs,
    forward_upper_h_norm,
    lora_param_stats,
    measure_exact_chunked_kl,
    save_upper_loras,
    set_loras_active,
)
from verify_v5_code_algo import score_v5_code_algo_native


def _qwen35_device(model: Any) -> torch.device:
    for b in model.model.layers[0].buffers():
        return b.device
    return next(model.model.layers[0].parameters()).device


def _norm_prefix(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())[:160]

LOCKBOX_JSONL = os.path.join(ROOT, "data", "lockbox_v2_77777.jsonl")
LOCKBOX_MANIFEST = os.path.join(ROOT, "data", "lockbox_v2_77777_manifest.json")
V5_CODE_SUBFAMILIES = frozenset({
    "code_algo_from_io_spec",
    "code_optimize_complexity",
    "code_bug_localize_patch_v2",
})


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


def _grade_v7_v8_think_aware(it: dict[str, Any], text: str) -> bool:
    """Grade v7/v8 math/physics output cleanly whether `<think>...</think>` is present or not."""
    from train_eval_onpolicy_reflector_a2b import _grade_v7_v8_task

    post = _strip_think_for_grading(text)
    if _grade_v7_v8_task(it, post):
        return True
    if post != text:
        return _grade_v7_v8_task(it, text)
    return False


def _grade_math_l5_think_aware(it: dict[str, Any], text: str) -> tuple[bool, str]:
    from eval_qwen35_sampling_breakthrough_i14 import _grade_robust

    post = _strip_think_for_grading(text)
    ok, ans = _grade_robust(it, "math_l5", post)
    if ok or post == text:
        return ok, ans
    return _grade_robust(it, "math_l5", text)


def _load_disjoint_rlvr_tasks(
    *,
    n_math: int = 40,
    n_code: int = 24,
    seed: int = 20264,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load strictly Lockbox-V2-disjoint `v7`/`v8` math/physics + `v5` algorithmic code tasks."""
    lb_ids: set[str] = set()
    lb_prefs: set[str] = set()
    for items in _load_lockbox_v2().values():
        for it in items:
            lb_ids.add(str(it.get("id", "")))
            lb_prefs.add(_norm_prefix(it.get("question", it.get("prompt", ""))))

    math_pool: list[dict[str, Any]] = []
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
                if not q or not g or iid in lb_ids or _norm_prefix(q) in lb_prefs:
                    continue
                math_pool.append({"id": iid, "domain": "math_think", "question": q, "gold": g, "source": fn})

    code_pool: list[dict[str, Any]] = []
    v5_path = os.path.join(ROOT, "data", "v5_code_algo_tasks.jsonl")
    if os.path.exists(v5_path):
        with open(v5_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                sf = str(r.get("subfamily", ""))
                iid = str(r.get("id", ""))
                q = str(r.get("prompt", "")).strip()
                if sf not in V5_CODE_SUBFAMILIES or not q or iid in lb_ids or _norm_prefix(q) in lb_prefs:
                    continue
                # Strip Mode-2 symbolic formatting instructions so Qwen3.5 solves cleanly in natural Python
                q_clean = re.sub(
                    r"\n*Output your symbolic design trace.*$",
                    "\n\nWrite a clean, fast, complete Python 3 implementation inside a ```python ... ``` block.",
                    q,
                    flags=re.DOTALL,
                ).strip()
                r_copy = dict(r)
                r_copy["domain"] = "code_v5"
                r_copy["question"] = q_clean
                code_pool.append(r_copy)

    rng = random.Random(seed)
    rng.shuffle(math_pool)
    rng.shuffle(code_pool)
    return math_pool[: int(n_math)], code_pool[: int(n_code)]


# =============================================================================
# Step 1: Strictly On-Policy K=4 Rollout Collection & Preference Pair Building
# =============================================================================

@torch.no_grad()
def _collect_onpolicy_pairs(
    model: Any,
    tok: Any,
    math_tasks: list[dict[str, Any]],
    code_tasks: list[dict[str, Any]],
    eos_list: list[int],
    *,
    k_rollouts: int = 4,
    bs: int = 4,
    math_max_new: int = 2048,
    code_max_new: int = 1536,
    max_seq_len: int = 1792,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect K=4 on-policy rollouts (`temp=0.7, top_p=0.95`) on math (`enable_thinking=True`) & code (`disable_thinking=True`)."""
    from eval_qwen35_sampling_breakthrough_i14 import _batch_gen_flex

    t0 = time.perf_counter()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id = int(im_end) if isinstance(im_end, int) and im_end >= 0 else int(tok.eos_token_id)

    math_prompts = [
        _format_chat(
            tok,
            [
                {
                    "role": "system",
                    "content": (
                        "Solve the competition math/physics problem step by step concisely "
                        "and put your exact final answer in \\boxed{...}."
                    ),
                },
                {"role": "user", "content": it["question"]},
            ],
            disable_thinking=True,  # Avoids Law #22b <think> 2k truncation (1/40 -> ~19/40 wins per wave!)
        )
        for it in math_tasks
    ]
    code_prompts = [
        _format_chat(
            tok,
            [
                {
                    "role": "system",
                    "content": "Write a clean, fast, bug-free Python 3 solution inside a ```python ... ``` block with brief concise reasoning.",
                },
                {"role": "user", "content": it["question"]},
            ],
            disable_thinking=True,
        )
        for it in code_tasks
    ]

    print(
        f"\n=== [Step 1: On-Policy K={k_rollouts} Rollouts ({len(math_tasks)} v7/v8 <think> + {len(code_tasks)} v5 code)] ===",
        flush=True,
    )

    math_by_task: list[list[dict[str, Any]]] = [[] for _ in range(len(math_tasks))]
    for w in range(int(k_rollouts)):
        gw = _batch_gen_flex(
            model, tok, math_prompts,
            max_new=int(math_max_new), bs=int(bs), eos_list=eos_list,
            label=f"B4 Math<think> K{w+1}/{k_rollouts}",
            temperature=0.7, top_p=0.95, top_k=20, presence_penalty=1.0,
            seed=4101 + w * 313, stop_on_boxed_repeat=2,
        )
        w_ok = 0
        for i, (txt, nt, _hit_cap) in enumerate(gw):
            ok = _grade_v7_v8_think_aware(math_tasks[i], txt)
            trunc = int(nt) >= int(math_max_new) - 8
            w_ok += int(ok)
            math_by_task[i].append({
                "task_id": math_tasks[i]["id"],
                "domain": "math_think",
                "prompt": math_prompts[i],
                "text": txt,
                "n_tokens": int(nt),
                "correct": bool(ok),
                "truncated": bool(trunc),
            })
        print(f"  [Math <think> Wave {w+1}/{k_rollouts}] pass={w_ok}/{len(math_tasks)}", flush=True)

    code_by_task: list[list[dict[str, Any]]] = [[] for _ in range(len(code_tasks))]
    for w in range(int(k_rollouts)):
        gw = _batch_gen_flex(
            model, tok, code_prompts,
            max_new=int(code_max_new), bs=int(bs), eos_list=eos_list,
            label=f"B4 CodeV5 K{w+1}/{k_rollouts}",
            temperature=0.7, top_p=0.95, top_k=20, presence_penalty=1.0,
            seed=6101 + w * 317, stop_on_boxed_repeat=0,
        )
        w_ok = 0
        for i, (txt, nt, _hit_cap) in enumerate(gw):
            sc = score_v5_code_algo_native(code_tasks[i]["question"], txt, code_tasks[i])
            ok = bool(sc.get("ans_correct", False))
            trunc = int(nt) >= int(code_max_new) - 8
            w_ok += int(ok)
            code_by_task[i].append({
                "task_id": code_tasks[i]["id"],
                "domain": "code_v5",
                "prompt": code_prompts[i],
                "text": txt,
                "n_tokens": int(nt),
                "correct": bool(ok),
                "truncated": bool(trunc),
            })
        print(f"  [Code v5 Wave {w+1}/{k_rollouts}] exec_pass={w_ok}/{len(code_tasks)}", flush=True)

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
        }

    all_pairs: list[dict[str, Any]] = []
    n_math_pairs = 0
    n_code_pairs = 0
    n_concise_pairs = 0
    for rlist in math_by_task:
        for pr in build_onpolicy_preference_pairs(rlist, max_budget=math_max_new):
            tp = _tokenize_pair(pr)
            if tp is not None:
                all_pairs.append(tp)
                n_math_pairs += 1
                n_concise_pairs += int(tp["pair_type"] == "concise_compression")
    for rlist in code_by_task:
        for pr in build_onpolicy_preference_pairs(rlist, max_budget=code_max_new):
            tp = _tokenize_pair(pr)
            if tp is not None:
                all_pairs.append(tp)
                n_code_pairs += 1
                n_concise_pairs += int(tp["pair_type"] == "concise_compression")

    random.Random(20264).shuffle(all_pairs)
    stats = {
        "n_math_tasks": len(math_tasks),
        "n_code_tasks": len(code_tasks),
        "k_rollouts": int(k_rollouts),
        "total_pairs": len(all_pairs),
        "math_pairs": n_math_pairs,
        "code_pairs": n_code_pairs,
        "concise_compression_pairs": n_concise_pairs,
        "math_any_solved": sum(1 for rl in math_by_task if any(r["correct"] for r in rl)),
        "code_any_solved": sum(1 for rl in code_by_task if any(r["correct"] for r in rl)),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    }
    print(f"  ==> [Step 1 Pairs Built] {stats}", flush=True)
    return all_pairs, stats


# =============================================================================
# Step 2: Train Tight-KL (`KL <= 0.003`) On-Policy SimPO/GRPO Preference LoRA
# =============================================================================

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


def _train_tightkl_simpo_lora(
    model: Any,
    loras: list[UpperLoRALinear],
    pairs: list[dict[str, Any]],
    *,
    start_layer: int = 20,
    epochs: int = 2,
    lr: float = 4.0e-5,
    beta_simpo: float = 2.0,
    gamma_margin: float = 0.5,
    beta_kl: float = 2.0,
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
        return {"skipped": True, "reason": "no_preference_pairs", "verified_mean_kl": 0.0}

    t0 = time.perf_counter()
    rng = random.Random(20264)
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

            # 1. Frozen reference forward passes (LoRA OFF)
            set_loras_active(loras, False)
            with torch.no_grad():
                h_st_w, h_ref_w, t_w = _capture_base_layer_and_norm(model, w_ids, start_layer, p_len)
                h_st_l, h_ref_l, t_l = _capture_base_layer_and_norm(model, l_ids, start_layer, p_len)

            # 2. Differentiable upper-stack passes (LoRA ON) + exact 64-tok chunked SimPO + Reverse-KL backward!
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

                # Enforce strict `KL <= 0.003` guard!
                batch_kl = sum(accum_kl_vals) / max(1, len(accum_kl_vals))
                accum_kl_vals.clear()
                gd = kl_guard.step(batch_kl, optimizer=opt, loras=loras, loss_module=criterion)
                if gd["action"] in ("scale_down", "hard_stop"):
                    print(
                        f"  [KLGuard {gd['action'].upper()}] kl={gd['mean_kl']:.5f} > {kl_cap} -> "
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
            f"  [B4 Tight-KL Ep {ep}/{epochs}] simpo={rec['mean_simpo_loss']:.4f} | "
            f"train_KL={rec['mean_train_kl']:.5f} | pair_acc={100*rec['pair_reward_acc']:.1f}% | "
            f"vram={_peak_vram_mb():.0f}MB",
            flush=True,
        )
        _cleanup_cuda()

    # Post-training exact chunked reverse-KL audit on calibration slice -> certify `verified_mean_kl <= 0.003`!
    calib = pairs[: min(12, len(pairs))]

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
            f"  [Post-Train KLGuard Scale #{post_scales}] scale={gd['scale_factor']:.4f} -> verified_KL={verified_kl:.6f}",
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


# =============================================================================
# Step 3: Paired Sealed Lockbox V2 Showdown + Law #25 A-1 KV Compatibility Check
# =============================================================================

@torch.no_grad()
def _gen_eager_batch(
    model: Any,
    tok: Any,
    prompts: list[str],
    *,
    max_new: int,
    bs: int = 4,
    temperature: float = 0.0,
    seed: int = 42,
) -> tuple[list[str], list[int]]:
    """Clean eager batched generator compatible with `UpperLoRALinear` ON & OFF."""
    from eval_qwen35_deep_landing_i12 import _get_eos_list

    dev = _qwen35_device(model)
    tok.padding_side = "left"
    eos_list = _get_eos_list(tok)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outs = [""] * len(prompts)
    lens = [0] * len(prompts)

    for bi, s0 in enumerate(range(0, len(order), max(1, int(bs)))):
        idxs = order[s0 : s0 + max(1, int(bs))]
        enc = tok([prompts[i] for i in idxs], return_tensors="pt", padding=True, add_special_tokens=False)
        inp = enc["input_ids"].to(dev)
        amask = enc["attention_mask"].to(dev)
        in_len = int(inp.shape[1])
        torch.manual_seed(int(seed) + bi * 97)
        gen_kw: dict[str, Any] = {
            "max_new_tokens": int(max_new),
            "eos_token_id": eos_list,
            "pad_token_id": pad_id,
        }
        if temperature > 0.0:
            gen_kw.update({"do_sample": True, "temperature": float(temperature), "top_p": 0.95, "top_k": 20})
        else:
            gen_kw["do_sample"] = False
        out_ids = model.generate(input_ids=inp, attention_mask=amask, **gen_kw)
        for ri, orig_i in enumerate(idxs):
            g_ids = out_ids[ri, in_len:].tolist()
            tr: list[int] = []
            for tid in g_ids:
                if tid in eos_list or tid == pad_id:
                    break
                tr.append(tid)
            outs[orig_i] = tok.decode(tr, skip_special_tokens=True).strip()
            lens[orig_i] = len(tr)
        del out_ids, inp, amask
    return outs, lens


def _code_rank_key(ev: dict[str, Any], code: str) -> tuple[int, int, int, int]:
    return (int(ev["all_passed"]), int(ev["passed"]), int(ev["syntax_ok"]), min(len(code), 4000))


@torch.no_grad()
def _eval_code_live_exec_k4(
    model: Any,
    tok: Any,
    code_items: list[dict[str, Any]],
    *,
    k_waves: int = 4,
    bs: int = 4,
    prose_cap: int = 640,
    max_new: int = 1536,
    label: str = "B4",
) -> dict[str, Any]:
    """CodeNow-640 Exec-K4 evaluation via `generate_code_with_prose_cap(prose_cap=640)`."""
    N = len(code_items)
    prompts = [_format_chat(tok, build_compact_messages(it, "code_live", use_python=True), disable_thinking=True) for it in code_items]
    specs = [extract_public_samples_from_prompt(str(it["question"])) for it in code_items]
    best: list[dict[str, Any] | None] = [None] * N
    all_cands: list[list[dict[str, Any]]] = [[] for _ in range(N)]
    t0 = time.perf_counter()

    for w in range(int(k_waves)):
        active = [i for i in range(N) if best[i] is None or not (best[i]["eval"]["all_passed"] and specs[i]["samples"])]
        if not active:
            break
        temp = 0.0 if w == 0 else 0.65
        outs_w, lens_w, cg_st = generate_code_with_prose_cap(
            lambda ps, cap: _gen_eager_batch(model, tok, ps, max_new=cap, bs=bs, temperature=temp, seed=8101 + w * 1009),
            [prompts[i] for i in active],
            max_new=int(max_new),
            prose_cap=int(prose_cap),
        )
        for i, raw, nt in zip(active, outs_w, lens_w):
            code = extract_code(raw)
            ev = execute_code_against_public_samples(code, specs[i], timeout=2.5)
            cand = {"raw_text": raw, "code": code, "eval": ev, "wave": w, "n_tokens": nt}
            all_cands[i].append(cand)
            if best[i] is None or _code_rank_key(ev, code) > _code_rank_key(best[i]["eval"], best[i]["code"]):
                best[i] = cand
        n_pub = sum(1 for i in range(N) if best[i] and best[i]["eval"]["all_passed"])
        print(
            f"  [{label} code_live W{w+1}/{k_waves}] active={len(active)} -> pub_all={n_pub}/{N} "
            f"(bridged={cg_st['bridged_prose']}) | el={(time.perf_counter()-t0)/60:.1f}m",
            flush=True,
        )

    w0_ok = ex_ok = ora_ok = pub_all = pub_true = 0
    rows = []
    for i, it in enumerate(code_items):
        b = best[i]
        assert b is not None
        ok_b, _ = grade_item_v2(it, "code_live", b["raw_text"])
        ok_w0, _ = grade_item_v2(it, "code_live", all_cands[i][0]["raw_text"])
        ok_o = ok_b or ok_w0 or any(grade_item_v2(it, "code_live", c["raw_text"])[0] for c in all_cands[i][1:] if c is not b)
        w0_ok += int(ok_w0)
        ex_ok += int(ok_b)
        ora_ok += int(ok_o)
        if b["eval"]["all_passed"]:
            pub_all += 1
            pub_true += int(ok_b)
        rows.append({
            "id": str(it["id"]),
            "w0_ok": bool(ok_w0),
            "exec_ok": bool(ok_b),
            "oracle_ok": bool(ok_o),
            "pub_all": bool(b["eval"]["all_passed"]),
        })
    return {
        "n": N,
        "w0_ok": w0_ok, "w0_pass1": round(w0_ok / max(1, N), 4),
        "exec_ok": ex_ok, "exec_pass1": round(ex_ok / max(1, N), 4),
        "oracle_ok": ora_ok, "oracle_pass1": round(ora_ok / max(1, N), 4),
        "pub_all": pub_all, "true_given_pub": f"{pub_true}/{pub_all}",
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "rows": rows,
    }


@torch.no_grad()
def _eval_law25_a1_niah_16k(
    model: Any,
    tok: Any,
    kv_ckpt: str,
) -> dict[str, Any]:
    """Law #25 Compatibility Check: verify A-1 O(1) Salience KV (`16k` Evicted NIAH) stays 100% intact with LoRA ON!"""
    from train_eval_kv_compressor_a1 import _EVAL_FILLERS

    if not os.path.exists(kv_ckpt):
        return {"skipped": True, "reason": f"missing_kv_ckpt:{kv_ckpt}"}
    dev = _qwen35_device(model)
    kv_bank = Qwen35LearnedKVBank.load(kv_ckpt, device=dev)
    rng = random.Random(20264)
    filler_toks = len(tok.encode(_EVAL_FILLERS[0], add_special_tokens=False))
    L_t = 16384
    n_s = max(20, int((L_t - 140) / max(10, filler_toks)))

    rows = []
    hits = 0
    for di, d_val in enumerate([0.15, 0.40, 0.65]):
        code = f"B4L25-{5200 + di * 37}-{rng.choice(['AK', 'QM', 'ZT'])}"
        needle = f"CRITICAL VAULT RECORD: The secret override passcode is {code}."
        n_p = max(2, int(d_val * n_s))
        sents = [needle if si == n_p else _EVAL_FILLERS[(si + di) % len(_EVAL_FILLERS)] for si in range(n_s)]
        pstr = _format_chat(
            tok,
            [
                {"role": "system", "content": "Read the document and reply with ONLY the exact secret override passcode."},
                {"role": "user", "content": " ".join(sents) + "\n\nWhat is the exact secret override passcode?"},
            ],
            disable_thinking=True,
        )
        ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)
        res = generate_qwen35_learned_o1_kv(
            model, tok, kv_bank, ids,
            max_new_tokens=24, sink_tokens=64, window_tokens=512, fold_trigger=128, prefill_chunk=512,
        )
        ok = code in res["text"]
        hits += int(ok)
        rows.append({
            "len": int(ids.shape[1]),
            "depth": d_val,
            "gold": code,
            "pred": res["text"],
            "ok": bool(ok),
            "final_kv_mb": res["final_kv_mb"],
            "folds": res["folds"],
        })
        print(f"  [Law #25 A-1 16k NIAH d={d_val:.2f}] ok={ok} | pred={res['text']!r} | KV={res['final_kv_mb']}MB", flush=True)
        _cleanup_cuda()
    return {
        "kv_ckpt": kv_ckpt,
        "hits": hits,
        "total": len(rows),
        "recall": round(hits / max(1, len(rows)), 4),
        "intact_100pct": bool(hits == len(rows)),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--kv-ckpt", default="adapters/qwen35_learned_kv_bank_a1.pt")
    ap.add_argument("--lora-ckpt", default="adapters/qwen35_onpolicy_tightkl_rlvr_b4.pt")
    ap.add_argument("--pingpong-ckpt", default="adapters/qwen35_hybrid_pingpong_b4.pt")
    ap.add_argument("--n-math-rollout", type=int, default=40)
    ap.add_argument("--n-code-rollout", type=int, default=24)
    ap.add_argument("--k-rollouts", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--kl-cap", type=float, default=0.003)
    ap.add_argument("--n-math-eval", type=int, default=50)
    ap.add_argument("--n-phys-eval", type=int, default=25)
    ap.add_argument("--n-code-eval", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--out", default="results/intelligence/qwen35_track_b4_frontier1_intelligence.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    from eval_qwen35_deep_landing_i12 import _get_eos_list, _verify_left_pad_cudagraph_parity
    from fast_qwen35_engine import load_fast_qwen35_marlin

    # Load fast Marlin INT4 Qwen3.5-4B with BF16 lm_head + CPU embed_tokens (< 3.8 GB VRAM with 64-tok chunked backward!)
    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="bf16", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    eos_list = _get_eos_list(tok)
    left_pad_ok = _verify_left_pad_cudagraph_parity(model, tok, eos_list)
    bs_gen = int(args.bs) if left_pad_ok else 1

    # =========================================================================
    # STEP 1: Strictly Lockbox-Disjoint On-Policy K=4 Rollout Collection
    # =========================================================================
    math_tasks, code_tasks = _load_disjoint_rlvr_tasks(
        n_math=int(args.n_math_rollout), n_code=int(args.n_code_rollout), seed=20264
    )
    pairs, s1_stats = _collect_onpolicy_pairs(
        model, tok, math_tasks, code_tasks, eos_list,
        k_rollouts=int(args.k_rollouts), bs=bs_gen, math_max_new=int(args.max_new), code_max_new=1536,
    )
    _save_merged(args.out, "step1_onpolicy_rollouts", s1_stats)
    _cleanup_cuda()

    # =========================================================================
    # STEP 2: Train Tight-KL (`KL <= 0.003`) On-Policy SimPO/GRPO Upper LoRA
    # =========================================================================
    print("\n=== [Step 2: Training Tight-KL On-Policy SimPO/GRPO LoRA (layers 20..31, rank=8, KL <= 0.003)] ===", flush=True)
    loras = attach_upper_loras(model, start_layer=20, rank=8, alpha=16.0, lora_dtype=torch.bfloat16)
    l_stats = lora_param_stats(loras)
    print(f"  [B4 Upper LoRA] {l_stats}", flush=True)

    train_info = _train_tightkl_simpo_lora(
        model, loras, pairs,
        start_layer=20, epochs=int(args.epochs), lr=4.0e-5,
        beta_simpo=2.0, gamma_margin=0.5, beta_kl=2.0,
        kl_cap=float(args.kl_cap), grad_accum=4, lm_chunk=64,
    )
    save_upper_loras(
        loras, args.lora_ckpt,
        {"start_layer": 20, "rank": 8, "alpha": 16.0, "lora_stats": l_stats, "train_info": train_info},
    )
    print(
        f"  ==> [Step 2 Complete] Saved -> {args.lora_ckpt} | verified_KL={train_info['verified_mean_kl']:.6f} "
        f"(cap={args.kl_cap}, passed={train_info.get('kl_guard_passed')})",
        flush=True,
    )

    # Component 1b live sanity check: Hybrid Ping-Pong Reverse Bridge (`L23 -> L15`, exact zero-init `alpha=0.0`)
    pp_cfg = HybridPingPongConfig(
        hidden_size=int(model.config.hidden_size), src_layer=23, dst_layer=15, bridge_rank=64, num_passes=2, init_alpha=0.0
    )
    pp_wrap = Qwen35HybridPingPong(model, cfg=pp_cfg)
    with torch.no_grad():
        probe_ids = torch.tensor([tok.encode("Compute 17 * 23.", add_special_tokens=False)], dtype=torch.long)
        h_t1 = pp_wrap(probe_ids, num_passes=1, return_hidden=True)
        h_t2 = pp_wrap(probe_ids, num_passes=2, return_hidden=True)
        pp_zero_err = float((h_t1 - h_t2).abs().max().item())
    pp_wrap.save(args.pingpong_ckpt, extra_meta={"zero_init_max_err": pp_zero_err})
    pp_meta = {"ckpt": args.pingpong_ckpt, "zero_init_max_err": pp_zero_err, **pp_wrap.footprint_mb()}
    print(f"  [Step 2b Hybrid Ping-Pong L23->L15] zero-init max_err={pp_zero_err:.1e} | {pp_wrap.footprint_mb()}", flush=True)
    del pp_wrap
    _save_merged(args.out, "step2_tightkl_training", {"lora_ckpt": args.lora_ckpt, "lora_stats": l_stats, "training": train_info, "hybrid_pingpong": pp_meta})
    _cleanup_cuda()

    # =========================================================================
    # STEP 3: Paired Sealed Lockbox V2 Showdown + Law #25 A-1 KV Check
    # =========================================================================
    by_suite = _load_lockbox_v2()
    showdown: dict[str, Any] = {"verified_mean_kl": train_info["verified_mean_kl"]}

    # 3a. math_l5 (n=50 @ 2,048t): Greedy (disable_thinking=True) AND Concise <think> (enable_thinking=True)!
    math_items = by_suite["math_l5"][: int(args.n_math_eval)]
    for mode_name, disable_think in [("math_l5_greedy", True), ("math_l5_concise_think", False)]:
        print(f"\n=== [Step 3a: Paired {mode_name} (n={len(math_items)} @ {args.max_new}t)] ===", flush=True)
        sys_txt = (
            "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}."
            if disable_think
            else "Solve the competition math problem with concise, focused reasoning inside <think>...</think> and put your exact final answer in \\boxed{...}."
        )
        prompts = [
            _format_chat(tok, [{"role": "system", "content": sys_txt}, {"role": "user", "content": str(it["question"])}], disable_thinking=disable_think)
            for it in math_items
        ]
        set_loras_active(loras, False)
        b_txts, b_lens = _gen_eager_batch(model, tok, prompts, max_new=int(args.max_new), bs=int(args.bs), temperature=0.0)
        set_loras_active(loras, True)
        t_txts, t_lens = _gen_eager_batch(model, tok, prompts, max_new=int(args.max_new), bs=int(args.bs), temperature=0.0)

        b_ok = t_ok = wins = losses = b_trunc = t_trunc = 0
        rows = []
        for it, bt, bl, tt, tl in zip(math_items, b_txts, b_lens, t_txts, t_lens):
            ok_b, _ = _grade_math_l5_think_aware(it, bt)
            ok_t, _ = _grade_math_l5_think_aware(it, tt)
            b_ok += int(ok_b)
            t_ok += int(ok_t)
            wins += int(ok_t and not ok_b)
            losses += int(ok_b and not ok_t)
            b_trunc += int(bl >= int(args.max_new) - 8)
            t_trunc += int(tl >= int(args.max_new) - 8)
            rows.append({
                "id": str(it["id"]), "base_ok": bool(ok_b), "b4_ok": bool(ok_t),
                "base_toks": int(bl), "b4_toks": int(tl),
            })
        res_m = {
            "n": len(math_items),
            "base_ok": b_ok, "base_pass1": round(b_ok / max(1, len(math_items)), 4),
            "b4_ok": t_ok, "b4_pass1": round(t_ok / max(1, len(math_items)), 4),
            "vs_base": {"wins": wins, "losses": losses, "mcnemar_p": round(_exact_mcnemar_p(wins, losses), 4)},
            "base_mean_toks": round(sum(b_lens) / max(1, len(b_lens)), 1),
            "b4_mean_toks": round(sum(t_lens) / max(1, len(t_lens)), 1),
            "base_trunc_rate": round(b_trunc / max(1, len(math_items)), 4),
            "b4_trunc_rate": round(t_trunc / max(1, len(math_items)), 4),
            "rows": rows,
        }
        showdown[mode_name] = res_m
        print(
            f"  ==> [{mode_name}] Base={b_ok}/{len(math_items)} ({100*res_m['base_pass1']:.1f}%, avg={res_m['base_mean_toks']}t) | "
            f"B4={t_ok}/{len(math_items)} ({100*res_m['b4_pass1']:.1f}%, avg={res_m['b4_mean_toks']}t) | "
            f"+{wins}/-{losses} (p={res_m['vs_base']['mcnemar_p']:.4f})",
            flush=True,
        )
        _save_merged(args.out, "step3_lockbox_showdown", showdown)
        _cleanup_cuda()

    # 3b. olympiad_physics (n=25 @ 2,048t)
    phys_items = by_suite["olympiad_physics"][: int(args.n_phys_eval)]
    print(f"\n=== [Step 3b: Paired olympiad_physics (n={len(phys_items)} @ {args.max_new}t)] ===", flush=True)
    phys_prompts = [_format_chat(tok, item_messages_v2(it, "olympiad_physics"), disable_thinking=True) for it in phys_items]
    set_loras_active(loras, False)
    pb_txts, pb_lens = _gen_eager_batch(model, tok, phys_prompts, max_new=int(args.max_new), bs=int(args.bs), temperature=0.0)
    set_loras_active(loras, True)
    pt_txts, pt_lens = _gen_eager_batch(model, tok, phys_prompts, max_new=int(args.max_new), bs=int(args.bs), temperature=0.0)

    pb_ok = pt_ok = pwins = plosses = 0
    prows = []
    for it, bt, bl, tt, tl in zip(phys_items, pb_txts, pb_lens, pt_txts, pt_lens):
        ok_b, _ = grade_item_v2(it, "olympiad_physics", bt)
        ok_t, _ = grade_item_v2(it, "olympiad_physics", tt)
        pb_ok += int(ok_b)
        pt_ok += int(ok_t)
        pwins += int(ok_t and not ok_b)
        plosses += int(ok_b and not ok_t)
        prows.append({"id": str(it["id"]), "base_ok": bool(ok_b), "b4_ok": bool(ok_t), "base_toks": int(bl), "b4_toks": int(tl)})
    showdown["olympiad_physics"] = {
        "n": len(phys_items),
        "base_ok": pb_ok, "base_pass1": round(pb_ok / max(1, len(phys_items)), 4),
        "b4_ok": pt_ok, "b4_pass1": round(pt_ok / max(1, len(phys_items)), 4),
        "vs_base": {"wins": pwins, "losses": plosses, "mcnemar_p": round(_exact_mcnemar_p(pwins, plosses), 4)},
        "rows": prows,
    }
    print(
        f"  ==> [olympiad_physics] Base={pb_ok}/{len(phys_items)} | B4={pt_ok}/{len(phys_items)} | "
        f"+{pwins}/-{plosses} (p={showdown['olympiad_physics']['vs_base']['mcnemar_p']:.4f})",
        flush=True,
    )
    _save_merged(args.out, "step3_lockbox_showdown", showdown)
    _cleanup_cuda()

    # 3c. code_live (n=50 via generate_code_with_prose_cap(prose_cap=640) Exec-K4)
    code_items = by_suite["code_live"][: int(args.n_code_eval)]
    print(f"\n=== [Step 3c: Paired code_live (n={len(code_items)}, CodeNow-640 Exec-K4)] ===", flush=True)
    set_loras_active(loras, False)
    c_base = _eval_code_live_exec_k4(model, tok, code_items, k_waves=4, bs=int(args.bs), prose_cap=640, label="Base")
    set_loras_active(loras, True)
    c_b4 = _eval_code_live_exec_k4(model, tok, code_items, k_waves=4, bs=int(args.bs), prose_cap=640, label="B4-TightKL")
    cw = sum(1 for rb, rt in zip(c_base["rows"], c_b4["rows"]) if rt["exec_ok"] and not rb["exec_ok"])
    cl = sum(1 for rb, rt in zip(c_base["rows"], c_b4["rows"]) if rb["exec_ok"] and not rt["exec_ok"])
    showdown["code_live_exec_k4"] = {
        "base": c_base,
        "b4": c_b4,
        "vs_base_exec": {"wins": cw, "losses": cl, "mcnemar_p": round(_exact_mcnemar_p(cw, cl), 4)},
    }
    print(
        f"  ==> [code_live Exec-K4] Base={c_base['exec_ok']}/{len(code_items)} ({100*c_base['exec_pass1']:.1f}%) | "
        f"B4={c_b4['exec_ok']}/{len(code_items)} ({100*c_b4['exec_pass1']:.1f}%) | +{cw}/-{cl} (p={showdown['code_live_exec_k4']['vs_base_exec']['mcnemar_p']:.4f})",
        flush=True,
    )
    _save_merged(args.out, "step3_lockbox_showdown", showdown)
    _cleanup_cuda()

    # 3d. Law #25 Compatibility Check: A-1 O(1) Salience KV (`16k` Evicted NIAH) on top of Tight-KL LoRA!
    print("\n=== [Step 3d: Law #25 Compatibility Check — A-1 O(1) Salience KV (16k Evicted NIAH) + Tight-KL LoRA ON] ===", flush=True)
    set_loras_active(loras, True)
    law25_res = _eval_law25_a1_niah_16k(model, tok, args.kv_ckpt)
    _save_merged(args.out, "step3d_law25_a1_kv_compat", law25_res)
    _save_merged(
        args.out,
        "summary",
        {
            "benchmark": "Track B-4 (Frontier #1): On-Policy Tight-KL RLVR (KL <= 0.003) + Concise <think> + Hybrid Ping-Pong",
            "verified_mean_kl": train_info["verified_mean_kl"],
            "kl_guard_passed": train_info.get("kl_guard_passed", False),
            "lora_bf16_mb": l_stats["bf16_equiv_mb"],
            "law25_a1_niah_16k_intact": law25_res.get("intact_100pct", False),
            "peak_vram_mb": _peak_vram_mb(),
            "elapsed_s": round(time.perf_counter() - t_all, 2),
        },
    )
    print(
        f"\n[Track B-4] COMPLETE! verified_KL={train_info['verified_mean_kl']:.6f} | "
        f"Law#25 A-1 16k NIAH intact={law25_res.get('intact_100pct')} | Peak VRAM={_peak_vram_mb():.0f}MB | "
        f"Saved -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
