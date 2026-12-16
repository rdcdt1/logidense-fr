"""Lever 3B: Zero-SFT On-Policy RLVR Trainer for `LoopedQwen3` (`train_looped_rlvr.py`).

Fixes the Stage-1 off-policy SFT style-forgetting bottleneck (`32.2% T1 -> 22.8% T2` on Lockbox):
  1. **Starts DIRECTLY from Zero-Init `LoopedQwen3` on top of frozen `Super-V4`** (`--loop-init None`):
     - At step 0, `T=2` is **bit-identical** to `Super-V4` (`32.2%` Lockbox / `57.1%` physics / `36%` math),
       while `WorkspaceEntry`'s full-rank `s_hat - anchor` has non-zero gradient immediately!
     - `T=1` remains **bit-exact `Super-V4` forever** (zero catastrophic forgetting possible).
  2. **100% On-Policy `T=2` RLVR on Zero-Contamination Procedural Curriculum:**
     - `60%` V6 Procedural `stdin/stdout` Competitive Algo (`data/v6_stdin_algo_tasks.jsonl`, 16 archetypes,
       `0/326` SHA-256 overlap with `dev_2026 + lockbox_99999`, timed stress rejection)
     - `20%` `math_nt_recurrence` (Olympiad NT / recurrences / Diophantine)
     - `20%` `frontier_v2` (Plain-CoT adversarial symbolic tasks)
  3. **Detached Frozen `T=1` Stem + 64-Token Checkpointed Chunked LogP & Exact Residual-Tail Top-K KL:**
     - Keeps peak update VRAM at `~3.6–4.2 GB` (zero Windows WDDM spill on 8 GB RTX 4070!).
     - Updates ONLY the `13.3M` (`53.4 MB`) loop overlay params via GRPO advantage-weighted PG
       + SimPO pairwise margin preference + tight `beta_kl * KL(p_{T=1} || p_{T=2})` against frozen `T=1`.

Usage:
  # 0-GPU CPU end-to-end verification:
  python -u train_looped_rlvr.py --tiny-smoke

  # RTX 4070 Zero-SFT Stage-2 Looped-Qwen3 RLVR (3 rounds x 60 tasks, ~3h):
  python -u train_looped_rlvr.py --base-adapter adapters/native_mg_halt_v4_super/final \
      --out adapters/looped_qwen3_v2_rlvr --rounds 3 --tasks-per-round 60 --K 4 --bs 4
"""
from __future__ import annotations

import argparse
import collections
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
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from looped_qwen3 import LoopConfig, LoopedQwen3, load_raw_4bit_base
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3
from soft_boundary_pingpong import SoftBoundaryPingPongConfig, SoftBoundaryPingPongLoopedQwen3
from train_lever2_plain_rlvr import (
    FRONTIER_SUBFAMS,
    V6_STDIN_ALGO_SUBFAMILIES,
    clean_plain_prompt,
    grade_plain_rollout,
)
from train_looped_qwen3 import topk_kl_loss
from train_native_rlvr import load_native_model, prompt_string
from win_nommap_loader import windows_nommap_safetensors


_CAS_ENV_RESULT_RE = re.compile(r"(?m)^[ \t]*(?:\[CAS\]|CAS:)[^\n]*?=>([^\n]*(?:\n|$))")
_CAS_THRASH_PIVOT_RE = re.compile(r"\[Verify with CAS instead of repeating:\]\n\[CAS\] ")


def find_cas_env_char_spans(text: str) -> list[tuple[int, int]]:
    """Return sorted character spans `[start, end)` injected by SymPy `[CAS]` or `ThrashGuard`."""
    spans: list[tuple[int, int]] = []
    for m in _CAS_ENV_RESULT_RE.finditer(text):
        s0, s1 = m.span(1)
        if s1 > s0:
            spans.append((s0, s1))
    for m in _CAS_THRASH_PIVOT_RE.finditer(text):
        s0, s1 = m.span(0)
        if s1 > s0:
            spans.append((s0, s1))
    spans.sort()
    return spans


def encode_completion_with_cas_mask(
    tok: Any,
    text: str,
    mask_cas_env: bool = False,
) -> tuple[list[int], list[float]]:
    """Encode completion text and return `(token_ids, policy_mask)` (`0.0` on env-injected `[CAS]` outputs)."""
    clean = text.strip()
    if not clean:
        return [], []
    if not mask_cas_env:
        ids = tok.encode(clean, add_special_tokens=False)
        return ids, [1.0] * len(ids)

    env_spans = find_cas_env_char_spans(clean)
    if not env_spans:
        ids = tok.encode(clean, add_special_tokens=False)
        return ids, [1.0] * len(ids)

    try:
        enc = tok(clean, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offsets = list(enc["offset_mapping"])
    except Exception:
        # Fallback for slow tokenizers without offset_mapping: map tokens incrementally via decoded spans
        ids = tok.encode(clean, add_special_tokens=False)
        offsets = []
        cursor = 0
        for tid in ids:
            piece = tok.decode([tid], skip_special_tokens=False)
            pos = clean.find(piece, cursor) if piece else cursor
            if pos < 0:
                pos = cursor
            end = min(len(clean), pos + len(piece))
            offsets.append((pos, end))
            cursor = end

    mask: list[float] = []
    for a, b in offsets:
        tok_len = max(1, b - a)
        ov = 0
        for s0, s1 in env_spans:
            if s1 <= a:
                continue
            if s0 >= b:
                break
            ov += max(0, min(b, s1) - max(a, s0))
        mask.append(0.0 if (ov * 2 >= tok_len) else 1.0)
    return ids, mask


def _topk_kl_per_token(
    student_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    top_k: int = 64,
) -> torch.Tensor:
    """Exact per-token top-K + residual-tail forward KL `KL(p_ref || p_student)` of shape `[B, T]`."""
    rf = ref_logits.float()
    sf = student_logits.float()
    k = min(int(top_k), int(rf.shape[-1]))

    ref_lse = torch.logsumexp(rf, dim=-1, keepdim=True)
    ref_top_vals, ref_top_idx = torch.topk(rf, k=k, dim=-1)
    log_p_ref_top = ref_top_vals - ref_lse
    p_ref_top = torch.exp(log_p_ref_top)

    stu_lse = torch.logsumexp(sf, dim=-1, keepdim=True)
    stu_top_vals = torch.gather(sf, dim=-1, index=ref_top_idx)
    log_p_stu_top = stu_top_vals - stu_lse
    p_stu_top = torch.exp(log_p_stu_top)

    kl_top = torch.sum(p_ref_top * (log_p_ref_top - log_p_stu_top), dim=-1)
    p_ref_tail = (1.0 - p_ref_top.sum(dim=-1)).clamp(min=1e-7)
    p_stu_tail = (1.0 - p_stu_top.sum(dim=-1)).clamp(min=1e-7)
    kl_tail = p_ref_tail * (torch.log(p_ref_tail) - torch.log(p_stu_tail))
    return (kl_top + kl_tail).clamp(min=0.0)


def chunked_token_logp_and_kl(
    stu_hidden: torch.Tensor,
    ref_hidden: torch.Tensor,
    targets: torch.LongTensor,
    lm_head: torch.nn.Module,
    top_k: int = 64,
    chunk_size: int = 64,
    token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact mean token log-prob `mean_logp(targets)` and `KL(p_{T=1} || p_T)` in 64-tok chunks.

    When `token_mask` (`[B, seq_m]` float `0/1`) is provided (e.g. masking environment-injected `[CAS]`
    results and `ThrashGuard` pivots), averages strictly over policy-authored (`mask == 1`) tokens.
    """
    seq_m = int(stu_hidden.shape[1])
    sum_logp = torch.zeros((), device=stu_hidden.device, dtype=torch.float32)
    sum_kl = torch.zeros((), device=stu_hidden.device, dtype=torch.float32)
    sum_w = torch.zeros((), device=stu_hidden.device, dtype=torch.float32)

    for c0 in range(0, seq_m, chunk_size):
        c1 = min(seq_m, c0 + chunk_size)
        hc = stu_hidden[:, c0:c1, :]
        rc = ref_hidden[:, c0:c1, :]
        tc = targets[:, c0:c1]
        mc = token_mask[:, c0:c1].float() if token_mask is not None else None
        n_c = float(c1 - c0)

        def _chunk_fn(h_sub: torch.Tensor, _rc=rc, _tc=tc, _mc=mc) -> tuple[torch.Tensor, torch.Tensor]:
            lg_s = lm_head(h_sub).float()
            lse_s = torch.logsumexp(lg_s, dim=-1, keepdim=True)
            lp_tok = torch.gather(lg_s, dim=-1, index=_tc.unsqueeze(-1)).squeeze(-1) - lse_s.squeeze(-1)
            with torch.no_grad():
                lg_r = lm_head(_rc)
            if _mc is None:
                kl_c = topk_kl_loss(lg_s, lg_r, top_k=top_k)
                return lp_tok.sum(), kl_c * n_c
            kl_tok = _topk_kl_per_token(lg_s, lg_r, top_k=top_k)
            return (lp_tok * _mc).sum(), (kl_tok * _mc).sum()

        if hc.requires_grad:
            lp_c, kl_c_sum = _ckpt(_chunk_fn, hc, use_reentrant=False)
        else:
            lp_c, kl_c_sum = _chunk_fn(hc)

        sum_logp = sum_logp + lp_c
        sum_kl = sum_kl + kl_c_sum
        sum_w = sum_w + (mc.sum() if mc is not None else n_c)

    denom = sum_w.clamp(min=1.0)
    return sum_logp / denom, sum_kl / denom


def load_rlvr_pools(
    v6_path: str,
    v5_path: str,
    v7_path: str | None = None,
    v8_path: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load strictly `rlvr_train` splits from V6 stdin-algo + V7 math/physics + V8 olympiad + math_nt + frontier_v2."""
    pools: dict[str, list[dict[str, Any]]] = {
        "v6_stdin": [],
        "v7_math_phys": [],
        "v8_olympiad": [],
        "math_nt": [],
        "frontier_v2": [],
    }
    if v6_path and os.path.exists(v6_path):
        for ln in open(v6_path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("split") == "rlvr_train" and str(r.get("subfamily", "")) in V6_STDIN_ALGO_SUBFAMILIES:
                pools["v6_stdin"].append(r)

    if v7_path and os.path.exists(v7_path):
        for ln in open(v7_path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("split") == "rlvr_train" and str(r.get("subfamily", "")).startswith("v7_"):
                pools["v7_math_phys"].append(r)

    if v8_path and os.path.exists(v8_path):
        for ln in open(v8_path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("split") == "rlvr_train" and str(r.get("subfamily", "")).startswith("v8_"):
                pools["v8_olympiad"].append(r)

    if v5_path and os.path.exists(v5_path):
        for ln in open(v5_path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("split") != "rlvr_train":
                continue
            sf = str(r.get("subfamily", ""))
            if sf == "math_nt_recurrence":
                pools["math_nt"].append(r)
            elif sf in FRONTIER_SUBFAMS:
                pools["frontier_v2"].append(r)

    return pools


def sample_round_tasks(
    pools: dict[str, list[dict[str, Any]]],
    n_tasks: int,
    rng: random.Random,
    w_stdin: float = 0.60,
    w_math: float = 0.20,
    w_v7: float = 0.0,
    w_v8: float = 0.0,
) -> list[dict[str, Any]]:
    n_v8 = min(len(pools["v8_olympiad"]), int(round(n_tasks * w_v8))) if w_v8 > 0 else 0
    n_v7 = min(len(pools["v7_math_phys"]), int(round(n_tasks * w_v7))) if w_v7 > 0 else 0
    n_st = min(len(pools["v6_stdin"]), int(round(n_tasks * w_stdin)))
    n_ma = min(len(pools["math_nt"]), int(round(n_tasks * w_math)))
    n_fv = min(len(pools["frontier_v2"]), max(0, n_tasks - n_v8 - n_v7 - n_st - n_ma))
    chosen = (
        (rng.sample(pools["v8_olympiad"], n_v8) if n_v8 > 0 else [])
        + (rng.sample(pools["v7_math_phys"], n_v7) if n_v7 > 0 else [])
        + (rng.sample(pools["v6_stdin"], n_st) if n_st > 0 else [])
        + (rng.sample(pools["math_nt"], n_ma) if n_ma > 0 else [])
        + (rng.sample(pools["frontier_v2"], n_fv) if n_fv > 0 else [])
    )
    rng.shuffle(chosen)
    return chosen


def _grade_any_task(task: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Dispatch V8 olympiad tasks (if present) or delegate to `grade_plain_rollout`."""
    sf = str(task.get("subfamily", ""))
    if sf.startswith("v8_"):
        from verify_v8_olympiad import grade_v8_rollout
        return grade_v8_rollout(task, raw_text)
    return grade_plain_rollout(task, raw_text)


def _task_cas_suite(task: dict[str, Any]) -> str | None:
    """Map a procedural training task to its matching `cas_alu.build_cas_messages` suite, or `None` for code."""
    sf = str(task.get("subfamily", ""))
    if sf in V6_STDIN_ALGO_SUBFAMILIES:
        return None
    if sf.startswith("v8_aime_"):
        return "aime_24_25"
    if sf.startswith("v8_oly_"):
        return "olympiad_physics"
    if sf.startswith("v7_physics_"):
        return "olympiad_physics"
    if sf.startswith("v7_") or sf == "math_nt_recurrence":
        return "math_l5"
    if sf in FRONTIER_SUBFAMS:
        return "frontier_v2"
    return None


def _prompt_any_task(task: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    sf = str(task.get("subfamily", ""))
    if sf.startswith("v8_"):
        from verify_v8_olympiad import build_v8_plain_messages
        msgs = build_v8_plain_messages(task)
        return msgs[-1]["content"], msgs
    return clean_plain_prompt(task)


SYS_CODE_COMPACT = (
    "You are an expert competitive programmer. State your algorithm and time complexity in 2-4 concise "
    "sentences maximum — do NOT ramble, restart, or second-guess repeatedly. Then immediately write the "
    "complete, clean, fast Python solution inside a single ```python code block."
)


def _prompt_any_task_cas(
    task: dict[str, Any],
    use_cas: bool = False,
    compact_code: bool = False,
) -> tuple[str, list[dict[str, str]], bool]:
    """Return `(user_prompt, messages, task_uses_cas)`. Code tasks always remain plain/compact coding."""
    sf = str(task.get("subfamily", ""))
    if compact_code and sf in V6_STDIN_ALGO_SUBFAMILIES:
        body = str(task.get("prompt") or task.get("question") or "").strip()
        msgs = [{"role": "system", "content": SYS_CODE_COMPACT}, {"role": "user", "content": body}]
        return body, msgs, False
    if use_cas:
        cas_suite = _task_cas_suite(task)
        if cas_suite is not None:
            from cas_alu import build_cas_messages
            msgs = build_cas_messages(task, cas_suite)
            return msgs[-1]["content"], msgs, True
    u_txt, msgs = _prompt_any_task(task)
    return u_txt, msgs, False


def should_stop_task_early(
    grades_i: list[dict[str, Any]],
    lens_i: list[int],
    max_new: int,
    anti_rush: bool = False,
) -> bool:
    """Return True iff task `i` already has enough rollout signal to skip remaining RLVR waves.

    Zero-signal-loss policy:
      - Never drops unsolved (`0/k`) tasks (always explores all `K` waves on hard tasks!).
      - After >= 2 waves: stops early if we already have BOTH a verified win (`ans_ok=True`) AND
        a genuine finished/degenerate failure (so we already have an optimal SimPO+GRPO unit!).
      - After >= 3 waves: stops early if all waves passed (`100%` easy mastered task).
    """
    n_seen = len(grades_i)
    if n_seen < 2:
        return False
    oks = [bool(g["ans_ok"]) for g in grades_i]
    if n_seen >= 3 and all(oks):
        return True
    if not any(oks):
        return False
    trunc_thresh = max(1, int(max_new) - 2)
    for g, nt in zip(grades_i, lens_i):
        if bool(g["ans_ok"]):
            continue
        is_trunc = int(nt) >= trunc_thresh
        is_degen = bool(g.get("degen")) or str(g.get("reason", "")) in ("repeat_loop", "degenerate")
        if (not anti_rush) or (not is_trunc) or is_degen:
            return True
    return False


def select_contrastive_unit(
    prompt_str: str,
    outs_i: list[str],
    lens_i: list[int],
    grades: list[dict[str, Any]],
    subfamily: str,
    max_new: int,
    concise_win_bonus: float = 0.0,
    concise_pair_min_gap: int = 0,
    anti_rush: bool = False,
    cas_stats: list[dict[str, Any]] | None = None,
    cas_win_bonus: float = 0.0,
    mask_cas_env: bool = False,
) -> dict[str, Any] | None:
    """Build a GRPO + (optional SimPO) training unit from K graded rollouts.

    When `anti_rush=True` (recommended for raw Base `Qwen3-4B-Instruct-2507`), never
    contrast a winning derivation against a *clean* budget-truncated derivation:
      1. Prefer genuine finished reasoning errors (`not is_trunc`) or degenerate loops
         (`is_degen`) as the SimPO contrastive negative.
      2. If every failing rollout is a clean non-degenerate budget truncation, set
         `use_simpo=False` so the update applies positive-only PG + T=1 KL anchor on
         the verified winner without pushing down unfinished clean chains.
    When `cas_win_bonus > 0`, breaks ties strictly among verified `ans_ok=True` wins
    in favor of clean SymPy-backed derivations (`cas_ok >= 1`, `cas_err == 0`).
    """
    oks = [bool(g["ans_ok"]) for g in grades]
    rews = [float(g["reward"]) for g in grades]
    trunc_thresh = max(1, int(max_new) - 2)
    is_trunc = [int(nt) >= trunc_thresh for nt in lens_i]

    # Track I-6 Concise-Winner Pair: when ALL rollouts passed (`all(oks)`) and there is a genuine
    # length gap between shortest & longest verified correct traces (`>= concise_pair_min_gap`),
    # emit a gentle verified-only SimPO unit preferring the crisp proof over the verbose proof.
    if all(oks) and int(concise_pair_min_gap) > 0 and len(oks) >= 2:
        short_idx = min(range(len(oks)), key=lambda j: (int(lens_i[j]), len(outs_i[j])))
        long_idx = max(range(len(oks)), key=lambda j: (int(lens_i[j]), len(outs_i[j])))
        if (int(lens_i[long_idx]) - int(lens_i[short_idx])) >= int(concise_pair_min_gap):
            return {
                "prompt_str": prompt_str,
                "win_text": outs_i[short_idx],
                "lose_text": outs_i[long_idx],
                "win_trunc": bool(is_trunc[short_idx]),
                "lose_trunc": bool(is_trunc[long_idx]),
                "use_simpo": True,
                "mask_cas_env": bool(mask_cas_env),
                "win_adv": 0.25,
                "lose_adv": -0.25,
                "simpo_scale": 0.5,
                "concise_pair": True,
                "subfamily": subfamily,
            }
        return None

    if not (any(oks) and not all(oks)):
        return None

    mean_r = sum(rews) / len(rews)
    std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rews) / len(rews)) + 1e-4
    advs = [max(-2.0, min(2.0, (r - mean_r) / std_r)) for r in rews]
    c_scale = max(1.0, float(max_new) * 4.0)

    def _win_key(j: int) -> float:
        score = rews[j] + float(concise_win_bonus) * max(0.0, 1.0 - len(outs_i[j]) / c_scale)
        if cas_stats is not None and cas_win_bonus > 0.0:
            cs = cas_stats[j]
            if int(cs.get("cas_ok", 0)) >= 1:
                score += float(cas_win_bonus) if int(cs.get("cas_err", 0)) == 0 else 0.5 * float(cas_win_bonus)
        return score

    best_pos = max((j for j in range(len(oks)) if oks[j]), key=_win_key)

    is_degen = [
        bool(g.get("degen")) or str(g.get("reason", "")) in ("repeat_loop", "degenerate")
        for g in grades
    ]
    neg_idxs = [j for j in range(len(oks)) if not oks[j]]

    if anti_rush:
        valid_simpo_negs = [j for j in neg_idxs if (not is_trunc[j]) or is_degen[j]]
        if valid_simpo_negs:
            worst_neg = min(valid_simpo_negs, key=lambda j: rews[j])
            use_simpo = True
        else:
            worst_neg = min(neg_idxs, key=lambda j: rews[j])
            use_simpo = False
    else:
        worst_neg = min(neg_idxs, key=lambda j: rews[j])
        use_simpo = True

    return {
        "prompt_str": prompt_str,
        "win_text": outs_i[best_pos],
        "lose_text": outs_i[worst_neg],
        "win_trunc": bool(is_trunc[best_pos]),
        "lose_trunc": bool(is_trunc[worst_neg]),
        "use_simpo": bool(use_simpo),
        "mask_cas_env": bool(mask_cas_env),
        "win_adv": max(0.25, advs[best_pos]),
        "lose_adv": min(-0.25, advs[worst_neg]),
        "subfamily": subfamily,
    }


@torch.no_grad()
def generate_looped_cas_wave(
    model: LoopedQwen3,
    tok: Any,
    p_strs: list[str],
    cas_flags: list[bool],
    num_passes: int,
    temp: float,
    max_new: int,
    bs: int,
    cas_backend: Any,
    enable_thrash_guard: bool = True,
    max_cas_calls: int = 16,
) -> tuple[list[str], list[int], list[dict[str, Any]]]:
    """Generate a rollout wave using live inline `[CAS]` on `cas_flags=True` tasks and batched decoding on plain/code tasks."""
    from cas_alu import generate_with_cas_alu

    n = len(p_strs)
    outs: list[str] = [""] * n
    tok_lens: list[int] = [0] * n
    cas_stats: list[dict[str, Any]] = [
        {"cas_enabled": bool(cf), "cas_calls": 0, "cas_ok": 0, "cas_err": 0, "thrash": 0}
        for cf in cas_flags
    ]

    plain_idxs = [i for i, cf in enumerate(cas_flags) if not cf]
    cas_idxs = [i for i, cf in enumerate(cas_flags) if cf]

    if plain_idxs:
        p_outs, p_lens = generate_looped_batch(
            model, tok, [p_strs[i] for i in plain_idxs],
            num_passes=num_passes, temp=temp, max_new=max_new, bs=bs,
        )
        for i, txt, nt in zip(plain_idxs, p_outs, p_lens):
            outs[i] = txt
            tok_lens[i] = nt

    for i in cas_idxs:
        res = generate_with_cas_alu(
            model=model,
            tok=tok,
            prompt_str=p_strs[i],
            is_looped=True,
            num_passes=num_passes,
            omega=0.0,
            max_new_tokens=max_new,
            temperature=temp,
            top_p=0.95,
            cas_backend=cas_backend,
            reset_cas_session=True,
            enable_cas=True,
            enable_thrash_guard=enable_thrash_guard,
            max_cas_calls=max_cas_calls,
        )
        outs[i] = str(res["text"])
        tok_lens[i] = int(res["n_tokens"])
        cas_stats[i] = {
            "cas_enabled": True,
            "cas_calls": int(res["cas_calls"]),
            "cas_ok": int(res["cas_ok"]),
            "cas_err": int(res["cas_err"]),
            "thrash": int(res["thrash_interventions"]),
        }
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return outs, tok_lens, cas_stats


@torch.no_grad()
def generate_looped_batch(
    model: LoopedQwen3,
    tok: Any,
    p_strs: list[str],
    num_passes: int,
    temp: float,
    max_new: int,
    bs: int,
) -> tuple[list[str], list[int]]:
    model.eval()
    dev = next(model.workspace_entry.parameters()).device
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    order = sorted(range(len(p_strs)), key=lambda i: len(p_strs[i]))
    outs: list[str] = [""] * len(p_strs)
    tok_lens: list[int] = [0] * len(p_strs)
    for b0 in range(0, len(order), max(1, bs)):
        idxs = order[b0 : b0 + max(1, bs)]
        enc = tok(
            [p_strs[i] for i in idxs],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
            add_special_tokens=False,
        ).to(dev)
        in_len = int(enc["input_ids"].shape[1])
        out_ids = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new,
            num_passes=num_passes,
            loop_cd_omega=0.0,
            temperature=temp,
            top_p=0.95,
            eos_token_id=tok.eos_token_id,
            pad_token_id=pad_id,
        )
        for ri, orig_i in enumerate(idxs):
            new_ids = out_ids[ri, in_len:]
            tok_lens[orig_i] = int((new_ids != pad_id).sum().item())
            outs[orig_i] = tok.decode(new_ids, skip_special_tokens=True).strip()
        del out_ids, enc
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
    return outs, tok_lens


def main() -> None:
    ap = argparse.ArgumentParser(description="Lever 3B: Zero-SFT On-Policy RLVR for LoopedQwen3")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--base-adapter", default=os.path.join(ROOT, "adapters", "native_mg_halt_v4_super", "final"))
    ap.add_argument("--loop-init", default=None, help="Optional loop adapter init (omit for pure Zero-SFT zero-init!)")
    ap.add_argument(
        "--arch",
        default="forward",
        choices=[
            "forward",
            "pingpong",
            "coda_pingpong",
            "soft_boundary_pingpong",
            "qwen35_pingpong",
            "nested_cross_loop",
            "disjoint_dual_loop",
            "layer_walker",
        ],
        help="Looped architecture: forward, pingpong, coda_pingpong, soft_boundary_pingpong, qwen35_pingpong, nested_cross_loop, disjoint_dual_loop, or layer_walker",
    )
    ap.add_argument("--v6-stdin-data", default=os.path.join(ROOT, "data", "v6_stdin_algo_tasks.jsonl"))
    ap.add_argument("--v7-math-data", default=None, help="Optional V7 procedural math+physics RLVR jsonl (e.g. data/v7_math_physics_tasks.jsonl)")
    ap.add_argument("--v8-olympiad-data", default=None, help="Optional V8 procedural AIME+Olympiad-Physics jsonl (e.g. data/v8_olympiad_math_physics_tasks.jsonl)")
    ap.add_argument("--v5-data", default=os.path.join(ROOT, "data", "rlvr_v5_mega_tasks.jsonl"))
    ap.add_argument("--w-stdin", type=float, default=0.60, help="Fraction of round tasks from V6 stdin-algo")
    ap.add_argument("--w-v7", type=float, default=0.0, help="Fraction of round tasks from V7 math+physics")
    ap.add_argument("--w-v8", type=float, default=0.0, help="Fraction of round tasks from V8 AIME+Olympiad-Physics")
    ap.add_argument("--w-math", type=float, default=0.20, help="Fraction of round tasks from V5 math_nt_recurrence")
    ap.add_argument("--out", default=os.path.join(ROOT, "adapters", "looped_qwen3_v2_rlvr"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tasks-per-round", type=int, default=60)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--max-train-seq", type=int, default=1152)
    ap.add_argument("--train-passes", type=int, default=2, help="Primary recurrent passes T during RLVR rollouts & updates")
    ap.add_argument("--multi-depth", action="store_true", help="When train-passes>=3, jointly update T and T-1 sequentially on the shared detached stem (zero extra VRAM!)")
    ap.add_argument("--aux-depth-w", type=float, default=0.35, help="Loss weight on auxiliary depth T-1 when --multi-depth is set")
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--lr-gates", type=float, default=2e-4)
    ap.add_argument("--lr-lora", type=float, default=6e-5)
    ap.add_argument("--beta-kl", type=float, default=0.08, help="Forward KL anchor weight vs bit-exact frozen T=1")
    ap.add_argument("--simpo-w", type=float, default=0.35)
    ap.add_argument("--simpo-beta", type=float, default=2.0)
    ap.add_argument("--simpo-margin", type=float, default=0.50)
    ap.add_argument(
        "--concise-win-bonus",
        type=float,
        default=0.0,
        help="Optional tie-break bonus (e.g. 0.05) strictly among verified ans_ok=True wins favoring shorter proofs; never overrides correctness",
    )
    ap.add_argument(
        "--concise-pair-min-gap",
        type=int,
        default=0,
        help="When >0 and all rollouts on a task pass, emit a gentle SimPO pair (shortest_correct > longest_correct) if token gap >= this threshold",
    )
    ap.add_argument(
        "--anti-rush",
        action="store_true",
        help="Prevent CoT-rushing on raw Base: never apply SimPO against clean budget-truncated derivations and never append fake EOS to truncated rollouts",
    )
    ap.add_argument(
        "--use-cas-alu",
        action="store_true",
        help="Enable live inline SymPy `[CAS] <expr> =>` co-processor during math/physics rollouts with strict environment-token masking in PG/SimPO/KL",
    )
    ap.add_argument(
        "--cas-prob",
        type=float,
        default=0.80,
        help="Fraction of CAS-eligible math/physics tasks per round using `[CAS]` prompts+execution when --use-cas-alu is set (keeps plain-CoT sharp too!)",
    )
    ap.add_argument(
        "--cas-win-bonus",
        type=float,
        default=0.08,
        help="Tie-break bonus strictly among verified ans_ok=True wins favoring clean `[CAS]`-backed solutions (never rewards wrong answers)",
    )
    ap.add_argument("--cas-max-calls", type=int, default=16, help="Max inline `[CAS]` calls per rollout")
    ap.add_argument("--cas-no-thrash-guard", action="store_true", help="Disable ThrashGuard nudges during `--use-cas-alu` rollouts")
    ap.add_argument(
        "--early-stop-waves",
        action="store_true",
        help="Grade after each wave and skip remaining waves on tasks that already have a verified (win, finished_lose) SimPO pair or 3/3 passes (~1.5x faster RLVR!)",
    )
    ap.add_argument(
        "--compact-code-prompt",
        action="store_true",
        help="Use concise 2-4 sentence anti-essay prompt on V6 stdin/stdout tasks to eliminate verbal-planning truncation",
    )
    ap.add_argument(
        "--ponder-w",
        type=float,
        default=0.0,
        help="Optional ponder/compute regularizer weight for --arch layer_walker (e.g. 0.01 encourages early EXIT on easy tokens)",
    )
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--core-start", type=int, default=12)
    ap.add_argument("--core-end", type=int, default=22)
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    base_adp = None if (not args.base_adapter or str(args.base_adapter).lower() == "none") else args.base_adapter
    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base_m = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(tok),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=8 if args.arch in ("nested_cross_loop", "disjoint_dual_loop", "layer_walker") else 6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=512,
        ))
        if args.arch == "forward":
            lcfg: Any = LoopConfig(
                core_start=2, core_end=4, num_passes=args.train_passes, max_passes=5, t_max=5,
                entry_rank=8, mixer_rank=8, lora_rank=4, coda_lora_rank=4, coda_lora_layers=2,
                grad_checkpoint=True,
            )
            model = LoopedQwen3(base_m, lcfg)
        elif args.arch == "layer_walker":
            from layer_walker_qwen3 import LayerWalkerConfig, LayerWalkerQwen3
            lcfg = LayerWalkerConfig(
                core_start=2, core_end=6, num_blocks=2,
                num_passes=args.train_passes, max_passes=5, t_max=5,
                entry_rank=8, mixer_rank=6, rev_mixer_rank=6,
                router_hidden=16, coda_feedback=True, coda_fb_rank=8,
                lora_rank=4, coda_lora_rank=4, coda_lora_layers=2,
                grad_checkpoint=True,
            )
            model = LayerWalkerQwen3(base_m, lcfg)
        elif args.arch in ("nested_cross_loop", "disjoint_dual_loop"):
            from multi_loop_qwen3 import MultiLoopConfig, MultiLoopPingPongQwen3
            topo = "nested_cross" if args.arch == "nested_cross_loop" else "disjoint_dual"
            lcfg = MultiLoopConfig(
                topology=topo,
                outer_start=2, outer_end=6, inner_start=3, inner_end=5,
                early_start=1, early_end=3, late_start=4, late_end=6,
                num_passes=args.train_passes, max_passes=5, t_max=5,
                entry_rank=8, inner_entry_rank=8, early_entry_rank=8, cross_bridge_rank=8,
                mixer_rank=6, rev_mixer_rank=6, inner_mixer_rank=6,
                early_mixer_rank=6, early_rev_mixer_rank=6, late_mixer_rank=6, late_rev_mixer_rank=6,
                coda_feedback=True, coda_fb_rank=8,
                lora_rank=4, inner_lora_rank=4, early_lora_rank=4, late_lora_rank=4, coda_lora_rank=4, coda_lora_layers=2,
                grad_checkpoint=True,
            )
            model = MultiLoopPingPongQwen3(base_m, lcfg)
        elif args.arch == "soft_boundary_pingpong":
            lcfg = SoftBoundaryPingPongConfig(
                core_start=2, core_end=4, span_start=1, span_end=5,
                num_passes=args.train_passes, max_passes=5, t_max=5,
                entry_rank=8, mixer_rank=6, rev_mixer_rank=6,
                coda_feedback=True, coda_fb_rank=8, boundary_router_rank=8,
                lora_rank=4, coda_lora_rank=4, coda_lora_layers=2,
                grad_checkpoint=True,
            )
            model = SoftBoundaryPingPongLoopedQwen3(base_m, lcfg)
        else:
            lcfg = PingPongConfig(
                core_start=2, core_end=4, num_passes=args.train_passes, max_passes=5, t_max=5,
                entry_rank=8, mixer_rank=6, rev_mixer_rank=6,
                coda_feedback=(args.arch == "coda_pingpong"), coda_fb_rank=8,
                lora_rank=4, coda_lora_rank=4, coda_lora_layers=2,
                grad_checkpoint=True,
            )
            model = PingPongLoopedQwen3(base_m, lcfg)
        args.rounds = 1
        args.tasks_per_round = 3
        args.K = 2
        args.bs = 2
        args.max_new = 24
        args.max_train_seq = 384
        args.grad_accum = 1
    else:
        if args.max_train_seq < args.max_new + 256:
            print(
                f"[looped-rlvr] NOTE: max_train_seq={args.max_train_seq} < max_new+256 ({args.max_new + 256}); "
                "long rollouts will be truncated during update.",
                flush=True,
            )
        with windows_nommap_safetensors():
            if args.arch == "qwen35_pingpong":
                from qwen35_pingpong import Qwen35PingPongLooped, load_qwen35_marlin_text_base
                m_path = args.base_model[len("marlin://"):] if args.base_model.startswith("marlin://") else args.base_model
                base_m, tok = load_qwen35_marlin_text_base(m_path, group_size=64, dtype=torch.bfloat16, device="cuda")
                print(f"[looped-rlvr] Loaded Qwen3.5-4B text-only Marlin INT4: {m_path}", flush=True)
            elif base_adp is None:
                base_m, tok = load_raw_4bit_base(args.base_model, for_training=True, load_in_4bit=True)
                print(f"[looped-rlvr] Loaded RAW frozen base model (NO PEFT adapter): {args.base_model}", flush=True)
            else:
                base_m, tok = load_native_model(
                    args.base_model, adapter_dir=base_adp, lora_r=16, load_in_4bit=True
                )
        if args.arch == "qwen35_pingpong":
            from qwen35_pingpong import Qwen35PingPongLooped
            lcfg = PingPongConfig(
                core_start=10, core_end=20, num_passes=args.train_passes, max_passes=5, t_max=5,
                entry_rank=28, mixer_rank=18, rev_mixer_rank=18,
                coda_feedback=True, coda_fb_rank=24,
                lora_rank=16, coda_lora_rank=16, coda_lora_layers=6,
                grad_checkpoint=True,
            )
            model = Qwen35PingPongLooped(base_m, lcfg)
        elif args.arch == "forward":
            lcfg = LoopConfig(
                core_start=12, core_end=22, num_passes=args.train_passes, max_passes=5, t_max=3,
                entry_rank=64, mixer_rank=64, lora_rank=16, coda_lora_rank=16, coda_lora_layers=6,
                grad_checkpoint=True,
            )
            model = LoopedQwen3(base_m, lcfg)
        elif args.arch == "pingpong":
            lcfg = PingPongConfig(
                core_start=12, core_end=22, num_passes=args.train_passes, max_passes=5, t_max=5,
                entry_rank=36, mixer_rank=20, rev_mixer_rank=20,
                coda_feedback=False,
                lora_rank=16, coda_lora_rank=16, coda_lora_layers=6,
                grad_checkpoint=True,
            )
            model = PingPongLoopedQwen3(base_m, lcfg)
        elif args.arch == "layer_walker":
            from layer_walker_qwen3 import LayerWalkerConfig, LayerWalkerQwen3
            lcfg = LayerWalkerConfig(
                core_start=12, core_end=24, num_blocks=3,
                num_passes=args.train_passes, max_passes=5, t_max=5,
                coda_feedback=True, grad_checkpoint=True,
            )
            model = LayerWalkerQwen3(base_m, lcfg)
        elif args.arch in ("nested_cross_loop", "disjoint_dual_loop"):
            from multi_loop_qwen3 import MultiLoopConfig, MultiLoopPingPongQwen3
            topo = "nested_cross" if args.arch == "nested_cross_loop" else "disjoint_dual"
            if topo == "nested_cross":
                lcfg = MultiLoopConfig(
                    topology="nested_cross",
                    outer_start=12, outer_end=24, inner_start=15, inner_end=21,
                    num_passes=args.train_passes, max_passes=5, t_max=5,
                    coda_feedback=True, grad_checkpoint=True,
                )
            else:
                lcfg = MultiLoopConfig(
                    topology="disjoint_dual",
                    early_start=8, early_end=14, late_start=18, late_end=24,
                    num_passes=args.train_passes, max_passes=5, t_max=5,
                    coda_feedback=True, grad_checkpoint=True,
                )
            model = MultiLoopPingPongQwen3(base_m, lcfg)
        elif args.arch == "soft_boundary_pingpong":
            lcfg = SoftBoundaryPingPongConfig(
                core_start=12, core_end=22, span_start=8, span_end=26,
                num_passes=args.train_passes, max_passes=5, t_max=5,
                entry_rank=28, mixer_rank=18, rev_mixer_rank=18,
                coda_feedback=True, coda_fb_rank=24, boundary_router_rank=32,
                lora_rank=16, coda_lora_rank=16, coda_lora_layers=6,
                grad_checkpoint=True,
            )
            model = SoftBoundaryPingPongLoopedQwen3(base_m, lcfg)
        else:
            lcfg = PingPongConfig(
                core_start=int(args.core_start), core_end=int(args.core_end), num_passes=args.train_passes, max_passes=5, t_max=5,
                entry_rank=28, mixer_rank=18, rev_mixer_rank=18,
                coda_feedback=True, coda_fb_rank=24,
                lora_rank=16, coda_lora_rank=16, coda_lora_layers=6,
                grad_checkpoint=True,
            )
            model = PingPongLoopedQwen3(base_m, lcfg)
    print(f"[looped-rlvr] Architecture: {args.arch} ({type(model).__name__})", flush=True)
    base_label = f"RAW frozen {args.base_model}" if base_adp is None else f"frozen {base_adp}"
    if args.loop_init and os.path.exists(os.path.join(args.loop_init, "loop_adapter.safetensors")):
        model.load_loop_adapter(args.loop_init)
        print(f"[looped-rlvr] Initialized loop weights from {args.loop_init} (base={base_label})", flush=True)
    else:
        print(
            f"[looped-rlvr] Pure Zero-SFT Zero-Init (step-0 T={args.train_passes} is bit-identical to {base_label}!)",
            flush=True,
        )

    dev = next(model.workspace_entry.parameters()).device
    pcounts = model.count_loop_params()
    print(f"[looped-rlvr] Trainable loop params: {pcounts} (~{pcounts['total']*4/1e6:.1f} MB fp32)", flush=True)

    pools = load_rlvr_pools(args.v6_stdin_data, args.v5_data, v7_path=args.v7_math_data, v8_path=args.v8_olympiad_data)
    print(
        f"[looped-rlvr] Curriculum pools: v6_stdin={len(pools['v6_stdin'])}, "
        f"v7_math_phys={len(pools['v7_math_phys'])}, v8_olympiad={len(pools['v8_olympiad'])}, "
        f"math_nt={len(pools['math_nt'])}, frontier_v2={len(pools['frontier_v2'])} "
        f"(weights: stdin={args.w_stdin:.2f}, v7={args.w_v7:.2f}, v8={args.w_v8:.2f}, math_nt={args.w_math:.2f}, multi_depth={args.multi_depth})",
        flush=True,
    )

    param_groups = model.build_optimizer_param_groups(lr_gates=args.lr_gates, lr_lora=args.lr_lora, weight_decay=0.01)
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    trainable_params = [p for _, p in model.loop_named_parameters()]

    rng = random.Random(args.seed)
    log_path = os.path.join(args.out, "train_looped_rlvr.log.jsonl")
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else 0
    update_depths: list[tuple[int, float]] = (
        [(args.train_passes, 1.0 - float(args.aux_depth_w)), (args.train_passes - 1, float(args.aux_depth_w))]
        if (args.multi_depth and args.train_passes >= 3)
        else [(args.train_passes, 1.0)]
    )

    cas_backend: Any = None
    if args.use_cas_alu:
        from cas_alu import CasSession, PersistentCasWorker
        cas_backend = CasSession() if args.tiny_smoke else PersistentCasWorker(timeout_s=1.5)
        print(
            f"[looped-rlvr] Symbolic Thinking v2 `[CAS]`-Native RLVR ENABLED "
            f"(cas_prob={args.cas_prob:.2f}, cas_win_bonus={args.cas_win_bonus:.2f}, "
            f"max_calls={args.cas_max_calls}, thrash_guard={not args.cas_no_thrash_guard})",
            flush=True,
        )

    try:
      for rd in range(1, args.rounds + 1):
        t_rd = time.time()
        tasks = sample_round_tasks(
            pools, args.tasks_per_round, rng,
            w_stdin=args.w_stdin, w_math=args.w_math, w_v7=args.w_v7, w_v8=args.w_v8,
        )
        print(f"\n==================== [Looped-RLVR Round {rd}/{args.rounds}] n={len(tasks)}, T={args.train_passes}, multi={args.multi_depth}, K={args.K}, cas={args.use_cas_alu} ====================", flush=True)

        p_strs: list[str] = []
        cas_flags: list[bool] = []
        for t in tasks:
            want_cas = bool(args.use_cas_alu) and (rng.random() < float(args.cas_prob))
            _, msgs, uses_cas = _prompt_any_task_cas(
                t, use_cas=want_cas, compact_code=bool(args.compact_code_prompt)
            )
            if args.arch == "qwen35_pingpong":
                try:
                    p_strs.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
                except Exception:
                    p_strs.append(prompt_string(tok, msgs))
            else:
                p_strs.append(prompt_string(tok, msgs))
            cas_flags.append(uses_cas)

        # 1. On-policy K rollouts with optional per-wave adaptive early-stop!
        # When --multi-depth & --early-stop-waves, run wave k==1 at T-1 so every task sees both T and T-1 before any early drop.
        all_outs: list[list[str]] = [[] for _ in tasks]
        all_lens: list[list[int]] = [[] for _ in tasks]
        all_cas_stats: list[list[dict[str, Any]]] = [[] for _ in tasks]
        all_grades: list[list[dict[str, Any]]] = [[] for _ in tasks]
        all_depths: list[list[int]] = [[] for _ in tasks]
        active_idxs = list(range(len(tasks)))
        t_minus_1_wave = 1 if (args.early_stop_waves and args.K >= 2) else (args.K - 1)

        for k in range(args.K):
            if not active_idxs:
                break
            torch.manual_seed(args.seed + 1000 * rd + 97 * k)
            tk = 0.0 if k == 0 else args.temp
            t_pass_k = (args.train_passes - 1) if (args.multi_depth and args.train_passes >= 3 and args.K >= 2 and k == t_minus_1_wave) else args.train_passes
            sub_p = [p_strs[i] for i in active_idxs]
            sub_cf = [cas_flags[i] for i in active_idxs]
            if args.use_cas_alu and any(sub_cf):
                outs_k, lens_k, cstats_k = generate_looped_cas_wave(
                    model, tok, sub_p, sub_cf,
                    num_passes=t_pass_k, temp=tk, max_new=args.max_new, bs=args.bs,
                    cas_backend=cas_backend,
                    enable_thrash_guard=(not args.cas_no_thrash_guard),
                    max_cas_calls=args.cas_max_calls,
                )
            else:
                outs_k, lens_k = generate_looped_batch(
                    model, tok, sub_p, num_passes=t_pass_k, temp=tk, max_new=args.max_new, bs=args.bs
                )
                cstats_k = [{"cas_enabled": False, "cas_calls": 0, "cas_ok": 0, "cas_err": 0, "thrash": 0} for _ in active_idxs]

            next_active: list[int] = []
            for orig_i, txt, nt, cs in zip(active_idxs, outs_k, lens_k, cstats_k):
                all_outs[orig_i].append(txt)
                all_lens[orig_i].append(nt)
                all_cas_stats[orig_i].append(cs)
                all_depths[orig_i].append(t_pass_k)
                g = _grade_any_task(tasks[orig_i], txt)
                all_grades[orig_i].append(g)
                if (not args.early_stop_waves) or (not should_stop_task_early(
                    all_grades[orig_i], all_lens[orig_i], max_new=args.max_new, anti_rush=bool(args.anti_rush)
                )):
                    next_active.append(orig_i)
            print(
                f"  [r{rd}] Rollout wave {k+1}/{args.K} (T={t_pass_k}, temp={tk:.2f}, n={len(active_idxs)}/{len(tasks)}) "
                f"done ({(time.time()-t_rd)/60:.1f}m)",
                flush=True,
            )
            active_idxs = next_active

        # 2. Aggregate deterministic grading & mixed-task filtering (GRPO + SimPO units)
        n_orc = 0
        n_pass_tot = 0
        n_trunc_roll = 0
        n_roll_tot = sum(len(o) for o in all_outs)
        n_roll_saved = len(tasks) * args.K - n_roll_tot
        n_cas_elig = 0
        n_cas_used = 0
        n_cas_calls = 0
        n_cas_ok = 0
        n_cas_err = 0
        n_thrash_tot = 0
        by_sf: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0])  # [n, orc, pass, rolls]
        by_depth: dict[int, list[int]] = collections.defaultdict(lambda: [0, 0])  # T -> [ok, tot]
        train_units: list[dict[str, Any]] = []
        trunc_thresh = max(1, int(args.max_new) - 2)

        for i, (t, outs_i, lens_i, cstats_i, grades_i, depths_i, cf_i) in enumerate(
            zip(tasks, all_outs, all_lens, all_cas_stats, all_grades, all_depths, cas_flags)
        ):
            sf = str(t.get("subfamily", "other"))
            grades = list(grades_i)
            oks = [bool(g["ans_ok"]) for g in grades]
            for dk, ok_k, nt_k, cs_k in zip(depths_i, oks, lens_i, cstats_i):
                by_depth[dk][0] += int(ok_k)
                by_depth[dk][1] += 1
                n_trunc_roll += int(nt_k >= trunc_thresh)
                if cs_k.get("cas_enabled"):
                    n_cas_elig += 1
                    n_cas_used += int(int(cs_k.get("cas_calls", 0)) > 0)
                    n_cas_calls += int(cs_k.get("cas_calls", 0))
                    n_cas_ok += int(cs_k.get("cas_ok", 0))
                    n_cas_err += int(cs_k.get("cas_err", 0))
                    n_thrash_tot += int(cs_k.get("thrash", 0))
            n_ok_i = sum(int(x) for x in oks)
            n_orc += int(n_ok_i > 0)
            n_pass_tot += n_ok_i
            by_sf[sf][0] += 1
            by_sf[sf][1] += int(n_ok_i > 0)
            by_sf[sf][2] += n_ok_i
            by_sf[sf][3] += len(oks)

            # Tiny-smoke synthetic unit fallback so backward/optimizer path is ALWAYS tested on CPU!
            if args.tiny_smoke and (n_ok_i == 0 or n_ok_i == len(oks)):
                grades = [
                    {"ans_ok": True, "reward": 1.0, "reason": "smoke_ok", "degen": False},
                    {"ans_ok": False, "reward": -0.2, "reason": "smoke_wrong", "degen": False},
                ][: len(outs_i)]

            u = select_contrastive_unit(
                prompt_str=p_strs[i],
                outs_i=outs_i,
                lens_i=lens_i,
                grades=grades,
                subfamily=sf,
                max_new=args.max_new,
                concise_win_bonus=args.concise_win_bonus,
                concise_pair_min_gap=int(args.concise_pair_min_gap),
                anti_rush=bool(args.anti_rush),
                cas_stats=cstats_i if cf_i else None,
                cas_win_bonus=args.cas_win_bonus if cf_i else 0.0,
                mask_cas_env=bool(cf_i),
            )
            if u is not None:
                train_units.append(u)

        n_simpo_units = sum(1 for u in train_units if u.get("use_simpo", True))
        n_pos_only_units = len(train_units) - n_simpo_units
        depth_str = ", ".join(f"T={dk}:{ok}/{tot}({100*ok/max(1,tot):.1f}%)" for dk, (ok, tot) in sorted(by_depth.items()))
        cas_str = (
            f" | CAS={n_cas_used}/{n_cas_elig}({100*n_cas_used/max(1,n_cas_elig):.0f}%), "
            f"calls={n_cas_calls}(ok={n_cas_ok},err={n_cas_err},thr={n_thrash_tot})"
            if n_cas_elig > 0
            else ""
        )
        saved_str = f", saved={n_roll_saved}/{len(tasks)*args.K}" if n_roll_saved > 0 else ""
        print(
            f"  [r{rd}] Graded {len(tasks)} tasks: Oracle@{args.K}={n_orc}/{len(tasks)} ({100*n_orc/max(1,len(tasks)):.1f}%), "
            f"pass_rate={n_pass_tot}/{n_roll_tot} ({100*n_pass_tot/max(1,n_roll_tot):.1f}%){saved_str}, "
            f"trunc={n_trunc_roll}/{n_roll_tot} ({100*n_trunc_roll/max(1,n_roll_tot):.1f}%), "
            f"mixed_units={len(train_units)} (simpo={n_simpo_units}, pos_only={n_pos_only_units}) | {depth_str}{cas_str}",
            flush=True,
        )
        for sf, (cn, co, cp, cr) in sorted(by_sf.items()):
            print(f"    {sf:28s}: oracle@{args.K}={co:2d}/{cn:2d} ({100*co/max(1,cn):5.1f}%), pass={cp:2d}/{cr:2d} ({100*cp/max(1,cr):5.1f}%)", flush=True)

        # 3. Detached-stem 64-tok chunked RLVR + SimPO + T=1 KL Update strictly on Loop Overlay!
        t_upd = time.time()
        model.train()
        rng.shuffle(train_units)
        opt.zero_grad(set_to_none=True)
        n_opt_steps = 0
        loss_sum = kl_sum = simpo_sum = 0.0
        n_simpo_eff = 0
        win_toks_sum = lose_toks_sum = trunc_units = 0
        env_masked_toks = total_comp_toks = 0
        accum_cnt = 0

        def _encode_pair(
            p_s: str, c_s: str, is_trunc: bool = False, mask_cas_env: bool = False
        ) -> tuple[torch.LongTensor, torch.Tensor | None, int, int, bool, int] | None:
            p_ids = tok.encode(p_s, add_special_tokens=False)
            c_ids, c_mask = encode_completion_with_cas_mask(tok, c_s, mask_cas_env=mask_cas_env)
            if not c_ids:
                return None
            raw_c_len = len(c_ids)
            if (not is_trunc) and c_ids[-1] != eos_id:
                c_ids = c_ids + [eos_id]
                c_mask = c_mask + [1.0]
            if len(p_ids) >= args.max_train_seq - 8:
                return None
            was_trunc = (len(p_ids) + len(c_ids)) > args.max_train_seq
            full = (p_ids + c_ids)[: args.max_train_seq]
            comp_len = len(full) - len(p_ids)
            if comp_len <= 2:
                return None
            comp_mask = c_mask[:comp_len]
            if mask_cas_env:
                n_pol = sum(1 for x in comp_mask if x > 0.5)
                if n_pol < 2:
                    return None
                n_env = comp_len - n_pol
                t_mask: torch.Tensor | None = torch.tensor([comp_mask], dtype=torch.float32) if n_env > 0 else None
            else:
                n_env = 0
                t_mask = None
            return torch.tensor([full], dtype=torch.long), t_mask, len(p_ids), raw_c_len, was_trunc, n_env

        for ui, u in enumerate(train_units):
            use_simpo = bool(u.get("use_simpo", True))
            m_cas = bool(u.get("mask_cas_env", False))
            enc_w = _encode_pair(u["prompt_str"], u["win_text"], is_trunc=bool(u.get("win_trunc", False)), mask_cas_env=m_cas)
            if enc_w is None:
                continue
            enc_l = _encode_pair(u["prompt_str"], u["lose_text"], is_trunc=bool(u.get("lose_trunc", False)), mask_cas_env=m_cas) if use_simpo else None
            if use_simpo and enc_l is None:
                continue
            win_toks_sum += enc_w[3]
            total_comp_toks += int(enc_w[0].shape[1]) - enc_w[2]
            env_masked_toks += enc_w[5]
            if enc_l is not None:
                lose_toks_sum += enc_l[3]
                total_comp_toks += int(enc_l[0].shape[1]) - enc_l[2]
                env_masked_toks += enc_l[5]
            trunc_units += int(enc_w[4] or (enc_l[4] if enc_l is not None else False))

            # Compute detached frozen T=1 stems ONCE per unit (reused across all depths in update_depths!)
            ids_w, mask_w, pl_w = enc_w[0].to(dev), (enc_w[1].to(dev) if enc_w[1] is not None else None), enc_w[2]
            sl_w = slice(pl_w - 1, ids_w.shape[1] - 1)
            tg_w = ids_w[:, pl_w:]
            stem_w = model.compute_stem(ids_w, logit_slice=sl_w, return_ref_logits=False, return_ref_hidden=True)

            stem_l = None
            mask_l = None
            if use_simpo and enc_l is not None:
                ids_l, mask_l, pl_l = enc_l[0].to(dev), (enc_l[1].to(dev) if enc_l[1] is not None else None), enc_l[2]
                sl_l = slice(pl_l - 1, ids_l.shape[1] - 1)
                tg_l = ids_l[:, pl_l:]
                stem_l = model.compute_stem(ids_l, logit_slice=sl_l, return_ref_logits=False, return_ref_hidden=True)

            unit_loss_val = 0.0
            unit_kl_val = 0.0
            unit_simpo_val = 0.0
            for t_d, w_d in update_depths:
                out_w = model.forward_from_stem(stem_w, num_passes=t_d, logit_slice=sl_w, skip_lm_head=True)
                lp_w, kl_w = chunked_token_logp_and_kl(
                    out_w["hidden"], stem_w["ref_hidden"], tg_w, model.causallm.lm_head,
                    top_k=64, chunk_size=64, token_mask=mask_w,
                )
                pg_loss = -float(u["win_adv"]) * lp_w
                if use_simpo and stem_l is not None:
                    out_l = model.forward_from_stem(stem_l, num_passes=t_d, logit_slice=sl_l, skip_lm_head=True)
                    lp_l, kl_l = chunked_token_logp_and_kl(
                        out_l["hidden"], stem_l["ref_hidden"], tg_l, model.causallm.lm_head,
                        top_k=64, chunk_size=64, token_mask=mask_l,
                    )
                    simpo_loss = -F.logsigmoid(args.simpo_beta * (lp_w - lp_l) - args.simpo_margin)
                    kl_mean = 0.5 * (kl_w + kl_l)
                    simpo_scale = float(u.get("simpo_scale", 1.0))
                    depth_loss = 0.5 * pg_loss + (args.simpo_w * simpo_scale) * simpo_loss + args.beta_kl * kl_mean
                    if args.ponder_w > 0.0 and hasattr(model, "walker_ponder_loss"):
                        depth_loss = depth_loss + float(args.ponder_w) * model.walker_ponder_loss(out_w)
                    unit_simpo_val += float(w_d) * float(simpo_loss.detach().item())
                    del out_l, lp_l, kl_l, simpo_loss
                else:
                    kl_mean = kl_w
                    depth_loss = 0.5 * pg_loss + args.beta_kl * kl_mean
                    if args.ponder_w > 0.0 and hasattr(model, "walker_ponder_loss"):
                        depth_loss = depth_loss + float(args.ponder_w) * model.walker_ponder_loss(out_w)
                (float(w_d) * depth_loss / float(args.grad_accum)).backward()

                unit_loss_val += float(w_d) * float(depth_loss.detach().item())
                unit_kl_val += float(w_d) * float(kl_mean.detach().item())
                del out_w, lp_w, kl_w, pg_loss, kl_mean, depth_loss

            loss_sum += unit_loss_val
            kl_sum += unit_kl_val
            if use_simpo:
                simpo_sum += unit_simpo_val
                n_simpo_eff += 1
            accum_cnt += 1

            del stem_w
            if stem_l is not None:
                del stem_l

            if accum_cnt % args.grad_accum == 0 or ui == len(train_units) - 1:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                n_opt_steps += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        n_eff = max(1, accum_cnt)
        rec = {
            "round": rd,
            "n_tasks": len(tasks),
            "oracle_k": round(n_orc / max(1, len(tasks)), 4),
            "pass_rate": round(n_pass_tot / max(1, n_roll_tot), 4),
            "rollouts_run": n_roll_tot,
            "rollouts_saved": n_roll_saved,
            "rollout_trunc_rate": round(n_trunc_roll / max(1, n_roll_tot), 4),
            "mixed_units": len(train_units),
            "simpo_units": n_simpo_units,
            "pos_only_units": n_pos_only_units,
            "opt_steps": n_opt_steps,
            "mean_loss": round(loss_sum / n_eff, 4),
            "mean_kl_t1": round(kl_sum / n_eff, 4),
            "mean_simpo": round(simpo_sum / max(1, n_simpo_eff), 4),
            "mean_win_toks": round(win_toks_sum / n_eff, 1),
            "mean_lose_toks": round(lose_toks_sum / max(1, n_simpo_eff), 1),
            "trunc_units": trunc_units,
            "cas_used_rate": round(n_cas_used / max(1, n_cas_elig), 4) if n_cas_elig > 0 else 0.0,
            "cas_calls": n_cas_calls,
            "cas_ok": n_cas_ok,
            "cas_err": n_cas_err,
            "thrash_tot": n_thrash_tot,
            "env_mask_frac": round(env_masked_toks / max(1, total_comp_toks), 4),
            "peak_gb": round(peak_gb, 2),
            "upd_s": round(time.time() - t_upd, 1),
            "round_min": round((time.time() - t_rd) / 60.0, 1),
        }
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")
        print(f"  [r{rd}] UPDATE DONE: {json.dumps(rec)}", flush=True)

        # Save per-round checkpoint + final
        rd_dir = os.path.join(args.out, f"round{rd}")
        save_meta = {
            "round": rd,
            "metrics": rec,
            "base_model": args.base_model,
            "base_adapter": base_adp,
            "train_passes": args.train_passes,
            "multi_depth": bool(args.multi_depth),
            "anti_rush": bool(args.anti_rush),
            "use_cas_alu": bool(args.use_cas_alu),
            "early_stop_waves": bool(args.early_stop_waves),
            "compact_code_prompt": bool(args.compact_code_prompt),
        }
        model.save_loop_adapter(rd_dir, extra_meta=save_meta)
        if rd == args.rounds:
            fin_dir = os.path.join(args.out, "final")
            model.save_loop_adapter(fin_dir, extra_meta=save_meta)
            print(f"[looped-rlvr] Saved final loop adapter -> {fin_dir}", flush=True)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        if cas_backend is not None and hasattr(cas_backend, "close"):
            cas_backend.close()

    print("[looped-rlvr] COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
