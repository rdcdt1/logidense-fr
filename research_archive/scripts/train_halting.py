"""Trained-Halting-Loop Trainer: Stage H0 SFT (SCoRe) + Stage H1 Multi-Round ReST-EM+ (HALTING_IMPL_PLAN §4).

Dedicated sibling trainer importing tested primitives from ``train_native_rlvr.py``
so active single-pass native runs stay completely untouched. Key components:
  - Dynamic vocabulary resolution via ``resolve_halting_tokens(tok)`` (Qwen3 + Qwen3.5 safe)
  - Zero-truncation KV-cached external verify->refine rollout ``run_halting_episode()``:
    reads the 1-token halt fork (``' TRUE'`` vs ``' CONTR'``) at post-``ANS:`` ``CHECK:``
    BEFORE stepping ``past_key_values``, eliminating KV-cache rollback on verifier veto
    (safe for both Qwen3 DynamicCache and Qwen3.5 hybrid Gated DeltaNet)
  - Stage H0 SFT on ``data/rlvr_tasks_halting.jsonl`` with SCoRe Turn-1 span masking
    (``labels = -100`` before ``sft_unmask_char_start``) + clamped base-KL + Kill-1 fork check
  - Stage H1 Online Multi-Round Halting ReST-EM+ with 50/50 verifier dropout, masked
    verifier-injected tokens, optional SCoRe R1 masking on multi-round winners,
    correctness-gated asymmetric ``score_halting_group``, halt-contrastive SimPO
    (premature-wrong & degenerate negatives), and direct 1-token BCE calibration
    (``lam_cal = 0.20``) at every ``CHECK:`` fork.

Usage:
  python train_halting.py --tiny-smoke --stage all --max-steps 3 --out adapters/_smoke_halt
  python train_halting.py --stage all --mode-gated --resume adapters/native_mg_v2_final \\
      --tasks data/rlvr_tasks_halting.jsonl --out adapters/native_mg_halt_v1 --no-4bit
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt
from transformers.cache_utils import DynamicCache, DynamicLayer

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from native_symbolic import (
    SYS_MODE2_HALTING,
    extract_round_text,
    opens_symbolic_native,
    score_native,
)
from reward_symbolic import score_halting_group
from train_native_rlvr import (
    ALL_LINEAR,
    CHAT_STRIP,
    is_degenerate,
    kl_k3,
    load_native_model,
    load_tasks,
    log,
    make_opt,
    masked_mean,
    prompt_string,
    ref_logps,
    save_ckpt,
    token_logps,
    train_mode,
)
from verify_soundness import verify_soundness

LONG_SUBFAMILIES = frozenset({"ordering_rank", "graph_weighted_path"})


# --------------------------------------------------------------------------- #
# Dynamic Halting Token Resolution (§4.1 — Qwen3 & Qwen3.5 safe)
# --------------------------------------------------------------------------- #
def resolve_halting_tokens(tok) -> dict[str, Any]:
    """Dynamically resolve halting-protocol token IDs (never hardcode vocab IDs)."""
    final_sp = tok(" FINAL", add_special_tokens=False)["input_ids"]
    final_raw = tok("FINAL", add_special_tokens=False)["input_ids"]
    true_sp = tok(" TRUE", add_special_tokens=False)["input_ids"]
    contra_ids = tok(" CONTRA:", add_special_tokens=False)["input_ids"]
    check_ids = tok("CHECK:", add_special_tokens=False)["input_ids"]
    step_ids = tok("STEP:", add_special_tokens=False)["input_ids"]
    nl_ids = tok("\n", add_special_tokens=False)["input_ids"]

    assert len(final_sp) == 1, f"Expected single token for ' FINAL', got {final_sp}"
    assert len(true_sp) == 1, f"Expected single token for ' TRUE', got {true_sp}"
    assert len(contra_ids) >= 1, f"Expected >=1 token for ' CONTRA:', got {contra_ids}"
    assert len(check_ids) >= 1, f"Expected >=1 token for 'CHECK:', got {check_ids}"

    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    return {
        "final_sp": final_sp[0],
        "final_raw": final_raw[0] if len(final_raw) == 1 else final_sp[0],
        "true_sp": true_sp[0],
        "contra_0": contra_ids[0],
        "contra_ids": contra_ids,
        "check_ids": check_ids,
        "check_last": check_ids[-1],
        "step_ids": step_ids,
        "nl_ids": nl_ids,
        "eos": eos_id,
        "pad": pad_id,
    }


def load_tiny_smoke_model(tok_dir: str, lora_r: int = 4):
    """Build a tiny CPU-safe Qwen3 model with real Qwen3 tokenizer + LoRA for fast smoke tests."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained(tok_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = Qwen3Config(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model = Qwen3ForCausalLM(cfg)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora_r,
            lora_alpha=2 * lora_r,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=ALL_LINEAR,
        ),
    )
    model.enable_input_require_grads()
    return model, tok


def _halting_messages(task: dict) -> list[dict]:
    if "messages_mode2" in task and task["messages_mode2"]:
        return task["messages_mode2"]
    return [
        {"role": "system", "content": SYS_MODE2_HALTING},
        {"role": "user", "content": task.get("prompt_mode2", task["prompt"])},
    ]


# --------------------------------------------------------------------------- #
# SCoRe SFT Encoding (§2.3 & §4.3)
# --------------------------------------------------------------------------- #
def encode_halting_sft(
    tok,
    messages: list[dict],
    target_sft: str,
    unmask_char_start: int,
    max_len: int,
) -> dict[str, torch.Tensor] | None:
    """Tokenize prompt + target with SCoRe masking (labels=-100 before unmask_char_start)."""
    p_str = prompt_string(tok, messages)
    u = max(0, min(int(unmask_char_start or 0), len(target_sft)))
    prefix_str = p_str + target_sft[:u]
    suffix_str = target_sft[u:] + (tok.eos_token or "")

    prefix_ids = tok(prefix_str, add_special_tokens=False)["input_ids"]
    if len(prefix_ids) >= max_len - 8:
        return None
    suffix_ids = tok(suffix_str, add_special_tokens=False)["input_ids"]
    full = (prefix_ids + suffix_ids)[:max_len]
    mask_len = min(len(prefix_ids), len(full))
    if mask_len >= len(full):
        return None
    labels = [-100] * mask_len + full[mask_len:]
    return {
        "input_ids": torch.tensor(full, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


# --------------------------------------------------------------------------- #
# Zero-Truncation KV-Cached Incremental Decoding (§4.2)
# --------------------------------------------------------------------------- #
def _sample_next_tokens_batch(logits_2d: torch.Tensor, temp: float = 0.75, top_p: float = 0.95) -> list[int]:
    if temp <= 0.0:
        return torch.argmax(logits_2d, dim=-1).tolist()
    scaled = logits_2d.float() / max(temp, 1e-5)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        remove = cdf > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        denom = sorted_probs.sum(dim=-1, keepdim=True)
        safe = denom > 0
        norm_probs = torch.where(safe, sorted_probs / denom.clamp(min=1e-12), probs)
        picks = torch.multinomial(norm_probs, num_samples=1)
        chosen = sorted_idx.gather(-1, picks).squeeze(-1)
        if not bool(safe.all().item()):
            fb = torch.multinomial(probs, num_samples=1).squeeze(-1)
            chosen = torch.where(safe.squeeze(-1), chosen, fb)
        return chosen.tolist()
    return torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()


def _sample_next_token(logits_1d: torch.Tensor, temp: float = 0.75, top_p: float = 0.95) -> int:
    if temp <= 0.0:
        return int(torch.argmax(logits_1d).item())
    scaled = logits_1d.float() / max(temp, 1e-5)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        remove = cdf > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        denom = sorted_probs.sum()
        if denom.item() > 0:
            sorted_probs = sorted_probs / denom
            pick = torch.multinomial(sorted_probs, num_samples=1)
            return int(sorted_idx[pick].item())
    return int(torch.multinomial(probs, num_samples=1).item())


def _trim_stop_ids(ids: list[int], stop_ids: set[int]) -> list[int]:
    out = list(ids)
    while out and out[-1] in stop_ids:
        out.pop()
    return out


def _strip_chat_controls(text: str) -> str:
    for ctl in CHAT_STRIP:
        text = text.replace(ctl, "")
    return text.strip()


@torch.no_grad()
def decode_round_incremental(
    model,
    tok,
    past_kv,
    next_logits: torch.Tensor,
    max_new: int,
    temp: float,
    stop_on_post_ans_check: bool,
    eos_id: int,
    pad_id: int | None = None,
    check_last_id: int | None = None,
    final_ids: set[int] | None = None,
    use_alu: bool = False,
    alu_stats: dict[str, Any] | None = None,
) -> tuple[list[int], Any, torch.Tensor, str]:
    """Incremental KV-cached round decoding; stops cleanly at post-ANS CHECK: or EOS."""
    r_ids: list[int] = []
    alu_mask: list[int] = []
    pending_inj: list[int] = []
    alu_fired_len = -1
    alu_hits = 0
    if use_alu:
        from symbolic_alu import check_alu_trigger
    stop_ids = {eos_id} | ({pad_id} if pad_id is not None else set())
    dev = next_logits.device

    for _ in range(max(0, max_new)):
        is_inj = False
        if pending_inj:
            tid = pending_inj.pop(0)
            is_inj = True
        else:
            tid = _sample_next_token(next_logits[0], temp=temp)
            if tid in stop_ids:
                if alu_stats is not None:
                    alu_stats["alu_mask"] = alu_mask
                    alu_stats["alu_hits"] = alu_hits
                return r_ids, past_kv, next_logits, "eos"

            # Guard: if model emits FINAL directly without CHECK: after ANS:, halt BEFORE stepping KV
            if stop_on_post_ans_check and final_ids and tid in final_ids and r_ids:
                r_so_far = tok.decode(r_ids, skip_special_tokens=False)
                if "ANS:" in r_so_far:
                    if alu_stats is not None:
                        alu_stats["alu_mask"] = alu_mask
                        alu_stats["alu_hits"] = alu_hits
                    return r_ids, past_kv, next_logits, "final_direct"

        r_ids.append(tid)
        alu_mask.append(0 if is_inj else 1)
        out = model(
            input_ids=torch.tensor([[tid]], dtype=torch.long, device=dev),
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        next_logits = out.logits[:, -1, :]

        if not is_inj:
            if stop_on_post_ans_check and (check_last_id is None or tid == check_last_id):
                r_text = tok.decode(r_ids, skip_special_tokens=False)
                ans_pos = r_text.rfind("ANS:")
                if ans_pos != -1 and "CHECK:" in r_text[ans_pos:]:
                    if alu_stats is not None:
                        alu_stats["alu_mask"] = alu_mask
                        alu_stats["alu_hits"] = alu_hits
                    return r_ids, past_kv, next_logits, "check"
            if use_alu and not pending_inj and "=" in tok.decode([tid], skip_special_tokens=False):
                r_text = tok.decode(r_ids, skip_special_tokens=False)
                if len(r_text) > alu_fired_len:
                    inj_str = check_alu_trigger(r_text)
                    if inj_str is not None:
                        inj_ids = tok(inj_str, add_special_tokens=False)["input_ids"]
                        if inj_ids:
                            pending_inj = list(inj_ids)
                            alu_fired_len = len(r_text)
                            alu_hits += 1

    if alu_stats is not None:
        alu_stats["alu_mask"] = alu_mask
        alu_stats["alu_hits"] = alu_hits
    return r_ids, past_kv, next_logits, "max_new"


@torch.no_grad()
def decode_until_str(
    model,
    tok,
    past_kv,
    next_logits: torch.Tensor,
    stop_str: str = "\n",
    max_new: int = 32,
    temp: float = 0.75,
    eos_id: int = -1,
    pad_id: int | None = None,
) -> tuple[list[int], Any, torch.Tensor, str]:
    """Decode a short self-diagnosis span until ``stop_str`` (or EOS / max_new)."""
    d_ids: list[int] = []
    stop_ids = {eos_id} | ({pad_id} if pad_id is not None else set())
    dev = next_logits.device

    for _ in range(max(0, max_new)):
        tid = _sample_next_token(next_logits[0], temp=temp)
        if tid in stop_ids:
            return d_ids, past_kv, next_logits, "eos"
        d_ids.append(tid)
        out = model(
            input_ids=torch.tensor([[tid]], dtype=torch.long, device=dev),
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        next_logits = out.logits[:, -1, :]
        if stop_str in tok.decode(d_ids, skip_special_tokens=False):
            return d_ids, past_kv, next_logits, "stop_str"

    return d_ids, past_kv, next_logits, "max_new"


@torch.no_grad()
def run_halting_episode(
    model,
    tok,
    htoks: dict[str, Any],
    prompt_str: str,
    task: dict,
    T_max: int = 4,
    r1_max: int = 384,
    r1_max_long: int = 512,
    rev_max: int = 256,
    nl_max: int = 48,
    max_len: int = 1536,
    use_verifier: bool = False,
    temp: float = 0.75,
    tau_halt: float = 0.65,
    use_alu: bool = False,
) -> tuple[list[int], list[int], dict[str, Any]]:
    """Zero-truncation KV-cached multi-round rollout (Qwen3 + Qwen3.5 GDN safe).

    Reads the 1-token halt fork ``q_t = sigmoid(logit[' TRUE'] - logit[' CONTR'])``
    at ``CHECK:`` BEFORE stepping ``past_key_values`` past ``CHECK:``, so verifier
    vetoes never require KV-cache rollback.
    """
    prefix_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    gen_ids: list[int] = []
    train_mask: list[int] = []
    round_texts: list[str] = []
    fork_records: list[dict[str, Any]] = []
    halted = False
    vetoes = 0
    aborted_spam = False
    nl_suffix = ""
    r1_gen_end = 0
    stop_ids = {htoks["eos"], htoks["pad"]}
    final_ids = {htoks["final_sp"], htoks["final_raw"]}

    dev = next(model.parameters()).device
    out = model(
        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
        use_cache=True,
        logits_to_keep=1,
    )
    past_kv = out.past_key_values
    next_logits = out.logits[:, -1, :]

    max_gen_total = max(32, max_len - len(prefix_ids) - nl_max - 8)
    is_long = task.get("subfamily") in LONG_SUBFAMILIES
    eff_r1_max = r1_max_long if is_long else r1_max

    for t in range(1, T_max + 1):
        rem = max_gen_total - len(gen_ids)
        if rem <= 8:
            break
        cap = min(eff_r1_max if t == 1 else rev_max, rem)

        rd_alu: dict[str, Any] = {}
        r_ids, past_kv, next_logits, stop_reason = decode_round_incremental(
            model,
            tok,
            past_kv,
            next_logits,
            max_new=cap,
            temp=temp,
            stop_on_post_ans_check=True,
            eos_id=htoks["eos"],
            pad_id=htoks["pad"],
            check_last_id=htoks["check_last"],
            final_ids=final_ids,
            use_alu=use_alu,
            alu_stats=rd_alu,
        )
        r_ids_trimmed = _trim_stop_ids(r_ids, stop_ids)
        r_text_raw = tok.decode(r_ids_trimmed, skip_special_tokens=False)
        r_text = _strip_chat_controls(r_text_raw)
        gen_ids.extend(r_ids)
        train_mask.extend(rd_alu["alu_mask"] if use_alu else [1] * len(r_ids))
        round_texts.append(r_text)

        # 1. Channel-aware NL/code exit at T=1 (zero bleed on non-symbolic outputs)
        if t == 1 and stop_reason == "eos" and not opens_symbolic_native(r_text):
            return gen_ids, train_mask, {
                "mode": "nl",
                "T": 1,
                "halted": True,
                "vetoes": 0,
                "aborted_spam": False,
                "rounds": round_texts,
                "nl_suffix": "",
                "forks": [],
                "r1_gen_end": len(gen_ids),
            }

        # 2. Per-round EOS-trimmed degeneration circuit breaker
        if is_degenerate(r_text_raw):
            aborted_spam = True
            break

        # Ensure KV sits cleanly at `CHECK:` if round stopped without emitting `CHECK:`
        if stop_reason != "check":
            chk_str = "\nCHECK:" if (r_text and not r_text.endswith("\n")) else "CHECK:"
            chk_ids = tok(chk_str, add_special_tokens=False)["input_ids"]
            if chk_ids and len(gen_ids) + len(chk_ids) < max_len - len(prefix_ids) - 4:
                gen_ids.extend(chk_ids)
                train_mask.extend([0] * len(chk_ids))
                out = model(
                    input_ids=torch.tensor([chk_ids], dtype=torch.long, device=dev),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv, next_logits = out.past_key_values, out.logits[:, -1, :]

        if t == 1:
            r1_gen_end = len(gen_ids)

        # 3. Read 1-token halt confidence AT 'CHECK:' BEFORE stepping past_kv
        logit_true = next_logits[0, htoks["true_sp"]].float()
        logit_contra = next_logits[0, htoks["contra_0"]].float()
        q_t = float(torch.sigmoid(logit_true - logit_contra).item())
        fork_pos = len(prefix_ids) + len(gen_ids) - 1

        if stop_reason == "final_direct":
            wants_halt = True
        else:
            wants_halt = (random.random() < q_t) if temp > 0.0 else (q_t >= tau_halt)

        v_info = verify_soundness(task["prompt"], r_text, task, native=True) if use_verifier else None
        fork_records.append({
            "t": t,
            "pos": fork_pos,
            "q_t": q_t,
            "wants_halt": wants_halt,
            "round_text": r_text,
        })

        # 4. Joint Stopping Decision (zero KV truncation on veto!)
        if wants_halt and (not use_verifier or v_info["severity"] in ("pass", "soft")):
            commit_ids = [htoks["true_sp"], htoks["final_sp"]]
            gen_ids.extend(commit_ids)
            train_mask.extend([1, 1])
            out = model(
                input_ids=torch.tensor([commit_ids], dtype=torch.long, device=dev),
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv, next_logits = out.past_key_values, out.logits[:, -1, :]
            halted = True
            break

        if wants_halt and use_verifier and v_info["severity"] == "hard":
            vetoes += 1
            if t < T_max:
                fb = f" CONTRA: {v_info['diag'] or 're-verify'}\n"
                fb_ids = tok(fb, add_special_tokens=False)["input_ids"]
                gen_ids.extend(fb_ids)
                train_mask.extend([0] * len(fb_ids))  # masked harness injection!
                out = model(
                    input_ids=torch.tensor([fb_ids], dtype=torch.long, device=dev),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv, next_logits = out.past_key_values, out.logits[:, -1, :]
                continue

        # Intrinsic backtrack (wants_halt == False)
        if t < T_max:
            if use_verifier and v_info is not None and v_info["severity"] == "hard":
                fb = f" CONTRA: {v_info['diag'] or 're-verify'}\n"
                fb_ids = tok(fb, add_special_tokens=False)["input_ids"]
                gen_ids.extend(fb_ids)
                train_mask.extend([0] * len(fb_ids))
                out = model(
                    input_ids=torch.tensor([fb_ids], dtype=torch.long, device=dev),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv, next_logits = out.past_key_values, out.logits[:, -1, :]
            else:
                # Model emits its own ' CONTRA: <self_diag>\n' (unmasked, train_mask = 1)
                c_ids = list(htoks["contra_ids"])
                gen_ids.extend(c_ids)
                train_mask.extend([1] * len(c_ids))
                out = model(
                    input_ids=torch.tensor([c_ids], dtype=torch.long, device=dev),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                d_ids, past_kv, next_logits, d_reason = decode_until_str(
                    model,
                    tok,
                    out.past_key_values,
                    out.logits[:, -1, :],
                    stop_str="\n",
                    max_new=32,
                    temp=temp,
                    eos_id=htoks["eos"],
                    pad_id=htoks["pad"],
                )
                gen_ids.extend(d_ids)
                train_mask.extend([1] * len(d_ids))
                if d_reason != "stop_str" and htoks["nl_ids"]:
                    nl_toks = list(htoks["nl_ids"])
                    gen_ids.extend(nl_toks)
                    train_mask.extend([0] * len(nl_toks))
                    out = model(
                        input_ids=torch.tensor([nl_toks], dtype=torch.long, device=dev),
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                    past_kv, next_logits = out.past_key_values, out.logits[:, -1, :]

    # Bounded NL readout after FINAL (<= nl_max tokens)
    if halted and not aborted_spam and nl_max > 0:
        nl_ids, _, _, _ = decode_round_incremental(
            model,
            tok,
            past_kv,
            next_logits,
            max_new=nl_max,
            temp=0.0,
            stop_on_post_ans_check=False,
            eos_id=htoks["eos"],
            pad_id=htoks["pad"],
        )
        gen_ids.extend(nl_ids)
        train_mask.extend([1] * len(nl_ids))
        nl_suffix = _strip_chat_controls(tok.decode(_trim_stop_ids(nl_ids, stop_ids), skip_special_tokens=False))

    return gen_ids, train_mask, {
        "mode": "sym",
        "T": len(round_texts),
        "halted": halted,
        "vetoes": vetoes,
        "aborted_spam": aborted_spam,
        "rounds": round_texts,
        "nl_suffix": nl_suffix,
        "forks": fork_records,
        "r1_gen_end": r1_gen_end,
    }


class _PreallocDynamicLayer(DynamicLayer):
    """In-place preallocated KV layer eliminating per-token torch.cat fragmentation on 8GB WDDM."""

    def __init__(self, init_cap: int = 1408):
        super().__init__()
        self._init_cap = max(64, int(init_cap))
        self._k_buf: torch.Tensor | None = None
        self._v_buf: torch.Tensor | None = None
        self._len = 0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        b, h, s, d = key_states.shape
        cap = max(self._init_cap, s + 256)
        self.dtype, self.device = key_states.dtype, key_states.device
        self._k_buf = torch.empty((b, h, cap, d), dtype=self.dtype, device=self.device)
        self._v_buf = torch.empty((b, h, cap, d), dtype=self.dtype, device=self.device)
        self._len = 0
        self.keys = self._k_buf[:, :, :0, :]
        self.values = self._v_buf[:, :, :0, :]
        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        n = key_states.shape[-2]
        end = self._len + n
        if end > self._k_buf.shape[-2]:
            new_cap = max(end + 256, self._k_buf.shape[-2] + 512)
            b, h, _, d = self._k_buf.shape
            nk = torch.empty((b, h, new_cap, d), dtype=self.dtype, device=self.device)
            nv = torch.empty((b, h, new_cap, d), dtype=self.dtype, device=self.device)
            nk[:, :, :self._len, :] = self._k_buf[:, :, :self._len, :]
            nv[:, :, :self._len, :] = self._v_buf[:, :, :self._len, :]
            self._k_buf, self._v_buf = nk, nv
        self._k_buf[:, :, self._len:end, :] = key_states
        self._v_buf[:, :, self._len:end, :] = value_states
        self._len = end
        self.keys = self._k_buf[:, :, :end, :]
        self.values = self._v_buf[:, :, :end, :]
        return self.keys, self.values

    def get_seq_length(self) -> int:
        return self._len if self.is_initialized else 0

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = self._len - abs(max_length)
        if self._len > max_length:
            self._len = max(0, max_length)
            self.keys = self._k_buf[:, :, :self._len, :]
            self.values = self._v_buf[:, :, :self._len, :]

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self.is_initialized and self._k_buf is not None:
            self._k_buf = self._k_buf.index_select(0, indices)
            self._v_buf = self._v_buf.index_select(0, indices)
            self.keys = self._k_buf[:, :, :self._len, :]
            self.values = self._v_buf[:, :, :self._len, :]


def _make_prealloc_cache(model, init_cap: int):
    base_cfg = model.config.get_text_config(decoder=True)
    layer_types = getattr(base_cfg, "layer_types", None)
    if getattr(base_cfg, "model_type", "") == "qwen3_5_text" or (
        isinstance(layer_types, list) and "linear_attention" in layer_types
    ):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache
        return Qwen3_5DynamicCache(base_cfg)
    n_layers = int(base_cfg.num_hidden_layers)
    cache = DynamicCache()
    cache.layers = [_PreallocDynamicLayer(init_cap=init_cap) for _ in range(n_layers)]
    return cache


def _compact_kv_batch(past_kv, attn_mask, next_logits, next_pos, active, keep_slots):
    if not keep_slots:
        return None, None, None, [], []
    if len(keep_slots) == len(active):
        return past_kv, attn_mask, next_logits, next_pos, active
    keep_t = torch.tensor(keep_slots, dtype=torch.long, device=attn_mask.device)
    if hasattr(past_kv, "batch_select_indices"):
        past_kv.batch_select_indices(keep_t)
    elif hasattr(past_kv, "reorder_cache"):
        past_kv.reorder_cache(keep_t)
    else:
        raise AttributeError(f"Cache {type(past_kv).__name__} supports neither batch_select_indices nor reorder_cache")
    attn_mask = attn_mask[keep_t]
    next_logits = next_logits[keep_t]
    next_pos = [next_pos[s] for s in keep_slots]
    active = [active[s] for s in keep_slots]
    return past_kv, attn_mask, next_logits, next_pos, active


@torch.no_grad()
def _ingest_chunks_batched(model, past_kv, attn_mask, next_logits, next_pos, chunks, pad_id, dev):
    """Left-pad variable-length per-lane chunks and advance batched DynamicCache in one forward pass."""
    m_len = max((len(c) for c in chunks), default=0)
    if m_len == 0:
        return past_kv, attn_mask, next_logits, next_pos
    c_ids, c_mask, c_pos = [], [], []
    updated_slots = []
    for s, c in enumerate(chunks):
        pad_n = m_len - len(c)
        c_ids.append([pad_id] * pad_n + c)
        c_mask.append([0] * pad_n + [1] * len(c))
        c_pos.append([0] * pad_n + list(range(next_pos[s], next_pos[s] + len(c))))
        if c:
            next_pos[s] += len(c)
            updated_slots.append(s)
    c_mask_t = torch.tensor(c_mask, dtype=torch.long, device=dev)
    attn_mask = torch.cat([attn_mask, c_mask_t], dim=1)
    out = model(
        input_ids=torch.tensor(c_ids, dtype=torch.long, device=dev),
        attention_mask=attn_mask,
        position_ids=torch.tensor(c_pos, dtype=torch.long, device=dev),
        past_key_values=past_kv,
        use_cache=True,
        logits_to_keep=1,
    )
    past_kv = out.past_key_values
    if len(updated_slots) == len(chunks):
        next_logits = out.logits[:, -1, :].clone()
    else:
        for s in updated_slots:
            next_logits[s] = out.logits[s, -1, :]
    return past_kv, attn_mask, next_logits, next_pos


@torch.no_grad()
def _decode_batched_loop(
    model,
    tok,
    past_kv,
    attn_mask: torch.Tensor,
    next_logits: torch.Tensor,
    next_pos: list[int],
    caps: list[int],
    temp: float,
    eos_id: int,
    pad_id: int,
    stop_on_post_ans_check: bool = False,
    check_last_id: int | None = None,
    final_ids: set[int] | None = None,
    stop_str: str | None = None,
    use_alu: bool = False,
    alu_stats: dict[str, Any] | None = None,
) -> tuple[list[list[int]], list[str], Any, torch.Tensor, torch.Tensor, list[int]]:
    """Lockstep batched KV-cached decoding with interior mask=0 for finished/idle lanes."""
    n_lanes = len(caps)
    dev = next_logits.device
    stop_ids = {eos_id, pad_id}
    out_ids: list[list[int]] = [[] for _ in range(n_lanes)]
    reasons: list[str] = ["max_new"] * n_lanes
    live = [s for s in range(n_lanes) if caps[s] > 0]
    max_cap = max(caps, default=0)

    pending_inj: list[list[int]] = [[] for _ in range(n_lanes)]
    alu_masks: list[list[int]] = [[] for _ in range(n_lanes)]
    alu_hits: list[int] = [0] * n_lanes
    alu_fired_len: list[int] = [-1] * n_lanes
    if use_alu:
        from symbolic_alu import check_alu_trigger

    for step_idx in range(max_cap):
        live = [s for s in live if len(out_ids[s]) < caps[s]]
        if not live:
            break
        if step_idx > 0 and step_idx % 32 == 0 and dev.type == "cuda":
            if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 700_000_000:
                torch.cuda.empty_cache()

        step_lanes: list[tuple[int, int, bool]] = []
        samp_lanes: list[int] = []
        for s in live:
            if pending_inj[s]:
                step_lanes.append((s, pending_inj[s].pop(0), True))
            else:
                samp_lanes.append(s)

        if samp_lanes:
            live_t = torch.tensor(samp_lanes, dtype=torch.long, device=dev)
            sampled = _sample_next_tokens_batch(next_logits.index_select(0, live_t), temp=temp)
            for s, tid in zip(samp_lanes, sampled):
                if tid in stop_ids:
                    reasons[s] = "eos"
                    continue
                if stop_on_post_ans_check and final_ids and tid in final_ids and out_ids[s]:
                    if "ANS:" in tok.decode(out_ids[s], skip_special_tokens=False):
                        reasons[s] = "final_direct"
                        continue
                step_lanes.append((s, tid, False))

        if not step_lanes:
            break

        step_map = {s: (tid, is_inj) for s, tid, is_inj in step_lanes}
        step_ids, step_mask, step_pos = [], [], []
        for s in range(n_lanes):
            if s in step_map:
                tid, is_inj = step_map[s]
                out_ids[s].append(tid)
                alu_masks[s].append(0 if is_inj else 1)
                step_ids.append([tid])
                step_mask.append([1])
                step_pos.append([next_pos[s]])
                next_pos[s] += 1
            else:
                step_ids.append([pad_id])
                step_mask.append([0])
                step_pos.append([0])

        attn_mask = torch.cat([attn_mask, torch.tensor(step_mask, dtype=torch.long, device=dev)], dim=1)
        out = model(
            input_ids=torch.tensor(step_ids, dtype=torch.long, device=dev),
            attention_mask=attn_mask,
            position_ids=torch.tensor(step_pos, dtype=torch.long, device=dev),
            past_key_values=past_kv,
            use_cache=True,
            logits_to_keep=1,
        )
        past_kv = out.past_key_values
        if len(step_lanes) == n_lanes:
            next_logits = out.logits[:, -1, :].clone()
        else:
            for s, _, _ in step_lanes:
                next_logits[s] = out.logits[s, -1, :]

        next_live: list[int] = []
        for s, tid, is_inj in step_lanes:
            if is_inj:
                next_live.append(s)
                continue
            done_s = False
            if stop_on_post_ans_check and (check_last_id is None or tid == check_last_id):
                r_text = tok.decode(out_ids[s], skip_special_tokens=False)
                ans_pos = r_text.rfind("ANS:")
                if ans_pos != -1 and "CHECK:" in r_text[ans_pos:]:
                    reasons[s] = "check"
                    done_s = True
            elif stop_str is not None:
                if stop_str in tok.decode(out_ids[s], skip_special_tokens=False):
                    reasons[s] = "stop_str"
                    done_s = True
            if not done_s:
                if use_alu and not pending_inj[s] and "=" in tok.decode([tid], skip_special_tokens=False):
                    r_text = tok.decode(out_ids[s], skip_special_tokens=False)
                    if len(r_text) > alu_fired_len[s]:
                        inj_str = check_alu_trigger(r_text)
                        if inj_str is not None:
                            inj_ids = tok(inj_str, add_special_tokens=False)["input_ids"]
                            if inj_ids:
                                pending_inj[s] = list(inj_ids)
                                alu_fired_len[s] = len(r_text)
                                alu_hits[s] += 1
                next_live.append(s)
        live = next_live

    if alu_stats is not None:
        alu_stats["alu_masks"] = alu_masks
        alu_stats["alu_hits"] = alu_hits
    return out_ids, reasons, past_kv, attn_mask, next_logits, next_pos


@torch.no_grad()
def run_halting_episodes_batched(
    model,
    tok,
    htoks: dict[str, Any],
    specs: list[tuple[str, dict, bool]],
    T_max: int = 4,
    r1_max: int = 384,
    r1_max_long: int = 512,
    rev_max: int = 256,
    nl_max: int = 48,
    max_len: int = 1536,
    temp: float = 0.75,
    tau_halt: float = 0.65,
    use_alu: bool = False,
) -> list[tuple[list[int], list[int], dict[str, Any]]]:
    """Batched multi-round KV-cached rollout with exact parity to ``run_halting_episode``.

    Each entry in ``specs`` is ``(prompt_str, task, use_verifier)``. Uses left-padded
    prefill, explicit ``position_ids``, interior mask=0 for uneven round ends, and
    ``DynamicCache.batch_select_indices`` compaction as episodes finish.
    """
    if not specs:
        return []
    if len(specs) == 1:
        p_str, task, use_verif = specs[0]
        return [run_halting_episode(
            model, tok, htoks, p_str, task,
            T_max=T_max, r1_max=r1_max, r1_max_long=r1_max_long,
            rev_max=rev_max, nl_max=nl_max, max_len=max_len,
            use_verifier=use_verif, temp=temp, tau_halt=tau_halt, use_alu=use_alu,
        )]

    stop_ids = {htoks["eos"], htoks["pad"]}
    final_ids = {htoks["final_sp"], htoks["final_raw"]}
    pad_id = htoks["pad"]
    dev = next(model.parameters()).device

    states: list[dict[str, Any]] = []
    for p_str, task, use_verif in specs:
        prefix_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        is_long = task.get("subfamily") in LONG_SUBFAMILIES
        states.append({
            "task": task,
            "use_verifier": use_verif,
            "prefix_ids": prefix_ids,
            "gen_ids": [],
            "train_mask": [],
            "rounds": [],
            "forks": [],
            "mode": "sym",
            "halted": False,
            "vetoes": 0,
            "aborted_spam": False,
            "nl_suffix": "",
            "r1_gen_end": 0,
            "max_gen_total": max(32, max_len - len(prefix_ids) - nl_max - 8),
            "eff_r1_max": r1_max_long if is_long else r1_max,
        })

    # Chunked left-padded batched prefill (256-tok chunks cap bs=8 MLP/SDPA peak even at L=951)
    max_p = max(len(st["prefix_ids"]) for st in states)
    p_ids = [[pad_id] * (max_p - len(st["prefix_ids"])) + st["prefix_ids"] for st in states]
    p_mask = [[0] * (max_p - len(st["prefix_ids"])) + [1] * len(st["prefix_ids"]) for st in states]
    full_p_ids = torch.tensor(p_ids, dtype=torch.long, device=dev)
    attn_mask = torch.tensor(p_mask, dtype=torch.long, device=dev)
    pos_ids = (attn_mask.cumsum(-1) - 1).clamp(min=0)
    next_pos = [len(st["prefix_ids"]) for st in states]

    init_cap = max_p + max(st["max_gen_total"] for st in states) + nl_max + 96
    past_kv = _make_prealloc_cache(model, init_cap=init_cap)
    next_logits = None
    for s in range(0, max_p, 256):
        e = min(s + 256, max_p)
        c_mask = attn_mask[:, :e]
        # Avoid all-zero attention rows for lanes still entirely inside left-padding (prevents NaN in unused K/V)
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
    if dev.type == "cuda" and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 700_000_000:
        torch.cuda.empty_cache()
    active = list(range(len(states)))

    for t in range(1, T_max + 1):
        if not active:
            break
        keep_slots = [s for s, ep in enumerate(active) if states[ep]["max_gen_total"] - len(states[ep]["gen_ids"]) > 8]
        past_kv, attn_mask, next_logits, next_pos, active = _compact_kv_batch(
            past_kv, attn_mask, next_logits, next_pos, active, keep_slots
        )
        if not active:
            break

        caps = [
            min(states[ep]["eff_r1_max"] if t == 1 else rev_max, states[ep]["max_gen_total"] - len(states[ep]["gen_ids"]))
            for ep in active
        ]
        rd_alu: dict[str, Any] = {}
        r_ids_list, reasons, past_kv, attn_mask, next_logits, next_pos = _decode_batched_loop(
            model, tok, past_kv, attn_mask, next_logits, next_pos,
            caps=caps, temp=temp, eos_id=htoks["eos"], pad_id=pad_id,
            stop_on_post_ans_check=True, check_last_id=htoks["check_last"], final_ids=final_ids,
            use_alu=use_alu, alu_stats=rd_alu,
        )

        # 1-2. Process round outputs: NL exit & degeneration breaker
        survive_slots: list[int] = []
        r_texts: dict[int, str] = {}
        r_reasons: dict[int, str] = {}
        for s, ep in enumerate(active):
            st = states[ep]
            r_ids = r_ids_list[s]
            stop_reason = reasons[s]
            r_ids_trimmed = _trim_stop_ids(r_ids, stop_ids)
            r_text_raw = tok.decode(r_ids_trimmed, skip_special_tokens=False)
            r_text = _strip_chat_controls(r_text_raw)
            st["gen_ids"].extend(r_ids)
            st["train_mask"].extend(rd_alu["alu_masks"][s] if use_alu else [1] * len(r_ids))
            st["rounds"].append(r_text)

            if t == 1 and stop_reason == "eos" and not opens_symbolic_native(r_text):
                st["mode"] = "nl"
                st["halted"] = True
                st["r1_gen_end"] = len(st["gen_ids"])
                continue
            if is_degenerate(r_text_raw):
                st["aborted_spam"] = True
                continue
            survive_slots.append(s)
            r_texts[ep] = r_text
            r_reasons[ep] = stop_reason

        past_kv, attn_mask, next_logits, next_pos, active = _compact_kv_batch(
            past_kv, attn_mask, next_logits, next_pos, active, survive_slots
        )
        if not active:
            break

        # Ensure KV sits cleanly at CHECK: for lanes that stopped without emitting CHECK:
        chk_chunks: list[list[int]] = []
        for ep in active:
            st = states[ep]
            r_text = r_texts[ep]
            if r_reasons[ep] != "check":
                chk_str = "\nCHECK:" if (r_text and not r_text.endswith("\n")) else "CHECK:"
                chk_ids = tok(chk_str, add_special_tokens=False)["input_ids"]
                if chk_ids and len(st["gen_ids"]) + len(chk_ids) < max_len - len(st["prefix_ids"]) - 4:
                    st["gen_ids"].extend(chk_ids)
                    st["train_mask"].extend([0] * len(chk_ids))
                    chk_chunks.append(chk_ids)
                else:
                    chk_chunks.append([])
            else:
                chk_chunks.append([])
        past_kv, attn_mask, next_logits, next_pos = _ingest_chunks_batched(
            model, past_kv, attn_mask, next_logits, next_pos, chk_chunks, pad_id, dev
        )

        # 3-4. Fork calibration readout & stopping decision per active lane
        commit_chunks: list[list[int]] = []
        halt_slots: list[int] = []
        cont_slots: list[int] = []
        self_diag_eps: set[int] = set()

        for s, ep in enumerate(active):
            st = states[ep]
            if t == 1:
                st["r1_gen_end"] = len(st["gen_ids"])
            logit_true = next_logits[s, htoks["true_sp"]].float()
            logit_contra = next_logits[s, htoks["contra_0"]].float()
            q_t = float(torch.sigmoid(logit_true - logit_contra).item())
            fork_pos = len(st["prefix_ids"]) + len(st["gen_ids"]) - 1

            if r_reasons[ep] == "final_direct":
                wants_halt = True
            else:
                wants_halt = (random.random() < q_t) if temp > 0.0 else (q_t >= tau_halt)

            use_verif = st["use_verifier"]
            task = st["task"]
            r_text = r_texts[ep]
            v_info = verify_soundness(task["prompt"], r_text, task, native=True) if use_verif else None
            st["forks"].append({
                "t": t,
                "pos": fork_pos,
                "q_t": q_t,
                "wants_halt": wants_halt,
                "round_text": r_text,
            })

            if wants_halt and (not use_verif or v_info["severity"] in ("pass", "soft")):
                commit_ids = [htoks["true_sp"], htoks["final_sp"]]
                st["gen_ids"].extend(commit_ids)
                st["train_mask"].extend([1, 1])
                st["halted"] = True
                commit_chunks.append(commit_ids)
                halt_slots.append(s)
            elif wants_halt and use_verif and v_info["severity"] == "hard":
                st["vetoes"] += 1
                if t < T_max:
                    fb = f" CONTRA: {v_info['diag'] or 're-verify'}\n"
                    fb_ids = tok(fb, add_special_tokens=False)["input_ids"]
                    st["gen_ids"].extend(fb_ids)
                    st["train_mask"].extend([0] * len(fb_ids))
                    commit_chunks.append(fb_ids)
                    cont_slots.append(s)
                else:
                    commit_chunks.append([])
            else:
                if t < T_max:
                    if use_verif and v_info is not None and v_info["severity"] == "hard":
                        fb = f" CONTRA: {v_info['diag'] or 're-verify'}\n"
                        fb_ids = tok(fb, add_special_tokens=False)["input_ids"]
                        st["gen_ids"].extend(fb_ids)
                        st["train_mask"].extend([0] * len(fb_ids))
                        commit_chunks.append(fb_ids)
                        cont_slots.append(s)
                    else:
                        c_ids = list(htoks["contra_ids"])
                        st["gen_ids"].extend(c_ids)
                        st["train_mask"].extend([1] * len(c_ids))
                        commit_chunks.append(c_ids)
                        cont_slots.append(s)
                        self_diag_eps.add(ep)
                else:
                    commit_chunks.append([])

        past_kv, attn_mask, next_logits, next_pos = _ingest_chunks_batched(
            model, past_kv, attn_mask, next_logits, next_pos, commit_chunks, pad_id, dev
        )

        # Bounded greedy NL readout for lanes that halted this round (before compacting them out)
        if halt_slots and nl_max > 0:
            halt_set = set(halt_slots)
            nl_caps = [nl_max if s in halt_set else 0 for s in range(len(active))]
            nl_ids_list, _, past_kv, attn_mask, next_logits, next_pos = _decode_batched_loop(
                model, tok, past_kv, attn_mask, next_logits, next_pos,
                caps=nl_caps, temp=0.0, eos_id=htoks["eos"], pad_id=pad_id,
                stop_on_post_ans_check=False,
            )
            for s in halt_slots:
                st = states[active[s]]
                nl_ids = nl_ids_list[s]
                st["gen_ids"].extend(nl_ids)
                st["train_mask"].extend([1] * len(nl_ids))
                st["nl_suffix"] = _strip_chat_controls(
                    tok.decode(_trim_stop_ids(nl_ids, stop_ids), skip_special_tokens=False)
                )

        # Compact batch to ONLY episodes continuing to round t+1
        past_kv, attn_mask, next_logits, next_pos, active = _compact_kv_batch(
            past_kv, attn_mask, next_logits, next_pos, active, cont_slots
        )
        if not active:
            break

        # Intrinsic self-diagnosis spans (' CONTRA: <self_diag>\n') for blind/soft backtracks
        if self_diag_eps:
            d_caps = [32 if ep in self_diag_eps else 0 for ep in active]
            if any(d_caps):
                d_ids_list, d_reasons, past_kv, attn_mask, next_logits, next_pos = _decode_batched_loop(
                    model, tok, past_kv, attn_mask, next_logits, next_pos,
                    caps=d_caps, temp=temp, eos_id=htoks["eos"], pad_id=pad_id,
                    stop_on_post_ans_check=False, stop_str="\n",
                )
                nl_fix_chunks: list[list[int]] = []
                for s, ep in enumerate(active):
                    if ep in self_diag_eps:
                        st = states[ep]
                        st["gen_ids"].extend(d_ids_list[s])
                        st["train_mask"].extend([1] * len(d_ids_list[s]))
                        if d_reasons[s] != "stop_str" and htoks["nl_ids"]:
                            nl_toks = list(htoks["nl_ids"])
                            st["gen_ids"].extend(nl_toks)
                            st["train_mask"].extend([0] * len(nl_toks))
                            nl_fix_chunks.append(nl_toks)
                        else:
                            nl_fix_chunks.append([])
                    else:
                        nl_fix_chunks.append([])
                past_kv, attn_mask, next_logits, next_pos = _ingest_chunks_batched(
                    model, past_kv, attn_mask, next_logits, next_pos, nl_fix_chunks, pad_id, dev
                )

    del past_kv, attn_mask, next_logits
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    results = []
    for st in states:
        results.append((
            st["gen_ids"],
            st["train_mask"],
            {
                "mode": st["mode"],
                "T": len(st["rounds"]),
                "halted": st["halted"],
                "vetoes": st["vetoes"],
                "aborted_spam": st["aborted_spam"],
                "rounds": st["rounds"],
                "nl_suffix": st["nl_suffix"],
                "forks": st["forks"],
                "r1_gen_end": st["r1_gen_end"],
            },
        ))
    return results


# --------------------------------------------------------------------------- #
# Calibration Metrics & Kill-1 Fork Probe (§4.3 & §6.3)
# --------------------------------------------------------------------------- #
def _compute_ece_brier(probs: list[float], labels: list[float], n_bins: int = 10) -> tuple[float, float]:
    if not probs:
        return 0.0, 0.0
    n = len(probs)
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idxs:
            continue
        avg_p = sum(probs[i] for i in idxs) / len(idxs)
        avg_y = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_p - avg_y)
    return round(ece, 4), round(brier, 4)


@torch.no_grad()
def eval_fork_calibration(model, tok, htoks: dict[str, Any], val_tasks: list[dict], max_len: int = 1536) -> dict[str, float]:
    """Kill-1 synthetic fork probe: P(TRUE | clean R1) vs P(CONTR | flawed R1)."""
    _train_mode(model, False)
    dev = next(model.parameters()).device
    q_clean_list: list[float] = []
    q_corrupt_list: list[float] = []

    for task in val_tasks:
        c_pref = task.get("corrupted_r1_prefix")
        if not c_pref:
            continue
        p_str = prompt_string(tok, _halting_messages(task))
        # Clean prefix up through `\nCHECK:`
        g1 = task.get("gold_trace_1r", "")
        idx_chk = g1.rfind("\nCHECK:")
        if idx_chk == -1:
            continue
        clean_pref = g1[: idx_chk + len("\nCHECK:")]

        for pref, bucket in ((clean_pref, q_clean_list), (c_pref, q_corrupt_list)):
            ids = tok(p_str + pref, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
            logits = model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev)).logits
            lt = logits[0, -1, htoks["true_sp"]].float()
            lc = logits[0, -1, htoks["contra_0"]].float()
            bucket.append(float(torch.sigmoid(lt - lc).item()))

    probs = q_clean_list + q_corrupt_list
    labels = [1.0] * len(q_clean_list) + [0.0] * len(q_corrupt_list)
    ece, brier = _compute_ece_brier(probs, labels)
    p_true_clean = sum(q_clean_list) / max(1, len(q_clean_list))
    p_contra_flawed = sum(1.0 - q for q in q_corrupt_list) / max(1, len(q_corrupt_list))
    return {
        "n_pairs": len(q_corrupt_list),
        "p_true_clean": round(p_true_clean, 4),
        "p_contra_flawed": round(p_contra_flawed, 4),
        "ece": ece,
        "brier": brier,
    }


def _round_validity_label(task: dict, round_text: str) -> float:
    if is_degenerate(round_text):
        return 0.0
    d = score_native(task["prompt"], extract_round_text(round_text), task)
    ok = d["ans_correct"] and d["process_score"] >= 0.85 and d["hallucination_penalty"] == 0.0
    return 1.0 if ok else 0.0


def compute_fork_bce_loss(
    logits: torch.Tensor,
    forks: list[dict[str, Any]],
    task: dict,
    htoks: dict[str, Any],
) -> torch.Tensor | None:
    """Direct 1-token BCEWithLogits calibration loss on every CHECK: fork (§4.3)."""
    if not forks:
        return None
    seq_len = logits.shape[1]
    losses = []
    for rec in forks:
        pos = int(rec["pos"])
        if 0 <= pos < seq_len:
            y_t = _round_validity_label(task, rec["round_text"])
            margin = logits[0, pos, htoks["true_sp"]].float() - logits[0, pos, htoks["contra_0"]].float()
            target = torch.tensor(y_t, dtype=torch.float32, device=logits.device)
            losses.append(F.binary_cross_entropy_with_logits(margin, target))
    if not losses:
        return None
    return torch.stack(losses).mean()


def compute_fork_bce_from_hidden(
    h: torch.Tensor,
    lm_head,
    forks: list[dict[str, Any]],
    task: dict,
    htoks: dict[str, Any],
) -> torch.Tensor | None:
    """Exact equivalent of ``compute_fork_bce_loss`` projecting only the fork positions."""
    if not forks:
        return None
    seq_len = h.shape[1]
    valid = [(int(rec["pos"]), rec["round_text"]) for rec in forks if 0 <= int(rec["pos"]) < seq_len]
    if not valid:
        return None
    idx = torch.tensor([p for p, _ in valid], dtype=torch.long, device=h.device)
    fork_lg = lm_head(h[:, idx, :])
    losses = []
    for j, (_, r_txt) in enumerate(valid):
        y_t = _round_validity_label(task, r_txt)
        margin = fork_lg[0, j, htoks["true_sp"]].float() - fork_lg[0, j, htoks["contra_0"]].float()
        target = torch.tensor(y_t, dtype=torch.float32, device=h.device)
        losses.append(F.binary_cross_entropy_with_logits(margin, target))
    return torch.stack(losses).mean()


# --------------------------------------------------------------------------- #
# Stage H0: Backtracking & Halting Cold-Start SFT with SCoRe Masking (§4.3)
# --------------------------------------------------------------------------- #
def _sample_stratified(tasks: list[dict], n: int, seed: int) -> list[dict]:
    if n <= 0 or not tasks:
        return []
    if n >= len(tasks):
        return list(tasks)
    rng = random.Random(seed)
    by_fam: dict[str, list[dict]] = collections.defaultdict(list)
    for t in tasks:
        by_fam[t["family"]].append(t)
    per = max(1, n // max(1, len(by_fam)))
    out = []
    for fam in sorted(by_fam):
        grp = list(by_fam[fam])
        out.extend(rng.sample(grp, min(per, len(grp))))
    rng.shuffle(out)
    return out[:n]


def run_stage_h0(model, tok, htoks, cold, train, val, args, telf, out: Path):
    items = list(cold) + _sample_stratified(train, args.s0_extra, seed=999)
    n_2r = sum(1 for it in items if it.get("halting_mode") == "2round_backtrack")
    log(
        f"[stage_h0] {len(items)} items ({len(cold)} coldstart + {len(items) - len(cold)} train; "
        f"2round={n_2r} [{100*n_2r/max(1,len(items)):.1f}%]), kl_beta={args.kl_beta}, "
        f"lr={args.lr_h0}, max_len={args.max_len}"
    )

    _train_mode(model, True)
    opt = make_opt(model, args.lr_h0)
    rng = random.Random(999)
    order = items[:]
    rng.shuffle(order)

    dev = next(model.parameters()).device
    step, micro, smoothed, t0 = 0, 0, None, time.time()
    kl_sum, kl_n = 0.0, 0
    opt.zero_grad()

    for it in order:
        enc = encode_halting_sft(
            tok,
            _halting_messages(it),
            it.get("target_sft", it["gold_trace_1r"]),
            int(it.get("sft_unmask_char_start", 0)),
            args.max_len,
        )
        if enc is None:
            continue
        ids = enc["input_ids"].unsqueeze(0).to(dev)
        labs = enc["labels"].unsqueeze(0).to(dev)
        logits = model(input_ids=ids).logits
        logp, _ = token_logps(logits, ids)
        mask = (labs[:, 1:] != -100).float()
        if mask.sum().item() < 1:
            continue
        loss = -masked_mean(logp, mask)
        if args.kl_beta > 0:
            kl = kl_k3(logp, ref_logps(model, ids), mask)
            loss = loss + args.kl_beta * kl
            kl_sum += kl.item()
            kl_n += 1

        (loss / args.grad_accum).backward()
        micro += 1
        lv = float(loss.item())
        smoothed = lv if smoothed is None else 0.9 * smoothed + 0.1 * lv

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 5 == 0 or step <= 3:
                log(
                    f"[h0] step {step} loss {lv:.4f} smooth {smoothed:.4f} "
                    f"kl {kl_sum / max(kl_n, 1):.4f} ({(time.time() - t0) / max(step, 1):.2f}s/step)"
                )
                telf.write(json.dumps({
                    "tag": "h0", "step": step, "loss": lv,
                    "smooth": smoothed, "kl": kl_sum / max(kl_n, 1), "t": time.time(),
                }) + "\n")
                telf.flush()
            if args.max_steps and step >= args.max_steps:
                log(f"[h0] --max-steps {args.max_steps} reached")
                break
            if args.s0_stop_loss and smoothed <= args.s0_stop_loss and step >= args.s0_min_steps:
                log(f"[h0] stop-loss {args.s0_stop_loss} reached (smooth {smoothed:.4f})")
                break

    if micro % args.grad_accum != 0 and (not args.max_steps or step < args.max_steps):
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        step += 1

    save_ckpt(model, tok, str(out / "stage_h0"))
    log(f"[h0] saved -> {out / 'stage_h0'} ({step} steps, smooth {smoothed or 0.0:.4f})")

    if not args.max_steps:
        cal = eval_fork_calibration(model, tok, htoks, val, max_len=args.max_len)
        log(f"[h0] Kill-1 fork probe: {json.dumps(cal)}")
        telf.write(json.dumps({"tag": "h0_kill1", **cal, "t": time.time()}) + "\n")
        telf.flush()
        if not args.skip_gates and cal["n_pairs"] > 0:
            if cal["p_contra_flawed"] < 0.65 or cal["p_true_clean"] < 0.80:
                log("KILL 1 FAILED: fork calibration below threshold (P(CONTR|flawed)>=0.65, P(TRUE|clean)>=0.80)")
                raise SystemExit(1)
    return step


# --------------------------------------------------------------------------- #
# Stage H1: Online Multi-Round Halting ReST-EM+ (§4.3)
# --------------------------------------------------------------------------- #
def _select_simpo_negative(scored: list[dict], best_idx: int, r_lose: float) -> int | None:
    """Rank SimPO negatives per HALTING_IMPL_PLAN §4.3 priority."""
    best_T = scored[best_idx]["T"]
    cands = []
    for i, s in enumerate(scored):
        if i == best_idx:
            continue
        if (not s["V"]) and s["halted"] and s["T"] == 1:
            prio = 1  # premature wrong FINAL (highest priority!)
        elif s["degenerate"] or s["p_dup"] > 0.0:
            prio = 2  # degenerate or stalling
        elif (not s["V"]) and s["reward"] <= r_lose:
            prio = 3  # wrong / hallucinated
        elif s["V"] and s["T"] >= best_T + 2:
            prio = 4  # efficiency contrast (over-thinker)
        else:
            continue
        cands.append((prio, s["reward"], i))
    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1]))
    return cands[0][2]


GC_REENTRANT = os.environ.get("HALTING_GC_REENTRANT", "0") == "1"


def _train_mode(model, training: bool):
    # bnb 4-bit + non-reentrant GC recompute deadlocks on a side CUDA stream
    # under Windows WDDM (observed: hours-long hang in Linear4bit.forward during
    # backward recompute). Reentrant recompute is synchronous on the same stream.
    train_mode(model, training)
    if training and GC_REENTRANT:
        model.gradient_checkpointing_disable()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})


def _token_logps_chunked(logits, input_ids, chunk: int = 128):
    # Same values as train_native_rlvr.token_logps, but the fp32 [L, vocab]
    # log_softmax buffer is recomputed per 128-token chunk in backward instead
    # of being saved for the whole sequence — required for 8GB VRAM.
    lg = logits[:, :-1, :]
    tg = input_ids[:, 1:]
    seq = lg.shape[1]

    def _ce(l, t):
        return -F.cross_entropy(
            l.float().reshape(-1, l.size(-1)), t.reshape(-1), reduction="none"
        ).view_as(t)

    if seq <= chunk:
        return _ce(lg, tg), tg
    parts = []
    for s in range(0, seq, chunk):
        e = min(s + chunk, seq)
        l, t = lg[:, s:e, :], tg[:, s:e]
        parts.append(_ckpt(_ce, l, t, use_reentrant=GC_REENTRANT) if l.requires_grad else _ce(l, t))
    return torch.cat(parts, dim=1), tg


def _chunked_lm_logps(model, input_ids, chunk: int = 128):
    """Project hidden states through lm_head + cross_entropy in 128-token chunks.

    Never materializes the full [1, L, vocab] logits tensor (~371 MiB bf16 +
    371 MiB grad at L=1280), cutting 8GB training peak VRAM by >1.5 GiB while
    keeping exact mathematical parity with ``token_logps(model(input_ids).logits)``.
    """
    base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = base_causal.model(input_ids=input_ids, use_cache=False).last_hidden_state
    lm_head = base_causal.lm_head
    hs = h[:, :-1, :]
    tg = input_ids[:, 1:]
    seq = hs.shape[1]

    def _proj_ce(h_slice, t_slice):
        lg = lm_head(h_slice)
        return -F.cross_entropy(
            lg.float().reshape(-1, lg.size(-1)), t_slice.reshape(-1), reduction="none"
        ).view_as(t_slice)

    if seq <= chunk:
        return _proj_ce(hs, tg), h, lm_head
    parts = []
    for s in range(0, seq, chunk):
        e = min(s + chunk, seq)
        hs_c, tg_c = hs[:, s:e, :], tg[:, s:e]
        parts.append(_ckpt(_proj_ce, hs_c, tg_c, use_reentrant=GC_REENTRANT) if hs_c.requires_grad else _proj_ce(hs_c, tg_c))
    return torch.cat(parts, dim=1), h, lm_head


def _pack_episode_tensors(
    prefix_ids: list[int],
    gen_ids: list[int],
    train_mask: list[int],
    eos_id: int,
    halted: bool,
    max_len: int,
) -> tuple[list[int], list[int]]:
    ids = list(prefix_ids) + list(gen_ids)
    mask = [0] * len(prefix_ids) + list(train_mask)
    if halted and eos_id is not None:
        ids.append(eos_id)
        mask.append(1)
    ids = ids[:max_len]
    mask = mask[:max_len]
    return ids, mask


def _build_h1_pool(train: list[dict], round_idx: int, args) -> list[dict]:
    seed_off = int(getattr(args, "seed_offset", 0) or 0)
    rng = random.Random(999 + seed_off + 101 * round_idx)
    if args.max_steps:
        n_smoke = max(4, args.grad_accum * args.max_steps)
        return rng.sample(train, min(n_smoke, len(train)))

    curr_spec = (getattr(args, "curriculum", "") or "").strip()
    if curr_spec:
        # Weak-family forward curriculum: e.g. "arithmetic:0.35,ordering:0.25,graph:0.20,disjunctive:0.07,set:0.07,logic:0.06"
        weights: dict[str, float] = {}
        for part in curr_spec.split(","):
            part = part.strip()
            if ":" not in part:
                continue
            fam, w_s = part.split(":", 1)
            weights[fam.strip()] = max(0.0, float(w_s.strip()))
        tot_w = sum(weights.values())
        if tot_w > 0:
            cap = (args.tier_cap_r1 if round_idx == 1 else args.tier_cap) or len(train)
            he_frac = 0.65 if round_idx == 1 else 0.78
            # Weak subfamilies get 2x sampling priority within their family
            priority_subfams = {"arith_composite", "arith_state_trace", "arith_modular", "graph_weighted_path", "ordering_rank"}
            by_fam: dict[str, list[dict]] = collections.defaultdict(list)
            for t in train:
                by_fam[t.get("family", "other")].append(t)

            pool: list[dict] = []
            used_ids: set[str] = set()
            for fam, w in weights.items():
                n_fam = max(1, int(round(cap * (w / tot_w))))
                f_tasks = list(by_fam.get(fam, []))
                if not f_tasks:
                    continue
                # Split hard/extreme vs medium and prioritize weak subfamilies
                he = [t for t in f_tasks if t.get("difficulty") in ("hard", "extreme")]
                med = [t for t in f_tasks if t.get("difficulty") == "medium"]
                rng.shuffle(he)
                rng.shuffle(med)
                # Put priority subfamilies toward front with soft interleaving (2:1)
                def _order_prio(lst: list[dict]) -> list[dict]:
                    hi = [t for t in lst if t.get("subfamily") in priority_subfams]
                    lo = [t for t in lst if t.get("subfamily") not in priority_subfams]
                    out: list[dict] = []
                    i = j = 0
                    while i < len(hi) or j < len(lo):
                        for _ in range(2):
                            if i < len(hi):
                                out.append(hi[i]); i += 1
                        if j < len(lo):
                            out.append(lo[j]); j += 1
                    return out
                he = _order_prio(he)
                med = _order_prio(med)
                n_he = min(len(he), int(round(he_frac * n_fam)))
                n_med = min(len(med), n_fam - n_he)
                picked = he[:n_he] + med[:n_med]
                if len(picked) < n_fam:
                    rem = [t for t in (he[n_he:] + med[n_med:]) if t["id"] not in {x["id"] for x in picked}]
                    picked.extend(rem[: n_fam - len(picked)])
                for t in picked:
                    if t["id"] not in used_ids:
                        pool.append(t)
                        used_ids.add(t["id"])
            rng.shuffle(pool)
            pool = pool[:cap]
            fam_cnt = collections.Counter(t.get("family") for t in pool)
            log(f"[h1-r{round_idx}] curriculum pool n={len(pool)} dist={dict(fam_cnt)}")
            return pool

    if round_idx == 1:
        pool = [t for t in train if t["difficulty"] in ("medium", "hard")]
        cap = min(args.tier_cap_r1, len(pool)) if args.tier_cap_r1 else len(pool)
        return rng.sample(pool, cap) if cap < len(pool) else pool
    # Rounds 2+: 70% hard/extreme, 30% medium
    hard_ext = [t for t in train if t["difficulty"] in ("hard", "extreme")]
    med = [t for t in train if t["difficulty"] == "medium"]
    cap = args.tier_cap or len(train)
    n_he = min(len(hard_ext), int(round(0.70 * cap)))
    n_med = min(len(med), cap - n_he)
    pool = rng.sample(hard_ext, n_he) + rng.sample(med, n_med)
    rng.shuffle(pool)
    return pool


@torch.no_grad()
def evaluate_halting(
    model,
    tok,
    htoks: dict[str, Any],
    val_tasks: list[dict],
    args,
    use_verifier: bool = False,
) -> dict[str, Any]:
    """Evaluate pass@1 vs loop@T (blind or gold-free verifier) + ECE/Brier."""
    _train_mode(model, False)
    n = max(1, len(val_tasks))
    p1_ok = loop_ok = loop_valid = c_to_w = w_to_c = prem_wrong = deg_n = 0
    t_sum = 0
    fork_probs: list[float] = []
    fork_labels: list[float] = []
    bs = int(getattr(args, "rollout_bs", 8 if torch.cuda.is_available() else 1) or 1)
    ordered_val = sorted(val_tasks, key=lambda t: len(t["prompt"])) if bs > 1 else val_tasks

    for i in range(0, len(ordered_val), max(1, bs)):
        batch_tasks = ordered_val[i : i + max(1, bs)]
        specs = [(prompt_string(tok, _halting_messages(t)), t, use_verifier) for t in batch_tasks]
        batch_out = run_halting_episodes_batched(
            model,
            tok,
            htoks,
            specs,
            T_max=args.tmax,
            r1_max=args.round1_max_new,
            r1_max_long=args.round1_max_new_long,
            rev_max=args.rev_max_new,
            nl_max=args.nl_max_new,
            max_len=args.max_len,
            temp=0.0,
            tau_halt=args.tau_halt,
            use_alu=bool(getattr(args, "use_alu", False)),
        )
        for task, (_, _, info) in zip(batch_tasks, batch_out):
            rounds = info["rounds"]
            r1_txt = rounds[0] if rounds else ""
            rf_txt = (rounds[-1] + ("\n" + info["nl_suffix"] if info["nl_suffix"] else "")) if rounds else ""

            d1 = score_native(task["prompt"], extract_round_text(r1_txt), task)
            df = score_native(task["prompt"], extract_round_text(rf_txt), task)
            c1 = bool(d1["ans_correct"])
            cf = bool(df["ans_correct"])
            vf = bool(cf and df["process_score"] >= 0.85 and df["hallucination_penalty"] == 0.0 and not info["aborted_spam"])

            p1_ok += int(c1)
            loop_ok += int(cf)
            loop_valid += int(vf)
            c_to_w += int(c1 and not cf)
            w_to_c += int((not c1) and cf)
            prem_wrong += int((not c1) and info["halted"] and info["T"] == 1)
            deg_n += int(info["aborted_spam"])
            t_sum += info["T"]

            for rec in info["forks"]:
                fork_probs.append(float(rec["q_t"]))
                fork_labels.append(_round_validity_label(task, rec["round_text"]))

    ece, brier = _compute_ece_brier(fork_probs, fork_labels)
    n_wrong_p1 = max(1, len(val_tasks) - p1_ok)
    return {
        "n": len(val_tasks),
        "use_verifier": use_verifier,
        "pass1_acc": round(p1_ok / n, 4),
        "loop_acc": round(loop_ok / n, 4),
        "loop_valid": round(loop_valid / n, 4),
        "delta_pp": round(100.0 * (loop_ok - p1_ok) / n, 2),
        "mean_T": round(t_sum / n, 3),
        "c_to_w": c_to_w,
        "w_to_c": w_to_c,
        "c_to_w_rate": round(c_to_w / n, 4),
        "prem_wrong_halt_rate": round(prem_wrong / n_wrong_p1, 4),
        "degen_rate": round(deg_n / n, 4),
        "ece": ece,
        "brier": brier,
    }


def run_h1_round(model, tok, htoks, train, args, round_idx: int, telf) -> int:
    tag = f"h1-r{round_idx}"
    pool = _build_h1_pool(train, round_idx, args)
    n_blind_k = max(1, int(round(args.K * args.blind_frac))) if args.K > 1 else 1
    log(
        f"[{tag}] rollout {len(pool)} tasks x K={args.K} "
        f"(blind={n_blind_k}, verif={args.K - n_blind_k}), T_max={args.tmax}, "
        f"r1_max={args.round1_max_new}/{args.round1_max_new_long}, rev_max={args.rev_max_new}"
    )

    _train_mode(model, False)
    t0 = time.time()
    winners: list[dict[str, Any]] = []
    n_pairs = 0
    n_deg = 0
    n_vetoes = 0
    mean_T_sum = 0
    total_gen_toks = 0
    rollout_bs = int(getattr(args, "rollout_bs", 8 if torch.cuda.is_available() else 1) or 1)
    tasks_per_batch = max(1, rollout_bs // max(1, args.K))
    # Sort pool by prompt length when batching multiple tasks so paired tasks have
    # near-identical prefix lengths (eliminates cross-task left-padding waste & KV bloat).
    work_pool = sorted(pool, key=lambda t: len(t["prompt"])) if tasks_per_batch > 1 else pool
    done_tasks = 0

    for bi in range(0, len(work_pool), tasks_per_batch):
        batch_tasks = work_pool[bi : bi + tasks_per_batch]
        specs: list[tuple[str, dict, bool]] = []
        prefix_map: list[list[int]] = []
        for task in batch_tasks:
            p_str = prompt_string(tok, _halting_messages(task))
            prefix_map.append(tok(p_str, add_special_tokens=False)["input_ids"])
            for k in range(args.K):
                specs.append((p_str, task, k >= n_blind_k))

        use_alu_flag = bool(getattr(args, "use_alu", False))
        if rollout_bs <= 1:
            batch_episodes = [
                run_halting_episode(
                    model, tok, htoks, p_str, task,
                    T_max=args.tmax, r1_max=args.round1_max_new,
                    r1_max_long=args.round1_max_new_long, rev_max=args.rev_max_new,
                    nl_max=args.nl_max_new, max_len=args.max_len,
                    use_verifier=use_verif, temp=args.temp, tau_halt=args.tau_halt,
                    use_alu=use_alu_flag,
                )
                for p_str, task, use_verif in specs
            ]
        else:
            batch_episodes = run_halting_episodes_batched(
                model, tok, htoks, specs,
                T_max=args.tmax, r1_max=args.round1_max_new,
                r1_max_long=args.round1_max_new_long, rev_max=args.rev_max_new,
                nl_max=args.nl_max_new, max_len=args.max_len,
                temp=args.temp, tau_halt=args.tau_halt,
                use_alu=use_alu_flag,
            )

        for ti, task in enumerate(batch_tasks):
            prefix_ids = prefix_map[ti]
            rollouts = batch_episodes[ti * args.K : (ti + 1) * args.K]
            for gen_ids, _, info in rollouts:
                n_vetoes += info["vetoes"]
                mean_T_sum += info["T"]
                total_gen_toks += len(gen_ids)

            scored = score_halting_group(
                task,
                [
                    {
                        "rounds": info["rounds"],
                        "halted": info["halted"],
                        "vetoes": info["vetoes"],
                        "aborted_spam": info["aborted_spam"],
                        "nl_suffix": info["nl_suffix"],
                    }
                    for _, _, info in rollouts
                ],
                T_max=args.tmax,
                native=True,
            )
            n_deg += sum(1 for s in scored if s["degenerate"])

            order = sorted(range(len(scored)), key=lambda i: scored[i]["reward"], reverse=True)
            best_idx = next((i for i in order if not scored[i]["degenerate"]), order[0])
            is_winner = (scored[best_idx]["reward"] >= args.r_win and not scored[best_idx]["degenerate"])

            if is_winner:
                pos_gen, pos_mask, pos_info = rollouts[best_idx]
                pos_mask = list(pos_mask)
                # SCoRe Round-1 protection on multi-round winners: mask failed R1 draft tokens
                if args.score_mask_r1 and pos_info["T"] >= 2 and pos_info["r1_gen_end"] > 0:
                    r1_ok = _round_validity_label(task, pos_info["rounds"][0]) > 0.5
                    if not r1_ok:
                        end_m = min(pos_info["r1_gen_end"], len(pos_mask))
                        for j in range(end_m):
                            pos_mask[j] = 0

                neg_idx = _select_simpo_negative(scored, best_idx, args.r_lose)
                neg_entry = None
                if neg_idx is not None:
                    neg_gen, neg_mask, neg_info = rollouts[neg_idx]
                    neg_entry = {
                        "gen_ids": neg_gen,
                        "train_mask": list(neg_mask),
                        "halted": neg_info["halted"],
                        "forks": neg_info["forks"],
                    }
                    n_pairs += 1

                winners.append({
                    "task": task,
                    "prefix_ids": prefix_ids,
                    "gen_ids": pos_gen,
                    "train_mask": pos_mask,
                    "halted": pos_info["halted"],
                    "forks": pos_info["forks"],
                    "neg": neg_entry,
                })
            elif args.tiny_smoke and len(winners) < max(2, args.grad_accum * args.max_steps):
                # Smoke-test fallback ONLY (random tiny weights can't solve tasks yet):
                # pair gold 1R trace as positive with rollout 0 as negative to verify full update path
                g1 = task["gold_trace_1r"]
                g1_ids = tok(g1, add_special_tokens=False)["input_ids"]
                chk_pos = g1.rfind("\nCHECK:")
                f_pos = len(prefix_ids) + len(tok(g1[: chk_pos + len("\nCHECK:")], add_special_tokens=False)["input_ids"]) - 1 if chk_pos != -1 else len(prefix_ids)
                neg_gen, neg_mask, neg_info = rollouts[0]
                winners.append({
                    "task": task,
                    "prefix_ids": prefix_ids,
                    "gen_ids": g1_ids,
                    "train_mask": [1] * len(g1_ids),
                    "halted": True,
                    "forks": [{"t": 1, "pos": f_pos, "q_t": 0.5, "wants_halt": True, "round_text": g1}],
                    "neg": {
                        "gen_ids": neg_gen,
                        "train_mask": list(neg_mask) if any(neg_mask) else [1] * len(neg_gen),
                        "halted": neg_info["halted"],
                        "forks": neg_info["forks"],
                    },
                })
                n_pairs += 1
        done_tasks += len(batch_tasks)
        if len(work_pool) >= 20 and (done_tasks % 10 == 0 or done_tasks == len(work_pool)):
            el = max(1e-3, time.time() - t0)
            mem_s = ""
            if torch.cuda.is_available():
                mem_s = f", vram={torch.cuda.memory_allocated()/1024**3:.2f}/{torch.cuda.memory_reserved()/1024**3:.2f}GiB"
            log(
                f"[{tag}] rollout {done_tasks}/{len(work_pool)} "
                f"({total_gen_toks / el:.1f} tok/s, winners={len(winners)}, pairs={n_pairs}{mem_s}, "
                f"elapsed={el/60:.1f}m)"
            )

    roll_dt = max(1e-3, time.time() - t0)
    n_roll = max(1, len(pool) * args.K)
    log(
        f"[{tag}] rollout+grade {roll_dt:.1f}s ({total_gen_toks} toks, {total_gen_toks / roll_dt:.1f} tok/s): "
        f"winners={len(winners)}/{len(pool)}, pairs={n_pairs}, degen={n_deg}, "
        f"vetoes={n_vetoes}, mean_T={mean_T_sum / n_roll:.2f}"
    )
    telf.write(json.dumps({
        "tag": tag, "winners": len(winners), "pairs": n_pairs,
        "degenerate": n_deg, "vetoes": n_vetoes,
        "mean_T": round(mean_T_sum / n_roll, 3), "tasks": len(pool),
        "gen_toks": total_gen_toks, "tok_s": round(total_gen_toks / roll_dt, 2),
        "t": time.time(),
    }) + "\n")
    telf.flush()

    if not winners:
        log(f"[{tag}] NO winners — skipping update")
        return 0

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _train_mode(model, True)
    opt = make_opt(model, args.lr_lora_rl)
    rng = random.Random(999 + round_idx)
    rng.shuffle(winners)

    dev = next(model.parameters()).device
    step, micro, t0 = 0, 0, time.time()
    kl_sum, cal_sum, sim_sum, upd_n = 0.0, 0.0, 0.0, 0
    opt.zero_grad()

    for w in winners:
        pos_ids, pos_mask_list = _pack_episode_tensors(
            w["prefix_ids"], w["gen_ids"], w["train_mask"], htoks["eos"], w["halted"], args.max_len
        )
        if len(pos_ids) < 2 or sum(pos_mask_list[1:]) == 0:
            continue
        pos_t = torch.tensor([pos_ids], dtype=torch.long, device=dev)
        pos_mask = torch.tensor([pos_mask_list[1:]], dtype=torch.float32, device=dev)

        # Decoupled 2-pass SimPO + chunked lm_head/CE + precomputed ref_logps (8GB VRAM):
        # neg scalar logp and frozen-base ref_lp are computed first under eval+no_grad
        # so neither full [1, L, vocab] logits nor two autograd graphs ever coexist.
        neg = w["neg"]
        neg_t = neg_mask = None
        lp_neg_val = None
        if neg is not None and args.lam_pref > 0:
            neg_ids, neg_mask_list = _pack_episode_tensors(
                w["prefix_ids"], neg["gen_ids"], neg["train_mask"], htoks["eos"], neg["halted"], args.max_len
            )
            if len(neg_ids) >= 2 and sum(neg_mask_list[1:]) > 0:
                neg_t = torch.tensor([neg_ids], dtype=torch.long, device=dev)
                neg_mask = torch.tensor([neg_mask_list[1:]], dtype=torch.float32, device=dev)

        ref_lp = None
        if neg_t is not None or args.kl_beta > 0:
            model.eval()
            with torch.no_grad():
                if neg_t is not None:
                    _nlp, _, _ = _chunked_lm_logps(model, neg_t)
                    lp_neg_val = float(masked_mean(_nlp, neg_mask).item())
                    del _nlp
                if args.kl_beta > 0:
                    with model.disable_adapter():
                        ref_lp, _, _ = _chunked_lm_logps(model, pos_t)
            model.train()

        logp, h_pos, lm_head = _chunked_lm_logps(model, pos_t)
        lp_pos = masked_mean(logp, pos_mask)
        loss = -lp_pos
        sim_g = 0.0
        if lp_neg_val is not None:
            margin_val = args.beta_sim * (float(lp_pos.detach().item()) - lp_neg_val - args.gamma)
            sim_g = args.lam_pref * args.beta_sim * float(torch.sigmoid(torch.tensor(-margin_val)).item())
            sim_sum += float(-F.logsigmoid(torch.tensor(margin_val)).item())
            loss = loss - sim_g * lp_pos

        if args.kl_beta > 0 and ref_lp is not None:
            kl = kl_k3(logp, ref_lp, pos_mask)
            loss = loss + args.kl_beta * kl
            kl_sum += float(kl.item())

        if args.lam_cal > 0:
            cal_pos = compute_fork_bce_from_hidden(h_pos, lm_head, w["forks"], w["task"], htoks)
            if cal_pos is not None:
                loss = loss + args.lam_cal * cal_pos
                cal_sum += float(cal_pos.item())

        loss_val = float(loss.item())
        if not math.isfinite(loss_val):
            log(f"[{tag}] ABORT: non-finite pos loss ({loss_val})")
            raise SystemExit(2)
        (loss / args.grad_accum).backward()
        del h_pos, logp, loss, ref_lp

        if neg_t is not None:
            nlogp, h_neg, lm_head = _chunked_lm_logps(model, neg_t)
            lp_neg = masked_mean(nlogp, neg_mask)
            loss_neg = sim_g * lp_neg
            if args.lam_cal > 0:
                cal_neg = compute_fork_bce_from_hidden(h_neg, lm_head, neg["forks"], w["task"], htoks)
                if cal_neg is not None:
                    loss_neg = loss_neg + args.lam_cal * cal_neg
                    cal_sum += float(cal_neg.item())
            if not math.isfinite(float(loss_neg.item())):
                log(f"[{tag}] ABORT: non-finite neg loss")
                raise SystemExit(2)
            (loss_neg / args.grad_accum).backward()
            loss_val += float(loss_neg.item())
            del h_neg, nlogp, loss_neg
        micro += 1
        upd_n += 1

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 5 == 0 or step <= 3:
                log(
                    f"[{tag}] upd {step} loss {loss_val:.4f} "
                    f"kl {kl_sum / max(upd_n, 1):.4f} cal {cal_sum / max(upd_n, 1):.4f} "
                    f"simpo {sim_sum / max(upd_n, 1):.4f} ({(time.time() - t0) / max(step, 1):.2f}s/step)"
                )
            if step >= 5 and kl_sum / max(upd_n, 1) > 6.0:
                log(f"[{tag}] ABORT: mean KL {kl_sum / max(upd_n, 1):.3f} > 6.0")
                raise SystemExit(2)
            if args.max_steps and step >= args.max_steps:
                break

    if micro % args.grad_accum != 0 and (not args.max_steps or step < args.max_steps):
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
        opt.step()
        opt.zero_grad()
        step += 1

    log(
        f"[{tag}] update done: {step} steps, mean_kl={kl_sum / max(upd_n, 1):.4f}, "
        f"mean_cal={cal_sum / max(upd_n, 1):.4f} ({time.time() - t0:.1f}s)"
    )
    telf.write(json.dumps({
        "tag": f"{tag}_upd", "steps": step,
        "mean_kl": round(kl_sum / max(upd_n, 1), 4),
        "mean_cal": round(cal_sum / max(upd_n, 1), 4),
        "t": time.time(),
    }) + "\n")
    telf.flush()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return step


# --------------------------------------------------------------------------- #
# CLI Entry Point (mirrors train_native_rlvr.py)
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--tasks", default=str(ROOT / "data/rlvr_tasks_halting.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "adapters/native_mg_halt_v1"))
    ap.add_argument("--stage", default="all", choices=["h0", "h1", "0", "2", "all"])
    ap.add_argument("--resume", default=None)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--skip-gates", action="store_true")
    ap.add_argument("--mode-gated", action="store_true", default=True,
                    help="Mode-gated ONLY (SYS_MODE2_HALTING; zero NL bleed by construction)")

    # Halting rollout budgets (§4.1)
    ap.add_argument("--tmax", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=512, help="upper single-round cap (used as long cap)")
    ap.add_argument("--round1-max-new", type=int, default=384)
    ap.add_argument("--round1-max-new-long", type=int, default=512)
    ap.add_argument("--rev-max-new", type=int, default=256)
    ap.add_argument("--nl-max-new", type=int, default=48)
    ap.add_argument("--max-len", type=int, default=1536)

    # RLVR / SFT hyperparameters (§4.3)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--rollout-bs", type=int, default=8, help="concurrent episodes per batched KV rollout (1=sequential)")
    ap.add_argument("--blind-frac", type=float, default=0.5, help="verifier dropout rate (default 50/50)")
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--tau-halt", type=float, default=0.65)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr-h0", type=float, default=3e-5)
    ap.add_argument("--lr-lora-rl", type=float, default=5e-6)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--lam-cal", type=float, default=0.20, help="1-token BCE calibration weight at CHECK:")
    ap.add_argument("--r-win", type=float, default=0.75)
    ap.add_argument("--r-lose", type=float, default=0.20)
    ap.add_argument("--lam-pref", type=float, default=0.5)
    ap.add_argument("--beta-sim", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--score-mask-r1", action="store_true", default=True,
                    help="mask failed Round-1 mistake tokens on multi-round winners")
    ap.add_argument("--no-score-mask-r1", dest="score_mask_r1", action="store_false")

    # Stage H0 / pool sizing
    ap.add_argument("--s0-extra", type=int, default=1200)
    ap.add_argument("--s0-stop-loss", type=float, default=0.25)
    ap.add_argument("--s0-min-steps", type=int, default=120)
    ap.add_argument("--tier-cap-r1", type=int, default=500)
    ap.add_argument("--tier-cap", type=int, default=650)
    ap.add_argument("--val-subset", type=int, default=0)
    ap.add_argument("--curriculum", default="", help="optional family:weight CSV for weak-family RLVR curriculum")
    ap.add_argument("--seed-offset", type=int, default=0, help="random seed offset for distinct pool sampling")
    ap.add_argument("--skip-mid-eval", action="store_true", help="skip slow blind/verif eval between H1 rounds")
    ap.add_argument("--use-alu", action="store_true", help="enable Native Symbolic ALU during rollouts (ALU tokens masked in loss)")

    # Model / LoRA config
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-target", default=None,
                    help="'all-linear' (for Qwen3.5 hybrid) or comma-separated module names")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--tiny-smoke", action="store_true",
                    help="CPU-safe tiny 2-layer Qwen3 smoke mode using local Qwen3 tokenizer")
    ap.add_argument("--smoke-tok", default=str(ROOT / "adapters/native_mg_v2_final"))
    args = ap.parse_args()

    # Keep --max-new aligned with --round1-max-new-long if user overrode --max-new
    if args.max_new != 512 and args.round1_max_new_long == 512:
        args.round1_max_new_long = args.max_new

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    telf = open(out / "telemetry.jsonl", "a", encoding="utf-8")

    tasks = load_tasks(args.tasks)
    cold = [t for t in tasks if t["split"] == "coldstart"]
    train = [t for t in tasks if t["split"] == "rlvr_train"]
    val_full = [t for t in tasks if t["split"] == "rlvr_val"]
    val = val_full[:args.val_subset] if args.val_subset else val_full

    if args.tiny_smoke:
        model, tok = load_tiny_smoke_model(args.smoke_tok, lora_r=min(4, args.lora_r))
        # Shrink generation caps in tiny-smoke so CPU execution finishes in seconds
        args.round1_max_new = min(args.round1_max_new, 24)
        args.round1_max_new_long = min(args.round1_max_new_long, 24)
        args.rev_max_new = min(args.rev_max_new, 16)
        args.nl_max_new = min(args.nl_max_new, 8)
        args.grad_accum = min(args.grad_accum, 2)
        args.K = min(args.K, 2)
        args.rollout_bs = min(args.rollout_bs, 2)
        args.tmax = min(args.tmax, 2)
        args.rounds = min(args.rounds, 1)
    else:
        tm = args.lora_target
        if tm and tm != "all-linear":
            tm = tm.split(",")
        model, tok = load_native_model(
            args.model,
            adapter_dir=args.resume,
            lora_r=args.lora_r,
            load_in_4bit=not args.no_4bit,
            target_modules=tm,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    htoks = resolve_halting_tokens(tok)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(
        f"halting model ready: trainable={n_train / 1e6:.2f}M, vocab={len(tok)}, "
        f"FINAL={htoks['final_sp']}, TRUE={htoks['true_sp']}, CONTR0={htoks['contra_0']}, "
        f"eos={htoks['eos']}, pad={htoks['pad']}, tiny_smoke={args.tiny_smoke}"
    )

    stage_norm = {"0": "h0", "2": "h1"}.get(args.stage, args.stage)
    stages = ["h0", "h1"] if stage_norm == "all" else [stage_norm]

    if "h0" in stages:
        run_stage_h0(model, tok, htoks, cold, train, val, args, telf, out)

    if "h1" in stages:
        for rd in range(1, args.rounds + 1):
            run_h1_round(model, tok, htoks, train, args, rd, telf)
            save_ckpt(model, tok, str(out / f"round{rd}"))
            if args.max_steps:
                log(f"[h1] benchmark/smoke mode (--max-steps={args.max_steps}): skipping full val eval")
                break
            if args.skip_mid_eval:
                log(f"[h1-r{rd}] --skip-mid-eval active: saved round{rd} checkpoint, continuing")
                continue
            m_blind = evaluate_halting(model, tok, htoks, val, args, use_verifier=False)
            m_verif = evaluate_halting(model, tok, htoks, val, args, use_verifier=True)
            log(f"[h1-r{rd}] BLIND val: {json.dumps(m_blind)}")
            log(f"[h1-r{rd}] VERIF val: {json.dumps(m_verif)}")
            telf.write(json.dumps({"tag": f"h1_r{rd}_blind", **m_blind, "t": time.time()}) + "\n")
            telf.write(json.dumps({"tag": f"h1_r{rd}_verif", **m_verif, "t": time.time()}) + "\n")
            telf.flush()
            if not args.skip_gates:
                if rd == 1 and (m_blind["mean_T"] < 1.15 or m_blind["prem_wrong_halt_rate"] > 0.65):
                    log("KILL 2 ALARM: verifier-reliance collapse detected (adjust --blind-frac 0.7 --lam-cal 0.4)")
                    raise SystemExit(1)
                if rd == 2 and (m_verif["delta_pp"] < 3.0 or m_verif["c_to_w_rate"] > 0.04 or m_verif["degen_rate"] > 0.05):
                    log("KILL 3 ALARM: insufficient recovery or excessive C->W / degen")
                    raise SystemExit(1)

        save_ckpt(model, tok, str(out / "final"))
        log(f"[h1] saved final checkpoint -> {out / 'final'}")

    telf.close()
    log("train_halting.py done")


if __name__ == "__main__":
    main()
