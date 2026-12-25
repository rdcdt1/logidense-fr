"""On-policy multi-round rollout + multi-layer hidden-state & logit-dynamics extractor.

Reuses the verified batched KV-cached rollout engine in `train_halting.py` (read-only)
and extracts compact, anti-leakage step/prompt/window representations using 4 layer
forward hooks + chunked 64-token lm_head entropy/margin computation (<80 MB overhead,
100% 8 GB VRAM safe!).

Also exposes `HookedFeatureExtractor` for exact train/inference feature parity inside
`live_stopper_loop.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from native_symbolic import SYS_MODE2_HALTING, extract_round_text
from train_halting import (
    _halting_messages,
    _train_mode,
    load_tiny_smoke_model,
    resolve_halting_tokens,
    run_halting_episodes_batched,
)
from train_native_rlvr import load_native_model, load_tasks, prompt_string

from stopper_lab.step_parser import (
    align_spans_to_tokens,
    label_round_steps,
    parse_prompt_segments,
    parse_round_steps,
    strip_post_check_footer,
)

FAMILY_TO_ID = {
    "logic": 0,
    "arithmetic": 1,
    "set": 2,
    "graph": 3,
    "ordering": 4,
    "disjunctive": 5,
    "bbh": 6,
    "other": 7,
}
NUM_FAMILIES = len(FAMILY_TO_ID)


def resolve_tap_layers(model, ratios: tuple[float, ...] = (0.50, 0.67, 0.83, 1.00)) -> list[int]:
    """Select 4 mid-to-late transformer layer indices scaled to model depth."""
    base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    layers = base_causal.model.layers
    n = len(layers)
    idxs = [min(n - 1, max(0, int(round(n * r)) - 1)) for r in ratios]
    return idxs


def _get_base_causal(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


class HookedFeatureExtractor:
    """Memory-safe multi-layer hidden-state + chunked logit-dynamics extractor.

    Extracts:
      - prompt_h: [P, d_lm] fp16 (last tapped layer at each prompt premise segment end)
      - step_h:   [S, M, d_lm] fp16 (M tapped layers at each step's end token)
      - step_dyn: [S, 5] fp32 ([mean_ent, max_ent, min_margin, cos_drift, log_tok_len])
      - win_h:    [W, d_lm] fp16 (mean-pooled rolling 8-token windows across the draft)
    """

    def __init__(self, model, tok, tap_layers: list[int] | None = None, win_size: int = 8, max_wins: int = 64, max_len: int = 1280):
        self.model = model
        self.tok = tok
        self.base_causal = _get_base_causal(model)
        self.tap_layers = tap_layers if tap_layers is not None else resolve_tap_layers(model)
        self.win_size = win_size
        self.max_wins = max_wins
        self.max_len = max_len
        self.d_lm = int(self.base_causal.config.hidden_size)
        self.n_taps = len(self.tap_layers)

    @torch.no_grad()
    def _hooked_forward_taps(self, input_ids: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Run one no_grad pass capturing ONLY the 4 tapped layers (no all-37 allocation)."""
        captured: dict[int, torch.Tensor] = {}
        handles = []
        layers = self.base_causal.model.layers

        def _make_hook(slot: int):
            def _fn(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                # Immediately offload tap to CPU fp16 so 4 layers never sit in 8GB VRAM
                captured[slot] = h.detach().to(dtype=torch.float16, device="cpu")
            return _fn

        for slot, layer_idx in enumerate(self.tap_layers):
            handles.append(layers[layer_idx].register_forward_hook(_make_hook(slot)))

        try:
            try:
                tr_out = self.base_causal.model(input_ids=input_ids, use_cache=False)
            except RuntimeError as e:
                if "CUBLAS" in str(e) or "out of memory" in str(e).lower():
                    captured.clear()
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                    tr_out = self.base_causal.model(input_ids=input_ids, use_cache=False)
                else:
                    raise
            final_h = tr_out.last_hidden_state.detach()  # after final RMSNorm (kept for chunked lm_head)
        finally:
            for hdl in handles:
                hdl.remove()

        taps = [captured[i] for i in range(self.n_taps)]
        # Replace final tap with post-RMSNorm final_h (on CPU fp16) so it aligns cleanly with lm_head
        if self.tap_layers[-1] == len(layers) - 1:
            taps[-1] = final_h.to(dtype=torch.float16, device="cpu")
        return taps, final_h

    @torch.no_grad()
    def _chunked_token_dynamics(
        self,
        final_h: torch.Tensor,
        start_tok: int,
        end_tok: int,
        chunk: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact per-token entropy and top1-top2 logit margin in 64-token chunks.

        For token at index `j`, the predictive distribution that produced token `j`
        comes from `final_h[:, j - 1, :]`.
        Returns ``(entropies[L_span], margins[L_span])`` on CPU float32.
        """
        lm_head = self.base_causal.lm_head
        n_span = max(0, end_tok - start_tok)
        if n_span == 0:
            return torch.zeros(0, dtype=torch.float32), torch.zeros(0, dtype=torch.float32)

        # Predictive hidden states sit 1 position before each generated token
        pred_start = max(0, start_tok - 1)
        pred_end = max(pred_start, end_tok - 1)
        if pred_end <= pred_start:
            return torch.zeros(n_span, dtype=torch.float32), torch.zeros(n_span, dtype=torch.float32)

        ents = []
        margins = []
        for s in range(pred_start, pred_end, chunk):
            e = min(s + chunk, pred_end)
            lg = lm_head(final_h[:, s:e, :]).float()  # [1, c, V] (~38 MB for c=64)
            logp = F.log_softmax(lg, dim=-1)
            probs = logp.exp()
            ent = -(probs * logp).sum(dim=-1).squeeze(0)  # [c]
            top2 = lg.topk(2, dim=-1).values.squeeze(0)   # [c, 2]
            margin = top2[:, 0] - top2[:, 1]
            ents.append(ent.cpu())
            margins.append(margin.cpu())
            del lg, logp, probs

        ent_all = torch.cat(ents, dim=0)
        mrg_all = torch.cat(margins, dim=0)
        if ent_all.numel() < n_span:
            pad_n = n_span - ent_all.numel()
            ent_all = torch.cat([torch.zeros(pad_n), ent_all])
            mrg_all = torch.cat([torch.zeros(pad_n), mrg_all])
        return ent_all[:n_span], mrg_all[:n_span]

    @torch.no_grad()
    def extract_prompt_features(self, prompt_str: str, raw_prompt: str) -> dict[str, Any]:
        """Extract premise-segment hidden states for a prompt ONCE (reusable across K & rounds)."""
        dev = next(self.base_causal.parameters()).device
        p_ids = self.tok(prompt_str, add_special_tokens=False)["input_ids"]
        if len(p_ids) > self.max_len - 32:
            p_ids = p_ids[: self.max_len - 32]
        t_ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
        _, final_h = self._hooked_forward_taps(t_ids)
        h_seq = final_h[0]  # [Lp, d_lm]

        # Locate raw_prompt inside chat-formatted prompt_str
        offset = prompt_str.find(raw_prompt)
        if offset < 0:
            offset = 0
            seg_source = prompt_str
        else:
            seg_source = raw_prompt
        segs = parse_prompt_segments(seg_source, max_segments=32)
        aligned = align_spans_to_tokens(prompt_str, segs, self.tok, char_offset=offset, total_tokens=len(p_ids))
        if not aligned:
            p_h = h_seq[-1:].to(torch.float16).cpu()
        else:
            vecs = []
            for sp in aligned:
                ts, te = sp["tok_start"], sp["tok_end"]
                # Mean-pool premise segment tokens (captures full clue semantics)
                vecs.append(h_seq[ts:te].float().mean(dim=0))
            p_h = torch.stack(vecs, dim=0).to(torch.float16).cpu()
        return {"prompt_h": p_h, "n_prompt_tokens": len(p_ids), "n_prompt_segs": int(p_h.size(0))}

    @torch.no_grad()
    def extract_draft_features(
        self,
        prompt_str: str,
        raw_prompt: str,
        clean_draft: str,
        steps: list[dict[str, Any]],
        prior_context: str = "",
        round_idx: int = 0,
        prompt_cache: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Extract step_h, step_dyn, win_h, and prompt_h for a single clean draft.

        Anti-leakage: ``clean_draft`` MUST already have post-ANS CHECK/FINAL/CONTRA
        stripped via ``strip_post_check_footer``.
        """
        dev = next(self.base_causal.parameters()).device
        prefix = prompt_str + prior_context
        full_text = prefix + clean_draft
        p_ids = self.tok(prefix, add_special_tokens=False)["input_ids"]
        d_ids = self.tok(clean_draft, add_special_tokens=False)["input_ids"]
        full_ids = p_ids + d_ids
        if len(full_ids) > self.max_len:
            # Keep prefix tail + full draft when possible; otherwise truncate from right
            keep_d = min(len(d_ids), self.max_len - min(len(p_ids), 256))
            keep_p = self.max_len - keep_d
            p_ids = p_ids[-keep_p:] if keep_p > 0 else []
            d_ids = d_ids[:keep_d]
            full_ids = p_ids + d_ids
            prefix_used = self.tok.decode(p_ids, skip_special_tokens=False)
            draft_used = self.tok.decode(d_ids, skip_special_tokens=False)
            full_text = prefix_used + draft_used
            draft_char_offset = len(prefix_used)
        else:
            draft_char_offset = len(prefix)

        draft_tok_start = len(p_ids)
        draft_tok_end = len(full_ids)
        t_ids = torch.tensor([full_ids], dtype=torch.long, device=dev)
        taps, final_h = self._hooked_forward_taps(t_ids)
        ent_draft, mrg_draft = self._chunked_token_dynamics(final_h, draft_tok_start, draft_tok_end)
        final_h_cpu = final_h[0].to(dtype=torch.float16, device="cpu")
        del t_ids, final_h
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Prompt premise segments
        if prompt_cache is not None:
            prompt_h = prompt_cache["prompt_h"]
        else:
            p_off = full_text.find(raw_prompt)
            p_segs = parse_prompt_segments(raw_prompt if p_off >= 0 else prompt_str, max_segments=32)
            p_aligned = align_spans_to_tokens(full_text, p_segs, self.tok, char_offset=max(0, p_off), total_tokens=draft_tok_start)
            if p_aligned:
                prompt_h = torch.stack(
                    [final_h_cpu[sp["tok_start"] : sp["tok_end"]].float().mean(dim=0) for sp in p_aligned], dim=0
                ).to(torch.float16)
            else:
                prompt_h = final_h_cpu[max(0, draft_tok_start - 1) : max(1, draft_tok_start)]

        # Align parsed draft steps to token spans inside full_text
        if not steps:
            steps = parse_round_steps(clean_draft, strip_footer=False)
        aligned_steps = align_spans_to_tokens(
            full_text, steps, self.tok, char_offset=draft_char_offset, total_tokens=len(full_ids)
        )

        # Fallback if draft is empty: single dummy vector at last prompt token
        if not aligned_steps:
            idx = max(0, len(full_ids) - 1)
            step_h = torch.stack([t[0, idx] for t in taps], dim=0).unsqueeze(0).to(torch.float16)  # [1, M, d]
            step_dyn = torch.zeros(1, 5, dtype=torch.float32)
            step_types = torch.tensor([8], dtype=torch.long)
            step_rounds = torch.tensor([round_idx], dtype=torch.long)
            win_h = final_h_cpu[idx : idx + 1]
            return {
                "prompt_h": prompt_h,
                "step_h": step_h,
                "step_dyn": step_dyn,
                "step_types": step_types,
                "step_rounds": step_rounds,
                "win_h": win_h,
                "n_draft_tokens": len(d_ids),
            }

        step_h_list = []
        step_dyn_list = []
        step_types_list = []
        prev_last_h: torch.Tensor | None = None

        for sp in aligned_steps:
            ts = max(0, min(len(full_ids) - 1, sp["tok_start"]))
            te = max(ts + 1, min(len(full_ids), sp["tok_end"]))
            end_idx = te - 1
            # Multi-layer hidden state at step end token: [M, d_lm] (already on CPU fp16)
            h_m = torch.stack([t[0, end_idx] for t in taps], dim=0)
            step_h_list.append(h_m)

            # Per-step logit dynamics slice inside ent_draft / mrg_draft
            rel_s = max(0, ts - draft_tok_start)
            rel_e = max(rel_s + 1, min(len(ent_draft), te - draft_tok_start))
            if len(ent_draft) > 0 and rel_s < len(ent_draft):
                e_sl = ent_draft[rel_s:rel_e]
                m_sl = mrg_draft[rel_s:rel_e]
                mean_e = float(e_sl.mean().item()) if e_sl.numel() else 0.0
                max_e = float(e_sl.max().item()) if e_sl.numel() else 0.0
                min_m = float(m_sl.min().item()) if m_sl.numel() else 0.0
            else:
                mean_e = max_e = min_m = 0.0

            cur_h = final_h_cpu[end_idx].float()
            if prev_last_h is not None:
                cos = float(F.cosine_similarity(cur_h.unsqueeze(0), prev_last_h.unsqueeze(0)).item())
                drift = 1.0 - cos
            else:
                drift = 1.0
            prev_last_h = cur_h
            log_len = math.log1p(max(1, te - ts))
            step_dyn_list.append([mean_e, max_e, min_m, drift, log_len])
            step_types_list.append(int(sp["step_type_id"]))

        # Rolling token windows over the draft for Candidate B1 / MultiMax
        h_draft = final_h_cpu[draft_tok_start:draft_tok_end]
        if h_draft.size(0) == 0:
            win_h = final_h_cpu[-1:]
        else:
            stride = max(self.win_size, (h_draft.size(0) + self.max_wins - 1) // self.max_wins)
            wins = []
            for ws in range(0, h_draft.size(0), stride):
                we = min(h_draft.size(0), ws + stride)
                wins.append(h_draft[ws:we].float().mean(dim=0))
            win_h = torch.stack(wins[: self.max_wins], dim=0).to(torch.float16)

        return {
            "prompt_h": prompt_h,
            "step_h": torch.stack(step_h_list, dim=0),               # [S, M, d_lm] fp16
            "step_dyn": torch.tensor(step_dyn_list, dtype=torch.float32),  # [S, 5]
            "step_types": torch.tensor(step_types_list, dtype=torch.long),
            "step_rounds": torch.full((len(step_h_list),), int(round_idx), dtype=torch.long),
            "win_h": win_h,                                          # [W, d_lm] fp16
            "n_draft_tokens": len(d_ids),
        }


# --------------------------------------------------------------------------- #
# Dataset extraction driver (rlvr_train, rlvr_val, OOD bbh)
# --------------------------------------------------------------------------- #
def _stratified_select(tasks: list[dict], limit: int, seed: int = 999) -> list[dict]:
    if limit <= 0 or len(tasks) <= limit:
        return list(tasks)
    rng = random.Random(seed)
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for t in tasks:
        by_fam[t.get("family", "other")].append(t)
    for g in by_fam.values():
        rng.shuffle(g)
    fams = sorted(by_fam)
    idx = {f: 0 for f in fams}
    out = []
    while len(out) < limit:
        prog = False
        for f in fams:
            if idx[f] < len(by_fam[f]):
                out.append(by_fam[f][idx[f]])
                idx[f] += 1
                prog = True
                if len(out) >= limit:
                    break
        if not prog:
            break
    return out


def extract_on_policy_split(
    model,
    tok,
    htoks: dict[str, Any],
    extractor: HookedFeatureExtractor,
    tasks: list[dict],
    split_name: str,
    K: int = 2,
    T_max: int = 3,
    rollout_bs: int = 4,
    temp: float = 0.70,
    r1_max: int = 384,
    r1_max_long: int = 512,
    rev_max: int = 224,
    nl_max: int = 48,
    max_len: int = 1280,
    use_verifier_half: bool = False,
    partial_path: str | None = None,
) -> dict[str, Any]:
    """Run batched on-policy multi-round episodes and extract per-round features & labels.

    Supports incremental saving/resuming via ``partial_path`` and clears CUDA cache
    after every batch to stay comfortably under 8 GB WDDM VRAM.
    """
    _train_mode(model, False)
    t0 = time.time()
    records: list[dict[str, Any]] = []
    episodes_meta: list[dict[str, Any]] = []
    prompt_h_bank: dict[str, torch.Tensor] = {}
    start_bi = 0

    if partial_path and os.path.exists(partial_path):
        prev = torch.load(partial_path, map_location="cpu", weights_only=False)
        records = list(prev.get("records", []))
        episodes_meta = list(prev.get("episodes", []))
        prompt_h_bank = dict(prev.get("prompt_h_bank", {}))
        start_bi = int(prev.get("next_bi", 0))
        print(f"[{split_name}] resumed from {partial_path} at task {start_bi}/{len(tasks)} ({len(records)} rounds)", flush=True)

    tasks_per_batch = max(1, rollout_bs // max(1, K))
    for bi in range(start_bi, len(tasks), tasks_per_batch):
        bt = tasks[bi : bi + tasks_per_batch]
        specs = []
        p_strs = []
        for task in bt:
            p_str = prompt_string(tok, _halting_messages(task))
            p_strs.append(p_str)
            for k in range(K):
                # Default: blind rollouts so we capture realistic blind mistakes + H1 self-fork q_t
                use_v = bool(use_verifier_half and (k >= K // 2) and task.get("family") in FAMILY_TO_ID and task.get("family") != "bbh")
                specs.append((p_str, task, use_v))

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ep_outs = run_halting_episodes_batched(
            model,
            tok,
            htoks,
            specs,
            T_max=T_max,
            r1_max=r1_max,
            r1_max_long=r1_max_long,
            rev_max=rev_max,
            nl_max=nl_max,
            max_len=max_len,
            temp=temp,
            tau_halt=0.0,  # Let Thinker's natural fork run; we log raw q_t
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for ti, task in enumerate(bt):
            tid = str(task.get("id", f"{split_name}-{bi + ti}"))
            fam = task.get("family", "other")
            p_str = p_strs[ti]
            raw_prompt = task.get("prompt", "")
            p_cache = extractor.extract_prompt_features(p_str, raw_prompt)
            prompt_h_bank[tid] = p_cache["prompt_h"]

            for k in range(K):
                _, _, info = ep_outs[ti * K + k]
                rounds = info.get("rounds") or []
                forks = info.get("forks") or []
                ep_round_records = []

                cum_step_h = []
                cum_step_dyn = []
                cum_step_types = []
                cum_step_rounds = []
                prior_ctx = ""

                for r_idx, r_txt in enumerate(rounds):
                    lbl = label_round_steps(raw_prompt, r_txt, task, gold_aware=True)
                    clean_draft = lbl["clean_draft"]
                    feats = extractor.extract_draft_features(
                        prompt_str=p_str,
                        raw_prompt=raw_prompt,
                        clean_draft=clean_draft,
                        steps=lbl["steps"],
                        prior_context=prior_ctx,
                        round_idx=r_idx,
                        prompt_cache=p_cache,
                    )

                    # Accumulate multi-round trajectory context (capped at 48 steps)
                    cur_s_h = feats["step_h"]
                    cur_s_dyn = feats["step_dyn"]
                    cur_s_typ = feats["step_types"]
                    cur_s_rnd = feats["step_rounds"]

                    # Per-step labels for THIS round; prior rounds masked (-1) in step BCE
                    # so MultiMax/step loss focuses on diagnosing the active candidate draft
                    sv = [(-1 if x is None else int(x)) for x in lbl["step_valid"]]
                    if len(sv) != cur_s_h.size(0):
                        sv = (sv + [-1] * cur_s_h.size(0))[: cur_s_h.size(0)]
                    cur_sv = torch.tensor(sv, dtype=torch.long)

                    # Round-isolated + trajectory-aware sequence: keep last 16 prior steps + current round steps
                    if cum_step_h:
                        prev_h = torch.cat(cum_step_h, dim=0)[-16:]
                        prev_d = torch.cat(cum_step_dyn, dim=0)[-16:]
                        prev_t = torch.cat(cum_step_types, dim=0)[-16:]
                        prev_r = torch.cat(cum_step_rounds, dim=0)[-16:]
                        prev_sv = torch.full((prev_h.size(0),), -1, dtype=torch.long)
                        traj_h = torch.cat([prev_h, cur_s_h], dim=0)
                        traj_d = torch.cat([prev_d, cur_s_dyn], dim=0)
                        traj_t = torch.cat([prev_t, cur_s_typ], dim=0)
                        traj_r = torch.cat([prev_r, cur_s_rnd], dim=0)
                        traj_sv = torch.cat([prev_sv, cur_sv], dim=0)
                        cur_round_offset = int(prev_h.size(0))
                    else:
                        traj_h, traj_d, traj_t, traj_r, traj_sv = cur_s_h, cur_s_dyn, cur_s_typ, cur_s_rnd, cur_sv
                        cur_round_offset = 0

                    cum_step_h.append(cur_s_h)
                    cum_step_dyn.append(cur_s_dyn)
                    cum_step_types.append(cur_s_typ)
                    cum_step_rounds.append(cur_s_rnd)

                    # Extract Thinker's own H1 fork probability q_t if recorded for this round
                    q_t = float(forks[r_idx]["q_t"]) if r_idx < len(forks) else 0.5
                    rec = {
                        "task_id": tid,
                        "split": split_name,
                        "source": "on_policy",
                        "family": fam,
                        "family_id": FAMILY_TO_ID.get(fam, FAMILY_TO_ID["other"]),
                        "subfamily": task.get("subfamily", fam),
                        "difficulty": task.get("difficulty", "hard"),
                        "episode_idx": k,
                        "round_idx": r_idx,
                        "prompt": raw_prompt,
                        "clean_draft": clean_draft,
                        "h1_q_t": q_t,
                        "round_valid": int(lbl["round_valid"]),
                        "sound_pass": int(lbl["sound_pass"]),
                        "sound_severity": lbl["sound_severity"],
                        "ans_correct": int(bool(lbl["ans_correct"])) if lbl["ans_correct"] is not None else -1,
                        "process_score": float(lbl["process_score"]),
                        "degenerate": int(lbl["degenerate"]),
                        "action_label": int(lbl["action_label"]),
                        "first_err_step": int(lbl["first_err_step"]),
                        "cur_round_offset": cur_round_offset,
                        "n_draft_tokens": int(feats["n_draft_tokens"]),
                        "n_cur_steps": int(cur_s_h.size(0)),
                        "step_h": traj_h,             # [S_tot, M, d_lm] fp16
                        "step_dyn": traj_d,           # [S_tot, 5] fp32
                        "step_types": traj_t,         # [S_tot] int64
                        "step_rounds": traj_r,        # [S_tot] int64
                        "step_valid": traj_sv,        # [S_tot] int64 (1, 0, or -1 masked)
                        "win_h": feats["win_h"],      # [W, d_lm] fp16
                    }
                    records.append(rec)
                    ep_round_records.append(len(records) - 1)
                    prior_ctx += r_txt

                episodes_meta.append({
                    "task_id": tid,
                    "family": fam,
                    "episode_idx": k,
                    "record_indices": ep_round_records,
                    "halted": bool(info.get("halted", False)),
                    "T": len(rounds),
                })

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        done_n = min(bi + len(bt), len(tasks))
        if done_n % max(4, tasks_per_batch * 3) == 0 or done_n >= len(tasks):
            n_val = sum(r["round_valid"] for r in records)
            print(
                f"[{split_name}] {done_n}/{len(tasks)} tasks -> "
                f"{len(records)} rounds (valid={n_val}/{max(1, len(records))} "
                f"{100*n_val/max(1, len(records)):.1f}%) in {time.time() - t0:.1f}s",
                flush=True,
            )
            if partial_path and done_n < len(tasks):
                torch.save(
                    {
                        "next_bi": done_n,
                        "prompt_h_bank": prompt_h_bank,
                        "records": records,
                        "episodes": episodes_meta,
                    },
                    partial_path,
                )

    if partial_path and os.path.exists(partial_path):
        try:
            os.remove(partial_path)
        except OSError:
            pass

    return {
        "split": split_name,
        "d_lm": extractor.d_lm,
        "tap_layers": extractor.tap_layers,
        "n_taps": extractor.n_taps,
        "prompt_h_bank": prompt_h_bank,
        "records": records,
        "episodes": episodes_meta,
    }


def extract_synthetic_corrupt_augment(
    model,
    tok,
    extractor: HookedFeatureExtractor,
    tasks: list[dict],
    limit: int = 80,
    seed: int = 999,
) -> tuple[list[dict[str, Any]], dict[str, torch.Tensor]]:
    """Optional train-only augmentation from `gold_trace_2r` Round-1 corrupted drafts
    so high-accuracy families (e.g. disjunctive) still expose rich localized errors.
    NEVER used in val or OOD splits!
    """
    _train_mode(model, False)
    cand = [t for t in tasks if t.get("gold_trace_2r") and "CHECK: CONTRA:" in t["gold_trace_2r"]]
    picked = _stratified_select(cand, limit, seed=seed)
    recs: list[dict[str, Any]] = []
    p_bank: dict[str, torch.Tensor] = {}

    for t in picked:
        tid = str(t["id"])
        fam = t["family"]
        p_str = prompt_string(tok, _halting_messages(t))
        raw_prompt = t["prompt"]
        p_cache = extractor.extract_prompt_features(p_str, raw_prompt)
        p_bank[tid] = p_cache["prompt_h"]

        r1_bad = t["gold_trace_2r"].split("CHECK: CONTRA:")[0]
        for tag, draft_raw in (("corrupt", r1_bad), ("gold", t["gold_trace_1r"])):
            lbl = label_round_steps(raw_prompt, draft_raw, t, gold_aware=True)
            feats = extractor.extract_draft_features(
                prompt_str=p_str,
                raw_prompt=raw_prompt,
                clean_draft=lbl["clean_draft"],
                steps=lbl["steps"],
                prior_context="",
                round_idx=0,
                prompt_cache=p_cache,
            )
            sv = [(-1 if x is None else int(x)) for x in lbl["step_valid"]]
            if len(sv) != feats["step_h"].size(0):
                sv = (sv + [-1] * feats["step_h"].size(0))[: feats["step_h"].size(0)]
            recs.append({
                "task_id": tid,
                "split": "train",
                "source": f"synthetic_{tag}",
                "family": fam,
                "family_id": FAMILY_TO_ID.get(fam, FAMILY_TO_ID["other"]),
                "subfamily": t.get("subfamily", fam),
                "difficulty": t.get("difficulty", "hard"),
                "episode_idx": -1,
                "round_idx": 0,
                "prompt": raw_prompt,
                "clean_draft": lbl["clean_draft"],
                "h1_q_t": 0.5,
                "round_valid": int(lbl["round_valid"]),
                "sound_pass": int(lbl["sound_pass"]),
                "sound_severity": lbl["sound_severity"],
                "ans_correct": int(bool(lbl["ans_correct"])) if lbl["ans_correct"] is not None else -1,
                "process_score": float(lbl["process_score"]),
                "degenerate": int(lbl["degenerate"]),
                "action_label": int(lbl["action_label"]),
                "first_err_step": int(lbl["first_err_step"]),
                "cur_round_offset": 0,
                "n_draft_tokens": int(feats["n_draft_tokens"]),
                "n_cur_steps": int(feats["step_h"].size(0)),
                "step_h": feats["step_h"],
                "step_dyn": feats["step_dyn"],
                "step_types": feats["step_types"],
                "step_rounds": feats["step_rounds"],
                "step_valid": torch.tensor(sv, dtype=torch.long),
                "win_h": feats["win_h"],
            })
    return recs, p_bank


def load_bbh_ood_tasks(limit: int = 50, seed: int = 999) -> list[dict]:
    """Load BBH hard items (offline cached under data/) wrapped in halting task format."""
    from eval import datasets as D
    items = D.load_category("bbh", limit=limit, seed=seed, difficulty="hard")
    out = []
    for it in items:
        q = it.get("prompt") or it["question"]
        out.append({
            "id": str(it.get("id", f"bbh-{len(out)}")),
            "family": "bbh",
            "subfamily": "bbh",
            "difficulty": "hard",
            "split": "ood_bbh",
            "prompt": q,
            "question": q,
            "gold": it["gold"],
            "meta": it.get("meta", {}),
            "answer_type": it.get("answer_type", "choice"),
            "valid_choices": it.get("valid_choices", "ABCDEF"),
            "category": "bbh",
            "messages_mode2": [
                {"role": "system", "content": SYS_MODE2_HALTING},
                {"role": "user", "content": q},
            ],
        })
    return out


def main():
    ap = argparse.ArgumentParser(description="Extract on-policy hidden-state features for Stopper Lab")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "native_mg_halt_local_v1", "final"))
    ap.add_argument("--tasks", default=os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "features"))
    ap.add_argument("--n-train", type=int, default=160)
    ap.add_argument("--n-val", type=int, default=80)
    ap.add_argument("--n-bbh", type=int, default=40)
    ap.add_argument("--augment-synth", type=int, default=60, help="train-only synthetic 2r/1r pairs")
    ap.add_argument("--K-train", type=int, default=2)
    ap.add_argument("--K-val", type=int, default=2)
    ap.add_argument("--tmax", type=int, default=3)
    ap.add_argument("--rollout-bs", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1280)
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--tiny-smoke", action="store_true", help="CPU-only tiny Qwen3 smoke extraction")
    ap.add_argument("--seed", type=int, default=999)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    all_tasks = load_tasks(args.tasks)

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        tok_dir = os.path.join(ROOT, "adapters", "native_mg_v2_final")
        model, tok = load_tiny_smoke_model(tok_dir, lora_r=4)
        r1_max = r1_max_long = 28
        rev_max = 18
        nl_max = 8
        args.rollout_bs = min(args.rollout_bs, 2)
        args.tmax = min(args.tmax, 2)
    else:
        model, tok = load_native_model(
            args.base_model,
            adapter_dir=args.adapter,
            lora_r=16,
            load_in_4bit=not args.no_4bit,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        r1_max, r1_max_long, rev_max, nl_max = 384, 512, 224, 48

    htoks = resolve_halting_tokens(tok)
    extractor = HookedFeatureExtractor(model, tok, max_len=args.max_len)
    print(
        f"Extractor ready: d_lm={extractor.d_lm}, tap_layers={extractor.tap_layers}, "
        f"adapter={args.adapter if not args.tiny_smoke else 'tiny_smoke'}",
        flush=True,
    )

    train_pool = [t for t in all_tasks if t["split"] == "rlvr_train"]
    val_pool = [t for t in all_tasks if t["split"] == "rlvr_val"]
    # Always prioritize the exact 60 hard/extreme seed-999 items in val for paired comparison!
    val_he = [t for t in val_pool if t.get("difficulty") in ("hard", "extreme")]
    val_med = [t for t in val_pool if t.get("difficulty") not in ("hard", "extreme")]
    rng = random.Random(args.seed)
    val_sel = rng.sample(val_he, min(60, len(val_he)))
    if args.n_val > len(val_sel):
        val_sel += _stratified_select(val_med, args.n_val - len(val_sel), seed=args.seed)
    else:
        val_sel = val_sel[: args.n_val]

    train_sel = _stratified_select(train_pool, args.n_train, seed=args.seed)

    train_out_path = os.path.join(args.out_dir, "train_features.pt")
    val_out_path = os.path.join(args.out_dir, "val_features.pt")
    bbh_out_path = os.path.join(args.out_dir, "ood_bbh_features.pt")

    if os.path.exists(train_out_path):
        train_bundle = torch.load(train_out_path, map_location="cpu", weights_only=False)
        print(f"[train] loaded existing {train_out_path} ({len(train_bundle['records'])} rounds)", flush=True)
    else:
        train_bundle = extract_on_policy_split(
            model, tok, htoks, extractor, train_sel, "train",
            K=args.K_train, T_max=args.tmax, rollout_bs=args.rollout_bs, temp=args.temp,
            r1_max=r1_max, r1_max_long=r1_max_long, rev_max=rev_max, nl_max=nl_max,
            max_len=args.max_len, use_verifier_half=True,
            partial_path=os.path.join(args.out_dir, "train_partial.pt"),
        )
        if args.augment_synth > 0:
            aug_recs, aug_pb = extract_synthetic_corrupt_augment(
                model, tok, extractor, train_pool, limit=args.augment_synth, seed=args.seed + 1
            )
            train_bundle["records"].extend(aug_recs)
            train_bundle["prompt_h_bank"].update(aug_pb)
            print(f"[train] added {len(aug_recs)} train-only synthetic corrupt/gold pairs", flush=True)
        torch.save(train_bundle, train_out_path)

    if os.path.exists(val_out_path):
        val_bundle = torch.load(val_out_path, map_location="cpu", weights_only=False)
        print(f"[val] loaded existing {val_out_path} ({len(val_bundle['records'])} rounds)", flush=True)
    else:
        val_bundle = extract_on_policy_split(
            model, tok, htoks, extractor, val_sel, "val",
            K=args.K_val, T_max=args.tmax, rollout_bs=args.rollout_bs, temp=args.temp,
            r1_max=r1_max, r1_max_long=r1_max_long, rev_max=rev_max, nl_max=nl_max,
            max_len=args.max_len, use_verifier_half=False,
            partial_path=os.path.join(args.out_dir, "val_partial.pt"),
        )
        torch.save(val_bundle, val_out_path)

    summary = {
        "adapter": "tiny_smoke" if args.tiny_smoke else args.adapter,
        "d_lm": extractor.d_lm,
        "tap_layers": extractor.tap_layers,
        "train_records": len(train_bundle["records"]),
        "train_valid_rate": sum(r["round_valid"] for r in train_bundle["records"]) / max(1, len(train_bundle["records"])),
        "val_records": len(val_bundle["records"]),
        "val_valid_rate": sum(r["round_valid"] for r in val_bundle["records"]) / max(1, len(val_bundle["records"])),
    }

    if args.n_bbh > 0:
        try:
            if os.path.exists(bbh_out_path):
                bbh_bundle = torch.load(bbh_out_path, map_location="cpu", weights_only=False)
                print(f"[ood_bbh] loaded existing {bbh_out_path} ({len(bbh_bundle['records'])} rounds)", flush=True)
            else:
                bbh_tasks = load_bbh_ood_tasks(limit=args.n_bbh, seed=args.seed)
                bbh_bundle = extract_on_policy_split(
                    model, tok, htoks, extractor, bbh_tasks, "ood_bbh",
                    K=1, T_max=min(2, args.tmax), rollout_bs=args.rollout_bs, temp=0.0,
                    r1_max=r1_max, r1_max_long=r1_max_long, rev_max=rev_max, nl_max=nl_max,
                    max_len=args.max_len, use_verifier_half=False,
                    partial_path=os.path.join(args.out_dir, "ood_bbh_partial.pt"),
                )
                torch.save(bbh_bundle, bbh_out_path)
            summary["ood_bbh_records"] = len(bbh_bundle["records"])
            summary["ood_bbh_valid_rate"] = sum(r["round_valid"] for r in bbh_bundle["records"]) / max(1, len(bbh_bundle["records"]))
        except Exception as e:
            print(f"[ood_bbh] skipped ({e})", flush=True)
            summary["ood_bbh_error"] = str(e)

    with open(os.path.join(args.out_dir, "extract_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("EXTRACTION DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
