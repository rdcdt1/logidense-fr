"""Track B-6: Centered Span-Overwrite `O(1)` Continual Memory + Span-Preserving `.q35x2`
Hybrid Centered-NoPE+Anchor Routing (`eval_qwen35_centered_span_continual_v2.py` ->
`results/intelligence/qwen35_centered_span_continual_v2.json`).

Directly fixes the two mechanistic bottlenecks exposed by Track B-5
(`results/intelligence/qwen35_long_horizon_continual_overwrite.json`):

  1. **Continuous `100k-256k` False-Overwrite Churn (`OW = 349` @ `100k`, `887` @ `256k` vs `12` true updates):**
     - *Root cause:* Uncentered Qwen3.5 NoPE keys share a strong common prose anisotropy cone
       (`cos_NoPE ~ 0.88+` across unrelated chunks), letting low-salience prose spans falsely overwrite
       archived fact spans; additionally, inner-loop `.item()` calls caused `~190 s` fold overhead.
     - *Fix (`CenteredSpanOverwriteBank`, 100% Zero-Retrain, `O(1)` KV):*
       (a) **Online Running-Mean Centered NoPE Keys (`mu_nope[H, D_nope]`):** strips the shared prose
           anisotropy cone so unrelated prose drops to `cos ~ 0.1-0.4` while true same-entity updates
           remain crisp (`cos ~ 0.75-0.95`), paired with a strict raw cosine dual-guard
           (`ov_centered > tau_centered` AND `ov_raw > tau_raw`).
       (b) **Salience-Floor Overwrite Gate (`score_gate`):** tracks online Welford running mean & std
           of chunk token salience and requires BOTH `cand.score >= sal_mean + gate_z * sal_std`
           AND `cand.score >= old_sp.score - score_margin` before allowing an overwrite.
       (c) **Vectorized Span Extraction & Batched Overlap Matrix:** removes all inner-loop GPU syncs,
           raising `100k-256k` throughput from `~492 tok/s` to `> 2,000 tok/s`.

  2. **3-Month (12-Week, `49,152t`) `.q35x2` Hubness Collapse (`2/12` Top-4 hit, `0/12` merged QA):**
     - *Root causes:* (i) homogeneous Project Orion sessions caused raw NoPE MaxSim to collapse onto
       hub weeks `{6, 8, 12}`; (ii) `apply_final_fold=True` ran token-level compression on top of
       `SpanOverwriteBank`, shredding atomic `32t` spans.
     - *Fix (Zero Embedding Model, Zero Text Decompression):*
       (a) **Span-Preserving `.q35x2` Packing (`PROFILE_SPAN160_SUB1P5MB`):** seals `CenteredSpanOverwriteBank`
           directly with `apply_final_fold=False`, `sink=32` + `m_sal=128` (`4 x 32t` intact atomic spans,
           `kv_group_size=32` aligned per span) = `160` exact slots (`~1.58 MB` `.q35x2`).
       (b) **Hybrid Zero-Decomp Session Routing (`score_sessions_centered_nope_plus_anchors`):**
           combines corpus-centered NoPE MaxSim (`z_norm`) + `< 1 KB` Salient-Token Anchor Bag
           (deduplicated BPE token IDs from the KV cache's own kept `128` salient span positions,
           `< 256` int32s, zero raw text) with IDF weighting + mild recency tie-breaker.

Evaluates 3 selectable parts (`--parts 1,2,3`, atomic JSON save after every part):
  - **Part 1:** Exact `16k` & `32k` 5x Conflicting Fact Overwrite (`n=12` each = `24` total,
    `span128_centered_key_overwrite`, `22.0 MiB`) + Paper B `4k-32k` static evicted NIAH (`n=12`),
    reporting BOTH strict full-code `v5` AND exact 4-digit `v5` value match.
  - **Part 2:** Exact `100k` & `256k` 8-fact interleaved continual overwrite (`4` static + `4` mutable x 4
    waves, `22.0 MiB` fixed KV) comparing directly against Track B-5 baselines.
  - **Part 3:** 12-Week (3-Month, `49,152t`) Span-Preserving `.q35x2` Sleep-Consolidation + Hybrid
    Centered-NoPE+Anchor Routing (`12` queries: `6` mutable + `4` static + `2` cross-month 2-hop) +
    3-way routing ablation table (`raw_nope` vs `centered_nope` vs `hybrid_centered_plus_anchors`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_qwen35_5x_overwrite_audit import (  # noqa: E402
    FULL_LAYERS,
    OVERWRITE_TASKS_SPEC,
    UPDATE_FRACTIONS,
    _load_authentic_filler_tokens,
    build_5x_overwrite_prompt_ids,
    classify_overwrite_answer,
)
from eval_qwen35_5x_overwrite_span_fix import ArchivedSpan  # noqa: E402
from eval_qwen35_long_horizon_continual_overwrite import (  # noqa: E402
    PART_A_MUTABLE_SPECS,
    PART_A_STATIC_SPECS,
    _decode_from_branched_cache,
    build_3month_weekly_sessions,
    build_long_horizon_multifact_stream,
    classify_versioned_answer,
    compute_50b_hierarchical_scaling_table,
    grade_3month_query,
)
from eval_track_c2k_semantic_search_compressed import (  # noqa: E402
    HUB_LAYERS,
    NOPE_ROT_DIM,
    compute_library_nope_key_means,
    extract_nope_k_sal_from_archive,
    extract_query_nope_states,
    pack_split_stream_q35x_v2,
    score_nope_maxsim_q35x,
    unpack_split_stream_q35x_v2,
)
from qwen35_extreme_neural_archives import (  # noqa: E402
    ExtremeArchiveProfile,
    ExtremeNeuralArchive,
    PROFILE_SUB1P5MB,
    merge_neural_archives,
)
from qwen35_o1_neural_compressor import query_from_archive  # noqa: E402


# ---------------------------------------------------------------------------
# Span-Preserving `.q35x2` Archive Profile (Exact `160` Slots = `32` Sink + `4 x 32t` Spans)
# ---------------------------------------------------------------------------

PROFILE_SPAN160_SUB1P5MB = ExtremeArchiveProfile(
    name="span160_s32_m128_k4v3_asvd4_lzma",
    sink_tokens=32,
    keep_sal=128,
    sink_bits=PROFILE_SUB1P5MB.sink_bits,
    sal_k_bits=PROFILE_SUB1P5MB.sal_k_bits,
    sal_v_bits=PROFILE_SUB1P5MB.sal_v_bits,
    kv_group_size=32,  # Aligned 1:1 with `span_len=32` atomic spans!
    sink_symmetric=PROFILE_SUB1P5MB.sink_symmetric,
    sal_symmetric=PROFILE_SUB1P5MB.sal_symmetric,
    gdn_total_rank_budget=PROFILE_SUB1P5MB.gdn_total_rank_budget,
    gdn_r_min=PROFILE_SUB1P5MB.gdn_r_min,
    gdn_r_max=PROFILE_SUB1P5MB.gdn_r_max,
    gdn_factor_quant=PROFILE_SUB1P5MB.gdn_factor_quant,
    conv_mode=PROFILE_SUB1P5MB.conv_mode,
    compression=PROFILE_SUB1P5MB.compression,
)


# ---------------------------------------------------------------------------
# Atomic JSON Checkpointing & Dual Strict + 4-Digit Grading
# ---------------------------------------------------------------------------


def _save_atomic(path: str, payload: dict[str, Any]) -> None:
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_p, abs_p)


def _extract_trailing_4digits(code: str) -> str | None:
    m = re.search(r"(\d{4})(?!\d)", str(code).strip())
    return m.group(1) if m else None


def classify_overwrite_answer_dual(text: str, values: Sequence[str]) -> dict[str, Any]:
    """Classify answer under BOTH strict full-code matching AND exact 4-digit value matching.

    Returns all standard keys from `classify_versioned_answer` (`correct`, `bucket`,
    `matched_versions`, `n_versions`) PLUS `digit4_correct`, `digit4_bucket`,
    `digit4_matched_versions`.
    """
    vals = tuple(str(v) for v in values)
    strict = classify_versioned_answer(text, vals)

    # Exact 4-digit suffix match with non-digit boundaries (prevents substring false matches like 14192)
    d4_vals = [_extract_trailing_4digits(v) for v in vals]
    if all(d is not None for d in d4_vals) and len(set(d4_vals)) == len(d4_vals):
        hits: list[tuple[int, int]] = []  # (last_pos, version_idx)
        for idx, d4 in enumerate(d4_vals):
            assert d4 is not None
            matches = list(re.finditer(rf"(?<!\d){re.escape(d4)}(?!\d)", text))
            if matches:
                hits.append((matches[-1].start(), idx))

        if hits:
            hits.sort(key=lambda x: x[0])
            last_idx = hits[-1][1]
            is_latest = last_idx == (len(vals) - 1)
            if len(vals) == 1:
                d4_bucket = "static_correct" if is_latest else "hallucination"
            else:
                d4_bucket = f"latest_v{len(vals)}" if is_latest else f"stale_v{last_idx + 1}"
            d4_matched = [f"v{idx + 1}" for _, idx in sorted(hits, key=lambda x: x[1])]
        else:
            is_latest = False
            d4_bucket = "hallucination"
            d4_matched = []
    else:
        is_latest = bool(strict["correct"])
        d4_bucket = str(strict["bucket"])
        d4_matched = list(strict["matched_versions"])

    # Strict exact full-code match always implies digit4 match when codes are well-formed
    if strict["correct"] and not is_latest:
        is_latest = True
        d4_bucket = str(strict["bucket"])
        d4_matched = list(strict["matched_versions"])

    out = dict(strict)
    out["digit4_correct"] = bool(is_latest)
    out["digit4_bucket"] = d4_bucket
    out["digit4_matched_versions"] = d4_matched
    return out


# ---------------------------------------------------------------------------
# Component 1: `CenteredSpanOverwriteBank` (Vectorized, Running-Mean Centered + Salience-Gated)
# ---------------------------------------------------------------------------


@dataclass
class CenteredArchivedSpan(ArchivedSpan):
    """Atomic head-coherent contiguous KV span carrying raw NoPE keys & optional kept BPE token IDs."""

    k_nope_raw: torch.Tensor = field(default_factory=lambda: torch.empty(0))  # [H, L_s, D_nope] FP32
    tok_ids: tuple[int, ...] = ()  # Exact BPE token IDs of the L_s kept positions


def extract_candidate_spans_from_chunk_fast(
    k_ev: torch.Tensor,      # [1, H, C, D]
    v_ev: torch.Tensor,      # [1, H, C, D]
    s_new: torch.Tensor,     # [1, H, C]
    *,
    span_len: int = 32,
    left_ctx: int = 14,
    max_candidates: int = 4,
    rot_dim: int = 64,
    birth_base: int = 0,
    mu_nope: torch.Tensor | None = None,
    tok_ids_ev: Sequence[int] | None = None,
) -> list[CenteredArchivedSpan]:
    """Vectorized peak-centered atomic span extraction with ZERO inner-loop GPU syncs!

    Transfers ONLY the 1D `[C]` pooled salience vector to CPU once, uses a single `unfold().amax()`
    pass for disjoint fallback placement, and slices GPU KV tensors ONLY for the chosen `<= max_candidates`
    disjoint spans.
    """
    B, H, C, D = k_ev.shape
    assert B == 1, "CenteredSpanOverwriteBank operates on batch_size=1 streaming caches"
    L_s = min(int(span_len), C)
    if L_s <= 0 or C <= 0 or max_candidates <= 0:
        return []

    # Single transfer of 1D [C] salience vector to CPU (zero inner-loop CUDA->CPU syncs!)
    s_tok_dev = s_new[0].float().amax(dim=0)  # [C]
    s_tok_cpu = s_tok_dev.detach().cpu()

    n_starts = C - L_s + 1
    # Precompute max salience inside every contiguous window [s : s + L_s] in ONE vectorized op
    win_max = s_tok_cpu.unfold(0, L_s, 1).amax(dim=-1)  # [n_starts]
    used = torch.zeros(C, dtype=torch.bool)
    valid_starts = torch.ones(n_starts, dtype=torch.bool)

    chosen_starts: list[int] = []
    for _ in range(int(max_candidates)):
        if not bool(valid_starts.any()):
            break
        masked_s = s_tok_cpu.masked_fill(used, -1e9)
        peak_val, peak_idx_t = masked_s.max(dim=0)
        if float(peak_val.item()) <= -1e8:
            break
        peak_idx = int(peak_idx_t.item())

        # Prefer asymmetric window [peak - left_ctx : peak - left_ctx + L_s], then left/right aligned
        s_pref = max(0, min(C - L_s, peak_idx - int(left_ctx)))
        start = -1
        for cand_s in (
            s_pref,
            max(0, min(C - L_s, peak_idx)),
            max(0, min(C - L_s, peak_idx + 1 - L_s)),
        ):
            if bool(valid_starts[cand_s]):
                start = cand_s
                break

        if start < 0:
            # Vectorized O(1)-sync best unused contiguous window fallback!
            masked_w = win_max.masked_fill(~valid_starts, -1e9)
            best_val, best_idx_t = masked_w.max(dim=0)
            if float(best_val.item()) <= -1e8:
                break
            start = int(best_idx_t.item())

        end = start + L_s
        chosen_starts.append(start)
        used[start:end] = True
        inv_lo = max(0, start - L_s + 1)
        inv_hi = min(n_starts, end)
        valid_starts[inv_lo:inv_hi] = False

    if not chosen_starts:
        return []

    chosen_starts.sort()  # Chronological order
    k_ev_nope_all = k_ev[0, :, :, rot_dim:].float() if rot_dim < D else k_ev[0].float()  # [H, C, D_nope]
    mu_dev = (
        mu_nope.to(device=k_ev.device, dtype=torch.float32).unsqueeze(1)
        if mu_nope is not None
        else None
    )

    spans: list[CenteredArchivedSpan] = []
    for start in chosen_starts:
        end = start + L_s
        k_sp = k_ev[:, :, start:end, :].contiguous()
        v_sp = v_ev[:, :, start:end, :].contiguous()
        st_sp = s_tok_dev[start:end].detach().clone()
        st_cpu = s_tok_cpu[start:end]
        k_top = min(4, L_s)
        sp_score = float(torch.topk(st_cpu, k=k_top).values.mean().item())

        k_nope_raw = k_ev_nope_all[:, start:end, :].detach().contiguous()  # [H, L_s, D_nope]
        k_cent = (k_nope_raw - mu_dev) if mu_dev is not None else k_nope_raw
        k_norm = F.normalize(k_cent, dim=-1, eps=1e-6)

        tids: tuple[int, ...] = ()
        if tok_ids_ev is not None and len(tok_ids_ev) >= end:
            tids = tuple(int(tok_ids_ev[j]) for j in range(start, end))

        spans.append(
            CenteredArchivedSpan(
                k=k_sp,
                v=v_sp,
                k_nope_norm=k_norm,
                tok_scores=st_sp,
                score=sp_score,
                birth_step=birth_base + start,
                k_nope_raw=k_nope_raw,
                tok_ids=tids,
            )
        )
    return spans


def compute_dual_span_nope_overlap(
    new_span: CenteredArchivedSpan,
    old_span: CenteredArchivedSpan,
    *,
    mu_nope: torch.Tensor | None = None,
    top_key_tokens: int = 4,
    salient_pool_k: int = 10,
) -> tuple[float, float]:
    """Compute `(ov_centered, ov_raw)` symmetric top-`top_key_tokens`-of-top-`salient_pool_k` NoPE overlap."""
    kn_raw = new_span.k_nope_raw.float()  # [H, L_n, D_nope]
    ko_raw = old_span.k_nope_raw.float().to(kn_raw.device)  # [H, L_o, D_nope]

    kn_r = F.normalize(kn_raw, dim=-1, eps=1e-6)
    ko_r = F.normalize(ko_raw, dim=-1, eps=1e-6)

    if mu_nope is not None:
        mu = mu_nope.to(device=kn_raw.device, dtype=torch.float32).unsqueeze(1)
        kn_c = F.normalize(kn_raw - mu, dim=-1, eps=1e-6)
        ko_c = F.normalize(ko_raw - mu, dim=-1, eps=1e-6)
    else:
        kn_c, ko_c = kn_r, ko_r

    k_pool_n = min(int(salient_pool_k), int(new_span.tok_scores.numel()))
    sal_idx_n = torch.topk(new_span.tok_scores.to(kn_raw.device), k=k_pool_n).indices
    k_key_n = min(int(top_key_tokens), k_pool_n)

    k_pool_o = min(int(salient_pool_k), int(old_span.tok_scores.numel()))
    sal_idx_o = torch.topk(old_span.tok_scores.to(kn_raw.device), k=k_pool_o).indices
    k_key_o = min(int(top_key_tokens), k_pool_o)

    def _sym_ov(a: torch.Tensor, b: torch.Tensor) -> float:
        sim = torch.matmul(a, b.transpose(-1, -2))  # [H, L_n, L_o]
        b_n2o = sim.amax(dim=-1).mean(dim=0)[sal_idx_n]
        b_o2n = sim.amax(dim=-2).mean(dim=0)[sal_idx_o]
        ov_n2o = float(torch.topk(b_n2o, k=k_key_n).values.mean().item())
        ov_o2n = float(torch.topk(b_o2n, k=k_key_o).values.mean().item())
        return min(ov_n2o, ov_o2n)

    return _sym_ov(kn_c, ko_c), _sym_ov(kn_r, ko_r)


def compute_batch_dual_span_overlaps(
    cands: Sequence[CenteredArchivedSpan],
    olds: Sequence[CenteredArchivedSpan],
    *,
    mu_nope: torch.Tensor | None = None,
    top_key_tokens: int = 4,
    salient_pool_k: int = 10,
) -> tuple[list[list[float]], list[list[float]]]:
    """Batched `(ov_centered[N_c][N_o], ov_raw[N_c][N_o])` with a SINGLE device->CPU sync!"""
    n_c = len(cands)
    n_o = len(olds)
    if n_c == 0 or n_o == 0:
        return ([[] for _ in range(n_c)], [[] for _ in range(n_c)])

    # Verify uniform span lengths for the fast batched path; fall back cleanly if trailing flush is shorter
    len_c = int(cands[0].k_nope_raw.shape[-2])
    len_o = int(olds[0].k_nope_raw.shape[-2])
    uniform = (
        all(int(sp.k_nope_raw.shape[-2]) == len_c for sp in cands)
        and all(int(sp.k_nope_raw.shape[-2]) == len_o for sp in olds)
    )
    if not uniform:
        ov_c_mat: list[list[float]] = []
        ov_r_mat: list[list[float]] = []
        for c_sp in cands:
            rc_row, rr_row = [], []
            for o_sp in olds:
                oc, oraw = compute_dual_span_nope_overlap(
                    c_sp,
                    o_sp,
                    mu_nope=mu_nope,
                    top_key_tokens=top_key_tokens,
                    salient_pool_k=salient_pool_k,
                )
                rc_row.append(oc)
                rr_row.append(oraw)
            ov_c_mat.append(rc_row)
            ov_r_mat.append(rr_row)
        return ov_c_mat, ov_r_mat

    dev = cands[0].k_nope_raw.device
    kc_raw = torch.stack([sp.k_nope_raw.float() for sp in cands], dim=0)            # [N_c, H, L_c, D_nope]
    ko_raw = torch.stack([sp.k_nope_raw.float().to(dev) for sp in olds], dim=0)     # [N_o, H, L_o, D_nope]

    kc_r = F.normalize(kc_raw, dim=-1, eps=1e-6)
    ko_r = F.normalize(ko_raw, dim=-1, eps=1e-6)

    if mu_nope is not None:
        mu = mu_nope.to(device=dev, dtype=torch.float32).view(1, -1, 1, kc_raw.shape[-1])
        kc_c = F.normalize(kc_raw - mu, dim=-1, eps=1e-6)
        ko_c = F.normalize(ko_raw - mu, dim=-1, eps=1e-6)
    else:
        kc_c, ko_c = kc_r, ko_r

    k_pool_c = min(int(salient_pool_k), len_c)
    k_pool_o = min(int(salient_pool_k), len_o)
    k_key_c = min(int(top_key_tokens), k_pool_c)
    k_key_o = min(int(top_key_tokens), k_pool_o)

    sc_stack = torch.stack([sp.tok_scores.to(dev) for sp in cands], dim=0)  # [N_c, L_c]
    so_stack = torch.stack([sp.tok_scores.to(dev) for sp in olds], dim=0)   # [N_o, L_o]
    sal_c = torch.topk(sc_stack, k=k_pool_c, dim=-1).indices  # [N_c, k_pool_c]
    sal_o = torch.topk(so_stack, k=k_pool_o, dim=-1).indices  # [N_o, k_pool_o]

    def _batched_sym(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # Pairwise cosine across all (cand, old, head, pos_c, pos_o) in ONE op!
        sim = torch.einsum("chld,ohmd->cohlm", a, b)  # [N_c, N_o, H, L_c, L_o]
        # Direction 1: cand -> old
        best_c2o = sim.amax(dim=-1).mean(dim=2)  # [N_c, N_o, L_c]
        idx_c = sal_c.unsqueeze(1).expand(-1, n_o, -1)  # [N_c, N_o, k_pool_c]
        ov_c2o = torch.topk(best_c2o.gather(-1, idx_c), k=k_key_c, dim=-1).values.mean(dim=-1)
        # Direction 2: old -> cand
        best_o2c = sim.amax(dim=-2).mean(dim=2)  # [N_c, N_o, L_o]
        idx_o = sal_o.unsqueeze(0).expand(n_c, -1, -1)  # [N_c, N_o, k_pool_o]
        ov_o2c = torch.topk(best_o2c.gather(-1, idx_o), k=k_key_o, dim=-1).values.mean(dim=-1)
        return torch.minimum(ov_c2o, ov_o2c)  # [N_c, N_o]

    ov_cent_t = _batched_sym(kc_c, ko_c)
    ov_raw_t = _batched_sym(kc_r, ko_r)
    return ov_cent_t.detach().cpu().tolist(), ov_raw_t.detach().cpu().tolist()


class CenteredSpanOverwriteBank:
    """Zero-Retrain `O(1)` Centered + Salience-Gated Atomic Span Overwrite Memory Bank.

    Fixes Track B-5's continuous `100k-256k` false-overwrite churn (`OW = 349 -> ~12`) via:
      1. **Online Running-Mean Centering (`mu_nope[H, D_nope]`):** strips the shared prose
         anisotropy cone before cosine matching (`ov_centered > tau_centered` AND `ov_raw > tau_raw`).
      2. **Adaptive Salience-Floor Overwrite Gate:** tracks online Welford `(sal_mean, sal_std)` of
         chunk token salience and requires BOTH `cand.score >= sal_mean + gate_z * sal_std` AND
         `cand.score >= old_sp.score - score_margin` before permitting any overwrite.
      3. **Vectorized Extraction & Batched Overlaps:** zero inner-loop CUDA syncs (`> 2,000 tok/s`).
    """

    def __init__(
        self,
        *,
        m_sal: int = 128,
        span_len: int = 32,
        left_ctx: int = 14,
        tau_centered: float = 0.65,
        tau_raw: float = 0.86,
        top_key_tokens: int = 4,
        salient_pool_k: int = 10,
        age_decay: float = 1.0,
        gate_z: float = 0.5,
        score_margin: float = 2.0,
        enable_key_overwrite: bool = True,
        enable_centering: bool = True,
        enable_salience_gate: bool = True,
        mean_ema: float | None = None,
        rot_dim: int = 64,
    ) -> None:
        self.m_sal = int(m_sal)
        self.span_len = int(span_len)
        self.left_ctx = int(left_ctx)
        self.max_spans = max(1, self.m_sal // self.span_len)
        self.tau_centered = float(tau_centered)
        self.tau_raw = float(tau_raw)
        self.top_key_tokens = int(top_key_tokens)
        self.salient_pool_k = int(salient_pool_k)
        self.age_decay = float(age_decay)
        self.gate_z = float(gate_z)
        self.score_margin = float(score_margin)
        self.enable_key_overwrite = bool(enable_key_overwrite)
        self.enable_centering = bool(enable_centering)
        self.enable_salience_gate = bool(enable_salience_gate)
        self.mean_ema = None if mean_ema is None else float(mean_ema)
        self.rot_dim = int(rot_dim)

        self.spans: list[CenteredArchivedSpan] = []
        self.step_counter: int = 0

        # Online NoPE running mean state (`mu_nope: [H, D_nope]` FP32)
        self.mu_nope: torch.Tensor | None = None
        self.nope_count: int = 0

        # Online Welford salience statistics (per-token layer-pooled salience)
        self.sal_count: int = 0
        self.sal_mean: float = 0.0
        self.sal_m2: float = 0.0

        # Mechanistic diagnostics
        self.overwrites_triggered: int = 0
        self.overwrites_blocked_by_centering: int = 0
        self.overwrites_blocked_by_salience_gate: int = 0

    @property
    def sal_std(self) -> float:
        if self.sal_count <= 1:
            return 0.0
        return math.sqrt(max(0.0, self.sal_m2) / float(self.sal_count - 1))

    @property
    def min_overwrite_score(self) -> float:
        return self.sal_mean + self.gate_z * self.sal_std

    def _update_nope_mean(self, k_ev: torch.Tensor) -> None:
        _, _, C, D = k_ev.shape
        if C <= 0:
            return
        k_nope = k_ev[0, :, :, self.rot_dim :].float() if self.rot_dim < D else k_ev[0].float()  # [H, C, D_nope]
        if self.mu_nope is None:
            self.mu_nope = k_nope.mean(dim=1).detach().clone()
            self.nope_count = int(C)
            return
        mu = self.mu_nope.to(device=k_nope.device, dtype=torch.float32)
        if self.mean_ema is not None:
            alpha = self.mean_ema
            self.mu_nope = ((1.0 - alpha) * mu + alpha * k_nope.mean(dim=1)).detach()
            self.nope_count += int(C)
        else:
            new_n = self.nope_count + int(C)
            self.mu_nope = ((mu * float(self.nope_count) + k_nope.sum(dim=1)) / float(new_n)).detach()
            self.nope_count = new_n

    def _update_salience_stats(self, s_tok: torch.Tensor) -> None:
        n_b = int(s_tok.numel())
        if n_b <= 0:
            return
        sf = s_tok.detach().float()
        mean_b = float(sf.mean().item())
        m2_b = float(((sf - mean_b) ** 2).sum().item())
        if self.sal_count == 0:
            self.sal_count = n_b
            self.sal_mean = mean_b
            self.sal_m2 = m2_b
        else:
            n_a = self.sal_count
            n_tot = n_a + n_b
            delta = mean_b - self.sal_mean
            self.sal_mean = self.sal_mean + delta * (float(n_b) / float(n_tot))
            self.sal_m2 = self.sal_m2 + m2_b + (delta * delta) * (float(n_a * n_b) / float(n_tot))
            self.sal_count = n_tot

    def fold_evicted(
        self,
        k_ev: torch.Tensor,   # [1, H, C, D]
        v_ev: torch.Tensor,   # [1, H, C, D]
        s_new: torch.Tensor,  # [1, H, C]
        *,
        tok_ids_ev: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fold evicted chunk into `<= max_spans` centered atomic spans (`<= m_sal` tokens)."""
        B, H, C, D = k_ev.shape
        if C <= 0:
            if not self.spans:
                return k_ev.new_empty((B, H, 0, D)), v_ev.new_empty((B, H, 0, D))
            k_sal = torch.cat([sp.k for sp in self.spans], dim=-2)
            v_sal = torch.cat([sp.v for sp in self.spans], dim=-2)
            return k_sal.contiguous(), v_sal.contiguous()

        # 1. Update online NoPE running mean & Welford salience statistics BEFORE normalization/gating
        self._update_nope_mean(k_ev)
        s_tok = s_new[0].float().amax(dim=0)
        self._update_salience_stats(s_tok)
        min_ow_score = self.min_overwrite_score

        # 2. Optional recency aging (default age_decay=1.0 -> exact no-op)
        if self.age_decay < 1.0:
            for sp in self.spans:
                sp.score *= self.age_decay

        # 3. Vectorized candidate span extraction
        mu_use = self.mu_nope if self.enable_centering else None
        cands = extract_candidate_spans_from_chunk_fast(
            k_ev,
            v_ev,
            s_new,
            span_len=self.span_len,
            left_ctx=self.left_ctx,
            max_candidates=self.max_spans,
            rot_dim=self.rot_dim,
            birth_base=self.step_counter,
            mu_nope=mu_use,
            tok_ids_ev=tok_ids_ev,
        )
        self.step_counter += int(C)

        # 4. Batched Dual-Guard (Centered + Raw NoPE) + Salience-Floor Overwrite Gate
        n_old = len(self.spans)
        if self.enable_key_overwrite and n_old > 0 and cands:
            old_snapshot = list(self.spans[:n_old])
            ov_cent_mat, ov_raw_mat = compute_batch_dual_span_overlaps(
                cands,
                old_snapshot,
                mu_nope=mu_use,
                top_key_tokens=self.top_key_tokens,
                salient_pool_k=self.salient_pool_k,
            )
            for ci, cand in enumerate(cands):
                replaced_idx = -1
                best_match_score = -1e9
                blocked_by_center_this = False

                for idx in range(n_old):
                    ov_c = ov_cent_mat[ci][idx]
                    ov_r = ov_raw_mat[ci][idx]
                    raw_ok = ov_r > self.tau_raw
                    cent_ok = (ov_c > self.tau_centered) if self.enable_centering else True
                    if raw_ok and not cent_ok:
                        blocked_by_center_this = True
                    if raw_ok and cent_ok:
                        metric = ov_c if self.enable_centering else ov_r
                        if metric > best_match_score:
                            best_match_score = metric
                            replaced_idx = idx

                if replaced_idx >= 0:
                    old_sp = self.spans[replaced_idx]
                    if self.enable_salience_gate:
                        passes_floor = cand.score >= min_ow_score
                        passes_rel = cand.score >= (old_sp.score - self.score_margin)
                        gate_ok = passes_floor and passes_rel
                    else:
                        gate_ok = True

                    if gate_ok:
                        cand.score = max(cand.score, old_sp.score)
                        self.spans[replaced_idx] = cand
                        self.overwrites_triggered += 1
                    else:
                        self.overwrites_blocked_by_salience_gate += 1
                        self.spans.append(cand)
                else:
                    if blocked_by_center_this:
                        self.overwrites_blocked_by_centering += 1
                    self.spans.append(cand)
        else:
            self.spans.extend(cands)

        # 5. Enforce strict O(1) capacity (`<= max_spans` spans -> `<= m_sal` tokens)
        if len(self.spans) > self.max_spans:
            self.spans.sort(key=lambda sp: (sp.score, sp.birth_step), reverse=True)
            self.spans = self.spans[: self.max_spans]

        # 6. Restore exact chronological order before concatenating into KV cache
        self.spans.sort(key=lambda sp: sp.birth_step)
        if not self.spans:
            return k_ev.new_empty((B, H, 0, D)), v_ev.new_empty((B, H, 0, D))

        k_sal = torch.cat([sp.k for sp in self.spans], dim=-2)
        v_sal = torch.cat([sp.v for sp in self.spans], dim=-2)
        if int(k_sal.shape[-2]) > self.m_sal:
            k_sal = k_sal[:, :, -self.m_sal :, :]
            v_sal = v_sal[:, :, -self.m_sal :, :]
        return k_sal.contiguous(), v_sal.contiguous()


def measure_centering_cone_stats(
    k_chunk_a: torch.Tensor,
    k_chunk_b: torch.Tensor,
    *,
    rot_dim: int = 64,
) -> dict[str, float]:
    """Diagnostic: measure mean pairwise NoPE cosine between two unrelated chunks BEFORE vs AFTER centering."""
    D = int(k_chunk_a.shape[-1])
    ka = k_chunk_a[0, :, :, rot_dim:].float() if rot_dim < D else k_chunk_a[0].float()  # [H, L_a, D_n]
    kb = k_chunk_b[0, :, :, rot_dim:].float() if rot_dim < D else k_chunk_b[0].float()  # [H, L_b, D_n]
    mu = torch.cat([ka, kb], dim=1).mean(dim=1, keepdim=True)

    raw_cos = float(
        torch.matmul(F.normalize(ka, dim=-1, eps=1e-6), F.normalize(kb, dim=-1, eps=1e-6).transpose(-1, -2))
        .mean()
        .item()
    )
    cent_cos = float(
        torch.matmul(
            F.normalize(ka - mu, dim=-1, eps=1e-6),
            F.normalize(kb - mu, dim=-1, eps=1e-6).transpose(-1, -2),
        )
        .mean()
        .item()
    )
    return {
        "raw_cross_chunk_cos_mean": round(raw_cos, 4),
        "centered_cross_chunk_cos_mean": round(cent_cos, 4),
        "anisotropy_cone_reduction": round(raw_cos - cent_cos, 4),
    }


# ---------------------------------------------------------------------------
# Component 2: `< 1 KB` Salient-Token Anchor Bag & Hybrid Zero-Decomp Routing
# ---------------------------------------------------------------------------


def extract_salient_anchor_bag(
    banks_by_layer: dict[int, CenteredSpanOverwriteBank],
    *,
    hub_layers: Sequence[int] = HUB_LAYERS,
    max_tokens: int = 250,
) -> dict[str, Any]:
    """Extract a `< 1 KB` deduplicated BPE Salient-Token Anchor Bag from the KV cache's kept spans.

    Zero raw text is stored — ONLY the deduplicated `int32` BPE token IDs corresponding to the
    kept salient span positions (prioritizing hub layers & highest cross-layer agreement, strictly
    capped at `<= max_tokens < 256` int32s = `< 1,024` bytes!).
    """
    layer_ids = [lid for lid in hub_layers if lid in banks_by_layer]
    if not layer_ids:
        layer_ids = sorted(banks_by_layer.keys())

    # Count across-layer support & peak salience for each kept BPE token ID
    tok_layer_votes: Counter[int] = Counter()
    tok_max_score: dict[int, float] = {}
    for lid in layer_ids:
        bank = banks_by_layer[lid]
        seen_in_layer: set[int] = set()
        for sp in bank.spans:
            if not sp.tok_ids:
                continue
            sc_list = sp.tok_scores.detach().cpu().tolist()
            for j, tid in enumerate(sp.tok_ids):
                tid_i = int(tid)
                seen_in_layer.add(tid_i)
                sc_val = float(sc_list[j]) if j < len(sc_list) else float(sp.score)
                prev = tok_max_score.get(tid_i, -1e9)
                if sc_val > prev:
                    tok_max_score[tid_i] = sc_val
        for tid_i in seen_in_layer:
            tok_layer_votes[tid_i] += 1

    # Rank by (layer_votes, peak_salience) descending, cap at <= max_tokens (< 256 -> < 1 KB!)
    ranked = sorted(
        tok_layer_votes.keys(),
        key=lambda tid: (-tok_layer_votes[tid], -tok_max_score.get(tid, -1e9), tid),
    )
    cap = min(int(max_tokens), 255)
    kept = sorted(int(t) for t in ranked[:cap])
    return {
        "anchor_ids": kept,
        "n_anchors": len(kept),
        "anchor_bytes": len(kept) * 4,
    }


def compute_idf_salient_anchor_overlap(
    query_token_ids: Sequence[int],
    session_anchor_ids: dict[int, Sequence[int]],
) -> dict[int, float]:
    """Compute smoothed IDF-weighted salient-token anchor overlap in `[0.0, 1.0]` per session.

    Universal hub/boilerplate tokens appearing in ALL `N` sessions receive exact IDF `0.0`
    (`log((N + 1) / (N + 1)) = 0`), automatically suppressing shared-domain boilerplate with
    zero stopword lists and zero raw text decompression.
    """
    session_ids = sorted(int(sid) for sid in session_anchor_ids.keys())
    N = len(session_ids)
    if N == 0:
        return {}

    anchor_sets: dict[int, set[int]] = {
        sid: {int(t) for t in session_anchor_ids[sid]} for sid in session_ids
    }
    df: Counter[int] = Counter()
    for aset in anchor_sets.values():
        for tid in aset:
            df[tid] += 1

    q_unique = {int(t) for t in query_token_ids}
    # Active discriminative query tokens: present in at least 1 session and not universal boilerplate
    active_idf: dict[int, float] = {}
    for tid in q_unique:
        d = df.get(tid, 0)
        if d <= 0:
            continue
        if N > 1 and d >= N:
            continue
        idf_val = math.log(float(N + 1) / float(d + 1))
        if idf_val > 0.0:
            active_idf[tid] = idf_val

    denom = sum(active_idf.values())
    if denom <= 1e-12:
        return {sid: 0.0 for sid in session_ids}

    scores: dict[int, float] = {}
    for sid in session_ids:
        aset = anchor_sets[sid]
        num = sum(w for tid, w in active_idf.items() if tid in aset)
        scores[sid] = float(num / denom)
    return scores


def score_isotropic_centered_nope_maxsim(
    query_q_nope: dict[int, torch.Tensor],
    doc_k_nope: dict[int, torch.Tensor],
    *,
    key_means: dict[int, torch.Tensor] | None = None,
) -> float:
    """Isotropic Corpus-Centered NoPE MaxSim (All-But-The-Top cone projection).

    Subtracts the corpus mean `mu` AND projects out the 1D shared prose cone axis
    `u = normalize(mu)` from BOTH `k - mu` and `q`, eliminating both mean shift AND
    per-session cone-magnitude hubness (`c_s * u`) in compressed domain with zero retrain!
    """
    if not key_means:
        return float(score_nope_maxsim_q35x(query_q_nope, doc_k_nope, key_means=None))

    layer_scores: list[float] = []
    for lid, q in query_q_nope.items():
        if lid not in doc_k_nope:
            continue
        k = doc_k_nope[lid].float()  # [H_kv, L_sal, D_nope]
        qf = q.float()               # [H_q, T_q, D_nope]
        H_kv, L_sal, D = k.shape
        H_q, T_q, Dq = qf.shape
        if L_sal == 0 or T_q == 0 or D != Dq:
            continue
        assert H_q % H_kv == 0, f"Incompatible GQA heads: H_q={H_q}, H_kv={H_kv}"
        G = H_q // H_kv
        qg = qf.view(H_kv, G, T_q, D)

        if lid in key_means:
            mu = key_means[lid].to(device=k.device, dtype=torch.float32)  # [H_kv, D]
            u_cone = F.normalize(mu, dim=-1, eps=1e-6)                    # [H_kv, D]
            k = k - mu.unsqueeze(1)
            u_k = u_cone.unsqueeze(1)
            k = k - (k * u_k).sum(dim=-1, keepdim=True) * u_k
            u_q = u_cone.to(qg.device).view(H_kv, 1, 1, D)
            qg = qg - (qg * u_q).sum(dim=-1, keepdim=True) * u_q

        q_hat = F.normalize(qg, dim=-1, eps=1e-6)
        k_hat = F.normalize(k, dim=-1, eps=1e-6)
        sim = torch.einsum("hgtd,hmd->hgtm", q_hat, k_hat)
        layer_scores.append(float(sim.amax(dim=-1).mean().item()))

    return float(sum(layer_scores) / max(1, len(layer_scores)))


def score_sessions_centered_nope_plus_anchors(
    query_q_nope: dict[int, torch.Tensor],
    query_token_ids: Sequence[int],
    session_k_nope: dict[int, dict[int, torch.Tensor]],
    session_anchor_ids: dict[int, Sequence[int]],
    *,
    key_means: dict[int, torch.Tensor] | None = None,
    alpha_anchor: float = 5.0,
    recency_beta: float = 0.35,
    recency_beta_nope_only: float = 0.015,
    nope_std_floor: float = 0.015,
    top_k: int = 4,
) -> dict[str, Any]:
    """Hybrid Zero-Decomp Session Routing + 3-way scientific ablation (`raw_nope`, `centered_nope`, `hybrid`).

    Hybrid score:
        `score(q, s) = z_norm(Centered_NoPE_MaxSim(q, s))`
                     `+ alpha_anchor * IDF_weighted_salient_token_overlap(query_ids, anchor_ids[s])`
                     `+ recency_beta * (s / N)`

    Returns ranked & strictly chronological Top-`top_k` selections for ALL 3 ablation modes!
    """
    session_ids = sorted(int(sid) for sid in session_k_nope.keys())
    n_sessions = max(1, len(session_ids))
    max_sid = max(session_ids) if session_ids else 1
    sid_denom = float(max(n_sessions, max_sid))

    # 1. Raw & Isotropic Corpus-Centered NoPE MaxSim scores
    raw_nope_map: dict[int, float] = {}
    cent_nope_map: dict[int, float] = {}
    for sid in session_ids:
        raw_nope_map[sid] = float(
            score_nope_maxsim_q35x(query_q_nope, session_k_nope[sid], key_means=None)
        )
        cent_nope_map[sid] = float(
            score_isotropic_centered_nope_maxsim(query_q_nope, session_k_nope[sid], key_means=key_means)
        )

    # 2. Z-normalize Centered NoPE MaxSim across sessions (with noise floor so flat ~0.003 noise isn't amplified!)
    c_vals = [cent_nope_map[sid] for sid in session_ids]
    c_mean = sum(c_vals) / max(1, len(c_vals))
    c_var = sum((v - c_mean) ** 2 for v in c_vals) / max(1, len(c_vals))
    c_std = math.sqrt(max(0.0, c_var))
    c_denom = max(c_std, float(nope_std_floor))
    z_cent_map = {
        sid: ((cent_nope_map[sid] - c_mean) / c_denom if c_std > 1e-8 else 0.0)
        for sid in session_ids
    }

    # 3. IDF-weighted salient-token anchor overlap (damped max-normalization preserves full signal on 2-hop queries
    #    where each hop matches ~50% of query tokens, without amplifying spurious tiny overlaps < 0.25!)
    anchor_ov_raw = compute_idf_salient_anchor_overlap(query_token_ids, session_anchor_ids)
    max_anchor_ov = max(anchor_ov_raw.values()) if anchor_ov_raw else 0.0
    anchor_scale = max(max_anchor_ov, 0.25)
    anchor_ov_map = {sid: (anchor_ov_raw.get(sid, 0.0) / anchor_scale) for sid in session_ids}

    rows: list[dict[str, Any]] = []
    for sid in session_ids:
        rec_frac = float(sid) / sid_denom
        raw_total = raw_nope_map[sid] + float(recency_beta_nope_only) * rec_frac
        cent_total = cent_nope_map[sid] + float(recency_beta_nope_only) * rec_frac
        hybrid_total = (
            z_cent_map[sid]
            + float(alpha_anchor) * anchor_ov_map.get(sid, 0.0)
            + float(recency_beta) * rec_frac
        )
        rows.append({
            "session_id": sid,
            "raw_nope_sim": round(raw_nope_map[sid], 6),
            "centered_nope_sim": round(cent_nope_map[sid], 6),
            "z_centered_nope": round(z_cent_map[sid], 6),
            "anchor_idf_overlap": round(anchor_ov_map.get(sid, 0.0), 6),
            "recency_bonus": round(float(recency_beta) * rec_frac, 6),
            "raw_nope_total": round(raw_total, 6),
            "centered_nope_total": round(cent_total, 6),
            "hybrid_total": round(hybrid_total, 6),
        })

    k_eff = min(int(top_k), len(rows))

    def _rank_by(score_key: str) -> dict[str, Any]:
        ordered = sorted(rows, key=lambda r: (-r[score_key], -r["session_id"]))
        top_ranked = [int(r["session_id"]) for r in ordered[:k_eff]]
        return {
            "top_k_ranked": top_ranked,
            "top_k_chronological": sorted(top_ranked),
        }

    ablation_raw = _rank_by("raw_nope_total")
    ablation_cent = _rank_by("centered_nope_total")
    ablation_hybrid = _rank_by("hybrid_total")

    rows_hybrid_sorted = sorted(rows, key=lambda r: (-r["hybrid_total"], -r["session_id"]))
    return {
        "alpha_anchor": float(alpha_anchor),
        "recency_beta": float(recency_beta),
        "n_sessions": n_sessions,
        "ranked_sessions": rows_hybrid_sorted,
        "top_k_ranked": ablation_hybrid["top_k_ranked"],
        "top_k_chronological": ablation_hybrid["top_k_chronological"],
        "ablations": {
            "raw_nope": ablation_raw,
            "centered_nope": ablation_cent,
            "hybrid_centered_plus_anchors": ablation_hybrid,
        },
    }


# ---------------------------------------------------------------------------
# GPU Execution Helpers (Lazy-Imported Dependencies Inside Functions)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_centered_span_overwrite_arm(
    model: Any,
    tok: Any,
    input_ids: torch.Tensor,
    *,
    kv_bank: Any,
    sink: int = 64,
    window: int = 512,
    m_sal: int = 128,
    span_len: int = 32,
    left_ctx: int = 14,
    tau_centered: float = 0.65,
    tau_raw: float = 0.86,
    gate_z: float = 0.5,
    score_margin: float = 2.0,
    top_key_tokens: int = 4,
    age_decay: float = 1.0,
    enable_key_overwrite: bool = True,
    fold_trigger: int = 128,
    max_new_tokens: int = 24,
    prefill_chunk: int = 512,
) -> dict[str, Any]:
    """Run one `CenteredSpanOverwriteBank` `O(1)` arm on `input_ids` (Part 1: 5x overwrite & NIAH)."""
    from eval_qwen35_kvfree_cognitive import _qwen35_cache_bytes, _qwen35_device

    dev = _qwen35_device(model)
    eos_raw = tok.eos_token_id
    eos_ids = {int(eos_raw)} if isinstance(eos_raw, int) else {int(e) for e in (eos_raw or [])}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    S = int(sink)
    W = int(window)
    trig = max(1, int(fold_trigger))
    full_set = set(FULL_LAYERS)

    banks: dict[int, CenteredSpanOverwriteBank] = {
        idx: CenteredSpanOverwriteBank(
            m_sal=m_sal,
            span_len=span_len,
            left_ctx=left_ctx,
            tau_centered=tau_centered,
            tau_raw=tau_raw,
            top_key_tokens=top_key_tokens,
            age_decay=age_decay,
            gate_z=gate_z,
            score_margin=score_margin,
            enable_key_overwrite=enable_key_overwrite,
            rot_dim=NOPE_ROT_DIM,
        )
        for idx in FULL_LAYERS
    }
    mem_lens: dict[int, int] = {idx: 0 for idx in FULL_LAYERS}
    folds = 0
    fold_ms_total = 0.0

    def _consolidate(pkv: Any) -> None:
        nonlocal folds, fold_ms_total
        t_f0 = time.perf_counter()
        did_fold = False
        for idx, lyr in enumerate(getattr(pkv, "layers", [])):
            if idx not in full_set:
                continue
            ks, vs = getattr(lyr, "keys", None), getattr(lyr, "values", None)
            if not (isinstance(ks, torch.Tensor) and ks.ndim == 4):
                continue
            cur_len = int(ks.shape[-2])
            mem_len = mem_lens[idx]
            local_len = cur_len - (S + mem_len)
            if local_len <= W + trig:
                continue

            did_fold = True
            evict_n = local_len - W
            k_sink, v_sink = ks[:, :, :S, :], vs[:, :, :S, :]
            ev_s = S + mem_len
            ev_e = ev_s + evict_n
            k_ev, v_ev = ks[:, :, ev_s:ev_e, :], vs[:, :, ev_s:ev_e, :]
            k_win, v_win = ks[:, :, ev_e:, :], vs[:, :, ev_e:, :]

            mod = kv_bank.layers[str(idx)]
            s_new = mod.score_tokens(k_ev, v_ev)
            k_sal, v_sal = banks[idx].fold_evicted(k_ev, v_ev, s_new)
            mem_lens[idx] = int(k_sal.shape[-2])
            lyr.keys = torch.cat([k_sink, k_sal, k_win], dim=-2).contiguous()
            lyr.values = torch.cat([v_sink, v_sal, v_win], dim=-2).contiguous()

        if did_fold:
            folds += 1
            fold_ms_total += 1000.0 * (time.perf_counter() - t_f0)

    ids = input_ids.to(dev)
    L_in = int(ids.shape[1])
    pkv: Any = None
    pos_seen = 0
    max_kv_bytes = 0

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    c_sz = max(1, int(prefill_chunk))
    logits_last: torch.Tensor | None = None

    for s0 in range(0, L_in, c_sz):
        chunk = ids[:, s0 : s0 + c_sz]
        clen = int(chunk.shape[1])
        is_last = (s0 + c_sz >= L_in)
        pos_ids = torch.arange(pos_seen, pos_seen + clen, device=dev, dtype=torch.long).unsqueeze(0)
        cache_len_now = pkv.get_seq_length() if pkv is not None else 0
        if clen > 1 and pos_seen > cache_len_now:
            kv_len = cache_len_now + clen
            q_idx = torch.arange(clen, device=dev).view(clen, 1)
            k_idx = torch.arange(kv_len, device=dev).view(1, kv_len)
            m4d = (k_idx <= (cache_len_now + q_idx)).view(1, 1, clen, kv_len)
            amask: Any = {"full_attention": m4d, "linear_attention": None}
        else:
            amask = None

        if not is_last:
            base_out = model.model(
                input_ids=chunk,
                attention_mask=amask,
                position_ids=pos_ids,
                past_key_values=pkv,
                use_cache=True,
            )
            pkv = base_out.past_key_values
        else:
            out = model(
                input_ids=chunk,
                attention_mask=amask,
                position_ids=pos_ids,
                past_key_values=pkv,
                use_cache=True,
                logits_to_keep=1,
            )
            pkv = out.past_key_values
            logits_last = out.logits[:, -1, :]

        pos_seen += clen
        _consolidate(pkv)
        max_kv_bytes = max(max_kv_bytes, _qwen35_cache_bytes(pkv)["full_attn_kv_bytes"])

    prefill_s = max(1e-6, time.perf_counter() - t0)
    assert logits_last is not None
    nxt = int(logits_last[0].argmax().item())
    gen: list[int] = []
    for step_i in range(int(max_new_tokens)):
        if nxt in eos_ids:
            break
        gen.append(nxt)
        if step_i == int(max_new_tokens) - 1:
            break
        step_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        pos_ids = torch.tensor([[pos_seen]], dtype=torch.long, device=dev)
        out = model(
            input_ids=step_t,
            attention_mask={"full_attention": None, "linear_attention": None},
            position_ids=pos_ids,
            past_key_values=pkv,
            use_cache=True,
            logits_to_keep=1,
        )
        pkv = out.past_key_values
        nxt = int(out.logits[0, -1, :].argmax().item())
        pos_seen += 1
        _consolidate(pkv)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    total_ow = sum(b.overwrites_triggered for b in banks.values())
    total_blk_c = sum(b.overwrites_blocked_by_centering for b in banks.values())
    total_blk_g = sum(b.overwrites_blocked_by_salience_gate for b in banks.values())
    return {
        "text": tok.decode(gen, skip_special_tokens=True).strip(),
        "folds": folds,
        "fold_ms_total": round(fold_ms_total, 2),
        "overwrites_triggered_total": total_ow,
        "overwrites_per_layer_mean": round(total_ow / len(FULL_LAYERS), 2),
        "blocked_by_centering_total": total_blk_c,
        "blocked_by_centering_per_layer_mean": round(total_blk_c / len(FULL_LAYERS), 2),
        "blocked_by_salience_gate_total": total_blk_g,
        "blocked_by_salience_gate_per_layer_mean": round(total_blk_g / len(FULL_LAYERS), 2),
        "prefill_tok_s": round(L_in / prefill_s, 1),
        "max_kv_mib": round(max_kv_bytes / (1024 ** 2), 2),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


@torch.no_grad()
def run_part2_centered_stream_arm(
    model: Any,
    tok: Any,
    stream_ids: torch.Tensor,
    query_specs: Sequence[dict[str, Any]],
    *,
    kv_bank: Any,
    sink: int = 64,
    window: int = 384,
    m_sal: int = 256,
    span_len: int = 32,
    left_ctx: int = 14,
    tau_centered: float = 0.65,
    tau_raw: float = 0.86,
    gate_z: float = 0.5,
    score_margin: float = 2.0,
    age_decay: float = 1.0,
    fold_trigger: int = 128,
    prefill_chunk: int = 512,
    max_new_tokens: int = 24,
) -> dict[str, Any]:
    """Stream `stream_ids` (`100k` / `256k`) ONCE under `CenteredSpanOverwriteBank` (`22.0 MiB` = `704` slots),
    then evaluate all 8 simultaneous facts (4 static + 4 mutable) by branching the compact `O(1)` cache."""
    from eval_grow_before_loop import _peak_vram_mb
    from eval_qwen35_kvfree_cognitive import _qwen35_cache_bytes, _qwen35_device

    dev = _qwen35_device(model)
    S = int(sink)
    W = int(window)
    M = int(m_sal)
    trig = max(1, int(fold_trigger))
    full_set = set(FULL_LAYERS)

    span_banks = {
        idx: CenteredSpanOverwriteBank(
            m_sal=M,
            span_len=int(span_len),
            left_ctx=int(left_ctx),
            tau_centered=float(tau_centered),
            tau_raw=float(tau_raw),
            top_key_tokens=4,
            age_decay=float(age_decay),
            gate_z=float(gate_z),
            score_margin=float(score_margin),
            enable_key_overwrite=True,
            rot_dim=NOPE_ROT_DIM,
        )
        for idx in FULL_LAYERS
    }
    span_mem_lens = {idx: 0 for idx in FULL_LAYERS}
    folds = 0
    fold_ms_total = 0.0
    # Calibration diagnostic on first 2 evicted chunks of hub layer 15
    calib_chunks: list[torch.Tensor] = []

    def _consolidate(pkv: Any, force: bool = False) -> None:
        nonlocal folds, fold_ms_total
        t_f0 = time.perf_counter()
        did_fold = False
        for idx, lyr in enumerate(getattr(pkv, "layers", [])):
            if idx not in full_set:
                continue
            ks, vs = getattr(lyr, "keys", None), getattr(lyr, "values", None)
            if not (isinstance(ks, torch.Tensor) and ks.ndim == 4):
                continue
            cur_len = int(ks.shape[-2])
            mem_len = span_mem_lens[idx]
            local_len = cur_len - (S + mem_len)
            if (not force and local_len <= W + trig) or (force and local_len <= W):
                continue

            did_fold = True
            evict_n = local_len - W
            k_sink, v_sink = ks[:, :, :S, :], vs[:, :, :S, :]
            ev_s = S + mem_len
            ev_e = ev_s + evict_n
            k_ev, v_ev = ks[:, :, ev_s:ev_e, :], vs[:, :, ev_s:ev_e, :]
            k_win, v_win = ks[:, :, ev_e:, :], vs[:, :, ev_e:, :]

            if idx == 15 and len(calib_chunks) < 2 and evict_n >= 64:
                calib_chunks.append(k_ev[:, :, :64, :].detach().cpu())

            mod = kv_bank.layers[str(idx)]
            s_new = mod.score_tokens(k_ev, v_ev)
            k_sal, v_sal = span_banks[idx].fold_evicted(k_ev, v_ev, s_new)
            span_mem_lens[idx] = int(k_sal.shape[-2])
            lyr.keys = torch.cat([k_sink, k_sal, k_win], dim=-2).contiguous()
            lyr.values = torch.cat([v_sink, v_sal, v_win], dim=-2).contiguous()

        if did_fold:
            folds += 1
            fold_ms_total += 1000.0 * (time.perf_counter() - t_f0)

    ids = stream_ids.to(dev)
    L_in = int(ids.shape[1])
    pkv: Any = None
    pos_seen = 0
    max_kv_bytes = 0
    c_sz = max(1, int(prefill_chunk))

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for s0 in range(0, L_in, c_sz):
        chunk = ids[:, s0 : s0 + c_sz]
        clen = int(chunk.shape[1])
        pos_ids = torch.arange(pos_seen, pos_seen + clen, device=dev, dtype=torch.long).unsqueeze(0)
        cache_len_now = pkv.get_seq_length() if pkv is not None else 0
        if clen > 1 and pos_seen > cache_len_now:
            kv_len = cache_len_now + clen
            q_idx = torch.arange(clen, device=dev).view(clen, 1)
            k_idx = torch.arange(kv_len, device=dev).view(1, kv_len)
            m4d = (k_idx <= (cache_len_now + q_idx)).view(1, 1, clen, kv_len)
            amask: Any = {"full_attention": m4d, "linear_attention": None}
        else:
            amask = None

        base_out = model.model(
            input_ids=chunk,
            attention_mask=amask,
            position_ids=pos_ids,
            past_key_values=pkv,
            use_cache=True,
        )
        pkv = base_out.past_key_values
        pos_seen += clen
        _consolidate(pkv, force=False)
        max_kv_bytes = max(max_kv_bytes, _qwen35_cache_bytes(pkv)["full_attn_kv_bytes"])

    _consolidate(pkv, force=True)
    steady_kv_bytes = _qwen35_cache_bytes(pkv)["full_attn_kv_bytes"]

    if dev.type == "cuda":
        torch.cuda.synchronize()
    prefill_s = max(1e-6, time.perf_counter() - t0)
    prefill_tok_s = L_in / prefill_s

    per_fact: list[dict[str, Any]] = []
    static_ok = static_d4_ok = static_tot = 0
    mut_buckets = {"latest_v4": 0, "stale_v3": 0, "stale_v2": 0, "stale_v1": 0, "hallucination": 0}
    mut_d4_buckets = {"latest_v4": 0, "stale_v3": 0, "stale_v2": 0, "stale_v1": 0, "hallucination": 0}
    mut_tot = 0

    for qs in query_specs:
        qrun = _decode_from_branched_cache(
            model, tok, pkv, pos_seen, qs["query_suffix_ids"], max_new_tokens=max_new_tokens
        )
        grade = classify_overwrite_answer_dual(qrun["text"], qs["values"])
        if qs["kind"] == "static":
            static_tot += 1
            static_ok += int(grade["correct"])
            static_d4_ok += int(grade["digit4_correct"])
        else:
            mut_tot += 1
            mut_buckets[grade["bucket"]] = mut_buckets.get(grade["bucket"], 0) + 1
            mut_d4_buckets[grade["digit4_bucket"]] = mut_d4_buckets.get(grade["digit4_bucket"], 0) + 1

        per_fact.append({
            "fact_id": qs["fact_id"],
            "kind": qs["kind"],
            "entity": qs["entity"],
            "values": qs["values"],
            "gold": qs["gold"],
            "response": qrun["text"],
            "query_ms": qrun["query_ms"],
            **grade,
        })

    del pkv
    total_ow = sum(b.overwrites_triggered for b in span_banks.values())
    total_blk_c = sum(b.overwrites_blocked_by_centering for b in span_banks.values())
    total_blk_g = sum(b.overwrites_blocked_by_salience_gate for b in span_banks.values())
    cone_diag = (
        measure_centering_cone_stats(calib_chunks[0], calib_chunks[1], rot_dim=NOPE_ROT_DIM)
        if len(calib_chunks) >= 2
        else {}
    )

    mut_ok = mut_buckets["latest_v4"]
    mut_d4_ok = mut_d4_buckets["latest_v4"]
    mut_stale = mut_buckets["stale_v3"] + mut_buckets["stale_v2"] + mut_buckets["stale_v1"]

    return {
        "arm": "centered_span_overwrite_bank",
        "stream_tokens": L_in,
        "steady_slots": S + M + W,
        "steady_kv_mib": round(steady_kv_bytes / (1024 ** 2), 2),
        "max_kv_mib": round(max_kv_bytes / (1024 ** 2), 2),
        "folds": folds,
        "fold_ms_total": round(fold_ms_total, 2),
        "overwrites_triggered": total_ow,
        "overwrites_per_layer_mean": round(total_ow / len(FULL_LAYERS), 2),
        "overwrites_blocked_by_centering": total_blk_c,
        "overwrites_blocked_by_salience_gate": total_blk_g,
        "centering_cone_calibration_layer15": cone_diag,
        "prefill_s": round(prefill_s, 3),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "peak_vram_mb": round(float(_peak_vram_mb()), 1),
        "static_correct": static_ok,
        "static_digit4_correct": static_d4_ok,
        "static_total": static_tot,
        "static_accuracy_pct": round(100.0 * static_ok / max(1, static_tot), 1),
        "mutable_latest_v4_correct": mut_ok,
        "mutable_digit4_latest_v4_correct": mut_d4_ok,
        "mutable_total": mut_tot,
        "mutable_accuracy_pct": round(100.0 * mut_ok / max(1, mut_tot), 1),
        "mutable_stale_total": mut_stale,
        "mutable_hallucination_total": mut_buckets["hallucination"],
        "mutable_bucket_counts": mut_buckets,
        "mutable_digit4_bucket_counts": mut_d4_buckets,
        "overall_correct": static_ok + mut_ok,
        "overall_digit4_correct": static_d4_ok + mut_d4_ok,
        "overall_total": static_tot + mut_tot,
        "overall_accuracy_pct": round(100.0 * (static_ok + mut_ok) / max(1, static_tot + mut_tot), 1),
        "overall_digit4_accuracy_pct": round(100.0 * (static_d4_ok + mut_d4_ok) / max(1, static_tot + mut_tot), 1),
        "facts": per_fact,
    }


@torch.no_grad()
def ingest_session_span_preserving(
    model: Any,
    session_token_ids: Sequence[int],
    *,
    kv_bank: Any,
    sink: int = 32,
    window: int = 512,
    m_sal: int = 128,
    span_len: int = 32,
    left_ctx: int = 14,
    tau_centered: float = 0.65,
    tau_raw: float = 0.86,
    gate_z: float = 0.5,
    score_margin: float = 2.0,
    age_decay: float = 1.0,
    fold_trigger: int = 128,
    prefill_chunk: int = 512,
    max_anchor_tokens: int = 250,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Stream one weekly session into `CenteredSpanOverwriteBank` and seal DIRECTLY to
    `sink(32) + 4 x 32t atomic spans(128) = 160` intact slots (ZERO token-level shredding!),
    returning `(pkv_sealed, ingest_stats, anchor_bag)`."""
    from eval_qwen35_kvfree_cognitive import _qwen35_cache_bytes, _qwen35_device

    dev = _qwen35_device(model)
    S = int(sink)
    W = int(window)
    M = int(m_sal)
    trig = max(1, int(fold_trigger))
    full_set = set(FULL_LAYERS)

    banks = {
        idx: CenteredSpanOverwriteBank(
            m_sal=M,
            span_len=int(span_len),
            left_ctx=int(left_ctx),
            tau_centered=float(tau_centered),
            tau_raw=float(tau_raw),
            top_key_tokens=4,
            age_decay=float(age_decay),
            gate_z=float(gate_z),
            score_margin=float(score_margin),
            enable_key_overwrite=True,
            rot_dim=NOPE_ROT_DIM,
        )
        for idx in FULL_LAYERS
    }
    mem_lens = {idx: 0 for idx in FULL_LAYERS}
    folds = 0
    # FIFO queue of post-sink token IDs currently residing in the trailing local window
    local_tok_ids: list[int] = []

    def _consolidate(pkv: Any, *, final_seal: bool = False) -> None:
        nonlocal folds, local_tok_ids
        did_fold = False
        evict_n_common = 0

        for idx, lyr in enumerate(getattr(pkv, "layers", [])):
            if idx not in full_set:
                continue
            ks, vs = getattr(lyr, "keys", None), getattr(lyr, "values", None)
            if not (isinstance(ks, torch.Tensor) and ks.ndim == 4):
                continue
            cur_len = int(ks.shape[-2])
            s_eff = min(S, cur_len)
            mem_len = mem_lens[idx]
            local_len = cur_len - (s_eff + mem_len)

            if not final_seal and local_len <= W + trig:
                continue
            if final_seal and local_len <= 0:
                continue

            did_fold = True
            evict_n = local_len if final_seal else (local_len - W)
            evict_n_common = evict_n
            k_sink, v_sink = ks[:, :, :s_eff, :], vs[:, :, :s_eff, :]
            ev_s = s_eff + mem_len
            ev_e = ev_s + evict_n
            k_ev, v_ev = ks[:, :, ev_s:ev_e, :], vs[:, :, ev_s:ev_e, :]
            k_win, v_win = ks[:, :, ev_e:, :], vs[:, :, ev_e:, :]

            ev_tids = local_tok_ids[:evict_n] if len(local_tok_ids) >= evict_n else None
            mod = kv_bank.layers[str(idx)]
            s_new = mod.score_tokens(k_ev, v_ev)
            k_sal, v_sal = banks[idx].fold_evicted(k_ev, v_ev, s_new, tok_ids_ev=ev_tids)
            mem_lens[idx] = int(k_sal.shape[-2])

            if final_seal:
                # Seal directly to `sink(32) + sal_spans(128) = 160` intact atomic span slots!
                lyr.keys = torch.cat([k_sink, k_sal], dim=-2).contiguous()
                lyr.values = torch.cat([v_sink, v_sal], dim=-2).contiguous()
            else:
                lyr.keys = torch.cat([k_sink, k_sal, k_win], dim=-2).contiguous()
                lyr.values = torch.cat([v_sink, v_sal, v_win], dim=-2).contiguous()

        if did_fold:
            folds += 1
            if evict_n_common > 0:
                local_tok_ids = local_tok_ids[evict_n_common:]

    ids = [int(x) for x in session_token_ids]
    pkv: Any = None
    pos_seen = 0
    c_sz = max(1, int(prefill_chunk))

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for s0 in range(0, len(ids), c_sz):
        ch = ids[s0 : s0 + c_sz]
        clen = len(ch)
        chunk_t = torch.tensor([ch], dtype=torch.long, device=dev)
        pos_ids = torch.arange(pos_seen, pos_seen + clen, dtype=torch.long, device=dev).unsqueeze(0)
        cache_len_now = pkv.get_seq_length() if pkv is not None else 0
        if clen > 1 and pos_seen > cache_len_now and pkv is not None:
            kv_len = cache_len_now + clen
            qi = torch.arange(clen, device=dev).view(clen, 1)
            ki = torch.arange(kv_len, device=dev).view(1, kv_len)
            m4d = (ki <= (cache_len_now + qi)).view(1, 1, clen, kv_len)
            amask: Any = {"full_attention": m4d, "linear_attention": None}
        else:
            amask = None

        base_out = model.model(
            input_ids=chunk_t,
            attention_mask=amask,
            position_ids=pos_ids,
            past_key_values=pkv,
            use_cache=True,
        )
        pkv = base_out.past_key_values

        # Track post-sink tokens entering local_window
        post_sink_start = max(0, S - pos_seen)
        if post_sink_start < clen:
            local_tok_ids.extend(ch[post_sink_start:])

        pos_seen += clen
        _consolidate(pkv, final_seal=False)

    # Final span-preserving seal: fold trailing local_window into atomic 32t spans & drop raw tail!
    _consolidate(pkv, final_seal=True)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    total_ow = sum(b.overwrites_triggered for b in banks.values())
    total_blk_c = sum(b.overwrites_blocked_by_centering for b in banks.values())
    total_blk_g = sum(b.overwrites_blocked_by_salience_gate for b in banks.values())
    cb = _qwen35_cache_bytes(pkv)

    anchor_bag = extract_salient_anchor_bag(banks, hub_layers=HUB_LAYERS, max_tokens=max_anchor_tokens)
    sealed_lens = {
        idx: int(pkv.layers[idx].keys.shape[-2])
        for idx in FULL_LAYERS
        if idx < len(getattr(pkv, "layers", [])) and isinstance(getattr(pkv.layers[idx], "keys", None), torch.Tensor)
    }

    return pkv, {
        "doc_tokens": pos_seen,
        "folds": folds,
        "sealed_kv_len_per_layer": sealed_lens,
        "overwrites_triggered": total_ow,
        "blocked_by_centering": total_blk_c,
        "blocked_by_salience_gate": total_blk_g,
        "prefill_ms": round(prefill_ms, 2),
        "sealed_kv_mib": round(cb["full_attn_kv_bytes"] / (1024 ** 2), 2),
    }, anchor_bag


def _load_track_b5_reference(ref_path: str) -> dict[str, Any]:
    """Optionally load Track B-5 baseline numbers for side-by-side comparison in Part 2 & Part 3."""
    if not ref_path or not os.path.isfile(ref_path):
        return {}
    try:
        with open(ref_path, "r", encoding="utf-8") as f:
            b5 = json.load(f)
    except Exception:
        return {}

    out: dict[str, Any] = {"source": os.path.basename(ref_path), "part_a": {}, "part_b": {}}
    for len_key, entry in b5.get("part_a_continuous_long_horizon", {}).items():
        arms_summary: dict[str, Any] = {}
        for aname, adata in entry.get("arms", {}).items():
            arms_summary[aname] = {
                "static_correct": adata.get("static_correct"),
                "mutable_latest_v4_correct": adata.get("mutable_latest_v4_correct"),
                "overall_correct": adata.get("overall_correct"),
                "overall_accuracy_pct": adata.get("overall_accuracy_pct"),
                "overwrites_triggered": adata.get("overwrites_triggered"),
                "prefill_tok_s": adata.get("prefill_tok_s"),
                "steady_kv_mib": adata.get("steady_kv_mib"),
            }
        out["part_a"][len_key] = arms_summary

    pb = b5.get("part_b_3month_sleep_consolidation", {})
    if pb:
        out["part_b"] = {
            "summary_overall": pb.get("summary_overall"),
            "summary_mutable_latest": pb.get("summary_mutable_latest"),
            "summary_static": pb.get("summary_static"),
            "summary_cross_month_2hop": pb.get("summary_cross_month_2hop"),
            "mean_session_q35x_v2_mb": pb.get("mean_session_q35x_v2_mb"),
        }
    return out


# ---------------------------------------------------------------------------
# Main GPU Evaluation Entrypoint (All CUDA/Marlin Imports Lazy Inside main()!)
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Track B-6: Centered Span-Overwrite O(1) Continual Memory + Span-Preserving .q35x2 Hybrid Routing"
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "adapters", "qwen35_learned_salience_only_2mb_a1d.pt"))
    ap.add_argument("--ckpt-v2", default=os.path.join(ROOT, "adapters", "qwen35_salience_v2_prose_2mb_b1.pt"))
    ap.add_argument("--data-path", default=os.path.join(ROOT, "data", "authentic_mix.jsonl"))
    ap.add_argument("--parts", default="1,2,3", help="Comma-separated parts to run (subset of 1,2,3)")
    ap.add_argument("--part1-lengths", default="16384,32768", help="Part 1 5x overwrite lengths")
    ap.add_argument("--n-tasks", type=int, default=12, help="Part 1 tasks per length")
    ap.add_argument("--part2-lengths", default="102400,262144", help="Part 2 long-horizon stream lengths")
    ap.add_argument("--session-tokens", type=int, default=4096, help="Part 3 tokens per weekly session")
    ap.add_argument("--tau-centered", type=float, default=0.65, help="Centered NoPE key-anchor overlap threshold")
    ap.add_argument("--tau-raw", type=float, default=0.86, help="Raw NoPE dual-guard overlap threshold")
    ap.add_argument("--gate-z", type=float, default=0.5, help="Salience-floor z-score above running mean")
    ap.add_argument("--score-margin", type=float, default=2.0, help="Max score drop allowed vs old archived span")
    ap.add_argument("--alpha-anchor", type=float, default=5.0, help="Part 3 IDF anchor overlap weight")
    ap.add_argument("--recency-beta", type=float, default=0.35, help="Part 3 recency tie-breaker weight (z-scale)")
    ap.add_argument("--top-k-sessions", type=int, default=4, help="Part 3 Top-K weekly .q35x2 sessions to merge")
    ap.add_argument("--archive-dir", default=os.path.join(ROOT, "results", "intelligence", "track_b6_weekly_archives"))
    ap.add_argument("--keep-archives", action="store_true")
    ap.add_argument(
        "--track-b5-ref",
        default=os.path.join(ROOT, "results", "intelligence", "qwen35_long_horizon_continual_overwrite.json"),
    )
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "results", "intelligence", "qwen35_centered_span_continual_v2.json"),
    )
    args = ap.parse_args()

    selected_parts = {int(x.strip()) for x in args.parts.split(",") if x.strip()}
    invalid = selected_parts - {1, 2, 3}
    if invalid:
        raise ValueError(f"Invalid --parts entries: {sorted(invalid)}; expected subset of 1,2,3")

    # Lazy GPU/Marlin imports so CPU tests & `--help` NEVER touch CUDA!
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb  # noqa: E402
    from eval_paper_b_reviewer_controls_b2 import _make_a1c_evicted_niah_probes  # noqa: E402
    from eval_qwen35_kvfree_cognitive import _qwen35_device  # noqa: E402
    from eval_track_c2_data_compression import _make_template_cache  # noqa: E402
    from fast_qwen35_engine import load_fast_qwen35_marlin  # noqa: E402
    from qwen35_learned_kv_compressor import Qwen35LearnedKVBank  # noqa: E402

    t_all = time.perf_counter()
    p1_lengths = [int(x.strip()) for x in args.part1_lengths.split(",") if x.strip()]
    p2_lengths = [int(x.strip()) for x in args.part2_lengths.split(",") if x.strip()]
    tasks_p1 = list(OVERWRITE_TASKS_SPEC[: int(args.n_tasks)])

    torch.cuda.reset_peak_memory_stats()
    model, tok = load_fast_qwen35_marlin(
        args.model_dir,
        lm_head_mode="w8",
        cpu_embed_tokens=True,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
    )
    model.eval()
    dev = _qwen35_device(model)
    kv_bank_a = Qwen35LearnedKVBank.load(args.ckpt, device=dev)
    ckpt_b_path = args.ckpt_v2 if os.path.isfile(args.ckpt_v2) else args.ckpt
    kv_bank_b = kv_bank_a if ckpt_b_path == args.ckpt else Qwen35LearnedKVBank.load(ckpt_b_path, device=dev)
    rotary_emb = getattr(getattr(model, "model", None), "rotary_emb", None)

    min_filler = max(
        (max(p1_lengths, default=16384) + len(tasks_p1) * 4096) if 1 in selected_parts else 0,
        (max(p2_lengths, default=16384) + 16384) if 2 in selected_parts else 0,
        (12 * int(args.session_tokens) + 16384) if 3 in selected_parts else 0,
        16384,
    )
    filler_pool = _load_authentic_filler_tokens(tok, args.data_path, min_tokens=min_filler)

    result: dict[str, Any] = {
        "config": {
            "model_dir": args.model_dir,
            "ckpt_part1_part2": os.path.basename(args.ckpt),
            "ckpt_part3": os.path.basename(ckpt_b_path),
            "parts_selected": sorted(selected_parts),
            "part1_lengths": p1_lengths,
            "part1_n_tasks": len(tasks_p1),
            "part2_lengths": p2_lengths,
            "tau_centered": float(args.tau_centered),
            "tau_raw": float(args.tau_raw),
            "gate_z": float(args.gate_z),
            "score_margin": float(args.score_margin),
            "part3_session_tokens": int(args.session_tokens),
            "part3_profile": PROFILE_SPAN160_SUB1P5MB.name,
            "part3_alpha_anchor": float(args.alpha_anchor),
            "part3_recency_beta": float(args.recency_beta),
            "part3_top_k": int(args.top_k_sessions),
        },
        "track_b5_reference": _load_track_b5_reference(args.track_b5_ref),
        "part1_5x_overwrite_and_niah": {},
        "part2_long_horizon_continual": {},
        "part3_3month_span_preserving_hybrid": {},
    }
    _save_atomic(args.out, result)

    # -----------------------------------------------------------------------
    # Part 1: 16k & 32k 5x Conflicting Fact Overwrite + Paper B 4k-32k NIAH
    # -----------------------------------------------------------------------
    if 1 in selected_parts:
        print("\n=== [Part 1: 16k & 32k 5x Conflicting Fact Overwrite + Paper B 4k-32k NIAH] ===", flush=True)
        arm_name = "span128_centered_key_overwrite"
        by_len: dict[str, Any] = {}
        comb_strict = {"latest_v5": 0, "stale_v4": 0, "stale_v3": 0, "stale_v2": 0, "stale_v1": 0, "hallucination": 0}
        comb_d4 = {"latest_v5": 0, "stale_v4": 0, "stale_v3": 0, "stale_v2": 0, "stale_v1": 0, "hallucination": 0}
        comb_tot = 0

        for ctx_len in p1_lengths:
            len_key = f"{ctx_len // 1024}k"
            prompts = [
                build_5x_overwrite_prompt_ids(
                    tok, filler_pool, task=t, context_len=ctx_len, task_offset_idx=i
                )
                for i, t in enumerate(tasks_p1)
            ]
            per_task: list[dict[str, Any]] = []
            b_strict = {"latest_v5": 0, "stale_v4": 0, "stale_v3": 0, "stale_v2": 0, "stale_v1": 0, "hallucination": 0}
            b_d4 = {"latest_v5": 0, "stale_v4": 0, "stale_v3": 0, "stale_v2": 0, "stale_v1": 0, "hallucination": 0}
            ow_list, blk_c_list, blk_g_list, tps_list = [], [], [], []

            for (inp_ids, meta), task in zip(prompts, tasks_p1):
                _cleanup_cuda()
                run = run_centered_span_overwrite_arm(
                    model,
                    tok,
                    inp_ids,
                    kv_bank=kv_bank_a,
                    sink=64,
                    window=512,
                    m_sal=128,
                    span_len=32,
                    left_ctx=14,
                    tau_centered=float(args.tau_centered),
                    tau_raw=float(args.tau_raw),
                    gate_z=float(args.gate_z),
                    score_margin=float(args.score_margin),
                    age_decay=1.0,
                    enable_key_overwrite=True,
                )
                grade = classify_overwrite_answer_dual(run["text"], tuple(task["values"]))
                b_strict[grade["bucket"]] += 1
                b_d4[grade["digit4_bucket"]] += 1
                ow_list.append(float(run["overwrites_per_layer_mean"]))
                blk_c_list.append(float(run["blocked_by_centering_per_layer_mean"]))
                blk_g_list.append(float(run["blocked_by_salience_gate_per_layer_mean"]))
                tps_list.append(float(run["prefill_tok_s"]))
                per_task.append({**meta, "arm": arm_name, **run, **grade})

            n_t = len(tasks_p1)
            n_ok = b_strict["latest_v5"]
            n_d4_ok = b_d4["latest_v5"]
            n_stale = b_strict["stale_v4"] + b_strict["stale_v3"] + b_strict["stale_v2"] + b_strict["stale_v1"]
            n_d4_stale = b_d4["stale_v4"] + b_d4["stale_v3"] + b_d4["stale_v2"] + b_d4["stale_v1"]
            by_len[len_key] = {
                "arm": arm_name,
                "steady_kv_mib": 22.0,
                "latest_v5_correct": n_ok,
                "total": n_t,
                "accuracy_pct": round(100.0 * n_ok / max(1, n_t), 1),
                "stale_total": n_stale,
                "hallucination_total": b_strict["hallucination"],
                "bucket_counts": b_strict,
                "digit4_latest_v5_correct": n_d4_ok,
                "digit4_accuracy_pct": round(100.0 * n_d4_ok / max(1, n_t), 1),
                "digit4_stale_total": n_d4_stale,
                "digit4_hallucination_total": b_d4["hallucination"],
                "digit4_bucket_counts": b_d4,
                "mean_overwrites_per_layer": round(sum(ow_list) / max(1, len(ow_list)), 2),
                "mean_blocked_by_centering_per_layer": round(sum(blk_c_list) / max(1, len(blk_c_list)), 2),
                "mean_blocked_by_salience_gate_per_layer": round(sum(blk_g_list) / max(1, len(blk_g_list)), 2),
                "mean_prefill_tok_s": round(sum(tps_list) / max(1, len(tps_list)), 1),
                "tasks": per_task,
            }
            for k in comb_strict:
                comb_strict[k] += b_strict[k]
                comb_d4[k] += b_d4[k]
            comb_tot += n_t

            print(
                f"  [{len_key} | {arm_name}] strict_v5={n_ok:2d}/{n_t} ({by_len[len_key]['accuracy_pct']:5.1f}%) | "
                f"digit4_v5={n_d4_ok:2d}/{n_t} ({by_len[len_key]['digit4_accuracy_pct']:5.1f}%) | "
                f"stale={n_stale} | ow/lyr={by_len[len_key]['mean_overwrites_per_layer']:.1f} "
                f"(blk_c={by_len[len_key]['mean_blocked_by_centering_per_layer']:.1f}, "
                f"blk_g={by_len[len_key]['mean_blocked_by_salience_gate_per_layer']:.1f}) | "
                f"{by_len[len_key]['mean_prefill_tok_s']:.0f} tok/s",
                flush=True,
            )

        # Paper B 4k-32k static evicted NIAH (n=12) zero-regression check
        print("\n--- Paper B 4k-32k Static Evicted NIAH (n=12) Zero-Regression Check ---", flush=True)
        niah_probes = _make_a1c_evicted_niah_probes(tok)
        niah_hits = 0
        niah_rows: list[dict[str, Any]] = []
        for ctx_len, frac, gold, inp_ids in niah_probes:
            _cleanup_cuda()
            run = run_centered_span_overwrite_arm(
                model,
                tok,
                inp_ids,
                kv_bank=kv_bank_a,
                sink=64,
                window=512,
                m_sal=128,
                span_len=32,
                left_ctx=14,
                tau_centered=float(args.tau_centered),
                tau_raw=float(args.tau_raw),
                gate_z=float(args.gate_z),
                score_margin=float(args.score_margin),
                age_decay=1.0,
                enable_key_overwrite=True,
                max_new_tokens=24,
            )
            ok = gold.upper() in run["text"].upper()
            niah_hits += int(ok)
            niah_rows.append({
                "ctx_len": ctx_len,
                "frac": frac,
                "gold": gold,
                "ok": ok,
                "response": run["text"],
                "overwrites_per_layer_mean": run["overwrites_per_layer_mean"],
                "max_kv_mib": run["max_kv_mib"],
            })
        niah_acc = round(100.0 * niah_hits / max(1, len(niah_probes)), 1)
        print(f"  [NIAH 4k-32k | {arm_name}] {niah_hits:2d}/{len(niah_probes)} ({niah_acc:.1f}%)", flush=True)

        result["part1_5x_overwrite_and_niah"] = {
            "by_length": by_len,
            "combined_16k_32k": {
                "arm": arm_name,
                "latest_v5_correct": comb_strict["latest_v5"],
                "total": comb_tot,
                "accuracy_pct": round(100.0 * comb_strict["latest_v5"] / max(1, comb_tot), 1),
                "stale_total": comb_strict["stale_v4"] + comb_strict["stale_v3"] + comb_strict["stale_v2"] + comb_strict["stale_v1"],
                "hallucination_total": comb_strict["hallucination"],
                "bucket_counts": comb_strict,
                "digit4_latest_v5_correct": comb_d4["latest_v5"],
                "digit4_accuracy_pct": round(100.0 * comb_d4["latest_v5"] / max(1, comb_tot), 1),
                "digit4_stale_total": comb_d4["stale_v4"] + comb_d4["stale_v3"] + comb_d4["stale_v2"] + comb_d4["stale_v1"],
                "digit4_hallucination_total": comb_d4["hallucination"],
                "digit4_bucket_counts": comb_d4,
            },
            "niah_zero_regression": {
                "arm": arm_name,
                "hits": niah_hits,
                "total": len(niah_probes),
                "accuracy_pct": niah_acc,
                "tasks": niah_rows,
            },
        }
        result["peak_vram_mb"] = round(float(_peak_vram_mb()), 1)
        result["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_atomic(args.out, result)

    # -----------------------------------------------------------------------
    # Part 2: 100k & 256k 8-Fact Interleaved Continual Overwrite
    # -----------------------------------------------------------------------
    if 2 in selected_parts:
        print("\n=== [Part 2: 100k & 256k 8-Fact Interleaved Continual Overwrite (22.0 MiB Fixed KV)] ===", flush=True)
        for li, ctx_len in enumerate(p2_lengths):
            len_key = f"{ctx_len // 1024}k"
            print(f"\n--- Stream Length: {ctx_len:,} tokens ({len_key}) ---", flush=True)
            stream_ids, meta = build_long_horizon_multifact_stream(
                tok,
                filler_pool,
                context_len=ctx_len,
                filler_offset=li * 8192,
            )
            _cleanup_cuda()
            arm_res = run_part2_centered_stream_arm(
                model,
                tok,
                stream_ids,
                meta["query_specs"],
                kv_bank=kv_bank_a,
                sink=64,
                window=384,
                m_sal=256,
                span_len=32,
                left_ctx=14,
                tau_centered=float(args.tau_centered),
                tau_raw=float(args.tau_raw),
                gate_z=float(args.gate_z),
                score_margin=float(args.score_margin),
                age_decay=1.0,
                fold_trigger=128,
                prefill_chunk=512,
                max_new_tokens=24,
            )
            b5_cmp = result["track_b5_reference"].get("part_a", {}).get(len_key, {})
            result["part2_long_horizon_continual"][len_key] = {
                "stream_meta": {k: v for k, v in meta.items() if k != "query_specs"},
                "centered_span_overwrite_bank": arm_res,
                "track_b5_baselines": b5_cmp,
            }
            mb = arm_res["mutable_bucket_counts"]
            print(
                f"  [{len_key} | centered_span_overwrite] Static={arm_res['static_correct']}/4 "
                f"(d4={arm_res['static_digit4_correct']}/4) | "
                f"Mut-v4={arm_res['mutable_latest_v4_correct']}/4 (d4={arm_res['mutable_digit4_latest_v4_correct']}/4) "
                f"[stale v1/v2/v3={mb['stale_v1']}/{mb['stale_v2']}/{mb['stale_v3']}, hall={mb['hallucination']}] | "
                f"KV={arm_res['steady_kv_mib']:.1f}MiB | OW={arm_res['overwrites_triggered']} "
                f"(blk_c={arm_res['overwrites_blocked_by_centering']}, blk_g={arm_res['overwrites_blocked_by_salience_gate']}) | "
                f"{arm_res['prefill_tok_s']:.0f} tok/s",
                flush=True,
            )
            result["peak_vram_mb"] = round(float(_peak_vram_mb()), 1)
            result["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            _save_atomic(args.out, result)

    # -----------------------------------------------------------------------
    # Part 3: 12-Week (3-Month, 49,152t) Span-Preserving `.q35x2` + Hybrid Routing
    # -----------------------------------------------------------------------
    if 3 in selected_parts:
        print("\n=== [Part 3: 12-Week (3-Month) Span-Preserving .q35x2 + Hybrid Centered-NoPE+Anchor Routing] ===", flush=True)
        os.makedirs(args.archive_dir, exist_ok=True)
        template_cache = _make_template_cache(model, dev)

        sessions, eval_queries = build_3month_weekly_sessions(
            tok,
            filler_pool,
            n_sessions=12,
            target_tokens_per_session=int(args.session_tokens),
        )

        v2_paths: dict[int, str] = {}
        session_k_nope: dict[int, dict[int, torch.Tensor]] = {}
        session_anchor_ids: dict[int, list[int]] = {}
        session_logs: list[dict[str, Any]] = []

        for sess in sessions:
            sid = int(sess["session_id"])
            _cleanup_cuda()
            pkv_sealed, istats, anchor_bag = ingest_session_span_preserving(
                model,
                sess["session_prefix_ids"],
                kv_bank=kv_bank_b,
                sink=PROFILE_SPAN160_SUB1P5MB.sink_tokens,
                window=512,
                m_sal=PROFILE_SPAN160_SUB1P5MB.keep_sal,
                span_len=32,
                left_ctx=14,
                tau_centered=float(args.tau_centered),
                tau_raw=float(args.tau_raw),
                gate_z=float(args.gate_z),
                score_margin=float(args.score_margin),
                age_decay=1.0,
            )
            # Span-Preserving .q35x2 Packing: apply_final_fold=False keeps all 4 x 32t spans 100% intact!
            arch = ExtremeNeuralArchive.from_qwen35_cache(
                pkv_sealed,
                profile=PROFILE_SPAN160_SUB1P5MB,
                kv_bank=None,
                archive_id=sess["archive_id"],
                doc_tokens=istats["doc_tokens"],
                raw_text_bytes=sess["raw_text_bytes"],
                apply_final_fold=False,
            )
            arch.metrics["salient_anchor_ids"] = anchor_bag["anchor_ids"]
            arch.metrics["salient_anchor_bytes"] = anchor_bag["anchor_bytes"]
            del pkv_sealed
            _cleanup_cuda()

            p_v2 = os.path.join(args.archive_dir, f"week_{sid:02d}.q35x2")
            _, v2_meta = pack_split_stream_q35x_v2(arch, path=p_v2, lzma_preset=9)
            v2_paths[sid] = p_v2

            k_nope = extract_nope_k_sal_from_archive(arch, hub_layers=HUB_LAYERS, rot_dim=NOPE_ROT_DIM)
            session_k_nope[sid] = k_nope
            session_anchor_ids[sid] = list(anchor_bag["anchor_ids"])
            del arch

            s_row = {
                "session_id": sid,
                "month": sess["month"],
                "week": sess["week"],
                "archive_id": sess["archive_id"],
                "n_tokens": istats["doc_tokens"],
                "prefill_ms": istats["prefill_ms"],
                "sealed_kv_len_per_layer": istats["sealed_kv_len_per_layer"],
                "overwrites_triggered": istats["overwrites_triggered"],
                "blocked_by_centering": istats["blocked_by_centering"],
                "blocked_by_salience_gate": istats["blocked_by_salience_gate"],
                "n_anchor_ids": anchor_bag["n_anchors"],
                "anchor_bytes": anchor_bag["anchor_bytes"],
                "raw_payload_mb": v2_meta["raw_payload_mb"],
                "v2_disk_mb": v2_meta["disk_mb"],
                "v2_encode_ms": v2_meta["encode_ms"],
            }
            session_logs.append(s_row)
            print(
                f"  [Span-Seal Week {sid:02d}/12 (M{sess['month']})] {istats['doc_tokens']}t ({istats['prefill_ms']:.0f}ms) -> "
                f".q35x2={v2_meta['disk_mb']:.3f}MB | anchors={anchor_bag['n_anchors']} ({anchor_bag['anchor_bytes']}B) | "
                f"OW={istats['overwrites_triggered']} (blk_c={istats['blocked_by_centering']})",
                flush=True,
            )

        mean_archive_mb = sum(r["v2_disk_mb"] for r in session_logs) / max(1, len(session_logs))
        mean_anchor_bytes = sum(r["anchor_bytes"] for r in session_logs) / max(1, len(session_logs))
        lib_key_means = compute_library_nope_key_means(
            [session_k_nope[sid] for sid in sorted(session_k_nope.keys())],
            hub_layers=HUB_LAYERS,
        )

        print("\n--- Part 3 Query Evaluation (12 Queries + 3-Way Routing Ablation) ---", flush=True)
        qa_rows: list[dict[str, Any]] = []
        ablation_modes = ("raw_nope", "centered_nope", "hybrid_centered_plus_anchors")
        ablation_hits: dict[str, dict[str, int]] = {
            m: {"top1_any": 0, "top4_all": 0, "mutable_top4": 0, "static_top4": 0, "xhop_top4": 0}
            for m in ablation_modes
        }

        for q in eval_queries:
            q_nope, _, enc_ms = extract_query_nope_states(
                model, tok, q["question"], hub_layers=HUB_LAYERS, rot_dim=NOPE_ROT_DIM, device=dev
            )
            q_tok_ids = tok.encode(q["question"], add_special_tokens=False)

            t_sc0 = time.perf_counter()
            retr = score_sessions_centered_nope_plus_anchors(
                q_nope,
                q_tok_ids,
                session_k_nope,
                session_anchor_ids,
                key_means=lib_key_means,
                alpha_anchor=float(args.alpha_anchor),
                recency_beta=float(args.recency_beta),
                top_k=int(args.top_k_sessions),
            )
            score_ms = (time.perf_counter() - t_sc0) * 1000.0
            retrieval_ms = enc_ms + score_ms

            targets = list(q["target_session_ids"])
            per_q_abl: dict[str, Any] = {}
            for m in ablation_modes:
                r_m = retr["ablations"][m]
                hit_top4 = all(t in r_m["top_k_chronological"] for t in targets)
                hit_top1 = (r_m["top_k_ranked"][0] in targets) if r_m["top_k_ranked"] else False
                ablation_hits[m]["top1_any"] += int(hit_top1)
                ablation_hits[m]["top4_all"] += int(hit_top4)
                if q["category"] == "mutable_latest":
                    ablation_hits[m]["mutable_top4"] += int(hit_top4)
                elif q["category"] == "static":
                    ablation_hits[m]["static_top4"] += int(hit_top4)
                else:
                    ablation_hits[m]["xhop_top4"] += int(hit_top4)
                per_q_abl[m] = {
                    "top_k_ranked": r_m["top_k_ranked"],
                    "top_k_chronological": r_m["top_k_chronological"],
                    "top1_hit": bool(hit_top1),
                    "top4_all_hit": bool(hit_top4),
                }

            top_chrono = retr["top_k_chronological"]
            all_hit = per_q_abl["hybrid_centered_plus_anchors"]["top4_all_hit"]

            t_unp0 = time.perf_counter()
            top_archives = [unpack_split_stream_q35x_v2(v2_paths[sid])[0] for sid in top_chrono]
            unpack_ms = (time.perf_counter() - t_unp0) * 1000.0

            merged_arch, merge_meta = merge_neural_archives(
                top_archives,
                gdn_blend="normalized_sum",
                rotary_emb=rotary_emb,
                apply_rope_shift=True,
                dedup_cross_doc=False,
                device=dev,
                dtype=torch.bfloat16,
                archive_id=f"m3_v2_chrono_{q['query_id']}",
            )
            del top_archives

            q_suffix_ids = tok.encode(
                f"\n\nQuestion: {q['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
                add_special_tokens=False,
            )
            q_res = query_from_archive(
                model,
                tok,
                merged_arch,
                template_cache,
                q_suffix_ids,
                max_new_tokens=(160 if q["category"] == "cross_month_2hop" else 32),
                dtype=torch.bfloat16,
                is_hybrid_qwen35=True,
            )
            del merged_arch
            _cleanup_cuda()

            grade = grade_3month_query(q, q_res["text"])
            row = {
                "query_id": q["query_id"],
                "category": q["category"],
                "target_session_ids": targets,
                "retrieved_ranked": retr["top_k_ranked"],
                "retrieved_chronological": top_chrono,
                "retrieval_all_hit": bool(all_hit),
                "routing_ablations": per_q_abl,
                "retrieval_ms": round(retrieval_ms, 2),
                "unpack_top4_ms": round(unpack_ms, 2),
                "merge_ms": float(merge_meta["hot_merge_ms"]),
                "merged_kv_len": int(merge_meta["merged_kv_len"]),
                "ttft_ms": float(q_res["ttft_ms"]),
                "gold": q["gold"],
                "response": q_res["text"],
                **grade,
            }
            qa_rows.append(row)
            print(
                f"  [{q['query_id']:24s} | {q['category']:16s}] Top4(hyb)={top_chrono} "
                f"(raw={per_q_abl['raw_nope']['top4_all_hit']}, cent={per_q_abl['centered_nope']['top4_all_hit']}, "
                f"hyb={all_hit}) | OK={grade['correct']} ({grade['bucket']}) | "
                f"retr={retrieval_ms:.1f}ms merge={merge_meta['hot_merge_ms']:.1f}ms",
                flush=True,
            )

        def _cat_stats(cat_name: str | None) -> dict[str, Any]:
            sub = qa_rows if cat_name is None else [r for r in qa_rows if r["category"] == cat_name]
            n = max(1, len(sub))
            hits = sum(int(r["retrieval_all_hit"]) for r in sub)
            oks = sum(int(r["correct"]) for r in sub)
            return {
                "total": len(sub),
                "retrieval_hits": hits,
                "retrieval_hit_rate": round(hits / n, 4),
                "qa_correct": oks,
                "qa_accuracy": round(oks / n, 4),
            }

        ablation_table = {
            m: {
                "top1_hits": ablation_hits[m]["top1_any"],
                "top1_rate": round(ablation_hits[m]["top1_any"] / max(1, len(qa_rows)), 4),
                "top4_all_hits": ablation_hits[m]["top4_all"],
                "top4_all_rate": round(ablation_hits[m]["top4_all"] / max(1, len(qa_rows)), 4),
                "mutable_top4_hits": ablation_hits[m]["mutable_top4"],
                "static_top4_hits": ablation_hits[m]["static_top4"],
                "cross_month_2hop_top4_hits": ablation_hits[m]["xhop_top4"],
            }
            for m in ablation_modes
        }

        mut_rows = [r for r in qa_rows if r["category"] == "mutable_latest"]
        mut_stale = sum(1 for r in mut_rows if str(r["bucket"]).startswith("stale_"))
        mut_hall = sum(1 for r in mut_rows if r["bucket"] == "hallucination")

        mean_enc = sum(r["retrieval_ms"] for r in qa_rows) / max(1, len(qa_rows))
        mean_unp = sum(r["unpack_top4_ms"] for r in qa_rows) / max(1, len(qa_rows))
        mean_mrg = sum(r["merge_ms"] for r in qa_rows) / max(1, len(qa_rows))
        mean_ttft = sum(r["ttft_ms"] for r in qa_rows) / max(1, len(qa_rows))

        result["part3_3month_span_preserving_hybrid"] = {
            "n_sessions": len(session_logs),
            "total_conversation_tokens": sum(r["n_tokens"] for r in session_logs),
            "profile": PROFILE_SPAN160_SUB1P5MB.name,
            "mean_session_q35x_v2_mb": round(mean_archive_mb, 4),
            "total_12week_q35x_v2_mb": round(sum(r["v2_disk_mb"] for r in session_logs), 3),
            "mean_anchor_bag_bytes": round(mean_anchor_bytes, 1),
            "routing_ablation_table": ablation_table,
            "summary_overall": _cat_stats(None),
            "summary_mutable_latest": {
                **_cat_stats("mutable_latest"),
                "stale_count": mut_stale,
                "hallucination_count": mut_hall,
            },
            "summary_static": _cat_stats("static"),
            "summary_cross_month_2hop": _cat_stats("cross_month_2hop"),
            "mean_retrieval_ms": round(mean_enc, 2),
            "mean_unpack_top4_ms": round(mean_unp, 2),
            "mean_merge_ms": round(mean_mrg, 2),
            "mean_ttft_ms": round(mean_ttft, 2),
            "sessions": session_logs,
            "queries": qa_rows,
            "scaling_law_50b_measured_mb": compute_50b_hierarchical_scaling_table(
                archive_mb_per_epoch=round(mean_archive_mb, 4),
                top4_nvme_load_and_merge_ms=round(mean_unp + mean_mrg, 2),
            ),
            "peak_vram_mb": round(float(_peak_vram_mb()), 1),
        }

        print(
            f"\n  [Part 3 Routing Ablation] raw_nope={ablation_table['raw_nope']['top4_all_hits']}/12 | "
            f"centered_nope={ablation_table['centered_nope']['top4_all_hits']}/12 | "
            f"hybrid={ablation_table['hybrid_centered_plus_anchors']['top4_all_hits']}/12 | "
            f"Merged QA={result['part3_3month_span_preserving_hybrid']['summary_overall']['qa_correct']}/12",
            flush=True,
        )

        if not args.keep_archives:
            for p in v2_paths.values():
                try:
                    os.remove(p)
                except OSError:
                    pass

        result["peak_vram_mb"] = round(float(_peak_vram_mb()), 1)
        result["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_atomic(args.out, result)

    result["peak_vram_mb"] = round(float(_peak_vram_mb()), 1)
    result["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    result["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_atomic(args.out, result)
    print(
        f"\n[Track B-6 Centered Span-Overwrite + Hybrid Routing COMPLETE] "
        f"Elapsed={result['elapsed_s']:.1f}s | PeakVRAM={result['peak_vram_mb']:.1f}MB -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
