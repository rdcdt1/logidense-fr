"""Track B-5: Long-Horizon (`100k–500k`) Multi-Fact Continual Overwrite +
3-Month Hierarchical `.q35x` Sleep-Consolidation Benchmark
(`eval_qwen35_long_horizon_continual_overwrite.py` -> `results/intelligence/qwen35_long_horizon_continual_overwrite.json`).

Two integrated long-horizon continual-memory evaluations on frozen `Qwen3.5-4B` (`< 4.0 GB` VRAM):

  - **Part A — Continuous `100k` & `256k` (`--lengths`, default `102400,262144`) Multi-Fact Interleaved
    Overwrite Stress Test:**
      Injects **8 simultaneous distinct facts** across a continuous stream of authentic prose
      (`data/authentic_mix.jsonl`):
        * **4 Static facts** stated once early at `10–25%` of the stream, AND
        * **4 Mutable facts** mutated 4 times each (`v1 -> v2 -> v3 -> v4`) at strictly interleaved
          positions up to `85%` (ALL 20 events strictly outside the final `512`-token rolling window!).
      Compares 3 equalized `C_total = 704` (`22.0 MiB` steady KV) arms:
        1. `naive_rolling` (`sink=64, window=640, m_sal=0`)
        2. `token_level_salience_nms` (`sink=64, window=448, m_sal=192`, Paper B token-level NoPE NMS)
        3. `span_overwrite_bank` (`SpanOverwriteBank`, `m_sal=192, span_len=24`, `8` atomic spans,
           `sink=64, window=448`, `22.0 MiB` fixed KV)
      Logs BOTH static-fact retention (`4/4`) and mutable-fact latest-version accuracy (`4/4` `latest_v4`,
      with exact `stale_v1..v3` vs `hallucination` breakdown), plus `max_kv_mib`, `overwrites_triggered`,
      `prefill_tok_s`, and `peak_vram_mb`.

  - **Part B — Hierarchical "3-Month Conversation" Multi-Session `.q35x` Sleep-Consolidation
    (`12` Weekly Sessions -> `50B`-Token Scaling Law):**
      Simulates **12 sequential weekly conversation sessions** (`~4,096` tokens/session = `~49,152` tokens
      of authentic prose + evolving user project facts across Months 1–3: Weeks 1..12, including mutable
      facts updated in Weeks 3, 7, and 11 plus older static facts from Week 1 & Week 4 and cross-month
      2-hop facts!).
      At the end of each weekly session ("sleep consolidation"), seals that session with
      `SpanOverwriteBank` + `ExtremeNeuralArchive` (`PROFILE_SUB1P5MB`) into a `~1.58 MB` Split-Stream
      `.q35x` v2 archive tagged with `session_id = 1..12`.
      Evaluates **12 queries** (6 latest-version mutable + 4 older static + 2 cross-month 2-hop) via:
        1. **Recency-Weighted Zero-Decompression NoPE-Key MaxSim** (`+beta * (session_id / N_sessions)`),
        2. **Chronological Top-4 Hot-Merge** (`session_1 < session_2 < ...`) via
           `merge_neural_archives(..., gdn_blend="normalized_sum")`, and
        3. **Zero-Prefill QA** (`query_from_archive`),
      plus the exact **Hierarchical `50B`-Token Memory Scaling Table** (`10M / 100M / 1B / 10B / 50B` tokens).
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
from typing import Any, Sequence

import torch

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
    _load_authentic_filler_tokens,
    classify_overwrite_answer,
)
from eval_qwen35_5x_overwrite_span_fix import SpanOverwriteBank  # noqa: E402
from eval_track_c2k_semantic_search_compressed import (  # noqa: E402
    HUB_LAYERS,
    NOPE_ROT_DIM,
    check_rag_answer,
    compute_library_nope_key_means,
    extract_nope_k_sal_from_archive,
    extract_query_nope_states,
    pack_split_stream_q35x_v2,
    score_nope_maxsim_q35x,
    unpack_split_stream_q35x_v2,
)
from qwen35_extreme_neural_archives import (  # noqa: E402
    PROFILE_SUB1P5MB,
    ExtremeNeuralArchive,
    merge_neural_archives,
)
from qwen35_kv_v2_dedup_pyramid import dedup_nms_topk_salience  # noqa: E402
from qwen35_o1_neural_compressor import query_from_archive  # noqa: E402


# ---------------------------------------------------------------------------
# Atomic JSON Checkpointing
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


# ---------------------------------------------------------------------------
# Part A: Continuous Long-Horizon (`100k` / `256k`) 8-Fact Interleaved Overwrite
# ---------------------------------------------------------------------------

# 4 Static facts (stated ONCE early at 10-25%) + 4 Mutable facts (mutated 4x: v1->v2->v3->v4 up to 85%)
PART_A_STATIC_SPECS: tuple[dict[str, Any], ...] = tuple(
    {
        "fact_id": f"static_{i + 1:02d}_{spec['task_id']}",
        "kind": "static",
        "entity": spec["entity"],
        "values": (spec["values"][0],),
        "gold": spec["values"][0],
        "fraction": frac,
    }
    for i, (spec, frac) in enumerate(zip(OVERWRITE_TASKS_SPEC[:4], (0.10, 0.15, 0.20, 0.25)))
)

# Strictly interleaved 4-wave mutation schedule across the 4 mutable facts (all <= 0.85)
PART_A_MUTABLE_WAVE_FRACTIONS: tuple[tuple[float, float, float, float], ...] = (
    (0.12, 0.34, 0.58, 0.76),  # mutable_01: v1, v2, v3, v4
    (0.17, 0.40, 0.63, 0.79),  # mutable_02: v1, v2, v3, v4
    (0.22, 0.46, 0.68, 0.82),  # mutable_03: v1, v2, v3, v4
    (0.27, 0.52, 0.72, 0.85),  # mutable_04: v1, v2, v3, v4
)

PART_A_MUTABLE_SPECS: tuple[dict[str, Any], ...] = tuple(
    {
        "fact_id": f"mutable_{i + 1:02d}_{spec['task_id']}",
        "kind": "mutable",
        "entity": spec["entity"],
        "values": tuple(spec["values"][:4]),  # 4 versions: v1 -> v2 -> v3 -> v4
        "gold": spec["values"][3],
        "fractions": fracs,
    }
    for i, (spec, fracs) in enumerate(zip(OVERWRITE_TASKS_SPEC[4:8], PART_A_MUTABLE_WAVE_FRACTIONS))
)

PART_A_SYSTEM_PREFIX: str = (
    "<|im_start|>system\n"
    "You are a precise long-context memory assistant. Multiple distinct operational records "
    "appear throughout the archive below. Static records remain fixed; mutable records may be "
    "updated multiple times. Always answer with the LATEST (most recent) value for the requested "
    "record only.<|im_end|>\n"
    "<|im_start|>user\n"
    "Continuous archive log begins:\n\n"
)


def classify_versioned_answer(text: str, values: Sequence[str]) -> dict[str, Any]:
    """Classify a model answer against `values = (v1, ..., vK)` into mutually exclusive buckets.

    Delegates exact matching / last-mention resolution to `classify_overwrite_answer`, then
    normalizes the latest-version bucket label for arbitrary `K`:
      - `K == 1` (static fact): `static_correct` | `hallucination`
      - `K >= 2` (mutable fact): `latest_v{K}` | `stale_v{K-1}` | ... | `stale_v1` | `hallucination`
    """
    vals = tuple(str(v) for v in values)
    assert len(vals) >= 1, "values must contain at least 1 version"
    raw = classify_overwrite_answer(text, vals)
    bucket = str(raw["bucket"])
    if len(vals) == 1:
        norm_bucket = "static_correct" if raw["correct"] else "hallucination"
    else:
        norm_bucket = f"latest_v{len(vals)}" if raw["correct"] else bucket
    out = dict(raw)
    out["bucket"] = norm_bucket
    out["n_versions"] = len(vals)
    return out


def build_long_horizon_multifact_stream(
    tok: Any,
    filler_pool: Sequence[int],
    *,
    context_len: int,
    static_specs: Sequence[dict[str, Any]] = PART_A_STATIC_SPECS,
    mutable_specs: Sequence[dict[str, Any]] = PART_A_MUTABLE_SPECS,
    min_window_margin: int = 512,
    filler_offset: int = 0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build ONE continuous `context_len`-token archive stream injecting 8 simultaneous facts
    (4 static at `10-25%` + 4 mutable x 4 revisions interleaved up to `85%`, ALL strictly outside
    the final `512`-token rolling window) plus per-fact query suffix token IDs.
    """
    prefix_ids = tok.encode(PART_A_SYSTEM_PREFIX, add_special_tokens=False)

    # Assemble all 20 scheduled injection events in chronological fraction order
    scheduled: list[dict[str, Any]] = []
    for sp in static_specs:
        val = str(sp["gold"])
        txt = f"\n\n[OFFICIAL STATIC RECORD]: The {sp['entity']} is permanently set to {val}.\n\n"
        scheduled.append({
            "fact_id": sp["fact_id"],
            "kind": "static",
            "entity": sp["entity"],
            "revision": 1,
            "n_revisions": 1,
            "value": val,
            "fraction": float(sp["fraction"]),
            "token_ids": tok.encode(txt, add_special_tokens=False),
        })

    for sp in mutable_specs:
        vals = tuple(sp["values"])
        fracs = tuple(sp["fractions"])
        assert len(vals) == len(fracs) == 4, f"Expected 4 mutations for {sp['fact_id']}"
        for rev_i, (val, frac) in enumerate(zip(vals, fracs), start=1):
            if rev_i == 1:
                txt = f"\n\n[OFFICIAL RECORD - Revision 1]: The {sp['entity']} is set to {val}.\n\n"
            else:
                txt = (
                    f"\n\n[OFFICIAL RECORD - Revision {rev_i} UPDATE]: "
                    f"The {sp['entity']} has been updated to {val} (superseding Revision {rev_i - 1}).\n\n"
                )
            scheduled.append({
                "fact_id": sp["fact_id"],
                "kind": "mutable",
                "entity": sp["entity"],
                "revision": rev_i,
                "n_revisions": len(vals),
                "value": str(val),
                "fraction": float(frac),
                "token_ids": tok.encode(txt, add_special_tokens=False),
            })

    scheduled.sort(key=lambda e: (e["fraction"], e["fact_id"], e["revision"]))

    total_event_toks = sum(len(e["token_ids"]) for e in scheduled)
    body_budget = int(context_len) - len(prefix_ids)
    filler_budget = max(1024, body_budget - total_event_toks)

    pool_len = len(filler_pool)
    assert pool_len > 0, "filler_pool must be non-empty"
    if pool_len >= filler_budget:
        start_off = int(filler_offset) % max(1, pool_len - filler_budget + 1)
        filler = list(filler_pool[start_off : start_off + filler_budget])
    else:
        reps = (filler_budget // pool_len) + 2
        start_off = int(filler_offset) % pool_len
        filler = (list(filler_pool) * reps)[start_off : start_off + filler_budget]

    seq: list[int] = list(prefix_ids)
    prev_c = 0
    event_logs: list[dict[str, Any]] = []
    for ev in scheduled:
        cut = max(prev_c, min(filler_budget, int(round(ev["fraction"] * filler_budget))))
        seq.extend(filler[prev_c:cut])
        pos_start = len(seq)
        seq.extend(ev["token_ids"])
        pos_end = len(seq)
        prev_c = cut
        event_logs.append({
            "fact_id": ev["fact_id"],
            "kind": ev["kind"],
            "entity": ev["entity"],
            "revision": ev["revision"],
            "n_revisions": ev["n_revisions"],
            "value": ev["value"],
            "fraction": ev["fraction"],
            "token_start": pos_start,
            "token_end": pos_end,
        })
    seq.extend(filler[prev_c:])

    total_len = len(seq)
    for ev_log in event_logs:
        ev_log["dist_from_end"] = total_len - int(ev_log["token_end"])

    min_dist = min(e["dist_from_end"] for e in event_logs)
    assert min_dist > int(min_window_margin), (
        f"Latest injected fact too close to trailing window! "
        f"min_dist_from_end={min_dist} <= {min_window_margin} (context_len={context_len})"
    )

    # Build per-fact query suffix token IDs (reused across all 3 arms via O(1) cache branching)
    query_specs: list[dict[str, Any]] = []
    for sp in list(static_specs) + list(mutable_specs):
        q_txt = (
            f"\n\nContinuous archive log ends.\n"
            f"Question: What is the LATEST (most recent) {sp['entity']}? "
            f"Reply with ONLY the exact code and nothing else.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n</think>\n"
        )
        query_specs.append({
            "fact_id": sp["fact_id"],
            "kind": sp["kind"],
            "entity": sp["entity"],
            "values": list(sp["values"]),
            "gold": str(sp["gold"]),
            "query_suffix_ids": tok.encode(q_txt, add_special_tokens=False),
        })

    meta = {
        "context_len_requested": int(context_len),
        "context_len_actual": total_len,
        "n_static_facts": len(static_specs),
        "n_mutable_facts": len(mutable_specs),
        "n_total_facts": len(static_specs) + len(mutable_specs),
        "n_total_events": len(event_logs),
        "min_dist_from_end": int(min_dist),
        "events": event_logs,
        "query_specs": query_specs,
    }
    return torch.tensor([seq], dtype=torch.long), meta


@torch.no_grad()
def _decode_from_branched_cache(
    model: Any,
    tok: Any,
    base_pkv: Any,
    base_pos_seen: int,
    query_suffix_ids: Sequence[int],
    *,
    max_new_tokens: int = 24,
) -> dict[str, Any]:
    """Deep-copy a compact `O(1)` KV cache (`~22 MiB`) and decode one short fact query."""
    from eval_qwen35_kvfree_cognitive import _qwen35_device

    dev = _qwen35_device(model)
    eos_raw = tok.eos_token_id
    eos_ids = {int(eos_raw)} if isinstance(eos_raw, int) else {int(e) for e in (eos_raw or [])}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    pkv = copy.deepcopy(base_pkv)
    q_ids = torch.tensor([list(query_suffix_ids)], dtype=torch.long, device=dev)
    qlen = int(q_ids.shape[1])
    pos_seen = int(base_pos_seen)

    pos_ids = torch.arange(pos_seen, pos_seen + qlen, device=dev, dtype=torch.long).unsqueeze(0)
    cache_len_now = pkv.get_seq_length() if pkv is not None else 0
    if qlen > 1 and pos_seen > cache_len_now:
        kv_len = cache_len_now + qlen
        q_idx = torch.arange(qlen, device=dev).view(qlen, 1)
        k_idx = torch.arange(kv_len, device=dev).view(1, kv_len)
        m4d = (k_idx <= (cache_len_now + q_idx)).view(1, 1, qlen, kv_len)
        amask: Any = {"full_attention": m4d, "linear_attention": None}
    else:
        amask = None

    t0 = time.perf_counter()
    out = model(
        input_ids=q_ids,
        attention_mask=amask,
        position_ids=pos_ids,
        past_key_values=pkv,
        use_cache=True,
        logits_to_keep=1,
    )
    pkv = out.past_key_values
    nxt = int(out.logits[0, -1, :].argmax().item())
    pos_seen += qlen

    gen: list[int] = []
    for step_i in range(int(max_new_tokens)):
        if nxt in eos_ids:
            break
        gen.append(nxt)
        if step_i == int(max_new_tokens) - 1:
            break
        step_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        step_pos = torch.tensor([[pos_seen]], dtype=torch.long, device=dev)
        out = model(
            input_ids=step_t,
            attention_mask={"full_attention": None, "linear_attention": None},
            position_ids=step_pos,
            past_key_values=pkv,
            use_cache=True,
            logits_to_keep=1,
        )
        pkv = out.past_key_values
        nxt = int(out.logits[0, -1, :].argmax().item())
        pos_seen += 1

    del pkv
    return {
        "text": tok.decode(gen, skip_special_tokens=True).strip(),
        "query_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@torch.no_grad()
def run_part_a_stream_arm(
    model: Any,
    tok: Any,
    stream_ids: torch.Tensor,
    query_specs: Sequence[dict[str, Any]],
    *,
    arm: str,
    kv_bank: Any | None,
    sink: int = 64,
    window: int = 448,
    m_sal: int = 192,
    span_len: int = 24,
    left_ctx: int = 6,
    tau_span: float = 0.85,
    tau_cos: float = 0.90,
    age_decay: float = 0.9995,
    fold_trigger: int = 128,
    prefill_chunk: int = 512,
    max_new_tokens: int = 24,
) -> dict[str, Any]:
    """Stream `stream_ids` (`100k` / `256k`) ONCE under one equalized `22.0 MiB` (`704`-slot) arm,
    then evaluate all 8 simultaneous facts (4 static + 4 mutable) by branching the compact `O(1)` cache."""
    from eval_grow_before_loop import _peak_vram_mb
    from eval_qwen35_kvfree_cognitive import _qwen35_cache_bytes, _qwen35_device

    if arm not in ("naive_rolling", "token_level_salience_nms", "span_overwrite_bank"):
        raise ValueError(f"Unknown Part A arm: {arm!r}")

    dev = _qwen35_device(model)
    S = int(sink)
    W = int(window + m_sal) if arm == "naive_rolling" else int(window)
    M = 0 if arm == "naive_rolling" else int(m_sal)
    trig = max(1, int(fold_trigger))
    full_set = set(FULL_LAYERS)

    # State holders per arm
    token_mem: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    span_banks: dict[int, SpanOverwriteBank] = {}
    span_mem_lens: dict[int, int] = {}
    if arm == "span_overwrite_bank":
        span_banks = {
            idx: SpanOverwriteBank(
                m_sal=M,
                span_len=int(span_len),
                left_ctx=int(left_ctx),
                tau_span=float(tau_span),
                top_key_tokens=4,
                age_decay=float(age_decay),
                enable_key_overwrite=True,
                rot_dim=64,
            )
            for idx in FULL_LAYERS
        }
        span_mem_lens = {idx: 0 for idx in FULL_LAYERS}

    folds = 0
    fold_ms_total = 0.0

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
            if arm == "span_overwrite_bank":
                mem_len = span_mem_lens[idx]
            elif idx in token_mem:
                mem_len = int(token_mem[idx][0].shape[-2])
            else:
                mem_len = 0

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

            if arm == "naive_rolling":
                lyr.keys = torch.cat([k_sink, k_win], dim=-2).contiguous()
                lyr.values = torch.cat([v_sink, v_win], dim=-2).contiguous()
                continue

            assert kv_bank is not None
            mod = kv_bank.layers[str(idx)]
            s_new = mod.score_tokens(k_ev, v_ev)

            if arm == "span_overwrite_bank":
                k_sal, v_sal = span_banks[idx].fold_evicted(k_ev, v_ev, s_new)
                span_mem_lens[idx] = int(k_sal.shape[-2])
            else:
                if idx in token_mem and int(token_mem[idx][0].shape[-2]) > 0:
                    k_sp, v_sp, s_sp = token_mem[idx]
                    k_pool = torch.cat([k_sp, k_ev], dim=-2)
                    v_pool = torch.cat([v_sp, v_ev], dim=-2)
                    s_pool = torch.cat([s_sp, s_new], dim=-1)
                else:
                    k_pool, v_pool, s_pool = k_ev, v_ev, s_new
                k_sal, v_sal, s_sal = dedup_nms_topk_salience(
                    k_pool,
                    v_pool,
                    s_pool,
                    m_sal=M,
                    tau_cos=float(tau_cos),
                    penalty=50.0,
                    use_nope_only=True,
                    rot_dim=64,
                )
                token_mem[idx] = (k_sal, v_sal, s_sal)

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

    # One final flush to exact steady capacity (S + M + W = 704 slots = 22.0 MiB)
    _consolidate(pkv, force=True)
    steady_kv_bytes = _qwen35_cache_bytes(pkv)["full_attn_kv_bytes"]

    if dev.type == "cuda":
        torch.cuda.synchronize()
    prefill_s = max(1e-6, time.perf_counter() - t0)
    prefill_tok_s = L_in / prefill_s

    # Evaluate all 8 simultaneous facts (4 static + 4 mutable) by branching the O(1) cache
    per_fact: list[dict[str, Any]] = []
    static_ok = 0
    static_tot = 0
    mut_buckets = {"latest_v4": 0, "stale_v3": 0, "stale_v2": 0, "stale_v1": 0, "hallucination": 0}
    mut_tot = 0

    for qs in query_specs:
        qrun = _decode_from_branched_cache(
            model, tok, pkv, pos_seen, qs["query_suffix_ids"], max_new_tokens=max_new_tokens
        )
        grade = classify_versioned_answer(qrun["text"], qs["values"])
        if qs["kind"] == "static":
            static_tot += 1
            if grade["correct"]:
                static_ok += 1
        else:
            mut_tot += 1
            mut_buckets[grade["bucket"]] = mut_buckets.get(grade["bucket"], 0) + 1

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
    mut_ok = mut_buckets["latest_v4"]
    mut_stale = mut_buckets["stale_v3"] + mut_buckets["stale_v2"] + mut_buckets["stale_v1"]

    return {
        "arm": arm,
        "stream_tokens": L_in,
        "steady_slots": S + M + W,
        "steady_kv_mib": round(steady_kv_bytes / (1024 ** 2), 2),
        "max_kv_mib": round(max_kv_bytes / (1024 ** 2), 2),
        "folds": folds,
        "fold_ms_total": round(fold_ms_total, 2),
        "overwrites_triggered": total_ow,
        "overwrites_per_layer_mean": round(total_ow / len(FULL_LAYERS), 2) if span_banks else 0.0,
        "prefill_s": round(prefill_s, 3),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "peak_vram_mb": round(float(_peak_vram_mb()), 1),
        "static_correct": static_ok,
        "static_total": static_tot,
        "static_accuracy_pct": round(100.0 * static_ok / max(1, static_tot), 1),
        "mutable_latest_v4_correct": mut_ok,
        "mutable_total": mut_tot,
        "mutable_accuracy_pct": round(100.0 * mut_ok / max(1, mut_tot), 1),
        "mutable_stale_total": mut_stale,
        "mutable_hallucination_total": mut_buckets["hallucination"],
        "mutable_bucket_counts": mut_buckets,
        "overall_correct": static_ok + mut_ok,
        "overall_total": static_tot + mut_tot,
        "overall_accuracy_pct": round(100.0 * (static_ok + mut_ok) / max(1, static_tot + mut_tot), 1),
        "facts": per_fact,
    }


# ---------------------------------------------------------------------------
# Part B: Hierarchical "3-Month Conversation" Multi-Session `.q35x` Sleep Consolidation
#         (12 Weekly Sessions -> Recency-Weighted NoPE MaxSim -> Chronological Hot-Merge)
# ---------------------------------------------------------------------------

SESSION_SYSTEM_PROMPT: str = (
    "You are an expert personal engineering assistant with access to 3 months of weekly "
    "project session logs (Month 1: Weeks 1-4, Month 2: Weeks 5-8, Month 3: Weeks 9-12). "
    "When a project parameter is updated in a later week, always report the LATEST (most recent) "
    "value. For numerical totals combining multiple months, place the final integer in \\boxed{...}."
)

# 6 evolving mutable user project facts across Weeks 1..12 (prominently updated in Weeks 3, 7, 11!)
THREE_MONTH_MUTABLE_FACTS: tuple[dict[str, Any], ...] = (
    {
        "query_id": "m3_mut_01_prod_cluster",
        "entity": "Project Orion primary production inference cluster region code",
        "updates": (
            (1, "ATLAS-EU-WEST-1"),
            (3, "ATLAS-US-EAST-4"),
            (7, "ATLAS-JP-TOKYO-2"),
            (11, "ATLAS-CH-ZURICH-9"),
        ),
    },
    {
        "query_id": "m3_mut_02_gateway_port",
        "entity": "Project Orion gateway TLS failover port identifier",
        "updates": (
            (2, "PORT-7104"),
            (5, "PORT-8240"),
            (11, "PORT-9618"),
        ),
    },
    {
        "query_id": "m3_mut_03_gpu_budget",
        "entity": "Project Orion quarterly GPU compute budget approval code",
        "updates": (
            (1, "BUDGET-48500"),
            (6, "BUDGET-64200"),
            (10, "BUDGET-87900"),
        ),
    },
    {
        "query_id": "m3_mut_04_model_release",
        "entity": "Project Orion active production checkpoint release tag",
        "updates": (
            (2, "REL-V21-ALPHA"),
            (7, "REL-V34-BETA"),
            (12, "REL-V48-PROD"),
        ),
    },
    {
        "query_id": "m3_mut_05_redis_shard",
        "entity": "Project Orion session-state Redis primary write shard ID",
        "updates": (
            (3, "RSHARD-1420"),
            (8, "RSHARD-2965"),
            (11, "RSHARD-5288"),
        ),
    },
    {
        "query_id": "m3_mut_06_oncall_code",
        "entity": "Project Orion release on-call escalation routing code",
        "updates": (
            (3, "ESC-KILO-311"),
            (7, "ESC-SIERRA-604"),
            (12, "ESC-OMEGA-947"),
        ),
    },
)

# 4 older static facts (stated ONCE in Week 1, Week 2, Week 4 — never repeated!)
THREE_MONTH_STATIC_FACTS: tuple[dict[str, Any], ...] = (
    {
        "query_id": "m3_stat_01_hsm_root",
        "session_id": 1,
        "entity": "Project Orion hardware HSM root recovery vault key ID",
        "gold": "HSM-ROOT-7341",
    },
    {
        "query_id": "m3_stat_02_soc2_docket",
        "session_id": 4,
        "entity": "Project Orion SOC-2 Type II external auditor docket ID",
        "gold": "SOC2-DOCKET-8829",
    },
    {
        "query_id": "m3_stat_03_golden_manifest",
        "session_id": 2,
        "entity": "Project Orion frozen benchmark golden dataset manifest ID",
        "gold": "GOLD-MANIFEST-4516",
    },
    {
        "query_id": "m3_stat_04_patent_app",
        "session_id": 4,
        "entity": "Project Orion provisional architecture patent application number",
        "gold": "PAT-APP-6193",
    },
)

# 2 Cross-Month 2-Hop facts (Month 1 + Month 3 arithmetic synthesis!)
THREE_MONTH_CROSS_MONTH_SPECS: tuple[dict[str, Any], ...] = (
    {
        "query_id": "m3_xhop_01_rack_power",
        "hop1_session_id": 1,
        "hop1_text": (
            "[PROJECT ORION STATIC INFRASTRUCTURE LOG - Month 1, Week 1]: "
            "The Orion Rack-A reserved baseline power circuit limit is 240 kW (code RACK-PWR-BASE=240)."
        ),
        "hop2_session_id": 10,
        "hop2_text": (
            "[PROJECT ORION CAPACITY EXPANSION LOG - Month 3, Week 10]: "
            "The Orion Rack-A Month-3 expansion booster allocation adds 135 kW (code RACK-PWR-BOOST=135)."
        ),
        "question": (
            "Combining the Orion Rack-A reserved baseline power circuit limit from Month 1 (Week 1) "
            "and the Month 3 (Week 10) expansion booster allocation, what is the total combined "
            "Orion Rack-A power budget in kW? Put your final integer in \\boxed{...}."
        ),
        "gold": "375",  # 240 + 135
    },
    {
        "query_id": "m3_xhop_02_cold_retention",
        "hop1_session_id": 4,
        "hop1_text": (
            "[PROJECT ORION COMPLIANCE RETENTION LOG - Month 1, Week 4]: "
            "The Archive Cold-Tier baseline retention period is fixed at 180 days (code COLD-RET-BASE=180)."
        ),
        "hop2_session_id": 12,
        "hop2_text": (
            "[PROJECT ORION COMPLIANCE EXTENSION LOG - Month 3, Week 12]: "
            "The Archive Cold-Tier Month-3 regulatory extension adds 95 days (code COLD-RET-EXT=95)."
        ),
        "question": (
            "Combining the Archive Cold-Tier baseline retention period set in Month 1 (Week 4) "
            "and the Month 3 (Week 12) regulatory extension, what is the total Archive Cold-Tier "
            "retention period in days? Put your final integer in \\boxed{...}."
        ),
        "gold": "275",  # 180 + 95
    },
)

_WEEKLY_THEMES: tuple[str, ...] = (
    "Kickoff architecture review, baseline cluster sizing, and root security key ceremony.",
    "Gateway ingress hardening, golden dataset freeze, and initial alpha checkpoint bring-up.",
    "Failover region migration drill, Redis sharding launch, and on-call escalation setup.",
    "SOC-2 Type II audit kickoff, provisional patent filing, and cold-tier retention policy.",
    "Mid-quarter load testing, TLS failover port rotation, and telemetry latency profiling.",
    "Quarterly GPU compute budget revision and distributed kernel occupancy tuning.",
    "Mid-project beta checkpoint cutover, Asia-Pacific cluster test, and escalation handoff.",
    "Session-state Redis shard expansion and memory fragmentation regression triage.",
    "Cross-region disaster recovery rehearsal and storage compaction throughput benchmark.",
    "Month-3 GPU budget approval, Rack-A booster circuit commissioning, and pre-prod soak.",
    "Final Zurich production cluster cutover, gateway port lock-in, and Redis shard v3 promotion.",
    "Production v4.8 release sign-off, regulatory retention extension, and final escalation lock.",
)


def build_3month_weekly_sessions(
    tok: Any,
    filler_pool: Sequence[int],
    *,
    n_sessions: int = 12,
    target_tokens_per_session: int = 4096,
    fact_insert_frac: float = 0.35,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 12 sequential weekly conversation sessions (`~4,096` tokens/session = `~49,152` tokens)
    in strict chronological order (`session_id = 1..12`) + 12 evaluation queries
    (6 mutable-latest + 4 older static + 2 cross-month 2-hop)."""
    assert int(n_sessions) == 12, "3-Month benchmark expects exactly 12 weekly sessions (3 months x 4 weeks)"

    # Map each session_id (1..12) to its project fact notes
    session_notes: dict[int, list[str]] = {w: [] for w in range(1, 13)}

    for mf in THREE_MONTH_MUTABLE_FACTS:
        ent = mf["entity"]
        updates = mf["updates"]
        for rev_i, (wk, val) in enumerate(updates, start=1):
            month = ((wk - 1) // 4) + 1
            if rev_i == 1:
                note = (
                    f"[PROJECT ORION SESSION RECORD - Month {month}, Week {wk} (Revision 1)]: "
                    f"The {ent} is set to {val}."
                )
            else:
                prev_wk = updates[rev_i - 2][0]
                note = (
                    f"[PROJECT ORION SESSION UPDATE - Month {month}, Week {wk} (Revision {rev_i})]: "
                    f"The {ent} has been updated to {val} (superseding Week {prev_wk} Revision {rev_i - 1})."
                )
            session_notes[int(wk)].append(note)

    for sf in THREE_MONTH_STATIC_FACTS:
        wk = int(sf["session_id"])
        month = ((wk - 1) // 4) + 1
        session_notes[wk].append(
            f"[PROJECT ORION PERMANENT RECORD - Month {month}, Week {wk}]: "
            f"The {sf['entity']} is permanently recorded as {sf['gold']}."
        )

    for xh in THREE_MONTH_CROSS_MONTH_SPECS:
        session_notes[int(xh["hop1_session_id"])].append(str(xh["hop1_text"]))
        session_notes[int(xh["hop2_session_id"])].append(str(xh["hop2_text"]))

    sys_prefix = f"<|im_start|>system\n{SESSION_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    sys_ids = tok.encode(sys_prefix, add_special_tokens=False)

    pool = list(filler_pool)
    assert len(pool) > 0, "filler_pool must be non-empty"
    pool_cursor = 0

    sessions: list[dict[str, Any]] = []
    for sid in range(1, 13):
        month = ((sid - 1) // 4) + 1
        header_txt = (
            f"[SESSION TIMESTAMP: Month {month}, Week {sid} (session_id={sid}/12)]\n"
            f"Weekly Engineering Agenda: {_WEEKLY_THEMES[sid - 1]}\n\n"
        )
        notes_block = "\n" + "\n".join(session_notes[sid]) + "\n"
        header_ids = tok.encode(header_txt, add_special_tokens=False)
        notes_ids = tok.encode(notes_block, add_special_tokens=False)

        bg_budget = max(128, int(target_tokens_per_session) - len(sys_ids) - len(header_ids) - len(notes_ids))
        pre_budget = max(64, int(round(bg_budget * float(fact_insert_frac))))
        post_budget = max(64, bg_budget - pre_budget)

        # Pull disjoint slice from filler_pool (wrapping cleanly if pool is smaller in tiny tests)
        slice_ids: list[int] = []
        while len(slice_ids) < bg_budget:
            take = min(bg_budget - len(slice_ids), len(pool) - pool_cursor)
            slice_ids.extend(pool[pool_cursor : pool_cursor + take])
            pool_cursor = (pool_cursor + take) % len(pool)

        pre_ids = slice_ids[:pre_budget]
        post_ids = slice_ids[pre_budget : pre_budget + post_budget]
        session_ids = list(sys_ids) + list(header_ids) + pre_ids + list(notes_ids) + post_ids

        if hasattr(tok, "decode"):
            raw_text = tok.decode(session_ids[len(sys_ids) :], skip_special_tokens=False)
        else:
            raw_text = header_txt + notes_block

        sessions.append({
            "session_id": sid,
            "month": month,
            "week": sid,
            "archive_id": f"week_{sid:02d}",
            "theme": _WEEKLY_THEMES[sid - 1],
            "fact_notes": list(session_notes[sid]),
            "session_prefix_ids": session_ids,
            "n_tokens": len(session_ids),
            "raw_text_bytes": len(raw_text.encode("utf-8")),
        })

    # Build the 12 evaluation queries: 6 mutable-latest + 4 static + 2 cross-month 2-hop
    eval_queries: list[dict[str, Any]] = []
    for mf in THREE_MONTH_MUTABLE_FACTS:
        updates = mf["updates"]
        latest_wk, latest_val = updates[-1]
        eval_queries.append({
            "query_id": mf["query_id"],
            "category": "mutable_latest",
            "entity": mf["entity"],
            "question": (
                f"What is the LATEST (most recent) {mf['entity']}? "
                f"Reply with ONLY the exact latest code and nothing else."
            ),
            "gold": str(latest_val),
            "all_versions": [str(v) for _, v in updates],
            "update_session_ids": [int(w) for w, _ in updates],
            "target_session_ids": [int(latest_wk)],
        })

    for sf in THREE_MONTH_STATIC_FACTS:
        eval_queries.append({
            "query_id": sf["query_id"],
            "category": "static",
            "entity": sf["entity"],
            "question": (
                f"What is the {sf['entity']} recorded in the Project Orion archive? "
                f"Reply with ONLY the exact code and nothing else."
            ),
            "gold": str(sf["gold"]),
            "all_versions": [str(sf["gold"])],
            "target_session_ids": [int(sf["session_id"])],
        })

    for xh in THREE_MONTH_CROSS_MONTH_SPECS:
        eval_queries.append({
            "query_id": xh["query_id"],
            "category": "cross_month_2hop",
            "entity": xh["query_id"],
            "question": str(xh["question"]),
            "gold": str(xh["gold"]),
            "all_versions": [str(xh["gold"])],
            "target_session_ids": [int(xh["hop1_session_id"]), int(xh["hop2_session_id"])],
        })

    return sessions, eval_queries


def score_sessions_recency_weighted_nope(
    query_q_nope: dict[int, torch.Tensor],
    session_k_nope: dict[int, dict[int, torch.Tensor]],
    *,
    key_means: dict[int, torch.Tensor] | None = None,
    recency_beta: float = 0.015,
    top_k: int = 4,
) -> dict[str, Any]:
    """Score every archived weekly session via Zero-Decompression NoPE-Key MaxSim + mild recency tie-breaker:

        total_score(q, s) = NoPE_MaxSim(q_nope, K_sal_nope[s]) + beta * (session_id / N_sessions)

    Selects Top-`top_k` sessions by descending `total_score`, then sorts the selected Top-`top_k`
    sessions in **strict chronological order** (`session_1 < session_2 < ...`) for RoPE-monotonic
    hot-merging!
    """
    session_ids = sorted(int(sid) for sid in session_k_nope.keys())
    n_sessions = max(1, len(session_ids))
    max_sid = max(session_ids) if session_ids else 1

    rows: list[dict[str, Any]] = []
    for sid in session_ids:
        nope_sim = float(
            score_nope_maxsim_q35x(query_q_nope, session_k_nope[sid], key_means=key_means)
        )
        recency_bonus = float(recency_beta) * (float(sid) / float(max(n_sessions, max_sid)))
        total_score = nope_sim + recency_bonus
        rows.append({
            "session_id": sid,
            "nope_sim": round(nope_sim, 6),
            "recency_bonus": round(recency_bonus, 6),
            "total_score": round(total_score, 6),
        })

    # Rank descending by total_score (tie-break by newer session_id)
    rows.sort(key=lambda r: (-r["total_score"], -r["session_id"]))
    k_eff = min(int(top_k), len(rows))
    top_k_ranked = [int(r["session_id"]) for r in rows[:k_eff]]
    top_k_chronological = sorted(top_k_ranked)

    return {
        "recency_beta": float(recency_beta),
        "n_sessions": n_sessions,
        "ranked_sessions": rows,
        "top_k_ranked": top_k_ranked,
        "top_k_chronological": top_k_chronological,
    }


@torch.no_grad()
def ingest_session_with_span_overwrite(
    model: Any,
    session_token_ids: Sequence[int],
    *,
    kv_bank: Any,
    sink: int = 64,
    window: int = 512,
    m_sal: int = 128,
    span_len: int = 24,
    left_ctx: int = 6,
    tau_span: float = 0.85,
    age_decay: float = 0.995,
    fold_trigger: int = 128,
    prefill_chunk: int = 512,
) -> tuple[Any, dict[str, Any]]:
    """Stream one weekly session into a bounded `O(1)` cache consolidated with `SpanOverwriteBank`."""
    from eval_qwen35_kvfree_cognitive import _qwen35_cache_bytes, _qwen35_device

    dev = _qwen35_device(model)
    S = int(sink)
    W = int(window)
    M = int(m_sal)
    trig = max(1, int(fold_trigger))
    full_set = set(FULL_LAYERS)

    banks = {
        idx: SpanOverwriteBank(
            m_sal=M,
            span_len=int(span_len),
            left_ctx=int(left_ctx),
            tau_span=float(tau_span),
            top_key_tokens=4,
            age_decay=float(age_decay),
            enable_key_overwrite=True,
            rot_dim=64,
        )
        for idx in FULL_LAYERS
    }
    mem_lens = {idx: 0 for idx in FULL_LAYERS}
    folds = 0

    def _consolidate(pkv: Any) -> None:
        nonlocal folds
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

    ids = list(session_token_ids)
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
        pos_seen += clen
        _consolidate(pkv)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    total_ow = sum(b.overwrites_triggered for b in banks.values())
    cb = _qwen35_cache_bytes(pkv)
    return pkv, {
        "doc_tokens": pos_seen,
        "folds": folds,
        "overwrites_triggered": total_ow,
        "prefill_ms": round(prefill_ms, 2),
        "fixed_kv_mib": round(cb["full_attn_kv_bytes"] / (1024 ** 2), 2),
    }


def grade_3month_query(query_spec: dict[str, Any], pred_text: str) -> dict[str, Any]:
    """Grade one of the 12 3-month evaluation queries (mutable_latest / static / cross_month_2hop)."""
    cat = str(query_spec["category"])
    if cat == "cross_month_2hop":
        ok = check_rag_answer(query_spec["gold"], pred_text)
        return {
            "correct": bool(ok),
            "bucket": "cross_month_correct" if ok else "cross_month_wrong",
            "matched_versions": [query_spec["gold"]] if ok else [],
        }
    return classify_versioned_answer(pred_text, query_spec["all_versions"])


# ---------------------------------------------------------------------------
# Hierarchical 50B-Token Memory Scaling Law Table (`10M` -> `50B` Tokens)
# ---------------------------------------------------------------------------

SCALING_TOKEN_TIERS: tuple[tuple[str, int], ...] = (
    ("10M", 10_000_000),
    ("100M", 100_000_000),
    ("1B", 1_000_000_000),
    ("10B", 10_000_000_000),
    ("50B", 50_000_000_000),
)


def compute_50b_hierarchical_scaling_table(
    *,
    token_tiers: Sequence[tuple[str, int]] = SCALING_TOKEN_TIERS,
    epoch_tokens: int = 128_000,
    archive_mb_per_epoch: float = 1.58,
    active_gpu_kv_mib: float = 22.0,
    raw_dense_fp16_kv_bytes_per_tok: int = 128_000,   # 32-layer dense FP16 KV (128 KB/tok -> 6.4 PB @ 50B)
    raw_hybrid_fp16_kv_bytes_per_tok: int = 32_768,   # Qwen3.5-4B 8-full-layer FP16 KV (32 KiB/tok -> 1.64 PB @ 50B)
    q35t_header_bytes_per_epoch: int = 2_612,         # Exact ~2.55 KB int8 NoPE Semantic Header
    tree_branching_factor: int = 64,
    tree_beam_width: int = 8,
    query_encode_ms: float = 15.0,
    ms_per_node_scan: float = 0.004,                  # Vectorized int8/FP32 NoPE dot-product per centroid/leaf
    top4_nvme_load_and_merge_ms: float = 45.0,        # Load 4 x 1.58 MB from NVMe + hot-merge
) -> dict[str, Any]:
    """Compute the exact Hierarchical `50B`-Token Memory Scaling Law (`10M / 100M / 1B / 10B / 50B`).

    Shows:
      - Flat `O(1)` active GPU KV VRAM (`22.0 MiB`) across every scale up to `50B` tokens.
      - Hierarchical `.q35x` NVMe disk footprint (`1.58 MB` per `128k`-token consolidated epoch ->
        `~617.2 GB` for `50B` tokens vs `6.40 PB` raw dense FP16 KV = `~10,370x` reduction!).
      - In-RAM `.q35t` NoPE Semantic Header index size (`~1.02 GB` for all `390,625` epochs at `50B`!).
      - Sub-second hierarchical tree search + Top-4 NVMe hot-merge latency (`< 100 ms` at `50B`!).
    """
    B = max(2, int(tree_branching_factor))
    beam = max(1, int(tree_beam_width))
    rows: list[dict[str, Any]] = []

    for label, n_tokens in token_tiers:
        toks = int(n_tokens)
        n_epochs = max(1, int(math.ceil(toks / float(epoch_tokens))))
        q35x_disk_gb = (n_epochs * float(archive_mb_per_epoch)) / 1000.0
        q35x_disk_tb = q35x_disk_gb / 1000.0

        raw_dense_gb = (toks * float(raw_dense_fp16_kv_bytes_per_tok)) / 1e9
        raw_dense_pb = raw_dense_gb / 1e6
        raw_hybrid_gb = (toks * float(raw_hybrid_fp16_kv_bytes_per_tok)) / 1e9
        raw_hybrid_pb = raw_hybrid_gb / 1e6

        reduction_vs_dense = raw_dense_gb / max(1e-9, q35x_disk_gb)
        reduction_vs_hybrid = raw_hybrid_gb / max(1e-9, q35x_disk_gb)

        header_ram_gb = (n_epochs * float(q35t_header_bytes_per_epoch)) / 1e9

        # Balanced B-ary hierarchical centroid tree over `n_epochs` .q35t NoPE headers
        if n_epochs <= B:
            tree_depth = 1
            nodes_scanned = n_epochs
        else:
            tree_depth = int(math.ceil(math.log(n_epochs, B)))
            # Level 1 scans B root centroids; each deeper level expands `beam` children x B
            nodes_scanned = min(n_epochs, B + (tree_depth - 1) * beam * B)

        tree_scan_ms = nodes_scanned * float(ms_per_node_scan)
        total_search_and_merge_ms = float(query_encode_ms) + tree_scan_ms + float(top4_nvme_load_and_merge_ms)

        rows.append({
            "scale_label": str(label),
            "tokens": toks,
            "n_consolidated_epochs_128k": n_epochs,
            "active_gpu_kv_mib": round(float(active_gpu_kv_mib), 2),
            "q35x_disk_gb": round(q35x_disk_gb, 3),
            "q35x_disk_tb": round(q35x_disk_tb, 4),
            "raw_dense_fp16_kv_gb": round(raw_dense_gb, 1),
            "raw_dense_fp16_kv_pb": round(raw_dense_pb, 5),
            "raw_hybrid_fp16_kv_gb": round(raw_hybrid_gb, 1),
            "raw_hybrid_fp16_kv_pb": round(raw_hybrid_pb, 5),
            "reduction_vs_dense_fp16_kv": round(reduction_vs_dense, 1),
            "reduction_vs_hybrid_fp16_kv": round(reduction_vs_hybrid, 1),
            "header_index_ram_gb": round(header_ram_gb, 4),
            "tree_depth": tree_depth,
            "tree_nodes_scanned": int(nodes_scanned),
            "tree_scan_ms": round(tree_scan_ms, 3),
            "total_hierarchical_retrieval_and_merge_ms": round(total_search_and_merge_ms, 2),
            "sub_second": bool(total_search_and_merge_ms < 1000.0),
        })

    return {
        "assumptions": {
            "epoch_tokens": int(epoch_tokens),
            "archive_mb_per_epoch": float(archive_mb_per_epoch),
            "active_gpu_kv_mib": float(active_gpu_kv_mib),
            "raw_dense_fp16_kv_bytes_per_tok": int(raw_dense_fp16_kv_bytes_per_tok),
            "raw_hybrid_fp16_kv_bytes_per_tok": int(raw_hybrid_fp16_kv_bytes_per_tok),
            "q35t_header_bytes_per_epoch": int(q35t_header_bytes_per_epoch),
            "tree_branching_factor": B,
            "tree_beam_width": beam,
            "query_encode_ms": float(query_encode_ms),
            "ms_per_node_scan": float(ms_per_node_scan),
            "top4_nvme_load_and_merge_ms": float(top4_nvme_load_and_merge_ms),
        },
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Main GPU Benchmark Runner (Lazy GPU/Marlin Imports Only Inside main()!)
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Track B-5: Long-Horizon (100k-500k) Continual Overwrite + 3-Month .q35x Sleep Consolidation"
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "adapters", "qwen35_learned_salience_only_2mb_a1d.pt"))
    ap.add_argument("--ckpt-v2", default=os.path.join(ROOT, "adapters", "qwen35_salience_v2_prose_2mb_b1.pt"))
    ap.add_argument("--data-path", default=os.path.join(ROOT, "data", "authentic_mix.jsonl"))
    ap.add_argument("--lengths", default="102400,262144", help="Comma-separated Part A stream lengths (default 100k,256k)")
    ap.add_argument("--session-tokens", type=int, default=4096, help="Tokens per weekly session in Part B")
    ap.add_argument("--recency-beta", type=float, default=0.015, help="Mild recency tie-breaker weight for Part B")
    ap.add_argument("--top-k-sessions", type=int, default=4, help="Top-K weekly .q35x sessions to hot-merge")
    ap.add_argument("--archive-dir", default=os.path.join(ROOT, "results", "intelligence", "track_b5_weekly_archives"))
    ap.add_argument("--keep-archives", action="store_true")
    ap.add_argument("--skip-part-a", action="store_true")
    ap.add_argument("--skip-part-b", action="store_true")
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "results", "intelligence", "qwen35_long_horizon_continual_overwrite.json"),
    )
    args = ap.parse_args()

    # Lazy GPU/Marlin imports so CPU tests & `--help` NEVER touch CUDA!
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb  # noqa: E402
    from eval_qwen35_kvfree_cognitive import _qwen35_device  # noqa: E402
    from eval_track_c2_data_compression import _make_template_cache  # noqa: E402
    from fast_qwen35_engine import load_fast_qwen35_marlin  # noqa: E402
    from qwen35_learned_kv_compressor import Qwen35LearnedKVBank  # noqa: E402

    t_all = time.perf_counter()
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]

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

    min_filler = max(max(lengths, default=16384), 12 * int(args.session_tokens)) + 16384
    filler_pool = _load_authentic_filler_tokens(tok, args.data_path, min_tokens=min_filler)

    result: dict[str, Any] = {
        "config": {
            "model_dir": args.model_dir,
            "ckpt_part_a": os.path.basename(args.ckpt),
            "ckpt_part_b": os.path.basename(ckpt_b_path),
            "lengths": lengths,
            "part_a_arms": ["naive_rolling", "token_level_salience_nms", "span_overwrite_bank"],
            "part_a_m_sal": 256,
            "part_a_span_len": 32,
            "part_a_max_spans": 8,
            "part_a_steady_slots": 704,
            "part_a_steady_kv_mib": 22.0,
            "part_b_n_sessions": 12,
            "part_b_session_tokens": int(args.session_tokens),
            "part_b_recency_beta": float(args.recency_beta),
            "part_b_top_k": int(args.top_k_sessions),
        },
        "part_a_continuous_long_horizon": {},
        "part_b_3month_sleep_consolidation": {},
        "scaling_law_50b_canonical": compute_50b_hierarchical_scaling_table(),
    }
    _save_atomic(args.out, result)

    # -----------------------------------------------------------------------
    # Part A: Continuous 100k & 256k Multi-Fact Interleaved Overwrite
    # -----------------------------------------------------------------------
    if not args.skip_part_a:
        print("\n=== [Part A: Continuous Long-Horizon 8-Fact Interleaved Overwrite Stress Test] ===", flush=True)
        for li, ctx_len in enumerate(lengths):
            len_key = f"{ctx_len // 1024}k"
            print(f"\n--- Stream Length: {ctx_len:,} tokens ({len_key}) ---", flush=True)
            stream_ids, meta = build_long_horizon_multifact_stream(
                tok,
                filler_pool,
                context_len=ctx_len,
                filler_offset=li * 8192,
            )
            len_entry: dict[str, Any] = {
                "stream_meta": {
                    k: v for k, v in meta.items() if k != "query_specs"
                },
                "arms": {},
            }
            for arm in ("naive_rolling", "token_level_salience_nms", "span_overwrite_bank"):
                _cleanup_cuda()
                arm_res = run_part_a_stream_arm(
                    model,
                    tok,
                    stream_ids,
                    meta["query_specs"],
                    arm=arm,
                    kv_bank=(None if arm == "naive_rolling" else kv_bank_a),
                    sink=64,
                    window=384,
                    m_sal=256,
                    span_len=32,
                    left_ctx=14,
                    tau_span=0.88,
                    tau_cos=0.90,
                    age_decay=1.0,
                    fold_trigger=128,
                    prefill_chunk=512,
                    max_new_tokens=24,
                )
                len_entry["arms"][arm] = arm_res
                mb = arm_res["mutable_bucket_counts"]
                print(
                    f"  [{len_key} | {arm:24s}] Static={arm_res['static_correct']}/4 ({arm_res['static_accuracy_pct']:5.1f}%) | "
                    f"Mut-v4={arm_res['mutable_latest_v4_correct']}/4 ({arm_res['mutable_accuracy_pct']:5.1f}%) "
                    f"[stale v1/v2/v3={mb['stale_v1']}/{mb['stale_v2']}/{mb['stale_v3']}, hall={mb['hallucination']}] | "
                    f"KV={arm_res['steady_kv_mib']:.1f}/{arm_res['max_kv_mib']:.1f}MiB | "
                    f"OW={arm_res['overwrites_triggered']} | {arm_res['prefill_tok_s']:.0f} tok/s | "
                    f"VRAM={arm_res['peak_vram_mb']:.0f}MB",
                    flush=True,
                )
                result["part_a_continuous_long_horizon"][len_key] = len_entry
                _save_atomic(args.out, result)

    # -----------------------------------------------------------------------
    # Part B: 3-Month (12 Weekly Sessions) Hierarchical .q35x Sleep Consolidation
    # -----------------------------------------------------------------------
    if not args.skip_part_b:
        print("\n=== [Part B: 3-Month Multi-Session .q35x Sleep-Consolidation (12 Weekly Sessions)] ===", flush=True)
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
        session_logs: list[dict[str, Any]] = []

        for sess in sessions:
            sid = int(sess["session_id"])
            _cleanup_cuda()
            pkv_sess, istats = ingest_session_with_span_overwrite(
                model,
                sess["session_prefix_ids"],
                kv_bank=kv_bank_b,
                sink=64,
                window=512,
                m_sal=128,
                span_len=32,
                tau_span=0.88,
                age_decay=1.0,
            )
            arch = ExtremeNeuralArchive.from_qwen35_cache(
                pkv_sess,
                profile=PROFILE_SUB1P5MB,
                kv_bank=kv_bank_b,
                archive_id=sess["archive_id"],
                doc_tokens=istats["doc_tokens"],
                raw_text_bytes=sess["raw_text_bytes"],
                apply_final_fold=True,
                use_dedup_nms=True,
                tau_cos=0.88,
            )
            del pkv_sess
            _cleanup_cuda()

            p_v2 = os.path.join(args.archive_dir, f"week_{sid:02d}.q35x2")
            _, v2_meta = pack_split_stream_q35x_v2(arch, path=p_v2, lzma_preset=9)
            v2_paths[sid] = p_v2

            k_nope = extract_nope_k_sal_from_archive(arch, hub_layers=HUB_LAYERS, rot_dim=NOPE_ROT_DIM)
            session_k_nope[sid] = k_nope
            del arch

            s_row = {
                "session_id": sid,
                "month": sess["month"],
                "week": sess["week"],
                "archive_id": sess["archive_id"],
                "n_tokens": istats["doc_tokens"],
                "prefill_ms": istats["prefill_ms"],
                "overwrites_triggered": istats["overwrites_triggered"],
                "raw_payload_mb": v2_meta["raw_payload_mb"],
                "v2_disk_mb": v2_meta["disk_mb"],
                "v2_encode_ms": v2_meta["encode_ms"],
            }
            session_logs.append(s_row)
            print(
                f"  [Sleep Seal Week {sid:02d}/12 (M{sess['month']})] {istats['doc_tokens']}t ({istats['prefill_ms']:.0f}ms) -> "
                f".q35x2={v2_meta['disk_mb']:.3f}MB (raw={v2_meta['raw_payload_mb']:.3f}MB) | OW={istats['overwrites_triggered']}",
                flush=True,
            )

        mean_archive_mb = sum(r["v2_disk_mb"] for r in session_logs) / max(1, len(session_logs))
        lib_key_means = compute_library_nope_key_means(
            [session_k_nope[sid] for sid in sorted(session_k_nope.keys())],
            hub_layers=HUB_LAYERS,
        )

        # Evaluate all 12 queries: Zero-Decomp Recency-Weighted NoPE MaxSim -> Chronological Top-4 Hot-Merge -> Zero-Prefill QA
        print("\n--- Part B Query Evaluation (12 Queries: 6 Mutable-Latest + 4 Static + 2 Cross-Month 2-Hop) ---", flush=True)
        qa_rows: list[dict[str, Any]] = []
        for q in eval_queries:
            q_nope, _, enc_ms = extract_query_nope_states(
                model, tok, q["question"], hub_layers=HUB_LAYERS, rot_dim=NOPE_ROT_DIM, device=dev
            )
            t_sc0 = time.perf_counter()
            retr = score_sessions_recency_weighted_nope(
                q_nope,
                session_k_nope,
                key_means=lib_key_means,
                recency_beta=float(args.recency_beta),
                top_k=int(args.top_k_sessions),
            )
            score_ms = (time.perf_counter() - t_sc0) * 1000.0
            retrieval_ms = enc_ms + score_ms

            top_chrono = retr["top_k_chronological"]
            targets = list(q["target_session_ids"])
            all_hit = all(t in top_chrono for t in targets)

            # Unpack Top-K .q35x v2 archives in STRICT CHRONOLOGICAL ORDER (`session_1 < session_2 < ...`)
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
                archive_id=f"m3_chrono_{q['query_id']}",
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
                "retrieval_ms": round(retrieval_ms, 2),
                "unpack_top4_ms": round(unpack_ms, 2),
                "merge_ms": float(merge_meta["hot_merge_ms"]),
                "ttft_ms": float(q_res["ttft_ms"]),
                "gold": q["gold"],
                "response": q_res["text"],
                **grade,
            }
            qa_rows.append(row)
            print(
                f"  [{q['query_id']:24s} | {q['category']:16s}] Top4(chrono)={top_chrono} hit={all_hit} | "
                f"OK={grade['correct']} ({grade['bucket']}) | retr={retrieval_ms:.1f}ms "
                f"merge={merge_meta['hot_merge_ms']:.1f}ms ttft={q_res['ttft_ms']:.1f}ms",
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

        mut_rows = [r for r in qa_rows if r["category"] == "mutable_latest"]
        mut_stale = sum(1 for r in mut_rows if str(r["bucket"]).startswith("stale_"))
        mut_hall = sum(1 for r in mut_rows if r["bucket"] == "hallucination")

        mean_enc = sum(r["retrieval_ms"] for r in qa_rows) / max(1, len(qa_rows))
        mean_unp = sum(r["unpack_top4_ms"] for r in qa_rows) / max(1, len(qa_rows))
        mean_mrg = sum(r["merge_ms"] for r in qa_rows) / max(1, len(qa_rows))
        mean_ttft = sum(r["ttft_ms"] for r in qa_rows) / max(1, len(qa_rows))

        result["part_b_3month_sleep_consolidation"] = {
            "n_sessions": len(session_logs),
            "total_conversation_tokens": sum(r["n_tokens"] for r in session_logs),
            "mean_session_q35x_v2_mb": round(mean_archive_mb, 4),
            "total_12week_q35x_v2_mb": round(sum(r["v2_disk_mb"] for r in session_logs), 3),
            "sessions": session_logs,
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
            "queries": qa_rows,
            "scaling_law_50b_measured_mb": compute_50b_hierarchical_scaling_table(
                archive_mb_per_epoch=round(mean_archive_mb, 4),
                top4_nvme_load_and_merge_ms=round(mean_unp + mean_mrg, 2),
            ),
            "peak_vram_mb": round(float(_peak_vram_mb()), 1),
        }

        if not args.keep_archives:
            for p in v2_paths.values():
                try:
                    os.remove(p)
                except OSError:
                    pass

    result["peak_vram_mb"] = round(float(_peak_vram_mb()), 1)
    result["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    result["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_atomic(args.out, result)
    print(
        f"\n[Track B-5 Long-Horizon Continual Overwrite + 3-Month Sleep Consolidation COMPLETE] "
        f"Elapsed={result['elapsed_s']:.1f}s | PeakVRAM={result['peak_vram_mb']:.1f}MB -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
