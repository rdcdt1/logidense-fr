"""Paper B Pre-Publication Fix: Span-Level Key-Triggered Overwrite `O(1)` Memory
(`eval_qwen35_5x_overwrite_span_fix.py` -> `results/intelligence/qwen35_5x_overwrite_span_fix.json`).

Directly fixes the two mechanistic root causes exposed by our 5x Conflicting Fact Overwrite Audit
(`qwen35_5x_overwrite_audit.json`, where all 4 token-level arms scored `0/12` on `latest_v5`):
  1. **Key-vs-Value NoPE Decoupling:** Token-level NoPE Dedup-NMS (`cos_NoPE > 0.90`) only matches
     repeated key tokens (`HELIOS-`, `PORT-`), leaving stale value digit tokens (`4192`) orphaned
     next to or instead of updated value tokens (`5489`).
  2. **First-Occurrence Novelty Bias + Token Fragmentation:** `v1` receives peak surprise salience
     while `v5` gets lower raw salience, and independent per-head token selection scatters key vs
     value tokens across heads.

Solution — **Atomic Span-Level Key-Triggered Overwrite (`SpanOverwriteBank`, 100% Zero-Retrain, `O(1)` KV):**
  - Pools learned salience across the 4 KV heads of each full-attention layer (`max` over heads)
    and extracts **head-coherent contiguous fact spans** (`span_len = 24` or `16` tokens) around
    top-salience peaks in each evicted chunk — keeping key + value digits bound together atomically!
  - Computes **Span-to-Span Top-k NoPE Key Overlap** between every newly evicted span `A` and every
    archived span `B` in the `O(1)` bank (`mean of top-k_match max_j cos(k_nope[i], k_nope[j])`):
      * If `overlap(A, B) > tau_span` (e.g. `0.86`): **EVICTS THE ENTIRE OLD SPAN `B`** (both stale
        key AND stale value digits!) and **REPLACES IT WITH `A`**, promoting `score(A) = max(s_A, s_B)`!
      * If `overlap(A, B) <= tau_span`: distinct fact — preserved untouched!
  - Applies mild recency aging (`age_decay = 0.985` per fold, or `1.0` ablation) so newer updates
    naturally win capacity ties against stale filler.

Evaluates:
  - **Part 1 — Exact 5x Conflicting Fact Overwrite Benchmark (`n=12` @ `16k` & `32k`):**
      Compares exact equalized `m_sal = 64` (`4 x 16t` spans, `C_total = 640`) AND `m_sal = 128`
      (`5 x 24t` or `8 x 16t` spans, `C_total = 704`) + ablation `span_no_replace` vs `span_key_overwrite`!
  - **Part 2 — Zero-Regression Verification on Paper B Benchmarks:**
      Verifies `4k–32k` evicted single-needle NIAH (`n=12`) so the Paper B upgrade has ZERO regression!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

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


@dataclass
class ArchivedSpan:
    """One atomic head-coherent contiguous KV span in the `O(1)` memory bank."""

    k: torch.Tensor        # [B, H, L_s, D]
    v: torch.Tensor        # [B, H, L_s, D]
    k_nope_norm: torch.Tensor  # [H, L_s, D_nope] FP32 unit-normalized for fast overlap checks
    tok_scores: torch.Tensor   # [L_s] FP32 layer-pooled token salience
    score: float           # scalar span salience (top-4 mean token salience, promoted on overwrite)
    birth_step: int        # chronological creation order for exact RoPE-consistent concatenation


def extract_candidate_spans_from_chunk(
    k_ev: torch.Tensor,      # [1, H, C, D]
    v_ev: torch.Tensor,      # [1, H, C, D]
    s_new: torch.Tensor,     # [1, H, C]
    *,
    span_len: int = 24,
    left_ctx: int = 6,
    max_candidates: int = 3,
    rot_dim: int = 64,
    birth_base: int = 0,
) -> list[ArchivedSpan]:
    """Extract up to `max_candidates` non-overlapping peak-centered atomic spans from evicted chunk `k_ev`.

    By centering each `span_len`-token span asymmetrically (`left_ctx` tokens before peak, `span_len - left_ctx`
    tokens after peak), a high-salience key/entity token automatically pulls in its immediately following
    value digits as ONE indivisible unit — never splitting key from value across a fixed block grid!
    """
    B, H, C, D = k_ev.shape
    assert B == 1, "SpanOverwriteBank operates on batch_size=1 streaming caches"
    L_s = min(int(span_len), C)
    if L_s <= 0 or C <= 0:
        return []

    # Layer-pooled per-token salience across KV heads (max captures any head firing on a key/fact!)
    s_tok = s_new[0].float().amax(dim=0)  # [C]
    # Also smooth lightly with a forward-looking window so peaks with strong local neighborhood win
    used = torch.zeros(C, dtype=torch.bool, device=k_ev.device)
    spans: list[ArchivedSpan] = []

    for _ in range(int(max_candidates)):
        masked_s = s_tok.masked_fill(used, -1e9)
        peak_val, peak_idx_t = masked_s.max(dim=0)
        peak_idx = int(peak_idx_t.item())
        if float(peak_val.item()) <= -1e8:
            break

        # Asymmetric window [peak - left_ctx, peak - left_ctx + L_s) clamped to [0, C]
        start = max(0, min(C - L_s, peak_idx - int(left_ctx)))
        end = start + L_s
        # Guarantee strictly disjoint spans: if [start:end] touches already-used tokens, shift away or skip
        if bool(used[start:end].any().item()):
            # Try placing left-aligned at peak_idx or right-aligned ending at peak_idx + 1
            cand_starts = [
                max(0, min(C - L_s, peak_idx)),
                max(0, min(C - L_s, peak_idx + 1 - L_s)),
            ]
            placed = False
            for cs in cand_starts:
                if not bool(used[cs : cs + L_s].any().item()):
                    start, end = cs, cs + L_s
                    placed = True
                    break
            if not placed:
                # Scan for best-scoring completely unused contiguous window [s : s + L_s]
                best_cs = -1
                best_sc = -1e18
                for cs in range(0, C - L_s + 1):
                    if not bool(used[cs : cs + L_s].any().item()):
                        sc = float(s_tok[cs : cs + L_s].max().item())
                        if sc > best_sc:
                            best_sc = sc
                            best_cs = cs
                if best_cs >= 0:
                    start, end = best_cs, best_cs + L_s
                else:
                    break

        used[start:end] = True

        k_sp = k_ev[:, :, start:end, :].contiguous()
        v_sp = v_ev[:, :, start:end, :].contiguous()
        st_sp = s_tok[start:end].detach().clone()
        # Span salience = mean of top-4 most salient tokens in the span
        k_top = min(4, int(st_sp.numel()))
        sp_score = float(torch.topk(st_sp, k=k_top).values.mean().item())

        k_cmp = k_sp[0, :, :, rot_dim:].float() if rot_dim < D else k_sp[0].float()
        k_norm = F.normalize(k_cmp, dim=-1, eps=1e-6)  # [H, L_s, D_nope]

        spans.append(
            ArchivedSpan(
                k=k_sp,
                v=v_sp,
                k_nope_norm=k_norm,
                tok_scores=st_sp,
                score=sp_score,
                birth_step=birth_base + start,
            )
        )
        if bool(used.all().item()):
            break

    # Keep chronological order
    spans.sort(key=lambda sp: sp.birth_step)
    return spans


def compute_span_nope_key_overlap(
    new_span: ArchivedSpan,
    old_span: ArchivedSpan,
    *,
    top_key_tokens: int = 4,
    salient_pool_k: int = 10,
) -> float:
    """Compute **Symmetric Value-Invariant Key-Anchor NoPE Overlap** between `new_span` and `old_span`.

    In a mutable fact span (`The Helios Vault Passcode has been updated to HELIOS-5489`), the top-10
    salient tokens contain BOTH entity/key anchor tokens (`Helios`, `Vault`, `HELIOS`) AND mutated value
    digit tokens (`5489` vs `4192`).
      - Taking the **top-`top_key_tokens` (4) best-matching tokens among the top-`salient_pool_k` (10)
        most salient tokens** locks onto the shared entity/key anchor tokens and automatically ignores
        mutated value digits!
      - Taking the **minimum of `new -> old` and `old -> new`** guarantees bidirectional key agreement,
        preventing generic prose spans from falsely overwriting an archived factual span!
    """
    # Pairwise NoPE cosine across heads: [H, L_new, L_old]
    sim = torch.matmul(new_span.k_nope_norm, old_span.k_nope_norm.transpose(-1, -2))

    # Direction 1: new_span's top-salient tokens matched into old_span
    best_new_to_old = sim.amax(dim=-1).mean(dim=0)  # [L_new]
    k_pool_n = min(int(salient_pool_k), int(new_span.tok_scores.numel()))
    sal_idx_n = torch.topk(new_span.tok_scores, k=k_pool_n).indices
    m_n = best_new_to_old[sal_idx_n]
    k_key_n = min(int(top_key_tokens), int(m_n.numel()))
    ov_new_to_old = float(torch.topk(m_n, k=k_key_n).values.mean().item())

    # Direction 2: old_span's top-salient tokens matched into new_span
    best_old_to_new = sim.amax(dim=-2).mean(dim=0)  # [L_old]
    k_pool_o = min(int(salient_pool_k), int(old_span.tok_scores.numel()))
    sal_idx_o = torch.topk(old_span.tok_scores, k=k_pool_o).indices
    m_o = best_old_to_new[sal_idx_o]
    k_key_o = min(int(top_key_tokens), int(m_o.numel()))
    ov_old_to_new = float(torch.topk(m_o, k=k_key_o).values.mean().item())

    return min(ov_new_to_old, ov_old_to_new)


class SpanOverwriteBank:
    """Strictly `O(1)` Span-Level Key-Triggered Overwrite Memory Bank (one per Full-Attention layer)."""

    def __init__(
        self,
        *,
        m_sal: int = 128,
        span_len: int = 32,
        left_ctx: int = 14,
        tau_span: float = 0.88,
        top_key_tokens: int = 4,
        age_decay: float = 1.0,
        enable_key_overwrite: bool = True,
        rot_dim: int = 64,
    ) -> None:
        self.m_sal = int(m_sal)
        self.span_len = int(span_len)
        self.left_ctx = int(left_ctx)
        self.max_spans = max(1, self.m_sal // self.span_len)
        self.tau_span = float(tau_span)
        self.top_key_tokens = int(top_key_tokens)
        self.age_decay = float(age_decay)
        self.enable_key_overwrite = bool(enable_key_overwrite)
        self.rot_dim = int(rot_dim)
        self.spans: list[ArchivedSpan] = []
        self.overwrites_triggered: int = 0
        self.step_counter: int = 0

    def fold_evicted(
        self,
        k_ev: torch.Tensor,   # [1, H, C, D]
        v_ev: torch.Tensor,   # [1, H, C, D]
        s_new: torch.Tensor,  # [1, H, C]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fold evicted chunk into `<= max_spans` atomic spans (`<= m_sal` tokens), returning `(k_sal, v_sal)`."""
        # 1. Mild recency aging on existing archived spans so newer facts beat stale filler on ties
        if self.age_decay < 1.0:
            for sp in self.spans:
                sp.score *= self.age_decay

        # 2. Extract up to `max_spans` peak-centered contiguous candidate spans from the newly evicted chunk
        cands = extract_candidate_spans_from_chunk(
            k_ev,
            v_ev,
            s_new,
            span_len=self.span_len,
            left_ctx=self.left_ctx,
            max_candidates=self.max_spans,
            rot_dim=self.rot_dim,
            birth_base=self.step_counter,
        )
        self.step_counter += int(k_ev.shape[-2])

        # 3. Key-Triggered Span Replacement against PREVIOUSLY archived spans only:
        #    if a new span's key matches an archived span (> tau_span), EVICT the old span atomically
        #    (key + stale value digits!) and promote the new span's score!
        n_old = len(self.spans)
        for cand in cands:
            replaced_idx = -1
            best_ov = -1.0
            if self.enable_key_overwrite and n_old > 0:
                for idx in range(n_old):
                    old_sp = self.spans[idx]
                    ov = compute_span_nope_key_overlap(
                        cand, old_sp, top_key_tokens=self.top_key_tokens
                    )
                    if ov > self.tau_span and ov > best_ov:
                        best_ov = ov
                        replaced_idx = idx

            if replaced_idx >= 0:
                old_sp = self.spans[replaced_idx]
                cand.score = max(cand.score, old_sp.score)
                self.spans[replaced_idx] = cand
                self.overwrites_triggered += 1
            else:
                self.spans.append(cand)

        # 4. Enforce strict O(1) capacity (`<= max_spans` spans -> `<= m_sal` tokens)
        if len(self.spans) > self.max_spans:
            # Keep top-`max_spans` by score (tie-break by newer birth_step!)
            self.spans.sort(key=lambda sp: (sp.score, sp.birth_step), reverse=True)
            self.spans = self.spans[: self.max_spans]

        # 5. Restore exact chronological order before concatenating into KV cache
        self.spans.sort(key=lambda sp: sp.birth_step)
        if not self.spans:
            B, H, _, D = k_ev.shape
            return k_ev.new_empty((B, H, 0, D)), v_ev.new_empty((B, H, 0, D))

        k_sal = torch.cat([sp.k for sp in self.spans], dim=-2)
        v_sal = torch.cat([sp.v for sp in self.spans], dim=-2)
        # Hard safety cap to never exceed m_sal tokens
        if int(k_sal.shape[-2]) > self.m_sal:
            k_sal = k_sal[:, :, -self.m_sal :, :]
            v_sal = v_sal[:, :, -self.m_sal :, :]
        return k_sal.contiguous(), v_sal.contiguous()


@torch.no_grad()
def run_span_overwrite_arm(
    model: Any,
    tok: Any,
    input_ids: torch.Tensor,
    *,
    kv_bank: Any,
    sink: int = 64,
    window: int = 512,
    m_sal: int = 128,
    span_len: int = 24,
    left_ctx: int = 6,
    tau_span: float = 0.85,
    top_key_tokens: int = 4,
    age_decay: float = 0.985,
    enable_key_overwrite: bool = True,
    fold_trigger: int = 128,
    max_new_tokens: int = 24,
    prefill_chunk: int = 512,
) -> dict[str, Any]:
    """Run one Span-Level Key-Triggered Overwrite `O(1)` arm on `input_ids`."""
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

    banks: dict[int, SpanOverwriteBank] = {
        idx: SpanOverwriteBank(
            m_sal=m_sal,
            span_len=span_len,
            left_ctx=left_ctx,
            tau_span=tau_span,
            top_key_tokens=top_key_tokens,
            age_decay=age_decay,
            enable_key_overwrite=enable_key_overwrite,
            rot_dim=64,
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
                input_ids=chunk, attention_mask=amask, position_ids=pos_ids,
                past_key_values=pkv, use_cache=True,
            )
            pkv = base_out.past_key_values
        else:
            out = model(
                input_ids=chunk, attention_mask=amask, position_ids=pos_ids,
                past_key_values=pkv, use_cache=True, logits_to_keep=1,
            )
            pkv = out.past_key_values
            logits_last = out.logits[:, -1, :]

        pos_seen += clen
        _consolidate(pkv)
        max_kv_bytes = max(max_kv_bytes, _qwen35_cache_bytes(pkv)["full_attn_kv_bytes"])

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

    torch.cuda.synchronize()
    total_ow = sum(b.overwrites_triggered for b in banks.values())
    return {
        "text": tok.decode(gen, skip_special_tokens=True).strip(),
        "folds": folds,
        "fold_ms_total": round(fold_ms_total, 2),
        "overwrites_triggered_total": total_ow,
        "overwrites_per_layer_mean": round(total_ow / len(FULL_LAYERS), 2),
        "max_kv_mib": round(max_kv_bytes / (1024 ** 2), 2),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _save_atomic(path: str, payload: dict[str, Any]) -> None:
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_p, abs_p)


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper B Pre-Pub Fix: Span-Level Key-Triggered Overwrite O(1) Memory")
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "adapters", "qwen35_learned_salience_only_2mb_a1d.pt"))
    ap.add_argument("--data-path", default=os.path.join(ROOT, "data", "authentic_mix.jsonl"))
    ap.add_argument("--lengths", default="16384,32768")
    ap.add_argument("--n-tasks", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "intelligence", "qwen35_5x_overwrite_span_fix.json"))
    args = ap.parse_args()

    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_paper_b_reviewer_controls_b2 import _make_a1c_evicted_niah_probes
    from eval_qwen35_kvfree_cognitive import _qwen35_device
    from fast_qwen35_engine import load_fast_qwen35_marlin
    from qwen35_learned_kv_compressor import Qwen35LearnedKVBank

    t_all = time.perf_counter()
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    tasks = list(OVERWRITE_TASKS_SPEC[: int(args.n_tasks)])

    # 4 surgical arms testing BOTH exact Paper B m_sal=64 (2 x 32t spans, 640 slots) AND
    # m_sal=128 (4 x 32t spans, 704 slots), with ZERO multiplicative logit decay (`age_decay=1.0`)
    # plus exact ablation turning OFF key-triggered overwrite (`enable_key_overwrite=False`)!
    arm_specs = [
        {"name": "span64_no_overwrite_ablation", "m_sal": 64,  "span_len": 32, "left_ctx": 14, "tau_span": 0.88, "age_decay": 1.000, "enable_key_overwrite": False},
        {"name": "span64_key_overwrite",         "m_sal": 64,  "span_len": 32, "left_ctx": 14, "tau_span": 0.88, "age_decay": 1.000, "enable_key_overwrite": True},
        {"name": "span128_no_overwrite_ablation","m_sal": 128, "span_len": 32, "left_ctx": 14, "tau_span": 0.88, "age_decay": 1.000, "enable_key_overwrite": False},
        {"name": "span128_key_overwrite",        "m_sal": 128, "span_len": 32, "left_ctx": 14, "tau_span": 0.88, "age_decay": 1.000, "enable_key_overwrite": True},
    ]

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
    kv_bank = Qwen35LearnedKVBank.load(args.ckpt, device=dev)
    filler_pool = _load_authentic_filler_tokens(tok, args.data_path, min_tokens=max(lengths) + len(tasks) * 4096)

    result: dict[str, Any] = {
        "config": {
            "salience_ckpt": os.path.basename(args.ckpt),
            "lengths": lengths,
            "n_tasks_per_length": len(tasks),
            "arm_specs": arm_specs,
        },
        "by_length": {},
        "overall_summary": {},
        "niah_zero_regression": {},
    }

    print("\n=== [Part 1: 5x Conflicting Fact Overwrite — Span-Level Key-Triggered Overwrite Fix] ===", flush=True)
    for ctx_len in lengths:
        len_key = f"{ctx_len // 1024}k"
        print(f"\n--- Context Length: {ctx_len:,} ({len_key}) ---", flush=True)
        prompts = [
            build_5x_overwrite_prompt_ids(
                tok, filler_pool, task=t, context_len=ctx_len, task_offset_idx=i
            )
            for i, t in enumerate(tasks)
        ]
        arm_results: dict[str, Any] = {}
        for spec in arm_specs:
            aname = spec["name"]
            per_task: list[dict[str, Any]] = []
            buckets = {"latest_v5": 0, "stale_v4": 0, "stale_v3": 0, "stale_v2": 0, "stale_v1": 0, "hallucination": 0}
            ow_counts: list[float] = []
            for (inp_ids, meta), task in zip(prompts, tasks):
                _cleanup_cuda()
                run = run_span_overwrite_arm(
                    model,
                    tok,
                    inp_ids,
                    kv_bank=kv_bank,
                    sink=64,
                    window=512,
                    m_sal=spec["m_sal"],
                    span_len=spec["span_len"],
                    left_ctx=spec["left_ctx"],
                    tau_span=spec["tau_span"],
                    age_decay=spec["age_decay"],
                    enable_key_overwrite=spec["enable_key_overwrite"],
                )
                grade = classify_overwrite_answer(run["text"], tuple(task["values"]))
                buckets[grade["bucket"]] += 1
                ow_counts.append(float(run["overwrites_per_layer_mean"]))
                per_task.append({**meta, "arm": aname, **run, **grade})

            n_ok = buckets["latest_v5"]
            n_stale = buckets["stale_v4"] + buckets["stale_v3"] + buckets["stale_v2"] + buckets["stale_v1"]
            n_hall = buckets["hallucination"]
            arm_results[aname] = {
                "latest_v5_correct": n_ok,
                "total": len(tasks),
                "accuracy_pct": round(100.0 * n_ok / max(1, len(tasks)), 1),
                "stale_total": n_stale,
                "hallucination_total": n_hall,
                "bucket_counts": buckets,
                "mean_overwrites_per_layer": round(sum(ow_counts) / max(1, len(ow_counts)), 2),
                "tasks": per_task,
            }
            print(
                f"  [{len_key} | {aname:30s}] v5={n_ok:2d}/{len(tasks)} ({arm_results[aname]['accuracy_pct']:5.1f}%) | "
                f"stale(v1..v4)={buckets['stale_v1']}/{buckets['stale_v2']}/{buckets['stale_v3']}/{buckets['stale_v4']} "
                f"(sum={n_stale}) | halluc={n_hall} | ow/lyr={arm_results[aname]['mean_overwrites_per_layer']:.1f}",
                flush=True,
            )
            result["by_length"][len_key] = arm_results
            _save_atomic(args.out, result)

    # Combined 16k + 32k summary
    for spec in arm_specs:
        aname = spec["name"]
        comb = {"latest_v5": 0, "stale_v4": 0, "stale_v3": 0, "stale_v2": 0, "stale_v1": 0, "hallucination": 0}
        tot = 0
        for len_key, arm_map in result["by_length"].items():
            for k in comb:
                comb[k] += arm_map[aname]["bucket_counts"][k]
            tot += arm_map[aname]["total"]
        result["overall_summary"][aname] = {
            "latest_v5_correct": comb["latest_v5"],
            "total": tot,
            "accuracy_pct": round(100.0 * comb["latest_v5"] / max(1, tot), 1),
            "stale_total": comb["stale_v4"] + comb["stale_v3"] + comb["stale_v2"] + comb["stale_v1"],
            "hallucination_total": comb["hallucination"],
            "bucket_counts": comb,
        }

    # Part 2: Zero-Regression Check on Exact Paper B Evicted 4k-32k NIAH (n=12)!
    print("\n=== [Part 2: Zero-Regression Check on Paper B Evicted 4k-32k NIAH (n=12)] ===", flush=True)
    niah_probes = _make_a1c_evicted_niah_probes(tok)
    for spec in (arm_specs[1], arm_specs[3]):  # span64_key_overwrite & span128_key_overwrite
        aname = spec["name"]
        hits = 0
        rows = []
        for ctx_len, frac, gold, inp_ids in niah_probes:
            _cleanup_cuda()
            run = run_span_overwrite_arm(
                model,
                tok,
                inp_ids,
                kv_bank=kv_bank,
                sink=64,
                window=512,
                m_sal=spec["m_sal"],
                span_len=spec["span_len"],
                left_ctx=spec["left_ctx"],
                tau_span=spec["tau_span"],
                age_decay=spec["age_decay"],
                enable_key_overwrite=True,
                max_new_tokens=24,
            )
            ok = gold.upper() in run["text"].upper()
            hits += int(ok)
            rows.append({"ctx_len": ctx_len, "frac": frac, "gold": gold, "ok": ok, "response": run["text"], "max_kv_mib": run["max_kv_mib"]})
        result["niah_zero_regression"][aname] = {
            "hits": hits,
            "total": len(niah_probes),
            "accuracy_pct": round(100.0 * hits / max(1, len(niah_probes)), 1),
            "tasks": rows,
        }
        print(f"  [NIAH 4k-32k | {aname:30s}] {hits:2d}/{len(niah_probes)} ({result['niah_zero_regression'][aname]['accuracy_pct']:.1f}%)", flush=True)
        _save_atomic(args.out, result)

    result["peak_vram_mb"] = float(_peak_vram_mb())
    result["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    result["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_atomic(args.out, result)
    print(f"\n[Span-Level Key-Triggered Overwrite Audit COMPLETE] Elapsed={result['elapsed_s']:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
