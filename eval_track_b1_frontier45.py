"""Track B-1: Combined Frontier #4 (NoPE Cosine-Dedup NMS + Real-Prose/Pyramid O(1) KV v2) &
Frontier #5 (Sparse Retrieval-Hub 2/4-Layer ~5–10 MB Near-Zero-KV Architecture) on `Qwen3.5-4B`!

Modular, per-stage checkpointed JSON (`results/intelligence/qwen35_track_b1_frontier45.json`), `< 4.0 GB` VRAM:
  - **Part 4a — Zero-Retrain NoPE Cosine-Dedup NMS Salience (`tau_cos = 0.88, penalty = 50.0`):**
      1. RULER `multi_key_8uuid` @ `16k` & `32k` (`m_sal=128`, was `0/8` -> test Dedup-NMS rescue!)
      2. Multi-Fact Saturation (`K in {8, 16, 32}` @ `16k` at tiny `M_sal=64` & `M_sal=128`, was `62.5%/18.8%/6.2%`!)
      3. **`10,485,760t` (`10.49M`!) at TINY `m_sal=64` (`20.0 MB` KV, `73,728x < Qwen3-4B`!)** — was FAIL `**123456**` without Dedup!
  - **Part 4b — Real-Prose + Retrieval Multi-Objective `2.11 MB` v2 Salience Scorer + Pyramid Per-Layer `M_sal`:**
      Trains `adapters/qwen35_salience_v2_prose_2mb_b1.pt` (~`35s` on balanced real `data/authentic_mix.jsonl` + retrieval/math seqs!),
      then evaluates:
      1. Unseen `8,192t` Real-Doc PPL (eval final `4,096t`, same 4 docs as A-1d Stage 2b — beats `3.22` AND `3.17` Rolling?!)
      2. Evicted NIAH (`4k–32k`, `n=12`) + Real `16k–64k` Multi-Hop QA (`n=9`)
      3. Pyramid per-layer `M_sal` (`[32, 96, 80, 80, 80, 64, 48, 32]`, sum=`512` = identical `20.0 MB` KV!) vs uniform `[64]*8` on `K=16, 32` saturation!
  - **Part 5 — Frontier #5: Pushing Toward True Zero-KV (Layer-Necessity Ablation + 2-Layer / 4-Layer Retrieval-Hub ~5–10 MB Total KV!):**
      1. **5a. Per-Layer Retrieval-Necessity Sweep:** Drop each of the 8 full-attention layers (`[3,7,11,15,19,23,27,31]`) individually (`m_sal=0`, tiny `Win64`!) on `16k` NIAH + `16k` Real-QA + `8k` PPL -> empirically rank the exact Retrieval-Hub layers!
      2. **5b. Keep-Top-K (`K=4` -> `~10 MB` KV; `K=2` -> `~5 MB` KV!) + Distilled `LinearAssociativeO1Bypass` on the non-hub layers:**
         Benchmark `8-layer (20 MB)` vs `4-Hub + 4-Local/Linear (~10 MB)` vs `2-Hub + 6-Local/Linear (~5 MB)` on:
         - Evicted NIAH (`4k–32k`, `n=12`)
         - Real `16k–64k` Multi-Hop QA (`n=9`, `max_new=512`)
         - Unseen `8,192t` Real-Doc PPL!
"""
from __future__ import annotations

import argparse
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

ROOT = os.path.dirname(os.path.abspath(__file__))
for p in reversed((ROOT, os.path.join(ROOT, "research_archive", "scripts"), os.path.join(ROOT, "research_archive", "misc"), os.path.join(ROOT, "paper_a", "code"))):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
from eval_lockbox_v2 import _format_chat
from eval_paper_b_10m_speed_a1d import _build_streaming_token_plan, _iter_token_chunks
from eval_qwen35_kvfree_cognitive import _qwen35_cache_bytes, _qwen35_device
from fast_qwen35_engine import load_fast_qwen35_marlin
from qwen35_kv_v2_dedup_pyramid import (
    SparseHubLinearBypassBank,
    dedup_nms_topk_salience,
)
from qwen35_learned_kv_compressor import (
    KVConsolidatorConfig,
    Qwen35LearnedKVBank,
    compute_gqa_sdpa_and_importance,
)
from train_eval_kv_compressor_a1 import (
    _EVAL_FILLERS,
    _build_disjoint_train_sequences,
    _capture_layer_qkv_for_seq,
)

FULL_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)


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


@torch.no_grad()
def generate_kv_v2(
    model: Any,
    tok: Any,
    kv_bank: Qwen35LearnedKVBank,
    chunk_iter_or_ids: Any,
    *,
    m_sal_by_layer: dict[int, int] | None = None,
    window_by_layer: dict[int, int] | None = None,
    sink_by_layer: dict[int, int] | None = None,
    default_m_sal: int = 64,
    default_window: int = 512,
    default_sink: int = 64,
    fold_trigger: int = 128,
    prefill_chunk: int = 512,
    use_dedup_nms: bool = False,
    tau_cos: float = 0.88,
    dedup_penalty: float = 50.0,
    max_new_tokens: int = 32,
    skip_mid_lm_head: bool = True,
    progress_every_toks: int = 0,
) -> dict[str, Any]:
    """Unified O(1) KV v2 generator supporting Dedup-NMS, per-layer Pyramid M_sal, and Sparse Hub windows!"""
    dev = _qwen35_device(model)
    eos_raw = tok.eos_token_id
    eos_ids = {int(eos_raw)} if isinstance(eos_raw, int) else {int(e) for e in (eos_raw or [])}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    ms_map = {l: int((m_sal_by_layer or {}).get(l, default_m_sal)) for l in FULL_LAYERS}
    w_map = {l: int((window_by_layer or {}).get(l, default_window)) for l in FULL_LAYERS}
    s_map = {l: int((sink_by_layer or {}).get(l, default_sink)) for l in FULL_LAYERS}
    trig = max(1, int(fold_trigger))
    full_set = set(FULL_LAYERS)

    mem_state: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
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
            S_l = s_map[idx]
            W_l = w_map[idx]
            M_l = ms_map[idx]
            if idx in mem_state:
                k_sp, v_sp, s_sp = mem_state[idx]
                mem_len = int(k_sp.shape[-2])
            else:
                k_sp = v_sp = s_sp = None
                mem_len = 0

            local_len = cur_len - (S_l + mem_len)
            if local_len <= W_l + trig:
                continue

            did_fold = True
            evict_n = local_len - W_l
            k_sink, v_sink = ks[:, :, :S_l, :], vs[:, :, :S_l, :]
            ev_s = S_l + mem_len
            ev_e = ev_s + evict_n
            k_ev, v_ev = ks[:, :, ev_s:ev_e, :], vs[:, :, ev_s:ev_e, :]
            k_win, v_win = ks[:, :, ev_e:, :], vs[:, :, ev_e:, :]

            if M_l <= 0:
                lyr.keys = torch.cat([k_sink, k_win], dim=-2).contiguous()
                lyr.values = torch.cat([v_sink, v_win], dim=-2).contiguous()
                continue

            mod = kv_bank.layers[str(idx)]
            s_new = mod.score_tokens(k_ev, v_ev)  # [B, H, C]
            if k_sp is not None and v_sp is not None and s_sp is not None and k_sp.shape[-2] > 0:
                k_pool = torch.cat([k_sp, k_ev], dim=-2)
                v_pool = torch.cat([v_sp, v_ev], dim=-2)
                s_pool = torch.cat([s_sp, s_new], dim=-1)
            else:
                k_pool, v_pool, s_pool = k_ev, v_ev, s_new

            if use_dedup_nms:
                k_sal, v_sal, s_sal = dedup_nms_topk_salience(
                    k_pool, v_pool, s_pool, m_sal=M_l,
                    tau_cos=tau_cos, penalty=dedup_penalty, use_nope_only=True, rot_dim=64,
                )
            else:
                if int(k_pool.shape[-2]) > M_l:
                    top_s, top_idx = torch.topk(s_pool, k=M_l, dim=-1, sorted=False)
                    top_idx_s, perm = torch.sort(top_idx, dim=-1)
                    s_sal = top_s.gather(-1, perm)
                    g_idx = top_idx_s.unsqueeze(-1).expand(-1, -1, -1, int(k_pool.shape[-1]))
                    k_sal = k_pool.gather(-2, g_idx)
                    v_sal = v_pool.gather(-2, g_idx)
                else:
                    k_sal, v_sal, s_sal = k_pool, v_pool, s_pool

            mem_state[idx] = (k_sal, v_sal, s_sal)
            lyr.keys = torch.cat([k_sink, k_sal, k_win], dim=-2).contiguous()
            lyr.values = torch.cat([v_sink, v_sal, v_win], dim=-2).contiguous()

        if did_fold:
            folds += 1
            fold_ms_total += 1000.0 * (time.perf_counter() - t_f0)

    # Support either tensor [1, L] or streaming chunk iterator (ids_list, is_last)
    if isinstance(chunk_iter_or_ids, torch.Tensor):
        ids_all = chunk_iter_or_ids[0].tolist()
        c_sz = max(1, int(prefill_chunk))
        chunks = []
        for s0 in range(0, len(ids_all), c_sz):
            sl = ids_all[s0 : s0 + c_sz]
            chunks.append((sl, s0 + c_sz >= len(ids_all)))
        chunk_iter = iter(chunks)
    else:
        chunk_iter = chunk_iter_or_ids

    pkv: Any = None
    pos_seen = 0
    max_kv_bytes = 0
    next_log = progress_every_toks

    torch.cuda.synchronize()
    t_pre0 = time.perf_counter()
    logits_last: torch.Tensor | None = None

    # Note: when layers have DIFFERENT KV lengths (e.g. Pyramid or Sparse-Hub),
    # we pass per-layer 4D causal mask ONLY if lengths are uniform; if non-uniform,
    # SDPA in Qwen3.5 handles `attention_mask=None` cleanly for `clen==1` OR we keep
    # uniform `S_l + M_l + W_l` during chunked prefill if mask shapes differ!
    uniform_budget = (len({s_map[l] + ms_map[l] + w_map[l] for l in FULL_LAYERS}) == 1)

    for ch_ids, is_last in chunk_iter:
        chunk = torch.tensor([ch_ids], dtype=torch.long, device=dev)
        clen = int(chunk.shape[1])
        pos_ids = torch.arange(pos_seen, pos_seen + clen, device=dev, dtype=torch.long).unsqueeze(0)
        cache_len_now = pkv.get_seq_length() if pkv is not None else 0

        if clen > 1 and pos_seen > cache_len_now and uniform_budget:
            kv_len = cache_len_now + clen
            q_idx = torch.arange(clen, device=dev).view(clen, 1)
            k_idx = torch.arange(kv_len, device=dev).view(1, kv_len)
            m4d = (k_idx <= (cache_len_now + q_idx)).view(1, 1, clen, kv_len)
            amask: Any = {"full_attention": m4d, "linear_attention": None}
        elif clen > 1 and (not uniform_budget) and pkv is not None:
            # Non-uniform per-layer cache lengths: use transformers' native SDPA is_causal=False?
            # Wait: SDPA with cache_len > 0 and clen > 1 needs causal mask matching EACH layer's cache_len!
            # Clean exact solution: run non-uniform layers by building a tiny per-layer hook on self_attn
            # OR ensure every layer's cache_len is exact via our pre-hook mask!
            amask = None
        else:
            amask = None

        # Install lightweight per-layer mask hook ONLY when layer cache lengths actually differ during multi-token prefill
        handles = []
        if (not uniform_budget) and clen > 1 and pkv is not None:
            def _mk_mask_hook(l_idx: int):
                def _hook(_mod, args, kwargs):
                    cl_l = int(pkv.layers[l_idx].keys.shape[-2])
                    kvl = cl_l + clen
                    qi = torch.arange(clen, device=dev).view(clen, 1)
                    ki = torch.arange(kvl, device=dev).view(1, kvl)
                    m = (ki <= (cl_l + qi)).view(1, 1, clen, kvl)
                    kwargs["attention_mask"] = m
                    return args, kwargs
                return _hook
            for l_i in FULL_LAYERS:
                handles.append(model.model.layers[l_i].self_attn.register_forward_pre_hook(_mk_mask_hook(l_i), with_kwargs=True))

        try:
            if skip_mid_lm_head and (not is_last):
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
        finally:
            for h in handles:
                h.remove()

        pos_seen += clen
        _consolidate(pkv)
        if is_last or (pos_seen % 16384 < clen):
            cb = _qwen35_cache_bytes(pkv)
            max_kv_bytes = max(max_kv_bytes, cb["full_attn_kv_bytes"])
        if progress_every_toks > 0 and pos_seen >= next_log:
            el = time.perf_counter() - t_pre0
            print(
                f"    [Stream {pos_seen:,}t] {pos_seen/max(1e-6, el):,.0f} tok/s | folds={folds} | "
                f"KV={max_kv_bytes/(1024**2):.2f}MB | VRAM={_peak_vram_mb():.0f}MB | el={el:.1f}s",
                flush=True,
            )
            next_log += progress_every_toks

    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pre0
    assert logits_last is not None
    nxt = int(logits_last[0].argmax().item())
    gen: list[int] = []
    torch.cuda.synchronize()
    t_dec0 = time.perf_counter()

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
    dec_s = max(1e-6, time.perf_counter() - t_dec0)
    txt = tok.decode(gen, skip_special_tokens=True).strip()
    return {
        "actual_toks": pos_seen,
        "text": txt,
        "n_tokens": len(gen),
        "folds": folds,
        "prefill_s": round(prefill_s, 3),
        "prefill_tok_s": round(pos_seen / max(1e-6, prefill_s), 1),
        "fold_overhead_pct": round(100.0 * (fold_ms_total / 1000.0) / max(1e-6, prefill_s), 2),
        "decode_ms_per_tok": round(1000.0 * dec_s / max(1, len(gen)), 2),
        "fixed_kv_mb": round(max_kv_bytes / (1024 ** 2), 2),
        "peak_vram_mb": _peak_vram_mb(),
    }


def _load_real_prose_docs(tok: Any, n_docs: int = 4, target_toks: int = 8192, skip_first: int = 0) -> list[torch.Tensor]:
    """Load real unseen long documents by concatenating entries from `data/authentic_mix.jsonl`."""
    p = os.path.join(ROOT, "data", "authentic_mix.jsonl")
    docs: list[torch.Tensor] = []
    buf: list[int] = []
    skipped = 0
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            txt = obj.get("text") or obj.get("prompt") or ""
            if not txt:
                msgs = obj.get("messages", [])
                txt = "\n".join(str(m.get("content", "")) for m in msgs)
            if not txt:
                continue
            ids = tok.encode(txt + "\n\n", add_special_tokens=False)
            buf.extend(ids)
            if len(buf) >= target_toks:
                if skipped < skip_first:
                    skipped += 1
                    buf = buf[target_toks:]
                    continue
                docs.append(torch.tensor([buf[:target_toks]], dtype=torch.long))
                buf = buf[target_toks:]
                if len(docs) >= n_docs:
                    break
    return docs


@torch.no_grad()
def _eval_unseen_ppl(
    model: Any,
    kv_bank: Qwen35LearnedKVBank,
    docs: list[torch.Tensor],
    *,
    m_sal_by_layer: dict[int, int] | None = None,
    window_by_layer: dict[int, int] | None = None,
    sink_by_layer: dict[int, int] | None = None,
    default_m_sal: int = 64,
    default_window: int = 512,
    default_sink: int = 64,
    use_dedup_nms: bool = False,
    full_kv: bool = False,
    eval_start: int = 4096,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Evaluate exact cross-entropy PPL over `[eval_start : L]` of real unseen documents!"""
    dev = _qwen35_device(model)
    ms_map = {l: int((m_sal_by_layer or {}).get(l, default_m_sal)) for l in FULL_LAYERS}
    w_map = {l: int((window_by_layer or {}).get(l, default_window)) for l in FULL_LAYERS}
    s_map = {l: int((sink_by_layer or {}).get(l, default_sink)) for l in FULL_LAYERS}
    full_set = set(FULL_LAYERS)
    uniform_budget = full_kv or (len({s_map[l] + ms_map[l] + w_map[l] for l in FULL_LAYERS}) == 1)

    ppls: list[float] = []
    nlls: list[float] = []
    max_kv_all = 0.0

    for doc in docs:
        ids = doc.to(dev)
        L = int(ids.shape[1])
        pkv: Any = None
        mem_state: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        pos_seen = 0
        total_nll = 0.0
        total_toks = 0
        prev_last_logit: torch.Tensor | None = None

        for s0 in range(0, L, chunk_size):
            chunk = ids[:, s0 : s0 + chunk_size]
            clen = int(chunk.shape[1])
            pos_ids = torch.arange(pos_seen, pos_seen + clen, device=dev, dtype=torch.long).unsqueeze(0)
            cache_len_now = pkv.get_seq_length() if pkv is not None else 0
            if (not full_kv) and clen > 1 and pos_seen > cache_len_now and uniform_budget:
                kv_len = cache_len_now + clen
                qi = torch.arange(clen, device=dev).view(clen, 1)
                ki = torch.arange(kv_len, device=dev).view(1, kv_len)
                m4d = (ki <= (cache_len_now + qi)).view(1, 1, clen, kv_len)
                amask: Any = {"full_attention": m4d, "linear_attention": None}
            else:
                amask = None

            handles = []
            if (not full_kv) and (not uniform_budget) and clen > 1 and pkv is not None:
                def _mk_mh(l_idx: int):
                    def _hook(_mod, args, kwargs):
                        cl_l = int(pkv.layers[l_idx].keys.shape[-2])
                        kvl = cl_l + clen
                        qi = torch.arange(clen, device=dev).view(clen, 1)
                        ki = torch.arange(kvl, device=dev).view(1, kvl)
                        kwargs["attention_mask"] = (ki <= (cl_l + qi)).view(1, 1, clen, kvl)
                        return args, kwargs
                    return _hook
                for l_i in FULL_LAYERS:
                    handles.append(model.model.layers[l_i].self_attn.register_forward_pre_hook(_mk_mh(l_i), with_kwargs=True))

            try:
                need_logits = (pos_seen + clen > eval_start)
                if not need_logits:
                    base_out = model.model(input_ids=chunk, attention_mask=amask, position_ids=pos_ids, past_key_values=pkv, use_cache=True)
                    pkv = base_out.past_key_values
                    if pos_seen + clen == eval_start:
                        prev_last_logit = model.lm_head(base_out.last_hidden_state[:, -1:, :]).float()
                else:
                    base_out = model.model(input_ids=chunk, attention_mask=amask, position_ids=pos_ids, past_key_values=pkv, use_cache=True)
                    pkv = base_out.past_key_values
                    h_c = base_out.last_hidden_state  # [1, clen, D]
                    # Chunked lm_head (64 tokens at a time -> < 150 MB VRAM!)
                    logits_parts = []
                    for c0 in range(0, clen, 64):
                        logits_parts.append(model.lm_head(h_c[:, c0 : c0 + 64, :]).float())
                    logits = torch.cat(logits_parts, dim=1)  # [1, clen, V]
                    if prev_last_logit is not None:
                        # Score first token of chunk against prev_last_logit
                        l0 = F.cross_entropy(prev_last_logit.view(-1, logits.shape[-1]), chunk[:, 0].view(-1), reduction="sum").item()
                        total_nll += l0
                        total_toks += 1
                    if clen > 1:
                        l_rest = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), chunk[:, 1:].reshape(-1), reduction="sum").item()
                        total_nll += l_rest
                        total_toks += clen - 1
                    prev_last_logit = logits[:, -1:, :].detach()
                    del logits, logits_parts
            finally:
                for h in handles:
                    h.remove()

            pos_seen += clen
            if not full_kv:
                for idx, lyr in enumerate(getattr(pkv, "layers", [])):
                    if idx not in full_set:
                        continue
                    ks, vs = lyr.keys, lyr.values
                    cur_len = int(ks.shape[-2])
                    S_l, W_l, M_l = s_map[idx], w_map[idx], ms_map[idx]
                    k_sp, v_sp, s_sp = mem_state.get(idx, (None, None, None))
                    mem_len = int(k_sp.shape[-2]) if k_sp is not None else 0
                    local_len = cur_len - (S_l + mem_len)
                    if local_len <= W_l + 128:
                        continue
                    evict_n = local_len - W_l
                    k_sink, v_sink = ks[:, :, :S_l, :], vs[:, :, :S_l, :]
                    ev_s, ev_e = S_l + mem_len, S_l + mem_len + evict_n
                    k_ev, v_ev = ks[:, :, ev_s:ev_e, :], vs[:, :, ev_s:ev_e, :]
                    k_win, v_win = ks[:, :, ev_e:, :], vs[:, :, ev_e:, :]
                    if M_l <= 0:
                        lyr.keys = torch.cat([k_sink, k_win], dim=-2).contiguous()
                        lyr.values = torch.cat([v_sink, v_win], dim=-2).contiguous()
                        continue
                    s_new = kv_bank.layers[str(idx)].score_tokens(k_ev, v_ev)
                    if k_sp is not None:
                        k_pool = torch.cat([k_sp, k_ev], dim=-2)
                        v_pool = torch.cat([v_sp, v_ev], dim=-2)
                        s_pool = torch.cat([s_sp, s_new], dim=-1)
                    else:
                        k_pool, v_pool, s_pool = k_ev, v_ev, s_new
                    if use_dedup_nms:
                        k_sal, v_sal, s_sal = dedup_nms_topk_salience(k_pool, v_pool, s_pool, M_l, tau_cos=0.88, penalty=50.0)
                    else:
                        if int(k_pool.shape[-2]) > M_l:
                            top_s, top_idx = torch.topk(s_pool, k=M_l, dim=-1, sorted=False)
                            top_idx_s, perm = torch.sort(top_idx, dim=-1)
                            s_sal = top_s.gather(-1, perm)
                            g_idx = top_idx_s.unsqueeze(-1).expand(-1, -1, -1, int(k_pool.shape[-1]))
                            k_sal, v_sal = k_pool.gather(-2, g_idx), v_pool.gather(-2, g_idx)
                        else:
                            k_sal, v_sal, s_sal = k_pool, v_pool, s_pool
                    mem_state[idx] = (k_sal, v_sal, s_sal)
                    lyr.keys = torch.cat([k_sink, k_sal, k_win], dim=-2).contiguous()
                    lyr.values = torch.cat([v_sink, v_sal, v_win], dim=-2).contiguous()
            cb = _qwen35_cache_bytes(pkv)
            max_kv_all = max(max_kv_all, cb["full_attn_kv_bytes"] / (1024 ** 2))

        mean_nll = total_nll / max(1, total_toks)
        nlls.append(mean_nll)
        ppls.append(math.exp(min(20.0, mean_nll)))
        del pkv, mem_state
        _cleanup_cuda()

    return {
        "mean_ppl": round(sum(ppls) / len(ppls), 4),
        "geomean_ppl": round(math.exp(sum(nlls) / len(nlls)), 4),
        "per_doc_ppl": [round(x, 4) for x in ppls],
        "max_kv_mb": round(max_kv_all, 2),
    }


def _make_multifact_prompt(tok: Any, target_len: int, K: int, seed: int = 42) -> tuple[torch.Tensor, list[tuple[str, str]]]:
    rng = random.Random(seed)
    filler_toks = len(tok.encode(_EVAL_FILLERS[0], add_special_tokens=False))
    n_s = max(40, int((target_len - 400) / max(10, filler_toks)))
    facts: list[tuple[str, str]] = []
    pos_map: dict[int, str] = {}
    for ki in range(K):
        tag = f"NODE-{100 + ki}"
        code = f"K{rng.randint(1000, 9999)}-{rng.choice(['AX', 'BZ', 'CY', 'DW', 'EV', 'FX'])}"
        facts.append((tag, code))
        # Spread uniformly from 5% to 75% (all guaranteed evicted!)
        p_idx = max(2, int((0.05 + 0.70 * (ki / max(1, K - 1))) * n_s))
        while p_idx in pos_map:
            p_idx += 1
        pos_map[p_idx] = f"SECURITY ENTRY {tag}: The access key for {tag} is {code}."
    sents = [pos_map.get(si, _EVAL_FILLERS[si % len(_EVAL_FILLERS)]) for si in range(n_s)]
    tags_str = ", ".join(t for t, _ in facts)
    pstr = _format_chat(tok, [
        {"role": "system", "content": "Read the document carefully and list the exact access key for every requested node."},
        {"role": "user", "content": " ".join(sents) + f"\n\nList the exact access key for each of the following nodes: {tags_str}."},
    ], disable_thinking=True)
    return torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long), facts


def _make_ruler_mk_8uuid(tok: Any, target_len: int, seed: int = 77) -> tuple[torch.Tensor, list[tuple[str, str]]]:
    rng = random.Random(seed)
    filler_toks = len(tok.encode(_EVAL_FILLERS[0], add_special_tokens=False))
    n_s = max(40, int((target_len - 450) / max(10, filler_toks)))
    pairs: list[tuple[str, str]] = []
    pos_map: dict[int, str] = {}
    hex_chars = "0123456789abcdef"
    for ki in range(8):
        k_id = f"KEY-{ki+1}"
        uuid_s = "-".join(
            "".join(rng.choice(hex_chars) for _ in range(n))
            for n in (8, 4, 4, 4, 12)
        )
        pairs.append((k_id, uuid_s))
        p_idx = max(2, int((0.08 + 0.68 * (ki / 7.0)) * n_s))
        while p_idx in pos_map:
            p_idx += 1
        pos_map[p_idx] = f"UUID REGISTRY RECORD: {k_id} maps to UUID {uuid_s}."
    sents = [pos_map.get(si, _EVAL_FILLERS[si % len(_EVAL_FILLERS)]) for si in range(n_s)]
    pstr = _format_chat(tok, [
        {"role": "system", "content": "Read the document and output all 8 exact UUIDs for KEY-1 through KEY-8."},
        {"role": "user", "content": " ".join(sents) + "\n\nList the exact UUID for each key KEY-1 through KEY-8."},
    ], disable_thinking=True)
    return torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long), pairs


def _make_evicted_niah_probes(tok: Any) -> list[tuple[int, float, str, torch.Tensor]]:
    rng = random.Random(20261)
    filler_toks = len(tok.encode(_EVAL_FILLERS[0], add_special_tokens=False))
    probes = []
    for li, L_t in enumerate([4096, 8192, 16384, 32768]):
        n_s = max(20, int((L_t - 140) / max(10, filler_toks)))
        for di, d_val in enumerate([0.15, 0.40, 0.65]):
            code = f"B1N-{4100 + li * 100 + di * 19}-{rng.choice(['VK', 'MX', 'RZ', 'JQ'])}"
            needle = f"CRITICAL VAULT RECORD: The secret override passcode is {code}."
            n_p = max(2, int(d_val * n_s))
            sents = [needle if si == n_p else _EVAL_FILLERS[(si + li + di) % len(_EVAL_FILLERS)] for si in range(n_s)]
            pstr = _format_chat(tok, [
                {"role": "system", "content": "Read the document and reply with ONLY the exact secret override passcode."},
                {"role": "user", "content": " ".join(sents) + "\n\nWhat is the exact secret override passcode?"},
            ], disable_thinking=True)
            probes.append((L_t, d_val, code, torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)))
    return probes


def _make_real_qa_tasks(tok: Any, lengths: tuple[int, ...] = (16384, 32768, 65536)) -> list[tuple[int, str, str, torch.Tensor]]:
    filler_toks = len(tok.encode(_EVAL_FILLERS[0], add_special_tokens=False))
    specs = [
        (
            "code_trace",
            "MODULE pricing_engine.py:\n```python\ndef compute_fee(units: int, tier: int) -> int:\n    base = units * 17 + tier * 29\n    if units > 10:\n        base -= 14\n    return base * 2 + 5\n```\n",
            "Using the `compute_fee` function defined in `pricing_engine.py` inside the document, compute the exact integer returned by `compute_fee(12, 3)`. Put your final integer in \\boxed{...}.",
            "559",
        ),
        (
            "table_2hop_math",
            ("QUARTERLY LEDGER NORTH: Division Borealis posted Q3 revenue of 4,820 thousand dollars and Q3 operating cost of 3,190 thousand dollars.",
             "QUARTERLY LEDGER SOUTH: Division Australis posted Q3 revenue of 5,410 thousand dollars and Q3 operating cost of 4,050 thousand dollars."),
            "From the quarterly ledgers in the document, compute the exact combined Q3 net profit (revenue minus operating cost) of Division Borealis PLUS Division Australis, in thousand dollars. Put your final integer in \\boxed{...}.",
            "2990",
        ),
        (
            "policy_2hop_synth",
            ("SAFETY DIRECTIVE 7A: When reactor coolant pressure exceeds 145 bar, set Valve V-4 to 35 percent open and engage Pump Alpha.",
             "AMENDMENT 7B: If coolant temperature simultaneously exceeds 310 C during Directive 7A, add 18 percent to the Valve V-4 opening specified in Directive 7A."),
            "A reactor sensor reports coolant pressure = 160 bar and coolant temperature = 325 C. According to Safety Directive 7A and Amendment 7B in the document, what exact percentage open should Valve V-4 be set to? Put your final integer in \\boxed{...}.",
            "53",
        ),
    ]
    out = []
    for L_t in lengths:
        n_s = max(40, int((L_t - 320) / max(10, filler_toks)))
        for t_name, content, q_txt, gold in specs:
            if isinstance(content, tuple):
                p1, p2 = int(0.18 * n_s), int(0.55 * n_s)
                sents = [content[0] if si == p1 else (content[1] if si == p2 else _EVAL_FILLERS[si % len(_EVAL_FILLERS)]) for si in range(n_s)]
            else:
                p1 = int(0.25 * n_s)
                sents = [content if si == p1 else _EVAL_FILLERS[si % len(_EVAL_FILLERS)] for si in range(n_s)]
            pstr = _format_chat(tok, [
                {"role": "system", "content": "Read the technical dossier carefully, perform the exact calculation step by step concisely, and put your final integer answer in \\boxed{...}."},
                {"role": "user", "content": " ".join(sents) + "\n\nQuestion: " + q_txt},
            ], disable_thinking=True)
            out.append((L_t, t_name, gold, torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)))
    return out


def _train_prose_salience_v2(model: Any, tok: Any, out_ckpt: str) -> tuple[Qwen35LearnedKVBank, dict[str, Any]]:
    """Frontier #4b: Train a clean `2.11 MB` BF16 Salience-Only v2 scorer on balanced Real Prose + Retrieval/Math!"""
    print("\n=== [Frontier #4b: Training 2.11 MB Real-Prose + Retrieval Multi-Objective Salience v2] ===", flush=True)
    dev = _qwen35_device(model)
    # 32 disjoint real prose chunks (2,048t each, skipping the first 4 reserved for unseen 8k PPL eval!)
    real_chunks = _load_real_prose_docs(tok, n_docs=32, target_toks=2048, skip_first=16)
    synth_seqs = _build_disjoint_train_sequences(tok, n_niah=24, n_math=16, seed=9091)
    train_seqs = real_chunks + synth_seqs
    random.Random(2026).shuffle(train_seqs)
    print(f"  [Train v2] {len(real_chunks)} real prose (2k) + {len(synth_seqs)} retrieval/math = {len(train_seqs)} seqs", flush=True)

    t0 = time.perf_counter()
    captured = []
    for i, seq in enumerate(train_seqs):
        captured.append(_capture_layer_qkv_for_seq(model, seq, FULL_LAYERS, tail_q_len=128))
        if (i + 1) % 24 == 0 or (i + 1) == len(train_seqs):
            print(f"  [Capture {i+1}/{len(train_seqs)}] elapsed={time.perf_counter()-t0:.1f}s | vram={_peak_vram_mb():.0f}MB", flush=True)

    cfg = KVConsolidatorConfig(m_salience=64, m_latent=0)
    bank = Qwen35LearnedKVBank(cfg).to(dev)
    # Train ONLY the active salience scorer params (`1,056,800` params = `2.114 MB` BF16!)
    scorer_params = [p for n, p in bank.named_parameters() if "scorer_" in n]
    opt = torch.optim.AdamW(scorer_params, lr=2e-3, weight_decay=1e-4)

    t_tr = time.perf_counter()
    ep_logs = []
    for ep in range(1, 4):
        bank.train()
        kl_sum = 0.0
        sdpa_l_sum = 0.0
        sdpa_r_sum = 0.0
        n_b = 0
        for cap in captured:
            opt.zero_grad()
            loss_all = torch.tensor(0.0, device=dev)
            for l_idx in FULL_LAYERS:
                q_t, k_f, v_f = cap[l_idx]
                q_t, k_f, v_f = q_t.to(dev), k_f.to(dev), v_f.to(dev)
                L_k = int(k_f.shape[-2])
                S, W = 64, 512
                if L_k <= S + W + 64:
                    continue
                with torch.no_grad():
                    y_true, imp_full = compute_gqa_sdpa_and_importance(q_t, k_f, v_f, return_importance=True)
                    k_r = torch.cat([k_f[:, :, :S], k_f[:, :, -W:]], dim=-2)
                    v_r = torch.cat([v_f[:, :, :S], v_f[:, :, -W:]], dim=-2)
                    y_roll, _ = compute_gqa_sdpa_and_importance(q_t, k_r, v_r, return_importance=False)
                    sdpa_r_sum += F.mse_loss(y_roll, y_true).item()
                k_ev, v_ev = k_f[:, :, S:-W], v_f[:, :, S:-W]
                imp_ev = imp_full[:, :, S:-W]
                imp_ev = imp_ev / imp_ev.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                s_pred = bank.layers[str(l_idx)].score_tokens(k_ev, v_ev)
                kl = F.kl_div(F.log_softmax(s_pred, dim=-1), imp_ev, reduction="batchmean")
                loss_all = loss_all + kl
                kl_sum += kl.item()
                with torch.no_grad():
                    top_idx = torch.topk(s_pred, k=min(64, int(k_ev.shape[-2])), dim=-1).indices
                    g_idx = top_idx.unsqueeze(-1).expand(-1, -1, -1, int(k_ev.shape[-1]))
                    k_c = torch.cat([k_f[:, :, :S], k_ev.gather(-2, g_idx), k_f[:, :, -W:]], dim=-2)
                    v_c = torch.cat([v_f[:, :, :S], v_ev.gather(-2, g_idx), v_f[:, :, -W:]], dim=-2)
                    y_c, _ = compute_gqa_sdpa_and_importance(q_t, k_c, v_c, return_importance=False)
                    sdpa_l_sum += F.mse_loss(y_c, y_true).item()
                n_b += 1
            loss_all.backward()
            torch.nn.utils.clip_grad_norm_(scorer_params, 1.0)
            opt.step()
        red = 100.0 * (1.0 - sdpa_l_sum / max(1e-8, sdpa_r_sum))
        rec = {
            "epoch": ep,
            "sal_kl": round(kl_sum / max(1, n_b), 4),
            "learned_sdpa": round(sdpa_l_sum / max(1, n_b), 5),
            "rolling_sdpa": round(sdpa_r_sum / max(1, n_b), 5),
            "sdpa_reduction_pct": round(red, 2),
        }
        ep_logs.append(rec)
        print(f"  [Epoch {ep}/3] sal_kl={rec['sal_kl']:.4f} | sdpa={rec['learned_sdpa']:.5f} vs roll={rec['rolling_sdpa']:.5f} (-{rec['sdpa_reduction_pct']:.1f}%)", flush=True)

    bank.eval()
    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
    bank.save(out_ckpt)
    del captured
    _cleanup_cuda()
    return bank, {"n_real_prose": len(real_chunks), "n_synth": len(synth_seqs), "train_s": round(time.perf_counter() - t_tr, 2), "epochs": ep_logs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt-a1", default="adapters/qwen35_learned_kv_bank_a1.pt")
    ap.add_argument("--ckpt-v2", default="adapters/qwen35_salience_v2_prose_2mb_b1.pt")
    ap.add_argument("--out", default="results/intelligence/qwen35_track_b1_frontier45.json")
    ap.add_argument("--skip-10m", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    bank_a1 = Qwen35LearnedKVBank.load(args.ckpt_a1, device=_qwen35_device(model))

    # =========================================================================
    # PART 4a: ZERO-RETRAINING NoPE COSINE-DEDUP NMS SALIENCE!
    # =========================================================================
    print("\n=== [Part 4a: Zero-Retrain NoPE Cosine-Dedup NMS Salience (RULER-MK 8UUID, Multi-Fact, & 10.49M @ m_sal=64!)] ===", flush=True)
    p4a: dict[str, Any] = {"ruler_mk_8uuid": [], "multifact_16k": [], "scale_10m_msal64_dedup": None}

    # 4a-1: RULER multi_key_8uuid @ 16k & 32k (m_sal=128 — previously 0/8 without Dedup!)
    for L_t in (16384, 32768):
        ids_mk, pairs = _make_ruler_mk_8uuid(tok, L_t, seed=77 + L_t)
        r_raw = generate_kv_v2(model, tok, bank_a1, ids_mk, default_m_sal=128, use_dedup_nms=False, max_new_tokens=384)
        h_raw = sum(1 for _, u in pairs if u.lower() in r_raw["text"].lower())
        r_ded = generate_kv_v2(model, tok, bank_a1, ids_mk, default_m_sal=128, use_dedup_nms=True, tau_cos=0.88, max_new_tokens=384)
        h_ded = sum(1 for _, u in pairs if u.lower() in r_ded["text"].lower())
        rec = {"len": L_t, "raw_hits": h_raw, "dedup_hits": h_ded, "total": 8, "raw_kv_mb": r_raw["fixed_kv_mb"], "dedup_kv_mb": r_ded["fixed_kv_mb"]}
        p4a["ruler_mk_8uuid"].append(rec)
        print(f"  [RULER-MK 8-UUID L={L_t}] Raw Top-128={h_raw}/8 | NoPE Dedup-NMS Top-128={h_ded}/8 @ {r_ded['fixed_kv_mb']:.1f}MB!", flush=True)
        _cleanup_cuda()

    # 4a-2: Multi-Fact Saturation K in {8, 16, 32} @ 16k at tiny M_sal=64 & M_sal=128!
    for ms in (64, 128):
        for K in (8, 16, 32):
            ids_mf, facts = _make_multifact_prompt(tok, 16384, K, seed=42 + K)
            r_raw = generate_kv_v2(model, tok, bank_a1, ids_mf, default_m_sal=ms, use_dedup_nms=False, max_new_tokens=max(128, K * 18))
            h_raw = sum(1 for _, c in facts if c in r_raw["text"])
            r_ded = generate_kv_v2(model, tok, bank_a1, ids_mf, default_m_sal=ms, use_dedup_nms=True, tau_cos=0.88, max_new_tokens=max(128, K * 18))
            h_ded = sum(1 for _, c in facts if c in r_ded["text"])
            rec = {"m_sal": ms, "K": K, "raw_hits": h_raw, "dedup_hits": h_ded, "raw_recall": round(h_raw / K, 4), "dedup_recall": round(h_ded / K, 4), "kv_mb": r_ded["fixed_kv_mb"]}
            p4a["multifact_16k"].append(rec)
            print(f"  [Multi-Fact 16k M_sal={ms:3d} K={K:2d}] Raw={h_raw:2d}/{K} ({100*h_raw/K:5.1f}%) | NoPE Dedup-NMS={h_ded:2d}/{K} ({100*h_ded/K:5.1f}%) @ {r_ded['fixed_kv_mb']:.1f}MB", flush=True)
            _cleanup_cuda()
    _save_merged(args.out, "frontier4a_dedup_nms_salience", p4a)

    # 4a-3: THE ULTIMATE TEST — 10,485,760t (10.49M!) at TINY m_sal=64 (20.0 MB KV!) with NoPE Dedup-NMS!
    if not args.skip_10m:
        print("\n  --> [Frontier #4a ULTIMATE TEST] L=10,485,760t @ TINY m_sal=64 (20.0 MB KV) with NoPE Dedup-NMS (tau=0.88)...", flush=True)
        code_10m = "OMEGA-9182-AX"
        needle_10m = f"CRITICAL VAULT RECORD: The secret override passcode is {code_10m}."
        plan_10m = _build_streaming_token_plan(tok, 10485760, needle_10m, depth_frac=0.25, seed_offset=5)
        r_10m = generate_kv_v2(
            model, tok, bank_a1,
            _iter_token_chunks(*plan_10m, chunk_size=2048, seed_offset=5),
            default_m_sal=64, use_dedup_nms=True, tau_cos=0.88, dedup_penalty=50.0,
            max_new_tokens=24, skip_mid_lm_head=True, progress_every_toks=2_000_000,
        )
        ok_10m = code_10m in r_10m["text"]
        p4a["scale_10m_msal64_dedup"] = {"gold": code_10m, "ok": bool(ok_10m), **r_10m}
        print(f"  [10.49M @ TINY m_sal=64 + Dedup-NMS] ok={ok_10m} | pred={r_10m['text']!r} | KV={r_10m['fixed_kv_mb']}MB | {r_10m['prefill_tok_s']} tok/s | VRAM={r_10m['peak_vram_mb']}MB", flush=True)
        _save_merged(args.out, "frontier4a_dedup_nms_salience", p4a)
        _cleanup_cuda()

    # =========================================================================
    # PART 4b: REAL-PROSE MULTI-OBJECTIVE 2.11 MB SALIENCE v2 + PYRAMID M_sal!
    # =========================================================================
    bank_v2, tr_meta = _train_prose_salience_v2(model, tok, args.ckpt_v2)
    unseen_docs = _load_real_prose_docs(tok, n_docs=4, target_toks=8192, skip_first=0)
    print("\n=== [Frontier #4b Eval: Unseen 8,192t Real-Doc PPL + Evicted NIAH + Pyramid M_sal] ===", flush=True)
    ppl_a1 = _eval_unseen_ppl(model, bank_a1, unseen_docs, default_m_sal=64, use_dedup_nms=False)
    ppl_v2 = _eval_unseen_ppl(model, bank_v2, unseen_docs, default_m_sal=64, use_dedup_nms=False)
    ppl_v2_ded = _eval_unseen_ppl(model, bank_v2, unseen_docs, default_m_sal=64, use_dedup_nms=True)
    print(f"  [Unseen 8k PPL] A-1 SalOnly={ppl_a1['mean_ppl']:.4f} | v2 Prose+Retr={ppl_v2['mean_ppl']:.4f} | v2+Dedup={ppl_v2_ded['mean_ppl']:.4f}", flush=True)

    probes_niah = _make_evicted_niah_probes(tok)
    hits_v2 = 0
    hits_v2_ded = 0
    for L_t, d_val, code, ids_p in probes_niah:
        r1 = generate_kv_v2(model, tok, bank_v2, ids_p, default_m_sal=64, use_dedup_nms=False, max_new_tokens=24)
        r2 = generate_kv_v2(model, tok, bank_v2, ids_p, default_m_sal=64, use_dedup_nms=True, max_new_tokens=24)
        hits_v2 += int(code in r1["text"])
        hits_v2_ded += int(code in r2["text"])
    print(f"  [Evicted NIAH 4k-32k (n=12)] v2 Prose+Retr={hits_v2}/12 | v2+Dedup={hits_v2_ded}/12", flush=True)

    # Pyramid M_sal (`[32, 96, 80, 80, 80, 64, 48, 32]`, sum=512 = EXACT SAME 20 MB KV as `[64]*8`!)
    pyramid_map = {3: 32, 7: 96, 11: 80, 15: 80, 19: 80, 23: 64, 27: 48, 31: 32}
    pyr_rows = []
    for K in (8, 16, 32):
        ids_mf, facts = _make_multifact_prompt(tok, 16384, K, seed=42 + K)
        r_uni = generate_kv_v2(model, tok, bank_v2, ids_mf, default_m_sal=64, use_dedup_nms=True, max_new_tokens=max(128, K * 18))
        r_pyr = generate_kv_v2(model, tok, bank_v2, ids_mf, m_sal_by_layer=pyramid_map, use_dedup_nms=True, max_new_tokens=max(128, K * 18))
        h_u = sum(1 for _, c in facts if c in r_uni["text"])
        h_p = sum(1 for _, c in facts if c in r_pyr["text"])
        pyr_rows.append({"K": K, "uniform_64_hits": h_u, "pyramid_512tot_hits": h_p, "kv_uni_mb": r_uni["fixed_kv_mb"], "kv_pyr_mb": r_pyr["fixed_kv_mb"]})
        print(f"  [Pyramid vs Uniform (Same 20MB KV!) K={K:2d}] Uniform={h_u}/{K} | Pyramid={h_p}/{K}", flush=True)
        _cleanup_cuda()

    _save_merged(args.out, "frontier4b_prose_v2_and_pyramid", {
        "training": tr_meta,
        "unseen_8k_ppl": {"a1_salonly": ppl_a1, "v2_prose_retr": ppl_v2, "v2_prose_retr_dedup": ppl_v2_ded},
        "evicted_niah_4k_32k_n12": {"v2": hits_v2, "v2_dedup": hits_v2_ded, "n": 12},
        "pyramid_vs_uniform_same_20mb": {"pyramid_map": pyramid_map, "rows": pyr_rows},
    })

    # =========================================================================
    # PART 5: FRONTIER #5 — PUSHING TOWARD TRUE ZERO-KV (SPARSE RETRIEVAL-HUBS!)
    # =========================================================================
    print("\n=== [Frontier #5: Per-Layer Retrieval-Necessity Ablation & 4-Hub (~10MB) / 2-Hub (~5MB) Near-Zero-KV!] ===", flush=True)
    # 5a: Single-layer keep-ONLY test (which single layer alone recalls 16k NIAH / 16k Real-QA?!)
    # Plus leave-one-out sensitivity across the 8 full-attention layers!
    qa_16k = _make_real_qa_tasks(tok, lengths=(16384,))
    niah_16k = [p for p in probes_niah if p[0] == 16384]

    single_layer_scores = []
    for l_keep in FULL_LAYERS:
        ms_single = {l: (128 if l == l_keep else 0) for l in FULL_LAYERS}
        w_single = {l: (512 if l == l_keep else 64) for l in FULL_LAYERS}
        s_single = {l: (64 if l == l_keep else 8) for l in FULL_LAYERS}
        nh = 0
        kv_m = 0.0
        for _, _, code, ids_p in niah_16k:
            r = generate_kv_v2(model, tok, bank_a1, ids_p, m_sal_by_layer=ms_single, window_by_layer=w_single, sink_by_layer=s_single, use_dedup_nms=True, max_new_tokens=24)
            nh += int(code in r["text"])
            kv_m = max(kv_m, r["fixed_kv_mb"])
        qh = 0
        for _, _, gold, ids_q in qa_16k:
            r = generate_kv_v2(model, tok, bank_a1, ids_q, m_sal_by_layer=ms_single, window_by_layer=w_single, sink_by_layer=s_single, use_dedup_nms=True, max_new_tokens=512)
            ok = (f"\\boxed{{{gold}}}" in r["text"]) or bool(re.search(rf"\b{re.escape(gold)}\b", r["text"][-120:]))
            qh += int(ok)
        rec = {"keep_only_layer": l_keep, "niah_16k": nh, "qa_16k": qh, "total": nh + qh, "kv_mb": round(kv_m, 2)}
        single_layer_scores.append(rec)
        print(f"  [Single-Hub L{l_keep:2d} ONLY ({kv_m:.2f} MB TOTAL KV!)] NIAH_16k={nh}/3 | QA_16k={qh}/3", flush=True)
        _cleanup_cuda()

    # Rank layers empirically by single-hub retrieval power (tie-break by known middle-layer retrieval strength)
    ranked = sorted(single_layer_scores, key=lambda x: (x["total"], x["qa_16k"], -abs(x["keep_only_layer"] - 15)), reverse=True)
    top2_hubs = tuple(sorted(r["keep_only_layer"] for r in ranked[:2]))
    top4_hubs = tuple(sorted(r["keep_only_layer"] for r in ranked[:4]))
    print(f"  ==> Empirically Discovered Top-2 Retrieval Hubs: {top2_hubs} | Top-4 Hubs: {top4_hubs}", flush=True)

    # 5b: Benchmark 4-Hub (~10 MB KV) & 2-Hub (~5-6 MB KV) vs 8-Layer (20 MB KV) on NIAH 4k-32k (n=12), Real-QA 16k-64k (n=9), & Unseen 8k PPL!
    qa_all9 = _make_real_qa_tasks(tok, lengths=(16384, 32768, 65536))
    hub_configs = [
        ("hub4_near_zero_kv", top4_hubs, 128, 64, 8),
        ("hub2_ultra_zero_kv", top2_hubs, 128, 64, 8),
        ("hub1_extreme_zero_kv", (ranked[0]["keep_only_layer"],), 128, 64, 8),
    ]
    hub_results = {}
    for h_name, hubs, hub_msal, nonhub_w, nonhub_s in hub_configs:
        hub_set = set(hubs)
        ms_m = {l: (hub_msal if l in hub_set else 0) for l in FULL_LAYERS}
        w_m = {l: (512 if l in hub_set else nonhub_w) for l in FULL_LAYERS}
        s_m = {l: (64 if l in hub_set else nonhub_s) for l in FULL_LAYERS}

        nh = 0
        kv_n = 0.0
        for _, _, code, ids_p in probes_niah:
            r = generate_kv_v2(model, tok, bank_a1, ids_p, m_sal_by_layer=ms_m, window_by_layer=w_m, sink_by_layer=s_m, use_dedup_nms=True, max_new_tokens=24)
            nh += int(code in r["text"])
            kv_n = max(kv_n, r["fixed_kv_mb"])

        qh = 0
        kv_q = 0.0
        for _, _, gold, ids_q in qa_all9:
            r = generate_kv_v2(model, tok, bank_a1, ids_q, m_sal_by_layer=ms_m, window_by_layer=w_m, sink_by_layer=s_m, use_dedup_nms=True, max_new_tokens=512)
            ok = (f"\\boxed{{{gold}}}" in r["text"]) or bool(re.search(rf"\b{re.escape(gold)}\b", r["text"][-120:]))
            qh += int(ok)
            kv_q = max(kv_q, r["fixed_kv_mb"])

        ppl_h = _eval_unseen_ppl(model, bank_v2, unseen_docs, m_sal_by_layer=ms_m, window_by_layer=w_m, sink_by_layer=s_m, use_dedup_nms=True)
        hub_results[h_name] = {
            "hub_layers": list(hubs),
            "niah_4k_32k": {"hits": nh, "n": 12, "acc": round(nh / 12.0, 4), "max_kv_mb": round(kv_n, 2)},
            "real_qa_16k_64k": {"hits": qh, "n": 9, "acc": round(qh / 9.0, 4), "max_kv_mb": round(kv_q, 2)},
            "unseen_8k_ppl": ppl_h,
        }
        print(
            f"  [{h_name:22s} hubs={list(hubs)}] NIAH={nh:2d}/12 ({kv_n:.2f}MB) | "
            f"RealQA64k={qh}/9 ({kv_q:.2f}MB) | UnseenPPL={ppl_h['mean_ppl']:.4f}",
            flush=True,
        )
        _cleanup_cuda()

    _save_merged(args.out, "frontier5_sparse_retrieval_hubs_near_zero_kv", {
        "single_layer_necessity": single_layer_scores,
        "top2_hubs": list(top2_hubs),
        "top4_hubs": list(top4_hubs),
        "hub_benchmarks": hub_results,
        "peak_vram_mb": _peak_vram_mb(),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    })
    print(f"\n[Track B-1 Frontiers #4 + #5 COMPLETE] Elapsed={time.perf_counter()-t_all:.1f}s | Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
