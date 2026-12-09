"""Phase 2 Radical Inference Primitives:
  1. `generate_adaptive_depth`: Dynamic per-token stopping (`T(x) in {1, T}`) with exact
     Pass-0 KV sharing (zero wasted Draft Coda compute on `Coda-Driven Ping-Pong` and works
     on standard `LoopedQwen3` like `BL-Unified-v1` too!).
  2. `retroactive_refine_kv_chunk`: Reverse-Time Retroactive Chunk KV Refinement — runs a
     bidirectional (future-to-past) pass over the most recent thought chunk + verified `[CAS]`
     output and blends the retroactively informed KV states into the live cache so earlier
     thought tokens update their representations using the verified future outcome.

Both primitives preserve exact mathematical boundaries:
  - `generate_adaptive_depth(..., conf_threshold=0.0)`  -> bit-exact `T=1` stock base!
  - `generate_adaptive_depth(..., conf_threshold=1.01)` -> exact full `T=3` model!
  - `retroactive_refine_kv_chunk(..., damping=0.0)`     -> bit-exact causal KV cache!
"""
from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from looped_qwen3 import LoopedDynamicCache, LoopedQwen3, LoopedStaticCache
from pingpong_looped_qwen3 import PingPongLoopedQwen3


def _copy_last_kv_from_main(
    main_cache: DynamicCache,
    target_cache: DynamicCache,
    layer_ids: range,
) -> None:
    """Copy the newest 1-token `(K, V)` slice from `main_cache` into `target_cache` for `layer_ids`.

    Keeps `target_cache` 100% sequence-length aligned with `main_cache` when a token exits early at `T=1`
    with zero matmul overhead (~0.02 ms), so future hard tokens running `T=3` attend to valid RoPE-aligned KVs!
    """
    for lid in layer_ids:
        k_last = main_cache.layers[lid].keys[:, :, -1:, :]
        v_last = main_cache.layers[lid].values[:, :, -1:, :]
        target_cache.update(k_last.clone(), v_last.clone(), lid)


def _sync_static_pass_caches_from_main(
    static_cache: LoopedStaticCache,
    cpos_tensor: torch.LongTensor,
    core_range: range,
    coda_range: range,
    T: int,
    extra_core_indices: tuple[int, ...] = (),
    coda_cache_indices: tuple[int, ...] | None = None,
) -> None:
    """Copy 1-token `(K, V)` at `cpos_tensor` from `main_cache` into `pass_caches` in-place.

    CUDAGraph-safe: uses only static-shape `index_select` + `StaticLayer.update` so all `cumulative_length`
    counters stay 100% in lockstep across `main_cache` and `pass_caches` on `T=1` early-exit tokens!
    """
    main_cache = static_cache.main_cache
    core_p_indices = tuple(range(T - 1)) + tuple(extra_core_indices)
    for p_idx in core_p_indices:
        pcache = static_cache.pass_caches[p_idx]
        for lid in core_range:
            ml = main_cache.layers[lid]
            pl = pcache.layers[lid]
            k_new = ml.keys.index_select(2, cpos_tensor)
            v_new = ml.values.index_select(2, cpos_tensor)
            pl.update(k_new, v_new)
    coda_idxs = (T - 1,) if coda_cache_indices is None else coda_cache_indices
    for c_idx in coda_idxs:
        coda_cache = static_cache.pass_caches[c_idx]
        for lid in coda_range:
            ml = main_cache.layers[lid]
            pl = coda_cache.layers[lid]
            k_new = ml.keys.index_select(2, cpos_tensor)
            v_new = ml.values.index_select(2, cpos_tensor)
            pl.update(k_new, v_new)


def _sync_static_tier3_from_tier2(
    static_cache: LoopedStaticCache,
    cpos_tensor: torch.LongTensor,
    core_range: range,
    coda_range: range,
    src_core_idx: int,
    dst_core_indices: tuple[int, ...],
    src_coda_idx: int,
    dst_coda_idx: int,
) -> None:
    """Copy 1-token `(K, V)` from Tier-2 (`T=3`) caches into Tier-3 (`T=5`) caches when exiting at `T=3`."""
    src_core = static_cache.pass_caches[src_core_idx]
    for d_idx in dst_core_indices:
        dst_core = static_cache.pass_caches[d_idx]
        for lid in core_range:
            sl = src_core.layers[lid]
            dl = dst_core.layers[lid]
            dl.update(sl.keys.index_select(2, cpos_tensor), sl.values.index_select(2, cpos_tensor))
    src_coda = static_cache.pass_caches[src_coda_idx]
    dst_coda = static_cache.pass_caches[dst_coda_idx]
    for lid in coda_range:
        sl = src_coda.layers[lid]
        dl = dst_coda.layers[lid]
        dl.update(sl.keys.index_select(2, cpos_tensor), sl.values.index_select(2, cpos_tensor))


def _kl_draft_vs_deep(draft_logits: torch.Tensor, deep_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute zero-cost forward `KL(p_draft || p_deep)` and argmax-flip indicator on `[1, V]` logits."""
    log_p1 = F.log_softmax(draft_logits.float(), dim=-1)
    log_p2 = F.log_softmax(deep_logits.float(), dim=-1)
    p1 = log_p1.exp()
    kl = (p1 * (log_p1 - log_p2)).sum(dim=-1).clamp(min=0.0)
    flipped = (draft_logits.argmax(dim=-1) != deep_logits.argmax(dim=-1)).to(torch.int32)
    return kl, flipped


def _run_pingpong_pair_cycle(
    model: PingPongLoopedQwen3,
    anchor: torch.Tensor,
    cur_fwd: list[torch.Tensor],
    h_draft_seed: torch.Tensor | None,
    p_rev: int,
    p_fwd: int,
    total_passes: int,
    masks: dict[str, torch.Tensor | None],
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    pos_ids: torch.LongTensor,
    cache: LoopedDynamicCache | LoopedStaticCache,
    rev_cache_idx: int,
    fwd_cache_idx: int,
    cache_position: torch.LongTensor | None = None,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Execute ONE Ping-Pong cycle (`R_{p_rev}` -> `F_{p_fwd}`) continuing from `cur_fwd`.

    Enables 3-tier adaptive depth (`T in {1, 3, 5}`) without recomputing `R_1 -> F_2` when
    escalating a hard pivot token from `T=3` to `T=5`, and seeds `R_3` with the `T=3` revised
    coda hidden state (`h_draft_t3`)!
    """
    n_core = model.cfg.core_end - model.cfg.core_start
    max_slot = model.cfg.max_trained_slot
    is_coda_fb = bool(getattr(model.cfg, "coda_feedback", False) and model.coda_feedback_bridge is not None)

    model._set_core_lora_active(True)
    # 1. Reverse sweep (core_end - 1 -> core_start)
    pi_r = p_rev - 1
    ri_r = max(0, total_passes - 1 - p_rev)
    model._set_core_pass_context(pi_r, ri_r, max_slot)
    pcache_r = cache.pass_caches[rev_cache_idx]

    delta_coda: torch.Tensor | None = None
    if is_coda_fb and h_draft_seed is not None:
        u_fb = model.coda_feedback_bridge(cur_fwd[n_core], h_draft_seed, pi_r, ri_r, max_slot=max_slot)
        delta_coda = u_fb - cur_fwd[n_core]
        u = u_fb
    else:
        u = cur_fwd[n_core]

    rev_states: list[torch.Tensor] = [cur_fwd[i] for i in range(n_core)]
    rev_deltas: list[torch.Tensor] = [torch.zeros_like(cur_fwd[i]) for i in range(n_core)]
    for ci in range(n_core - 1, -1, -1):
        lid = model.cfg.core_start + ci
        h_bot = cur_fwd[ci]
        h_rev = model._run_layer(lid, u, masks, pos_emb, pos_ids, pcache_r, True, cache_position=cache_position)
        u, d_td = model.reverse_mixers[ci](h_bot, u, h_rev - u, pi_r, ri_r, max_slot=max_slot)
        rev_states[ci] = u
        rev_deltas[ci] = d_td

    # 2. Forward synthesis sweep (core_start -> core_end - 1) with U-Net top-down skips
    pi_f = p_fwd - 1
    ri_f = max(0, total_passes - 1 - p_fwd)
    model._set_core_pass_context(pi_f, ri_f, max_slot)
    pcache_f = cache.pass_caches[fwd_cache_idx]

    x = model.workspace_entry(anchor, cur_fwd[n_core], pi_f, ri_f, max_slot=max_slot)
    next_fwd: list[torch.Tensor] = []
    for ci in range(n_core):
        lid = model.cfg.core_start + ci
        x_in = (x + rev_deltas[ci]) if model.cfg.rev_skip_unet else x
        next_fwd.append(x_in)
        h_l = model._run_layer(lid, x_in, masks, pos_emb, pos_ids, pcache_f, True, cache_position=cache_position)
        x = model.cross_mixers[ci](h_l, rev_states[ci], pi_f, ri_f, max_slot=max_slot)
    if delta_coda is not None and model.cfg.rev_skip_unet:
        x = x + delta_coda
    next_fwd.append(x)
    model._set_core_lora_active(False)
    return next_fwd, x


@torch.no_grad()
def create_adaptive_cudagraph_decode_step(
    model: LoopedQwen3,
    static_cache: LoopedStaticCache,
    *,
    num_passes: int = 3,
    loop_cd_omega: float = 0.0,
) -> Any:
    """Build a 3-graph zero-alloc Adaptive-Depth `CUDAGraph` decoder (`T=1` fast + `T=3` pivot).

    Captures 3 tiny CUDA Graphs sharing the same `LoopedStaticCache` and static intermediate buffers:
      1. `graph_draft` (runs on 100% of tokens): Frozen `Prelude + F_0 + Draft Coda` in `main_cache`
         -> computes exact `T=1` draft logits, `top1_prob`, `entropy`, and populates static `g_fwd_states`/`g_h_draft`.
      2. `graph_fast_sync` (runs on EASY tokens, ~75-85%): copies 1-token `(K, V)` from `main_cache`
         into `pass_caches[0..T-1]` (~0.1 ms, zero matmuls!) -> commits `T=1` draft immediately!
      3. `graph_deep` (runs on HARD pivot tokens, ~15-25%): executes Core passes `1..T-1` (`R_1 -> F_2`
         or `F_1 -> F_2`) + `LoopCD-Hidden` + `Final Coda` -> commits refined `T=3` logits!

    Properly isolates & restores `StaticLayer.cumulative_length` across warmup and all 3 captures.
    """
    dev = next(model.causallm.parameters()).device
    if dev.type != "cuda":
        raise RuntimeError("create_adaptive_cudagraph_decode_step requires CUDA device")
    T = int(num_passes)
    if T < 2:
        raise ValueError(f"Adaptive dual-graph requires num_passes >= 2, got {T}")

    is_pingpong = isinstance(model, PingPongLoopedQwen3)
    is_coda_fb = bool(is_pingpong and getattr(model.cfg, "coda_feedback", False))
    core_range = range(model.cfg.core_start, model.cfg.core_end)
    coda_range = range(model.cfg.core_end, model.num_layers)
    n_core = model.cfg.core_end - model.cfg.core_start

    h_dtype = model.qwen_model.embed_tokens.weight.dtype
    H = model.hidden_size
    head_dim = int(getattr(model.config, "head_dim", H // model.config.num_attention_heads))

    g_ids = torch.zeros((1, 1), dtype=torch.long, device=dev)
    g_pos = torch.zeros((1, 1), dtype=torch.long, device=dev)
    scratch_slot = max(0, static_cache.max_cache_len - 1)
    g_cpos = torch.full((1,), scratch_slot, dtype=torch.long, device=dev)

    g_mask = torch.zeros((1, 1, 1, static_cache.max_cache_len), dtype=torch.bool, device=dev)
    g_mask[..., 0] = True
    kv_idx = torch.arange(static_cache.max_cache_len, device=dev, dtype=torch.long).view(1, 1, 1, -1)
    mask_map: dict[str, torch.Tensor | None] = {"full_attention": g_mask, "sliding_attention": g_mask}

    # Shared static intermediate & output buffers (ALL pre-allocated outside graph pools!)
    vocab_size = int(model.causallm.lm_head.out_features)
    g_fwd_states = [torch.zeros((1, 1, H), dtype=h_dtype, device=dev) for _ in range(n_core + 1)]
    g_h_draft = torch.zeros((1, 1, H), dtype=h_dtype, device=dev)
    g_cos = torch.zeros((1, 1, head_dim), dtype=h_dtype, device=dev)
    g_sin = torch.zeros((1, 1, head_dim), dtype=h_dtype, device=dev)

    g_draft_logits = torch.zeros((1, vocab_size), dtype=h_dtype, device=dev)
    g_top1_prob = torch.zeros((1,), dtype=torch.float32, device=dev)
    g_entropy = torch.zeros((1,), dtype=torch.float32, device=dev)
    g_deep_logits = torch.zeros((1, vocab_size), dtype=h_dtype, device=dev)
    g_kl_t1_deep = torch.zeros((1,), dtype=torch.float32, device=dev)
    g_argmax_flip = torch.zeros((1,), dtype=torch.int32, device=dev)

    all_caches = [static_cache.main_cache] + list(static_cache.pass_caches)
    saved_cumlens: list[tuple[Any, torch.Tensor]] = [
        (layer, layer.cumulative_length.clone())
        for c in all_caches
        for layer in getattr(c, "layers", [])
        if getattr(layer, "is_initialized", False) and hasattr(layer, "cumulative_length")
    ]

    def _reset_to_scratch() -> None:
        g_cpos.fill_(scratch_slot)
        for layer, _ in saved_cumlens:
            layer.cumulative_length.fill_(scratch_slot)

    def _run_draft_body() -> None:
        model._set_core_lora_active(False)
        model._set_coda_lora_active(False)
        embeds = model.qwen_model.embed_tokens(g_ids)
        cos, sin = model.qwen_model.rotary_emb(embeds, g_pos)
        g_cos.copy_(cos)
        g_sin.copy_(sin)
        pos_emb = (g_cos, g_sin)

        h = embeds
        for lid in range(0, model.cfg.core_start):
            h = model._run_layer(lid, h, mask_map, pos_emb, g_pos, static_cache.main_cache, True, cache_position=g_cpos)
        g_fwd_states[0].copy_(h)

        for ci, lid in enumerate(core_range):
            h = model._run_layer(lid, h, mask_map, pos_emb, g_pos, static_cache.main_cache, True, cache_position=g_cpos)
            g_fwd_states[ci + 1].copy_(h)

        hc = h
        for lid in coda_range:
            hc = model._run_layer(lid, hc, mask_map, pos_emb, g_pos, static_cache.main_cache, True, cache_position=g_cpos)
        hd = model.qwen_model.norm(hc)
        g_h_draft.copy_(hd)
        dlg = model.causallm.lm_head(hd)[:, -1, :]
        g_draft_logits.copy_(dlg)
        probs = F.softmax(dlg.float(), dim=-1)
        g_top1_prob.copy_(probs.max(dim=-1).values)
        g_entropy.copy_(-(probs * probs.clamp(min=1e-12).log()).sum(dim=-1))

    def _run_fast_sync_body() -> None:
        _sync_static_pass_caches_from_main(static_cache, g_cpos, core_range, coda_range, T)

    def _run_deep_body() -> None:
        pos_emb = (g_cos, g_sin)
        anchor = g_fwd_states[0]
        s0 = g_fwd_states[-1]
        if is_pingpong:
            core_outs = model._run_pingpong_passes(
                anchor=anchor,
                fwd_states=g_fwd_states,
                T=T,
                masks=mask_map,
                pos_emb=pos_emb,
                pos_ids=g_pos,
                past_key_values=static_cache,
                use_cache=True,
                ckpt=False,
                cache_position=g_cpos,
                h_draft=(g_h_draft if is_coda_fb else None),
            )
        else:
            core_outs = [s0]
            m_prev = s0
            max_slot = model.cfg.max_trained_slot
            model._set_core_lora_active(True)
            for p in range(1, T):
                p_idx = p - 1
                rem_idx = T - 1 - p
                model._set_core_pass_context(p_idx, rem_idx, max_slot)
                pcache = static_cache.pass_caches[p - 1]
                x = model.workspace_entry(anchor, m_prev, p_idx, rem_idx, max_slot=max_slot)
                for ci, lid in enumerate(core_range):
                    h_l = model._run_layer(lid, x, mask_map, pos_emb, g_pos, pcache, True, cache_position=g_cpos)
                    x = model.cross_mixers[ci](h_l, m_prev, p_idx, rem_idx, max_slot=max_slot)
                core_outs.append(x)
                m_prev = x
            model._set_core_lora_active(False)

        h_coda_in = model._apply_loopcd_hidden(core_outs, omega=loop_cd_omega)
        coda_cache = static_cache.pass_caches[T - 1]
        flg, _ = model._run_coda_and_head(
            h_coda_in, mask_map, pos_emb, g_pos, coda_cache, True,
            logit_slice=slice(-1, None), ckpt=False, coda_lora_active=True,
            cache_position=g_cpos,
        )
        model._set_coda_lora_active(False)
        assert flg is not None
        dl = flg[:, -1, :]
        g_deep_logits.copy_(dl)
        kl_v, flp_v = _kl_draft_vs_deep(g_draft_logits, dl)
        g_kl_t1_deep.copy_(kl_v)
        g_argmax_flip.copy_(flp_v)

    # Warmup on default stream (matches `looped_qwen3.create_cudagraph_decode_step`), then capture
    # `graph_draft` and `graph_deep` into INDEPENDENT pools (never sharing a pool across conditional
    # branches, which violates PyTorch's sequential graph_pool_handle lifetime contract!).
    # Fast KV sync (`_run_fast_sync_body`) has zero matmuls (~0.15 ms eager) and runs eagerly to
    # avoid a 3rd graph pool completely.
    for _ in range(2):
        _reset_to_scratch()
        _run_draft_body()
        _run_deep_body()
    torch.cuda.synchronize()

    # Capture Graph 1 (Draft T=1) in its own private pool
    _reset_to_scratch()
    torch.cuda.synchronize()
    graph_draft = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_draft):
        _run_draft_body()
    torch.cuda.synchronize()

    # Capture Graph 2 (Deep Recurrent T=3) in its own private pool
    _reset_to_scratch()
    torch.cuda.synchronize()
    graph_deep = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_deep):
        _run_deep_body()
    torch.cuda.synchronize()

    # CRITICAL: Restore exact post-prefill `cumulative_length` (= L0) on ALL layers!
    for layer, sv in saved_cumlens:
        layer.cumulative_length.copy_(sv)

    # CRITICAL: Keep ALL graph-captured external buffers alive for the lifetime of `_replay`!
    # Without this, Python GC frees `g_cos`, `g_sin`, `g_fwd_states`, and `g_h_draft` the instant
    # `create_adaptive_cudagraph_decode_step()` returns, causing PyTorch's caching allocator to
    # overwrite the CUDA Graphs' hard-coded device pointers on step 1!
    _keepalive = (
        g_ids, g_pos, g_cpos, g_mask, kv_idx, mask_map,
        g_fwd_states, g_h_draft, g_cos, g_sin,
        g_draft_logits, g_top1_prob, g_entropy, g_deep_logits,
        g_kl_t1_deep, g_argmax_flip,
        static_cache, saved_cumlens,
    )

    def _replay(
        tok_ids: torch.LongTensor,
        pos_ids: torch.LongTensor,
        cpos_val: int,
        conf_threshold: float,
        entropy_threshold: float | None = None,
    ) -> tuple[torch.Tensor, bool, float, float, float, bool]:
        _ = _keepalive  # Pin all captured GPU buffers in closure
        g_ids.copy_(tok_ids)
        g_pos.copy_(pos_ids)
        g_cpos.fill_(int(cpos_val))
        g_mask.copy_(kv_idx <= int(cpos_val))

        graph_draft.replay()
        p1 = float(g_top1_prob.item())
        ent = float(g_entropy.item())

        want_exit = p1 >= float(conf_threshold)
        if want_exit and entropy_threshold is not None:
            want_exit = want_exit and (ent <= float(entropy_threshold))

        if want_exit:
            _run_fast_sync_body()
            return g_draft_logits, True, p1, ent, 0.0, False

        graph_deep.replay()
        return g_deep_logits, False, p1, ent, float(g_kl_t1_deep.item()), bool(g_argmax_flip.item())

    return _replay


@torch.no_grad()
def create_adaptive_t5_cudagraph_decode_step(
    model: PingPongLoopedQwen3,
    static_cache: LoopedStaticCache,
    *,
    loop_cd_omega: float = 0.0,
) -> Any:
    """Build a 3-Graph Adaptive Upward-Depth `CUDAGraph` decoder (`T(x) in {1, 3, 5}`, `36L / 70L / 104L`).

    Cache slot convention (`static_cache` allocated with `num_passes=7`, i.e., `main_cache` + 6 pass caches):
      - `main_cache`: Prelude + `F_0` + Draft Coda (`T=1`)
      - `pass_caches[0..1]`: Cycle 1 (`R_1`, `F_2`)
      - `pass_caches[2..3]`: Cycle 2 (`R_3`, `F_4`)
      - `pass_caches[4]`: Tier-2 (`T=3`) Coda
      - `pass_caches[5]`: Tier-3 (`T=5`) Final Coda

    Captures 3 independent private-pool CUDA Graphs:
      1. `graph_draft` (100% of tokens): `36L` (`T=1` draft + `p1`, `ent`, `g_h_draft`)
      2. `graph_mid` (~15-20% uncertain tokens): `+34L = 70L` (`R_1 -> F_2 -> Coda_3` + `p3`, `kl_13`, `g_h_mid_draft`)
      3. `graph_deep5` (~5-8% hardest pivots): `+34L = 104L` (`R_3 -> F_4 -> Coda_5` seeded by `g_h_mid_draft`!)
    """
    dev = next(model.causallm.parameters()).device
    if dev.type != "cuda":
        raise RuntimeError("create_adaptive_t5_cudagraph_decode_step requires CUDA device")
    if not isinstance(model, PingPongLoopedQwen3):
        raise TypeError("3-tier adaptive T={1,3,5} requires PingPongLoopedQwen3")

    is_coda_fb = bool(getattr(model.cfg, "coda_feedback", False))
    core_range = range(model.cfg.core_start, model.cfg.core_end)
    coda_range = range(model.cfg.core_end, model.num_layers)
    n_core = model.cfg.core_end - model.cfg.core_start

    h_dtype = model.qwen_model.embed_tokens.weight.dtype
    H = model.hidden_size
    head_dim = int(getattr(model.config, "head_dim", H // model.config.num_attention_heads))
    vocab_size = int(model.causallm.lm_head.out_features)

    g_ids = torch.zeros((1, 1), dtype=torch.long, device=dev)
    g_pos = torch.zeros((1, 1), dtype=torch.long, device=dev)
    scratch_slot = max(0, static_cache.max_cache_len - 1)
    g_cpos = torch.full((1,), scratch_slot, dtype=torch.long, device=dev)
    g_mask = torch.zeros((1, 1, 1, static_cache.max_cache_len), dtype=torch.bool, device=dev)
    g_mask[..., 0] = True
    kv_idx = torch.arange(static_cache.max_cache_len, device=dev, dtype=torch.long).view(1, 1, 1, -1)
    mask_map: dict[str, torch.Tensor | None] = {"full_attention": g_mask, "sliding_attention": g_mask}

    g_fwd_states = [torch.zeros((1, 1, H), dtype=h_dtype, device=dev) for _ in range(n_core + 1)]
    g_mid_fwd_states = [torch.zeros((1, 1, H), dtype=h_dtype, device=dev) for _ in range(n_core + 1)]
    g_h_draft = torch.zeros((1, 1, H), dtype=h_dtype, device=dev)
    g_h_mid_draft = torch.zeros((1, 1, H), dtype=h_dtype, device=dev)
    g_cos = torch.zeros((1, 1, head_dim), dtype=h_dtype, device=dev)
    g_sin = torch.zeros((1, 1, head_dim), dtype=h_dtype, device=dev)

    g_draft_logits = torch.zeros((1, vocab_size), dtype=h_dtype, device=dev)
    g_mid_logits = torch.zeros((1, vocab_size), dtype=h_dtype, device=dev)
    g_deep5_logits = torch.zeros((1, vocab_size), dtype=h_dtype, device=dev)
    g_top1_p1 = torch.zeros((1,), dtype=torch.float32, device=dev)
    g_ent_p1 = torch.zeros((1,), dtype=torch.float32, device=dev)
    g_top1_p3 = torch.zeros((1,), dtype=torch.float32, device=dev)
    g_kl_13 = torch.zeros((1,), dtype=torch.float32, device=dev)
    g_flip_13 = torch.zeros((1,), dtype=torch.int32, device=dev)
    g_kl_15 = torch.zeros((1,), dtype=torch.float32, device=dev)
    g_flip_15 = torch.zeros((1,), dtype=torch.int32, device=dev)

    all_caches = [static_cache.main_cache] + list(static_cache.pass_caches)
    saved_cumlens: list[tuple[Any, torch.Tensor]] = [
        (layer, layer.cumulative_length.clone())
        for c in all_caches
        for layer in getattr(c, "layers", [])
        if getattr(layer, "is_initialized", False) and hasattr(layer, "cumulative_length")
    ]

    def _reset_to_scratch() -> None:
        g_cpos.fill_(scratch_slot)
        for layer, _ in saved_cumlens:
            layer.cumulative_length.fill_(scratch_slot)

    def _run_draft_body() -> None:
        model._set_core_lora_active(False)
        model._set_coda_lora_active(False)
        embeds = model.qwen_model.embed_tokens(g_ids)
        cos, sin = model.qwen_model.rotary_emb(embeds, g_pos)
        g_cos.copy_(cos)
        g_sin.copy_(sin)
        pos_emb = (g_cos, g_sin)

        h = embeds
        for lid in range(0, model.cfg.core_start):
            h = model._run_layer(lid, h, mask_map, pos_emb, g_pos, static_cache.main_cache, True, cache_position=g_cpos)
        g_fwd_states[0].copy_(h)
        for ci, lid in enumerate(core_range):
            h = model._run_layer(lid, h, mask_map, pos_emb, g_pos, static_cache.main_cache, True, cache_position=g_cpos)
            g_fwd_states[ci + 1].copy_(h)

        hc = h
        for lid in coda_range:
            hc = model._run_layer(lid, hc, mask_map, pos_emb, g_pos, static_cache.main_cache, True, cache_position=g_cpos)
        hd = model.qwen_model.norm(hc)
        g_h_draft.copy_(hd)
        dlg = model.causallm.lm_head(hd)[:, -1, :]
        g_draft_logits.copy_(dlg)
        probs = F.softmax(dlg.float(), dim=-1)
        g_top1_p1.copy_(probs.max(dim=-1).values)
        g_ent_p1.copy_(-(probs * probs.clamp(min=1e-12).log()).sum(dim=-1))

    def _run_mid_body() -> None:
        pos_emb = (g_cos, g_sin)
        next_fwd, s2 = _run_pingpong_pair_cycle(
            model, g_fwd_states[0], g_fwd_states, (g_h_draft if is_coda_fb else None),
            p_rev=1, p_fwd=2, total_passes=3,
            masks=mask_map, pos_emb=pos_emb, pos_ids=g_pos, cache=static_cache,
            rev_cache_idx=0, fwd_cache_idx=1, cache_position=g_cpos,
        )
        for ci, st_t in enumerate(next_fwd):
            g_mid_fwd_states[ci].copy_(st_t)

        h_coda_in = model._apply_loopcd_hidden([g_fwd_states[-1], s2], omega=loop_cd_omega)
        mlg, mnorm = model._run_coda_and_head(
            h_coda_in, mask_map, pos_emb, g_pos, static_cache.pass_caches[4], True,
            logit_slice=slice(-1, None), ckpt=False, coda_lora_active=True, cache_position=g_cpos,
        )
        model._set_coda_lora_active(False)
        assert mlg is not None
        g_h_mid_draft.copy_(mnorm)
        ml = mlg[:, -1, :]
        g_mid_logits.copy_(ml)
        probs3 = F.softmax(ml.float(), dim=-1)
        g_top1_p3.copy_(probs3.max(dim=-1).values)
        kl_v, flp_v = _kl_draft_vs_deep(g_draft_logits, ml)
        g_kl_13.copy_(kl_v)
        g_flip_13.copy_(flp_v)

    def _run_deep5_body() -> None:
        pos_emb = (g_cos, g_sin)
        _, s4 = _run_pingpong_pair_cycle(
            model, g_fwd_states[0], g_mid_fwd_states, (g_h_mid_draft if is_coda_fb else None),
            p_rev=3, p_fwd=4, total_passes=5,
            masks=mask_map, pos_emb=pos_emb, pos_ids=g_pos, cache=static_cache,
            rev_cache_idx=2, fwd_cache_idx=3, cache_position=g_cpos,
        )
        h_coda_in5 = model._apply_loopcd_hidden([g_fwd_states[-1], g_mid_fwd_states[-1], s4], omega=loop_cd_omega)
        dlg5, _ = model._run_coda_and_head(
            h_coda_in5, mask_map, pos_emb, g_pos, static_cache.pass_caches[5], True,
            logit_slice=slice(-1, None), ckpt=False, coda_lora_active=True, cache_position=g_cpos,
        )
        model._set_coda_lora_active(False)
        assert dlg5 is not None
        dl5 = dlg5[:, -1, :]
        g_deep5_logits.copy_(dl5)
        kl_v, flp_v = _kl_draft_vs_deep(g_draft_logits, dl5)
        g_kl_15.copy_(kl_v)
        g_flip_15.copy_(flp_v)

    for _ in range(2):
        _reset_to_scratch()
        _run_draft_body()
        _run_mid_body()
        _run_deep5_body()
    torch.cuda.synchronize()

    _reset_to_scratch()
    torch.cuda.synchronize()
    graph_draft = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_draft):
        _run_draft_body()
    torch.cuda.synchronize()

    _reset_to_scratch()
    torch.cuda.synchronize()
    graph_mid = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_mid):
        _run_mid_body()
    torch.cuda.synchronize()

    _reset_to_scratch()
    torch.cuda.synchronize()
    graph_deep5 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_deep5):
        _run_deep5_body()
    torch.cuda.synchronize()

    for layer, sv in saved_cumlens:
        layer.cumulative_length.copy_(sv)

    _keepalive = (
        g_ids, g_pos, g_cpos, g_mask, kv_idx, mask_map,
        g_fwd_states, g_mid_fwd_states, g_h_draft, g_h_mid_draft, g_cos, g_sin,
        g_draft_logits, g_mid_logits, g_deep5_logits,
        g_top1_p1, g_ent_p1, g_top1_p3, g_kl_13, g_flip_13, g_kl_15, g_flip_15,
        static_cache, saved_cumlens,
    )

    def _replay_t5(
        tok_ids: torch.LongTensor,
        pos_ids: torch.LongTensor,
        cpos_val: int,
        conf_threshold: float,
        entropy_threshold: float | None = None,
        deep_conf_threshold: float = 0.70,
        deep_kl_threshold: float | None = None,
    ) -> tuple[torch.Tensor, int, float, float, float, bool]:
        _ = _keepalive
        g_ids.copy_(tok_ids)
        g_pos.copy_(pos_ids)
        g_cpos.fill_(int(cpos_val))
        g_mask.copy_(kv_idx <= int(cpos_val))

        graph_draft.replay()
        p1 = float(g_top1_p1.item())
        ent = float(g_ent_p1.item())
        want_exit1 = p1 >= float(conf_threshold)
        if want_exit1 and entropy_threshold is not None:
            want_exit1 = want_exit1 and (ent <= float(entropy_threshold))
        if want_exit1:
            _sync_static_pass_caches_from_main(
                static_cache, g_cpos, core_range, coda_range, T=3,
                extra_core_indices=(2, 3), coda_cache_indices=(4, 5),
            )
            return g_draft_logits, 1, p1, ent, 0.0, False

        graph_mid.replay()
        p3 = float(g_top1_p3.item())
        kl13 = float(g_kl_13.item())
        flp13 = bool(g_flip_13.item())
        want_deep5 = p3 < float(deep_conf_threshold)
        if (not want_deep5) and (deep_kl_threshold is not None) and (kl13 >= float(deep_kl_threshold)):
            want_deep5 = True
        if not want_deep5:
            _sync_static_tier3_from_tier2(
                static_cache, g_cpos, core_range, coda_range,
                src_core_idx=1, dst_core_indices=(2, 3), src_coda_idx=4, dst_coda_idx=5,
            )
            return g_mid_logits, 3, p1, ent, kl13, flp13

        graph_deep5.replay()
        return g_deep5_logits, 5, p1, ent, float(g_kl_15.item()), bool(g_flip_15.item())

    return _replay_t5


@torch.no_grad()
def generate_adaptive_depth(
    model: LoopedQwen3,
    input_ids: torch.LongTensor,
    *,
    max_new_tokens: int = 128,
    num_passes: int = 3,
    deep_passes: int | None = None,
    loop_cd_omega: float = 0.0,
    conf_threshold: float = 0.92,
    entropy_threshold: float | None = None,
    deep_conf_threshold: float | None = None,
    deep_kl_threshold: float | None = None,
    temperature: float = 0.0,
    top_p: float = 0.95,
    eos_token_id: int | list[int] | None = None,
    use_cudagraph: bool = True,
) -> dict[str, Any]:
    """Dynamic per-token adaptive-depth generation (`T(x) in {1, 3}` or 3-tier `{1, 3, 5}`) with exact KV sharing.

    For each decode token (`B=1`):
      1. Runs frozen `Prelude (0..core_start-1)` + `Pass-0 Core (core_start..core_end-1)` +
         `Draft Coda (core_end..num_layers-1)` in `main_cache` -> exact `T=1` draft logits + `h_draft`.
      2. Checks draft confidence (`top1_prob >= conf_threshold`, and optionally `entropy <= entropy_threshold`):
         - EASY token (`T=1`): copies the newest 1-token KV slice from `main_cache` into `pass_caches`
           and immediately commits the `T=1` draft token (`36L`).
         - HARD token (`T=num_passes`, default `3`): runs `R_1 -> F_2 -> Coda` (`70L`) and computes
           zero-cost latent verifier metrics `KL(p_{T=1} || p_{T=3})` + `argmax_flip`.
      3. Optional Tier-3 escalation (`deep_passes=5` on `PingPongLoopedQwen3`): if `T=3` top-1 prob
         `< deep_conf_threshold` (or `KL(p_{T=1} || p_{T=3}) >= deep_kl_threshold`), runs a second full
         Ping-Pong cycle `R_3 -> F_4 -> Coda_5` (`104L`) seeded by the `T=3` revised coda hidden state!

    Boundary guarantees:
      - `conf_threshold <= 0.0` (and `entropy_threshold=None`): 100% early exit -> bit-exact `T=1`.
      - `conf_threshold > 1.0` (and `deep_passes=None` or `deep_conf_threshold <= 0.0`): exact `T=num_passes`.
      - `conf_threshold > 1.0`, `deep_passes=5`, `deep_conf_threshold > 1.0`: 100% full 2-cycle `T=5`.
    """
    if input_ids.shape[0] != 1:
        raise ValueError(f"generate_adaptive_depth currently requires B=1, got shape={tuple(input_ids.shape)}")
    T = int(num_passes)
    if T < 1 or T > model.cfg.max_passes:
        raise ValueError(f"num_passes={T} out of [1, {model.cfg.max_passes}]")

    use_t5 = deep_passes is not None
    if use_t5:
        if int(deep_passes) != 5 or T != 3:
            raise ValueError(f"3-tier adaptive depth currently requires num_passes=3 and deep_passes=5, got ({T}, {deep_passes})")
        if not isinstance(model, PingPongLoopedQwen3):
            raise TypeError("3-tier adaptive depth (deep_passes=5) requires PingPongLoopedQwen3")
        if model.cfg.max_passes < 5:
            raise ValueError(f"Model max_passes={model.cfg.max_passes} < 5")
    eff_deep_conf = 0.70 if deep_conf_threshold is None else float(deep_conf_threshold)

    was_training = model.training
    model.eval()
    t0 = time.perf_counter()

    dev = input_ids.device
    L0 = input_ids.shape[1]
    is_pingpong = isinstance(model, PingPongLoopedQwen3)
    is_coda_fb = bool(is_pingpong and getattr(model.cfg, "coda_feedback", False))

    if eos_token_id is None:
        eos_set: set[int] = set()
    elif isinstance(eos_token_id, int):
        eos_set = {eos_token_id}
    else:
        eos_set = {int(e) for e in eos_token_id}

    core_range = range(model.cfg.core_start, model.cfg.core_end)
    coda_range = range(model.cfg.core_end, model.num_layers)
    n_core = model.cfg.core_end - model.cfg.core_start
    n_coda = model.num_layers - model.cfg.core_end
    n_layers_t1 = model.num_layers
    n_layers_full = model.num_layers + (T - 1) * n_core + n_coda
    n_layers_t5 = n_layers_full + 2 * n_core + n_coda

    def _sample(logits: torch.Tensor) -> torch.LongTensor:
        if temperature > 0.0:
            probs = F.softmax(logits.float() / float(temperature), dim=-1)
            if 0.0 < top_p < 1.0:
                sp, si = torch.sort(probs, descending=True, dim=-1)
                csum = torch.cumsum(sp, dim=-1)
                sp = sp.masked_fill((csum - sp) > top_p, 0.0)
                sp = sp / sp.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                return si.gather(-1, torch.multinomial(sp, num_samples=1)).squeeze(-1)
            return torch.multinomial(probs, num_samples=1).squeeze(-1)
        return logits.argmax(dim=-1)

    def _run_step(
        tok_ids: torch.LongTensor,
        pos_ids: torch.LongTensor,
        cache: LoopedDynamicCache | LoopedStaticCache,
        allow_early_exit: bool,
        cache_position: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, int, float, float, float, bool]:
        main_cache = cache.main_cache
        embeds = model.qwen_model.embed_tokens(tok_ids)
        masks, pos_emb, pids = model._prepare_masks_and_pos(
            embeds, None, pos_ids, main_cache, cache_position=cache_position
        )

        # 1. Frozen Prelude + Pass-0 Core + Draft Coda in `main_cache`
        model._set_core_lora_active(False)
        model._set_coda_lora_active(False)

        h = embeds
        for lid in range(0, model.cfg.core_start):
            h = model._run_layer(lid, h, masks, pos_emb, pids, main_cache, True, cache_position=cache_position)
        anchor = h

        fwd_states: list[torch.Tensor] = [anchor]
        for lid in core_range:
            h = model._run_layer(lid, h, masks, pos_emb, pids, main_cache, True, cache_position=cache_position)
            fwd_states.append(h)
        s0 = fwd_states[-1]

        hc = s0
        for lid in coda_range:
            hc = model._run_layer(lid, hc, masks, pos_emb, pids, main_cache, True, cache_position=cache_position)
        h_draft = model.qwen_model.norm(hc)
        draft_logits = model.causallm.lm_head(h_draft[:, -1:, :])[:, -1, :]

        probs_t1 = F.softmax(draft_logits.float(), dim=-1)
        top1_p = float(probs_t1.max(dim=-1).values.item())
        ent = float(-(probs_t1 * (probs_t1.clamp(min=1e-12).log())).sum(dim=-1).item())

        if T == 1:
            return draft_logits, 1, top1_p, ent, 0.0, False

        want_exit = allow_early_exit and (top1_p >= float(conf_threshold))
        if want_exit and entropy_threshold is not None:
            want_exit = want_exit and (ent <= float(entropy_threshold))

        if want_exit:
            core_targets = (0, 1, 2, 3) if use_t5 else tuple(range(T - 1))
            coda_targets = (4, 5) if use_t5 else (T - 1,)
            if isinstance(cache, LoopedStaticCache):
                seq_n = tok_ids.shape[1]
                for p_idx in core_targets:
                    for lid in core_range:
                        ml = main_cache.layers[lid]
                        cache.pass_caches[p_idx].update(ml.keys[:, :, :seq_n, :].clone(), ml.values[:, :, :seq_n, :].clone(), lid)
                for c_idx in coda_targets:
                    for lid in coda_range:
                        ml = main_cache.layers[lid]
                        cache.pass_caches[c_idx].update(ml.keys[:, :, :seq_n, :].clone(), ml.values[:, :, :seq_n, :].clone(), lid)
            else:
                for p_idx in core_targets:
                    _copy_last_kv_from_main(main_cache, cache.pass_caches[p_idx], core_range)
                for c_idx in coda_targets:
                    _copy_last_kv_from_main(main_cache, cache.pass_caches[c_idx], coda_range)
            return draft_logits, 1, top1_p, ent, 0.0, False

        # 2. Tier-2 (`T=3`) + optional Tier-3 (`T=5`) 2-cycle Ping-Pong
        if use_t5:
            assert isinstance(model, PingPongLoopedQwen3)
            mid_fwd, s2 = _run_pingpong_pair_cycle(
                model, anchor, fwd_states, (h_draft if is_coda_fb else None),
                p_rev=1, p_fwd=2, total_passes=3,
                masks=masks, pos_emb=pos_emb, pos_ids=pids, cache=cache,
                rev_cache_idx=0, fwd_cache_idx=1, cache_position=cache_position,
            )
            h_coda_3 = model._apply_loopcd_hidden([s0, s2], omega=loop_cd_omega)
            model._set_coda_lora_active(True)
            hc3 = h_coda_3
            for lid in coda_range:
                hc3 = model._run_layer(
                    lid, hc3, masks, pos_emb, pids, cache.pass_caches[4], True, cache_position=cache_position
                )
            model._set_coda_lora_active(False)
            norm3 = model.qwen_model.norm(hc3)
            mid_logits = model.causallm.lm_head(norm3[:, -1:, :])[:, -1, :]
            probs_t3 = F.softmax(mid_logits.float(), dim=-1)
            top1_p3 = float(probs_t3.max(dim=-1).values.item())
            kl13_t, flp13_t = _kl_draft_vs_deep(draft_logits, mid_logits)
            kl13 = float(kl13_t.item())
            flp13 = bool(flp13_t.item())

            want_deep5 = (not allow_early_exit) or (top1_p3 < eff_deep_conf)
            if (not want_deep5) and (deep_kl_threshold is not None) and (kl13 >= float(deep_kl_threshold)):
                want_deep5 = True
            # On prefill (`not allow_early_exit`), run T=5 to populate StaticCache[2,3,5], then return the
            # logits matching the active escalation policy!
            if not want_deep5:
                if isinstance(cache, LoopedStaticCache):
                    seq_n = tok_ids.shape[1]
                    for d_idx in (2, 3):
                        for lid in core_range:
                            sl = cache.pass_caches[1].layers[lid]
                            cache.pass_caches[d_idx].update(sl.keys[:, :, :seq_n, :].clone(), sl.values[:, :, :seq_n, :].clone(), lid)
                    for lid in coda_range:
                        sl = cache.pass_caches[4].layers[lid]
                        cache.pass_caches[5].update(sl.keys[:, :, :seq_n, :].clone(), sl.values[:, :, :seq_n, :].clone(), lid)
                else:
                    for d_idx in (2, 3):
                        _copy_last_kv_from_main(cache.pass_caches[1], cache.pass_caches[d_idx], core_range)
                    _copy_last_kv_from_main(cache.pass_caches[4], cache.pass_caches[5], coda_range)
                return mid_logits, 3, top1_p, ent, kl13, flp13

            _, s4 = _run_pingpong_pair_cycle(
                model, anchor, mid_fwd, (norm3 if is_coda_fb else None),
                p_rev=3, p_fwd=4, total_passes=5,
                masks=masks, pos_emb=pos_emb, pos_ids=pids, cache=cache,
                rev_cache_idx=2, fwd_cache_idx=3, cache_position=cache_position,
            )
            h_coda_5 = model._apply_loopcd_hidden([s0, s2, s4], omega=loop_cd_omega)
            lg5, _ = model._run_coda_and_head(
                h_coda_5, masks, pos_emb, pids, cache.pass_caches[5], True,
                logit_slice=slice(-1, None), ckpt=False, coda_lora_active=True, cache_position=cache_position,
            )
            model._set_coda_lora_active(False)
            assert lg5 is not None
            deep5_logits = lg5[:, -1, :]
            kl15_t, flp15_t = _kl_draft_vs_deep(draft_logits, deep5_logits)
            # If prefill was forced only to initialize StaticCache layers, honor threshold for returned logits!
            prefill_wants_t5 = (top1_p3 < eff_deep_conf) or (
                deep_kl_threshold is not None and kl13 >= float(deep_kl_threshold)
            )
            if (not allow_early_exit) and (not prefill_wants_t5):
                if float(conf_threshold) <= 0.0 and entropy_threshold is None:
                    return draft_logits, 1, top1_p, ent, 0.0, False
                return mid_logits, 3, top1_p, ent, kl13, flp13
            return deep5_logits, 5, top1_p, ent, float(kl15_t.item()), bool(flp15_t.item())

        if is_pingpong:
            core_outs = model._run_pingpong_passes(
                anchor=anchor,
                fwd_states=fwd_states,
                T=T,
                masks=masks,
                pos_emb=pos_emb,
                pos_ids=pids,
                past_key_values=cache,
                use_cache=True,
                ckpt=False,
                cache_position=cache_position,
                h_draft=(h_draft if is_coda_fb else None),
            )
        else:
            core_outs = [s0]
            m_prev = s0
            max_slot = model.cfg.max_trained_slot
            model._set_core_lora_active(True)
            for p in range(1, T):
                p_idx = p - 1
                rem_idx = T - 1 - p
                model._set_core_pass_context(p_idx, rem_idx, max_slot)
                pcache = cache.pass_caches[p - 1]
                x = model.workspace_entry(anchor, m_prev, p_idx, rem_idx, max_slot=max_slot)
                for ci, lid in enumerate(core_range):
                    h_l = model._run_layer(lid, x, masks, pos_emb, pids, pcache, True, cache_position=cache_position)
                    x = model.cross_mixers[ci](h_l, m_prev, p_idx, rem_idx, max_slot=max_slot)
                core_outs.append(x)
                m_prev = x
            model._set_core_lora_active(False)

        h_coda_in = model._apply_loopcd_hidden(core_outs, omega=loop_cd_omega)
        coda_cache = cache.pass_caches[T - 1]
        final_logits, _ = model._run_coda_and_head(
            h_coda_in, masks, pos_emb, pids, coda_cache, True,
            logit_slice=slice(-1, None), ckpt=False, coda_lora_active=True,
            cache_position=cache_position,
        )
        model._set_coda_lora_active(False)
        assert final_logits is not None
        fl = final_logits[:, -1, :]
        kl_t, flp_t = _kl_draft_vs_deep(draft_logits, fl)
        if (not allow_early_exit) and (float(conf_threshold) <= 0.0 and entropy_threshold is None):
            return draft_logits, 1, top1_p, ent, 0.0, False
        return fl, T, top1_p, ent, float(kl_t.item()), bool(flp_t.item())

    try:
        pos_pre = torch.arange(L0, device=dev, dtype=torch.long).unsqueeze(0)
        # Running full prefill (`prefill_allow_exit=False`) before graph capture guarantees all StaticCache
        # layers in `pass_caches` are initialized through the exact same attention path as decode!
        prefill_allow_exit = (float(conf_threshold) <= 0.0 and entropy_threshold is None) and not (
            use_cudagraph and dev.type == "cuda" and T > 1
        )
        cg_step_fn: Any = None
        cache: LoopedDynamicCache | LoopedStaticCache
        cache_n_passes = 7 if use_t5 else (T + 1 if T > 1 else 1)

        if use_cudagraph and dev.type == "cuda" and T > 1:
            try:
                max_cache_len = L0 + int(max_new_tokens) + 16
                stat_cache = LoopedStaticCache(model.config, num_passes=cache_n_passes, max_cache_len=max_cache_len)
                next_logits, _, _, _, _, _ = _run_step(
                    input_ids, pos_pre, stat_cache,
                    allow_early_exit=prefill_allow_exit,
                    cache_position=torch.arange(L0, device=dev, dtype=torch.long),
                )
                if use_t5:
                    assert isinstance(model, PingPongLoopedQwen3)
                    cg_step_fn = create_adaptive_t5_cudagraph_decode_step(
                        model, stat_cache, loop_cd_omega=loop_cd_omega
                    )
                else:
                    cg_step_fn = create_adaptive_cudagraph_decode_step(
                        model, stat_cache, num_passes=T, loop_cd_omega=loop_cd_omega
                    )
                cache = stat_cache
            except Exception:
                cg_step_fn = None

        if cg_step_fn is None:
            cache = LoopedDynamicCache(model.config, num_passes=cache_n_passes)
            next_logits, _, _, _, _, _ = _run_step(input_ids, pos_pre, cache, allow_early_exit=prefill_allow_exit)

        out_ids_cpu: list[int] = [int(x) for x in input_ids[0].tolist()]
        cur_pos = pos_pre[:, -1:]
        cpos_val = L0
        n_early = 0
        n_full = 0
        n_deep5 = 0
        kl_deep_vals: list[float] = []
        ent_vals: list[float] = []
        n_flips = 0
        trace: list[dict[str, Any]] = []

        for step in range(int(max_new_tokens)):
            nxt = _sample(next_logits)
            tid = int(nxt.item())
            out_ids_cpu.append(tid)
            if eos_set and tid in eos_set:
                break
            if step == int(max_new_tokens) - 1:
                break
            cur_pos = cur_pos + 1
            if cg_step_fn is not None:
                if use_t5:
                    next_logits, depth_t, p1, ent, kl_v, flp = cg_step_fn(
                        nxt.view(1, 1), cur_pos, cpos_val, conf_threshold, entropy_threshold,
                        eff_deep_conf, deep_kl_threshold,
                    )
                else:
                    next_logits, exited, p1, ent, kl_v, flp = cg_step_fn(
                        nxt.view(1, 1), cur_pos, cpos_val, conf_threshold, entropy_threshold
                    )
                    depth_t = 1 if exited else T
                cpos_val += 1
            else:
                next_logits, depth_t, p1, ent, kl_v, flp = _run_step(
                    nxt.view(1, 1), cur_pos, cache, allow_early_exit=True
                )
            exited = depth_t == 1
            ent_vals.append(ent)
            if depth_t == 1:
                n_early += 1
            elif depth_t == 5:
                n_deep5 += 1
                kl_deep_vals.append(kl_v)
                if flp:
                    n_flips += 1
            else:
                n_full += 1
                kl_deep_vals.append(kl_v)
                if flp:
                    n_flips += 1
            trace.append({
                "step": step,
                "depth_t": depth_t,
                "exited_t1": exited,
                "top1_prob": round(p1, 4),
                "entropy": round(ent, 4),
                "kl_t1_deep": round(kl_v, 5),
                "flipped": bool(flp),
            })

        cur_ids = torch.tensor([out_ids_cpu], dtype=torch.long, device=dev)

        wall_s = time.perf_counter() - t0
        n_gen = int(cur_ids.shape[1] - L0)
        tot_steps = max(1, n_early + n_full + n_deep5)
        early_rate = n_early / tot_steps
        deep5_rate = n_deep5 / tot_steps
        mid_rate = n_full / tot_steps
        avg_layers = early_rate * n_layers_t1 + mid_rate * n_layers_full + deep5_rate * n_layers_t5
        n_non_early = max(1, n_full + n_deep5)
        return {
            "sequences": cur_ids,
            "n_generated": n_gen,
            "n_early_t1": n_early,
            "n_full_t": n_full,
            "n_deep_t5": n_deep5,
            "early_exit_rate": early_rate,
            "deep5_rate": deep5_rate,
            "avg_layers_per_token": avg_layers,
            "mean_kl_t1_deep": float(sum(kl_deep_vals) / max(1, len(kl_deep_vals))) if kl_deep_vals else 0.0,
            "mean_kl_all_tokens": float(sum(kl_deep_vals) / tot_steps) if kl_deep_vals else 0.0,
            "max_kl_t1_deep": float(max(kl_deep_vals)) if kl_deep_vals else 0.0,
            "flip_rate_deep": float(n_flips / n_non_early) if kl_deep_vals else 0.0,
            "flip_rate_all": float(n_flips / tot_steps),
            "n_argmax_flips": n_flips,
            "mean_draft_entropy": float(sum(ent_vals) / max(1, len(ent_vals))) if ent_vals else 0.0,
            "wall_s": wall_s,
            "tok_per_s": n_gen / max(1e-6, wall_s),
            "used_cudagraph": bool(cg_step_fn is not None),
            "trace": trace,
        }
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def retroactive_refine_kv_chunk(
    model: LoopedQwen3,
    cache: LoopedDynamicCache | LoopedStaticCache,
    chunk_input_ids: torch.LongTensor,
    chunk_start_pos: int,
    *,
    damping: float = 0.25,
    refine_layers: tuple[int, int] | None = None,
    current_seq_len: int | None = None,
) -> dict[str, Any]:
    """Reverse-Time Retroactive Chunk KV Refinement (Future -> Past memory rewrite!).

    Supports BOTH `LoopedDynamicCache` AND `LoopedStaticCache` (in-place update compatible with
    live `CUDAGraph` replay!). Given a live cache that has already decoded tokens `[0 .. P + M - 1]`:
      1. Runs ONE bidirectional-suffix forward pass over `chunk_input_ids` (`[B, M]`) where every
         token in the chunk attends to ALL prefix tokens `[0 .. P - 1]` AND ALL tokens
         in the chunk `[P .. P + M - 1]` (including FUTURE tokens!).
      2. Blends the retroactively informed `(K_bidir, V_bidir)` into `cache.main_cache` (and all
         `cache.pass_caches` for core layers!) at slice `[P : P + M]`:
             K_new = (1 - damping) * K_causal + damping * K_bidir
             V_new = (1 - damping) * V_causal + damping * V_bidir
    """
    t0 = time.perf_counter()
    B, M = chunk_input_ids.shape
    P = int(chunk_start_pos)
    dev = chunk_input_ids.device
    lam = float(damping)
    if M <= 0 or lam <= 0.0:
        return {"refined_tokens": 0, "damping": lam, "mean_kv_delta": 0.0, "wall_ms": 0.0}

    l_start, l_end = (0, model.num_layers) if refine_layers is None else refine_layers
    main_cache = cache.main_cache
    seq_len = int(current_seq_len) if current_seq_len is not None else int(main_cache.get_seq_length(0))
    if P + M != seq_len:
        raise ValueError(f"Expected chunk_start_pos ({P}) + M ({M}) == cache seq_len ({seq_len})")

    # Build a temporary DynamicCache populated with the exact frozen prefix [0 .. P-1]
    tmp_cache = DynamicCache(config=model.config)
    for lid in range(model.num_layers):
        k_pre = main_cache.layers[lid].keys[:, :, :P, :].clone()
        v_pre = main_cache.layers[lid].values[:, :, :P, :].clone()
        tmp_cache.update(k_pre, v_pre, lid)

    # Bidirectional suffix attention mask: every chunk token attends to ALL [0 .. P+M-1] (future-to-past!)
    bidir_mask = torch.ones((B, 1, M, P + M), dtype=torch.bool, device=dev)
    mask_map: dict[str, torch.Tensor | None] = {"full_attention": bidir_mask, "sliding_attention": bidir_mask}
    pos_ids = torch.arange(P, P + M, device=dev, dtype=torch.long).unsqueeze(0).expand(B, -1)

    was_training = model.training
    model.eval()
    model._set_core_lora_active(False)
    model._set_coda_lora_active(False)

    try:
        embeds = model.qwen_model.embed_tokens(chunk_input_ids)
        pos_emb = model.qwen_model.rotary_emb(embeds, pos_ids)
        h = embeds
        for lid in range(model.num_layers):
            h = model._run_layer(lid, h, mask_map, pos_emb, pos_ids, tmp_cache, True)

        # Blend retroactively informed K, V from `tmp_cache` slice [P : P+M] into live `cache`
        deltas: list[float] = []
        for lid in range(l_start, l_end):
            k_bi = tmp_cache.layers[lid].keys[:, :, P : P + M, :]
            v_bi = tmp_cache.layers[lid].values[:, :, P : P + M, :]

            k_cur = main_cache.layers[lid].keys[:, :, P : P + M, :]
            v_cur = main_cache.layers[lid].values[:, :, P : P + M, :]
            deltas.append(float((k_bi.float() - k_cur.float()).abs().mean().item()))

            main_cache.layers[lid].keys[:, :, P : P + M, :].copy_((1.0 - lam) * k_cur + lam * k_bi)
            main_cache.layers[lid].values[:, :, P : P + M, :].copy_((1.0 - lam) * v_cur + lam * v_bi)

            # Also gently propagate the retroactive update into initialized core & coda pass caches
            if lid >= model.cfg.core_start:
                for pcache in cache.pass_caches:
                    if lid < len(pcache.layers) and getattr(pcache.layers[lid], "keys", None) is not None:
                        if pcache.layers[lid].keys.shape[2] >= P + M:
                            pk = pcache.layers[lid].keys[:, :, P : P + M, :]
                            pv = pcache.layers[lid].values[:, :, P : P + M, :]
                            pcache.layers[lid].keys[:, :, P : P + M, :].copy_((1.0 - lam) * pk + lam * k_bi)
                            pcache.layers[lid].values[:, :, P : P + M, :].copy_((1.0 - lam) * pv + lam * v_bi)

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "refined_tokens": M,
            "prefix_tokens": P,
            "damping": lam,
            "layers": [l_start, l_end],
            "mean_kv_delta": float(sum(deltas) / max(1, len(deltas))),
            "wall_ms": wall_ms,
        }
    finally:
        if was_training:
            model.train()
