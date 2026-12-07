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

from looped_qwen3 import LoopedDynamicCache, LoopedQwen3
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


@torch.no_grad()
def generate_adaptive_depth(
    model: LoopedQwen3,
    input_ids: torch.LongTensor,
    *,
    max_new_tokens: int = 128,
    num_passes: int = 3,
    loop_cd_omega: float = 0.0,
    conf_threshold: float = 0.92,
    entropy_threshold: float | None = None,
    temperature: float = 0.0,
    top_p: float = 0.95,
    eos_token_id: int | list[int] | None = None,
) -> dict[str, Any]:
    """Dynamic per-token adaptive-depth generation (`T(x) in {1, num_passes}`) with exact KV sharing.

    For each decode token (`B=1`):
      1. Runs frozen `Prelude (0..core_start-1)` + `Pass-0 Core (core_start..core_end-1)` +
         `Draft Coda (core_end..num_layers-1)` in `main_cache` -> exact `T=1` draft logits + `h_draft`.
      2. Checks draft confidence (`top1_prob >= conf_threshold`, and optionally `entropy <= entropy_threshold`):
         - EASY token: copies the newest 1-token KV slice from `main_cache` into `pass_caches`
           and immediately commits the `T=1` draft token (skipping all extra Core & Final Coda passes!).
         - HARD token: runs full recurrent Core passes (`R_1 -> F_2` or `F_1 -> F_2`) + Final Coda
           (using `pass_caches[T-1]`) to revise the draft before committing!

    Boundary guarantees:
      - `conf_threshold <= 0.0` (and `entropy_threshold=None`): 100% early exit -> bit-exact `T=1`.
      - `conf_threshold > 1.0`: 0% early exit -> full `T=num_passes`.
    """
    if input_ids.shape[0] != 1:
        raise ValueError(f"generate_adaptive_depth currently requires B=1, got shape={tuple(input_ids.shape)}")
    T = int(num_passes)
    if T < 1 or T > model.cfg.max_passes:
        raise ValueError(f"num_passes={T} out of [1, {model.cfg.max_passes}]")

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
    n_layers_t1 = model.num_layers
    n_layers_full = model.num_layers + (T - 1) * (model.cfg.core_end - model.cfg.core_start) + (model.num_layers - model.cfg.core_end)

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
        cache: LoopedDynamicCache,
        allow_early_exit: bool,
    ) -> tuple[torch.Tensor, bool, float, float]:
        main_cache = cache.main_cache
        embeds = model.qwen_model.embed_tokens(tok_ids)
        masks, pos_emb, pids = model._prepare_masks_and_pos(embeds, None, pos_ids, main_cache)

        # 1. Frozen Prelude + Pass-0 Core + Draft Coda in `main_cache`
        model._set_core_lora_active(False)
        model._set_coda_lora_active(False)

        h = embeds
        for lid in range(0, model.cfg.core_start):
            h = model._run_layer(lid, h, masks, pos_emb, pids, main_cache, True)
        anchor = h

        fwd_states: list[torch.Tensor] = [anchor]
        for lid in core_range:
            h = model._run_layer(lid, h, masks, pos_emb, pids, main_cache, True)
            fwd_states.append(h)
        s0 = fwd_states[-1]

        hc = s0
        for lid in coda_range:
            hc = model._run_layer(lid, hc, masks, pos_emb, pids, main_cache, True)
        h_draft = model.qwen_model.norm(hc)
        draft_logits = model.causallm.lm_head(h_draft[:, -1:, :])[:, -1, :]

        probs_t1 = F.softmax(draft_logits.float(), dim=-1)
        top1_p = float(probs_t1.max(dim=-1).values.item())
        ent = float(-(probs_t1 * (probs_t1.clamp(min=1e-12).log())).sum(dim=-1).item())

        if T == 1:
            return draft_logits, True, top1_p, ent

        want_exit = allow_early_exit and (top1_p >= float(conf_threshold))
        if want_exit and entropy_threshold is not None:
            want_exit = want_exit and (ent <= float(entropy_threshold))

        if want_exit:
            # Copy the 1-token (K, V) from `main_cache` into every extra pass cache -> 100% aligned!
            for p_idx in range(T - 1):
                _copy_last_kv_from_main(main_cache, cache.pass_caches[p_idx], core_range)
            _copy_last_kv_from_main(main_cache, cache.pass_caches[T - 1], coda_range)
            return draft_logits, True, top1_p, ent

        # 2. Hard token (or prefill): execute full recurrent Core passes + Final Coda!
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
                    h_l = model._run_layer(lid, x, masks, pos_emb, pids, pcache, True)
                    x = model.cross_mixers[ci](h_l, m_prev, p_idx, rem_idx, max_slot=max_slot)
                core_outs.append(x)
                m_prev = x
            model._set_core_lora_active(False)

        h_coda_in = model._apply_loopcd_hidden(core_outs, omega=loop_cd_omega)
        coda_cache = cache.pass_caches[T - 1]
        final_logits, _ = model._run_coda_and_head(
            h_coda_in, masks, pos_emb, pids, coda_cache, True,
            logit_slice=slice(-1, None), ckpt=False, coda_lora_active=True,
        )
        model._set_coda_lora_active(False)
        assert final_logits is not None
        return final_logits[:, -1, :], False, top1_p, ent

    try:
        # Allocate T+1 caches (`main_cache` for Prelude+F_0+DraftCoda, `pass_caches[0..T-2]` for Core, `pass_caches[T-1]` for Final Coda)
        cache = LoopedDynamicCache(model.config, num_passes=(T + 1 if T > 1 else 1))
        pos_pre = torch.arange(L0, device=dev, dtype=torch.long).unsqueeze(0)
        # Always populate full pass caches cleanly on prefill (or T=1 if conf_threshold <= 0.0)
        prefill_allow_exit = (float(conf_threshold) <= 0.0 and entropy_threshold is None)
        next_logits, _, _, _ = _run_step(input_ids, pos_pre, cache, allow_early_exit=prefill_allow_exit)

        cur_ids = input_ids
        cur_pos = pos_pre[:, -1:]
        n_early = 0
        n_full = 0
        trace: list[dict[str, Any]] = []

        for step in range(int(max_new_tokens)):
            nxt = _sample(next_logits)
            cur_ids = torch.cat([cur_ids, nxt.unsqueeze(-1)], dim=-1)
            if eos_set and int(nxt.item()) in eos_set:
                break
            if step == int(max_new_tokens) - 1:
                break
            cur_pos = cur_pos + 1
            next_logits, exited, p1, ent = _run_step(nxt.unsqueeze(-1), cur_pos, cache, allow_early_exit=True)
            if exited:
                n_early += 1
            else:
                n_full += 1
            trace.append({"step": step, "exited_t1": exited, "top1_prob": round(p1, 4), "entropy": round(ent, 4)})

        wall_s = time.perf_counter() - t0
        n_gen = int(cur_ids.shape[1] - L0)
        tot_steps = max(1, n_early + n_full)
        early_rate = n_early / tot_steps
        avg_layers = early_rate * n_layers_t1 + (1.0 - early_rate) * n_layers_full
        return {
            "sequences": cur_ids,
            "n_generated": n_gen,
            "n_early_t1": n_early,
            "n_full_t": n_full,
            "early_exit_rate": early_rate,
            "avg_layers_per_token": avg_layers,
            "wall_s": wall_s,
            "tok_per_s": n_gen / max(1e-6, wall_s),
            "trace": trace,
        }
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def retroactive_refine_kv_chunk(
    model: LoopedQwen3,
    cache: LoopedDynamicCache,
    chunk_input_ids: torch.LongTensor,
    chunk_start_pos: int,
    *,
    damping: float = 0.25,
    refine_layers: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Reverse-Time Retroactive Chunk KV Refinement (Future -> Past memory rewrite!).

    Given a live `LoopedDynamicCache` that has already decoded tokens `[0 .. chunk_start_pos + M - 1]`
    causally (e.g., a thought block followed by a verified `[CAS]` `[OUT] ... [/OUT]` result):
      1. Runs ONE bidirectional-suffix forward pass over `chunk_input_ids` (`[B, M]`) where every
         token in the chunk attends to ALL prefix tokens `[0 .. chunk_start_pos - 1]` AND ALL tokens
         in the chunk `[chunk_start_pos .. chunk_start_pos + M - 1]` (including FUTURE tokens!).
      2. Blends the retroactively informed `(K_bidir, V_bidir)` into `cache.main_cache` (and all
         `cache.pass_caches` for core layers!) at slice `[chunk_start_pos : chunk_start_pos + M]`:
             K_new = (1 - damping) * K_causal + damping * K_bidir
             V_new = (1 - damping) * V_causal + damping * V_bidir

    Boundary guarantees:
      - `damping == 0.0`: 0.00e+00 change (bit-exact causal KV cache!).
      - `damping > 0.0`: Future tokens (e.g. verified `[CAS]` truth) propagate backward in time into
        earlier thought tokens' KV vectors!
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
    seq_len = int(main_cache.get_seq_length(0))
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

            # Also gently propagate the retroactive update into initialized core pass caches
            if model.cfg.core_start <= lid < model.cfg.core_end:
                for pcache in cache.pass_caches:
                    if lid < len(pcache.layers) and getattr(pcache.layers[lid], "keys", None) is not None:
                        if pcache.layers[lid].keys.shape[2] == seq_len:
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
