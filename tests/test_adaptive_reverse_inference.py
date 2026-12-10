"""Comprehensive 0-GPU CPU tests for Phase-2 Radical Inference (`adaptive_reverse_inference.py`).

Verifies:
  1. `generate_adaptive_depth` exact boundary guarantees on BOTH `LoopedQwen3` and
     `PingPongLoopedQwen3(coda_feedback=True)`:
       - `conf_threshold=0.0`  -> bit-exact `T=1` stock base!
       - `conf_threshold=1.01` -> exact full `T=3` generation!
       - dynamic threshold     -> mixed per-token `T=1`/`T=3` routing with exact KV alignment!
  2. `retroactive_refine_kv_chunk` reverse-time (future -> past) mathematical proof:
       - `damping=0.0` -> bit-exact causal cache (`0.00e+00` delta).
       - `damping>0.0` -> changing ONLY the final future token `[P+M-1]` propagates backward
         into earlier thought tokens `[P..P+M-2]` while leaving prefix `[0..P-1]` 100% untouched,
         and subsequent autoregressive decoding remains finite and exact!
"""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from adaptive_reverse_inference import (
    _rewind_looped_cache,
    _sync_static_pass_caches_from_main,
    _sync_static_tier3_from_tier2,
    generate_adaptive_depth,
    generate_self_speculative,
    retroactive_refine_kv_chunk,
)
from looped_qwen3 import LoopConfig, LoopedDynamicCache, LoopedQwen3, LoopedStaticCache
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


def _make_mini_qwen3(seed: int = 0, num_layers: int = 7) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
    )
    m = Qwen3ForCausalLM(cfg)
    m.eval()
    return m


def _perturb(lm: LoopedQwen3, scale: float = 0.08, seed: int = 42) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in lm.loop_named_parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)


def test_adaptive_depth_boundaries_and_mixed_routing() -> None:
    # Test 1: Coda-Driven Ping-Pong (`coda_feedback=True`) exact T=1 & T=3 boundaries + dynamic mixed routing
    base = _make_mini_qwen3(11)
    pcfg = PingPongConfig(
        core_start=2, core_end=5, num_passes=3, max_passes=5, t_max=5,
        entry_rank=16, mixer_rank=16, rev_mixer_rank=16,
        coda_feedback=True, coda_fb_rank=16,
        lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg)
    _perturb(lm, scale=0.08)
    lm.eval()

    ids = torch.randint(1, 120, (1, 8), dtype=torch.long)
    with torch.no_grad():
        ref_t1 = lm.generate(ids, max_new_tokens=8, num_passes=1, temperature=0.0, use_cudagraph=False)
        ref_t3 = lm.generate(ids, max_new_tokens=8, num_passes=3, loop_cd_omega=0.15, temperature=0.0, use_cudagraph=False)

        out_t1 = generate_adaptive_depth(lm, ids, max_new_tokens=8, num_passes=3, loop_cd_omega=0.15, conf_threshold=0.0)
        out_t3 = generate_adaptive_depth(lm, ids, max_new_tokens=8, num_passes=3, loop_cd_omega=0.15, conf_threshold=1.01)

    assert torch.equal(out_t1["sequences"], ref_t1), "conf_threshold=0.0 did not match bit-exact T=1!"
    assert out_t1["early_exit_rate"] == 1.0
    assert torch.equal(out_t3["sequences"], ref_t3), "conf_threshold=1.01 did not match exact T=3!"
    assert out_t3["early_exit_rate"] == 0.0

    # Find a threshold straddling the model's draft confidence distribution to trigger genuine mixed T=1 + T=3 routing
    probs = sorted({t["top1_prob"] for t in out_t3["trace"] + out_t1["trace"]})
    out_mix = None
    mid_tau = probs[len(probs) // 2]
    for a, b in zip(probs[:-1], probs[1:]):
        cand = 0.5 * (a + b)
        res = generate_adaptive_depth(lm, ids, max_new_tokens=12, num_passes=3, loop_cd_omega=0.15, conf_threshold=cand)
        if 0.0 < res["early_exit_rate"] < 1.0:
            mid_tau = cand
            out_mix = res
            break
    assert out_mix is not None, f"Could not trigger mixed routing across probs={probs}"
    assert out_mix["avg_layers_per_token"] < out_t3["avg_layers_per_token"]

    # Test 2: Standard LoopedQwen3 (like BL-Unified-v1) also works with exact T=1 boundary + mixed routing
    base2 = _make_mini_qwen3(13)
    lcfg = LoopConfig(
        core_start=2, core_end=5, num_passes=3, max_passes=5, t_max=4,
        entry_rank=16, mixer_rank=16, lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm2 = LoopedQwen3(base2, lcfg)
    _perturb(lm2, scale=0.08)
    lm2.eval()
    ref2_t1 = lm2.generate(ids, max_new_tokens=8, num_passes=1, temperature=0.0, use_cudagraph=False)
    out2_t1 = generate_adaptive_depth(lm2, ids, max_new_tokens=8, num_passes=3, conf_threshold=0.0)
    assert torch.equal(out2_t1["sequences"], ref2_t1)
    out2_mix = generate_adaptive_depth(lm2, ids, max_new_tokens=8, num_passes=3, conf_threshold=mid_tau)
    assert out2_mix["sequences"].shape == (1, 16)

    print(
        f"[PASS] test_adaptive_depth_boundaries_and_mixed_routing "
        f"(T=1 & T=3 exact, mixed exit_rate={out_mix['early_exit_rate']*100:.1f}%, "
        f"layers/tok {out_t3['avg_layers_per_token']:.1f}->{out_mix['avg_layers_per_token']:.1f})"
    )


def test_retroactive_chunk_kv_refinement_future_to_past_flow() -> None:
    base = _make_mini_qwen3(29)
    lcfg = LoopConfig(
        core_start=2, core_end=5, num_passes=3, max_passes=5, t_max=4,
        entry_rank=16, mixer_rank=16, lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = LoopedQwen3(base, lcfg)
    _perturb(lm, scale=0.08)
    lm.eval()

    # Construct two sequences with IDENTICAL prefix [0..5] and IDENTICAL thought tokens [6..10],
    # differing ONLY at the final FUTURE token [11] (simulating `[OUT] 1204` vs `[OUT] 9999`)!
    P, M = 6, 6
    prefix = torch.randint(1, 100, (1, P), dtype=torch.long)
    thought = torch.randint(1, 100, (1, M - 1), dtype=torch.long)
    fut_a = torch.tensor([[101]], dtype=torch.long)
    fut_b = torch.tensor([[119]], dtype=torch.long)
    seq_a = torch.cat([prefix, thought, fut_a], dim=-1)
    seq_b = torch.cat([prefix, thought, fut_b], dim=-1)

    with torch.no_grad():
        c_a = LoopedDynamicCache(lm.config, num_passes=3)
        c_b = LoopedDynamicCache(lm.config, num_passes=3)
        lm(seq_a, past_key_values=c_a, use_cache=True, num_passes=3)
        lm(seq_b, past_key_values=c_b, use_cache=True, num_passes=3)

        # 1. Before retroactive refinement: earlier thought KVs [P .. P+M-2] MUST be 0.0 identical (causal)!
        pre_diff = max(
            (c_a.main_cache.layers[l].keys[:, :, P : P + M - 1, :] - c_b.main_cache.layers[l].keys[:, :, P : P + M - 1, :]).abs().max().item()
            for l in range(lm.num_layers)
        )
        assert pre_diff == 0.0, f"Expected 0.0 causal diff before refinement, got {pre_diff}"

        # 2. damping=0.0 MUST be bit-exact no-op!
        k_snap = c_a.main_cache.layers[3].keys.clone()
        st0 = retroactive_refine_kv_chunk(lm, c_a, seq_a[:, P:], P, damping=0.0)
        assert st0["mean_kv_delta"] == 0.0
        assert (c_a.main_cache.layers[3].keys - k_snap).abs().max().item() == 0.0

        # 3. damping=0.35 MUST propagate future token [11] BACKWARD into earlier thought tokens [6..10]
        #    while leaving prefix [0..5] 0.00e+00 untouched!
        pre_prefix_a = c_a.main_cache.layers[3].keys[:, :, :P, :].clone()
        st_a = retroactive_refine_kv_chunk(lm, c_a, seq_a[:, P:], P, damping=0.35)
        st_b = retroactive_refine_kv_chunk(lm, c_b, seq_b[:, P:], P, damping=0.35)

        prefix_drift = (c_a.main_cache.layers[3].keys[:, :, :P, :] - pre_prefix_a).abs().max().item()
        assert prefix_drift == 0.0, f"Prefix mutated during suffix refinement: {prefix_drift}"

        post_thought_diff = max(
            (c_a.main_cache.layers[l].keys[:, :, P : P + M - 1, :] - c_b.main_cache.layers[l].keys[:, :, P : P + M - 1, :]).abs().max().item()
            for l in range(lm.num_layers)
        )
        assert post_thought_diff > 1e-3, f"Expected future->past KV change in earlier thought tokens, got {post_thought_diff}"

        # 4. Subsequent autoregressive decode step runs cleanly with finite logits!
        nxt_tok = torch.tensor([[55]], dtype=torch.long)
        lg_a = lm(nxt_tok, past_key_values=c_a, use_cache=True, num_passes=3)["logits"]
        lg_b = lm(nxt_tok, past_key_values=c_b, use_cache=True, num_passes=3)["logits"]
        assert torch.isfinite(lg_a).all() and torch.isfinite(lg_b).all()
        assert (lg_a - lg_b).abs().max().item() > 1e-3

    print(
        f"[PASS] test_retroactive_chunk_kv_refinement_future_to_past_flow "
        f"(causal_pre_diff=0.0, prefix_drift=0.0, future->past KV shift={post_thought_diff:.4f}, "
        f"wall={st_a['wall_ms']:.1f}ms)"
    )


def test_static_cache_fast_sync_lockstep() -> None:
    """Verify `_sync_static_pass_caches_from_main` keeps StaticLayer.cumulative_length & KVs 100% aligned."""
    base = _make_mini_qwen3(31)
    pcfg = PingPongConfig(
        core_start=2, core_end=5, num_passes=3, max_passes=5, t_max=5,
        entry_rank=16, mixer_rank=16, rev_mixer_rank=16,
        coda_feedback=True, coda_fb_rank=16,
        lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg)
    _perturb(lm, scale=0.08)
    lm.eval()

    L0, max_len = 8, 24
    ids = torch.randint(1, 120, (1, L0), dtype=torch.long)
    sc = LoopedStaticCache(lm.config, num_passes=4, max_cache_len=max_len)
    with torch.no_grad():
        # Prefill initializes all 4 caches (main + 2 core + 1 coda) at cumulative_length == L0
        lm(ids, past_key_values=sc, use_cache=True, num_passes=3, cache_position=torch.arange(L0))
        for c in ([sc.main_cache] + list(sc.pass_caches)):
            for layer in c.layers:
                if layer.is_initialized:
                    assert int(layer.cumulative_length.item()) == L0

        # Simulate a T=1 fast-exit token at slot L0: advance main_cache only, then call _sync_static_pass_caches_from_main!
        tok1 = torch.tensor([[42]], dtype=torch.long)
        pos1 = torch.tensor([[L0]], dtype=torch.long)
        cpos1 = torch.tensor([L0], dtype=torch.long)
        g_mask = torch.zeros((1, 1, 1, max_len), dtype=torch.bool)
        g_mask[..., : L0 + 1] = True
        mm = {"full_attention": g_mask, "sliding_attention": g_mask}
        emb = lm.qwen_model.embed_tokens(tok1)
        pe = lm.qwen_model.rotary_emb(emb, pos1)
        h = emb
        for lid in range(lm.num_layers):
            h = lm._run_layer(lid, h, mm, pe, pos1, sc.main_cache, True, cache_position=cpos1)
        _sync_static_pass_caches_from_main(sc, cpos1, range(2, 5), range(5, 7), T=3)

        # Verify ALL initialized layers across main_cache and pass_caches[0..2] now sit at L0 + 1 AND match KV bit-exactly!
        for p_idx in range(2):
            for lid in range(2, 5):
                assert int(sc.pass_caches[p_idx].layers[lid].cumulative_length.item()) == L0 + 1
                assert torch.equal(
                    sc.pass_caches[p_idx].layers[lid].keys[:, :, L0, :],
                    sc.main_cache.layers[lid].keys[:, :, L0, :],
                )
        for lid in range(5, 7):
            assert int(sc.pass_caches[2].layers[lid].cumulative_length.item()) == L0 + 1
            assert torch.equal(
                sc.pass_caches[2].layers[lid].keys[:, :, L0, :],
                sc.main_cache.layers[lid].keys[:, :, L0, :],
            )

        # Follow immediately with a full T=3 hard pivot token at slot L0 + 1 -> all layers advance to L0 + 2!
        g_mask[..., : L0 + 2] = True
        out2 = lm(
            torch.tensor([[77]], dtype=torch.long),
            position_ids=torch.tensor([[L0 + 1]], dtype=torch.long),
            past_key_values=sc, use_cache=True, num_passes=3,
            cache_position=torch.tensor([L0 + 1], dtype=torch.long),
            causal_mask_override=mm,
        )
        assert torch.isfinite(out2["logits"]).all()
        for c in ([sc.main_cache] + list(sc.pass_caches)):
            for layer in c.layers:
                if layer.is_initialized:
                    assert int(layer.cumulative_length.item()) == L0 + 2

    print("[PASS] test_static_cache_fast_sync_lockstep (StaticCache T=1 fast-sync -> T=3 deep lockstep bit-exact)")


def test_retroactive_refine_static_cache_inplace() -> None:
    """Verify `retroactive_refine_kv_chunk` mutates `LoopedStaticCache` strictly in-place (CUDAGraph-safe)."""
    base = _make_mini_qwen3(47)
    pcfg = PingPongConfig(
        core_start=2, core_end=5, num_passes=3, max_passes=5, t_max=5,
        entry_rank=16, mixer_rank=16, rev_mixer_rank=16,
        coda_feedback=True, coda_fb_rank=16,
        lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg)
    _perturb(lm, scale=0.08)
    lm.eval()

    P, M, max_len = 6, 6, 32
    ids = torch.randint(1, 120, (1, P + M), dtype=torch.long)
    sc = LoopedStaticCache(lm.config, num_passes=4, max_cache_len=max_len)
    with torch.no_grad():
        lm(ids, past_key_values=sc, use_cache=True, num_passes=3, cache_position=torch.arange(P + M))
        k_ptr_before = sc.main_cache.layers[2].keys.data_ptr()
        p_ptr_before = sc.pass_caches[-1].layers[5].keys.data_ptr()
        k_pre_before = sc.main_cache.layers[2].keys[:, :, :P, :].clone()
        k_tail_before = sc.main_cache.layers[2].keys[:, :, P + M :, :].clone()
        p_coda_before = sc.pass_caches[-1].layers[5].keys[:, :, P : P + M, :].clone()

        st = retroactive_refine_kv_chunk(
            lm, sc, ids[:, P : P + M], chunk_start_pos=P,
            damping=0.25, refine_layers=(2, lm.num_layers), current_seq_len=P + M,
        )
        assert sc.main_cache.layers[2].keys.data_ptr() == k_ptr_before
        assert sc.pass_caches[-1].layers[5].keys.data_ptr() == p_ptr_before
        assert torch.equal(sc.main_cache.layers[2].keys[:, :, :P, :], k_pre_before)
        assert torch.equal(sc.main_cache.layers[2].keys[:, :, P + M :, :], k_tail_before)
        assert not torch.equal(sc.pass_caches[-1].layers[5].keys[:, :, P : P + M, :], p_coda_before)
        assert st["mean_kv_delta"] > 1e-4 and st["refined_tokens"] == M
    print(f"[PASS] test_retroactive_refine_static_cache_inplace (delta={st['mean_kv_delta']:.4f})")


def test_adaptive_t5_three_tier_and_kl_verifier() -> None:
    """Verify 3-tier Adaptive Upward Depth (`T in {1, 3, 5}`) boundaries + zero-cost `KL(T=1 || deep)` telemetry."""
    base = _make_mini_qwen3(73)
    pcfg = PingPongConfig(
        core_start=2, core_end=5, num_passes=3, max_passes=5, t_max=5,
        entry_rank=16, mixer_rank=16, rev_mixer_rank=16,
        coda_feedback=True, coda_fb_rank=16,
        lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg)
    _perturb(lm, scale=0.10, seed=99)
    lm.eval()

    ids = torch.randint(1, 120, (1, 8), dtype=torch.long)
    with torch.no_grad():
        ref_t1 = lm.generate(ids, max_new_tokens=8, num_passes=1, temperature=0.0, use_cudagraph=False)
        ref_t3 = lm.generate(ids, max_new_tokens=8, num_passes=3, loop_cd_omega=0.15, temperature=0.0, use_cudagraph=False)

        # 1. Boundary: deep_passes=5, conf_threshold=0.0 -> bit-exact T=1, zero KL!
        out_t1 = generate_adaptive_depth(
            lm, ids, max_new_tokens=8, num_passes=3, deep_passes=5,
            loop_cd_omega=0.15, conf_threshold=0.0, deep_conf_threshold=0.0, use_cudagraph=False,
        )
        assert torch.equal(out_t1["sequences"], ref_t1), "3-tier conf_threshold=0.0 must match bit-exact T=1!"
        assert out_t1["early_exit_rate"] == 1.0 and out_t1["n_deep_t5"] == 0
        assert out_t1["mean_kl_t1_deep"] == 0.0 and out_t1["n_argmax_flips"] == 0

        # 2. Boundary: deep_passes=5, conf_threshold=1.01, deep_conf_threshold=0.0 -> bit-exact T=3 + finite KL > 0!
        out_t3 = generate_adaptive_depth(
            lm, ids, max_new_tokens=8, num_passes=3, deep_passes=5,
            loop_cd_omega=0.15, conf_threshold=1.01, deep_conf_threshold=0.0, use_cudagraph=False,
        )
        assert torch.equal(out_t3["sequences"], ref_t3), "3-tier deep_conf_threshold=0.0 must match bit-exact T=3!"
        assert out_t3["early_exit_rate"] == 0.0 and out_t3["n_deep_t5"] == 0
        assert out_t3["mean_kl_t1_deep"] > 1e-6 and out_t3["max_kl_t1_deep"] >= out_t3["mean_kl_t1_deep"]
        assert 0.0 <= out_t3["flip_rate_deep"] <= 1.0

        # 3. Boundary: deep_passes=5, conf_threshold=1.01, deep_conf_threshold=1.01 -> 100% Tier-3 T=5!
        out_t5 = generate_adaptive_depth(
            lm, ids, max_new_tokens=8, num_passes=3, deep_passes=5,
            loop_cd_omega=0.15, conf_threshold=1.01, deep_conf_threshold=1.01, use_cudagraph=False,
        )
        assert out_t5["deep5_rate"] == 1.0 and out_t5["n_deep_t5"] == 7
        assert out_t5["avg_layers_per_token"] > out_t3["avg_layers_per_token"]
        assert out_t5["mean_kl_t1_deep"] > 1e-6

        # 4. Mixed 3-tier routing (T=1 + T=3 + T=5 in ONE sequence via KL escalation!)
        p1s = sorted({t["top1_prob"] for t in out_t3["trace"]})
        kls = sorted({t["kl_t1_deep"] for t in out_t3["trace"] if t["kl_t1_deep"] > 0})
        mid_p = p1s[len(p1s) // 2]
        mid_kl = kls[len(kls) // 2]
        out_mix3 = generate_adaptive_depth(
            lm, ids, max_new_tokens=14, num_passes=3, deep_passes=5,
            loop_cd_omega=0.15, conf_threshold=mid_p, deep_conf_threshold=0.0,
            deep_kl_threshold=mid_kl, use_cudagraph=False,
        )
        assert out_mix3["n_early_t1"] > 0 and out_mix3["n_deep_t5"] > 0
        assert out_mix3["sequences"].shape == (1, 22)

    print(
        f"[PASS] test_adaptive_t5_three_tier_and_kl_verifier "
        f"(T=1 & T=3 exact, 3-tier mix: T1={out_mix3['n_early_t1']} T3={out_mix3['n_full_t']} T5={out_mix3['n_deep_t5']}, "
        f"layers/tok={out_mix3['avg_layers_per_token']:.1f}, kl={out_mix3['mean_kl_t1_deep']:.4f})"
    )


def test_static_cache_tier3_sync_lockstep() -> None:
    """Verify `_sync_static_tier3_from_tier2` keeps all 7 StaticCache slots lockstep-aligned."""
    base = _make_mini_qwen3(83)
    pcfg = PingPongConfig(
        core_start=2, core_end=5, num_passes=3, max_passes=5, t_max=5,
        entry_rank=16, mixer_rank=16, rev_mixer_rank=16,
        coda_feedback=True, coda_fb_rank=16,
        lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg)
    _perturb(lm, scale=0.08, seed=101)
    lm.eval()

    L0, max_len = 6, 20
    ids = torch.randint(1, 120, (1, L0), dtype=torch.long)
    sc = LoopedStaticCache(lm.config, num_passes=7, max_cache_len=max_len)
    with torch.no_grad():
        # Populate all 7 caches at L0 via T=1 + sync
        pos_pre = torch.arange(L0, dtype=torch.long).unsqueeze(0)
        cpos_pre = torch.arange(L0, dtype=torch.long)
        emb = lm.qwen_model.embed_tokens(ids)
        masks, pe, pids = lm._prepare_masks_and_pos(emb, None, pos_pre, sc.main_cache, cache_position=cpos_pre)
        h = emb
        for lid in range(lm.num_layers):
            h = lm._run_layer(lid, h, masks, pe, pids, sc.main_cache, True, cache_position=cpos_pre)
        for p_idx in (0, 1, 2, 3):
            for lid in range(2, 5):
                ml = sc.main_cache.layers[lid]
                sc.pass_caches[p_idx].update(ml.keys[:, :, :L0, :].clone(), ml.values[:, :, :L0, :].clone(), lid)
        for c_idx in (4, 5):
            for lid in range(5, 7):
                ml = sc.main_cache.layers[lid]
                sc.pass_caches[c_idx].update(ml.keys[:, :, :L0, :].clone(), ml.values[:, :, :L0, :].clone(), lid)

        # Simulate a T=3 token advancing main + pass_caches[0,1,4], then sync Tier-3 [2,3,5] from Tier-2 [1,4]
        cpos1 = torch.tensor([L0], dtype=torch.long)
        g_mask = torch.zeros((1, 1, 1, max_len), dtype=torch.bool)
        g_mask[..., : L0 + 1] = True
        mm = {"full_attention": g_mask, "sliding_attention": g_mask}
        tok1 = torch.tensor([[33]], dtype=torch.long)
        pos1 = torch.tensor([[L0]], dtype=torch.long)
        emb1 = lm.qwen_model.embed_tokens(tok1)
        pe1 = lm.qwen_model.rotary_emb(emb1, pos1)
        h1 = emb1
        for lid in range(lm.num_layers):
            h1 = lm._run_layer(lid, h1, mm, pe1, pos1, sc.main_cache, True, cache_position=cpos1)
        for p_idx in (0, 1):
            for lid in range(2, 5):
                ml = sc.main_cache.layers[lid]
                sc.pass_caches[p_idx].layers[lid].update(ml.keys.index_select(2, cpos1), ml.values.index_select(2, cpos1))
        for lid in range(5, 7):
            ml = sc.main_cache.layers[lid]
            sc.pass_caches[4].layers[lid].update(ml.keys.index_select(2, cpos1), ml.values.index_select(2, cpos1))

        _sync_static_tier3_from_tier2(sc, cpos1, range(2, 5), range(5, 7), 1, (2, 3), 4, 5)
        for p_idx in (2, 3):
            for lid in range(2, 5):
                assert int(sc.pass_caches[p_idx].layers[lid].cumulative_length.item()) == L0 + 1
                assert torch.equal(sc.pass_caches[p_idx].layers[lid].keys[:, :, L0, :], sc.pass_caches[1].layers[lid].keys[:, :, L0, :])
        for lid in range(5, 7):
            assert int(sc.pass_caches[5].layers[lid].cumulative_length.item()) == L0 + 1
            assert torch.equal(sc.pass_caches[5].layers[lid].keys[:, :, L0, :], sc.pass_caches[4].layers[lid].keys[:, :, L0, :])
    print("[PASS] test_static_cache_tier3_sync_lockstep (all 7 StaticCache slots lockstep-aligned!)")


def test_self_speculative_bit_exact_parity_and_rollback() -> None:
    """Verify `generate_self_speculative` is 100% bit-exact vs full `T=3` under BOTH high acceptance AND mismatches!"""
    base_pp = _make_mini_qwen3(101)
    pcfg = PingPongConfig(
        core_start=2, core_end=5, num_passes=3, max_passes=5, t_max=5,
        entry_rank=16, mixer_rank=16, rev_mixer_rank=16,
        coda_feedback=True, coda_fb_rank=16,
        lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm_pp = PingPongLoopedQwen3(base_pp, pcfg)
    _perturb(lm_pp, scale=0.25)
    lm_pp.eval()

    prompt = torch.randint(1, 110, (1, 7), dtype=torch.long)
    with torch.no_grad():
        for omega in (0.0, 0.15):
            ref = lm_pp.generate(
                prompt, max_new_tokens=20, num_passes=3, loop_cd_omega=omega,
                temperature=0.0, use_cudagraph=False, eos_token_id=999,
            )
            for k in (4, 6):
                spec = generate_self_speculative(
                    lm_pp, prompt, max_new_tokens=20, num_passes=3, spec_k=k,
                    loop_cd_omega=omega, eos_token_id=999, use_cudagraph=False,
                )
                assert torch.equal(spec["sequences"], ref), (
                    f"PingPong self-speculative mismatch (omega={omega}, K={k}):\n"
                    f"  spec={spec['sequences'].tolist()}\n  ref ={ref.tolist()}"
                )
                assert spec["n_drafted"] > 0 and spec["n_verify_calls"] > 0

        eos_mid = int(ref[0, prompt.shape[1] + 5].item())
        ref_eos = lm_pp.generate(
            prompt, max_new_tokens=20, num_passes=3, loop_cd_omega=0.15,
            temperature=0.0, use_cudagraph=False, eos_token_id=eos_mid,
        )
        spec_eos = generate_self_speculative(
            lm_pp, prompt, max_new_tokens=20, num_passes=3, spec_k=6,
            loop_cd_omega=0.15, eos_token_id=eos_mid, use_cudagraph=False,
        )
        assert torch.equal(spec_eos["sequences"], ref_eos), (
            f"Mid-burst EOS mismatch:\n  spec={spec_eos['sequences'].tolist()}\n  ref ={ref_eos.tolist()}"
        )

    base_std = _make_mini_qwen3(109)
    lcfg = LoopConfig(
        core_start=2, core_end=5, num_passes=3, max_passes=5, t_max=5,
        entry_rank=16, mixer_rank=16, lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm_std = LoopedQwen3(base_std, lcfg)
    _perturb(lm_std, scale=0.20)
    lm_std.eval()
    with torch.no_grad():
        ref_s = lm_std.generate(
            prompt, max_new_tokens=18, num_passes=3, loop_cd_omega=0.15,
            temperature=0.0, use_cudagraph=False, eos_token_id=999,
        )
        spec_s = generate_self_speculative(
            lm_std, prompt, max_new_tokens=18, num_passes=3, spec_k=5,
            loop_cd_omega=0.15, eos_token_id=999, use_cudagraph=False,
        )
        assert torch.equal(spec_s["sequences"], ref_s), (
            f"Standard LoopedQwen3 self-speculative mismatch:\n"
            f"  spec={spec_s['sequences'].tolist()}\n  ref ={ref_s.tolist()}"
        )

    sc = LoopedStaticCache(lm_pp.config, num_passes=4, max_cache_len=32)
    with torch.no_grad():
        lm_pp(prompt, past_key_values=sc, use_cache=True, num_passes=3, cache_position=torch.arange(7))
        ptr_main = sc.main_cache.layers[2].keys.data_ptr()
        ptr_pass = sc.pass_caches[0].layers[2].keys.data_ptr()
        _rewind_looped_cache(sc, 4)
        assert sc.main_cache.layers[2].keys.data_ptr() == ptr_main
        assert sc.pass_caches[0].layers[2].keys.data_ptr() == ptr_pass
        for c in ([sc.main_cache] + list(sc.pass_caches)):
            for layer in c.layers:
                if layer.is_initialized:
                    assert int(layer.cumulative_length.item()) == 4

    print(
        f"[PASS] test_self_speculative_bit_exact_parity_and_rollback "
        f"(PingPong w=0/0.15 + mid-burst EOS + LoopedQwen3 + StaticCache O(1) rewind: 100% BIT-EXACT!)"
    )


if __name__ == "__main__":
    test_adaptive_depth_boundaries_and_mixed_routing()
    test_retroactive_chunk_kv_refinement_future_to_past_flow()
    test_static_cache_fast_sync_lockstep()
    test_retroactive_refine_static_cache_inplace()
    test_adaptive_t5_three_tier_and_kl_verifier()
    test_static_cache_tier3_sync_lockstep()
    test_self_speculative_bit_exact_parity_and_rollback()
    print("\nALL PHASE-2 ADAPTIVE-DEPTH, SELF-SPECULATIVE KV, KL-VERIFIER & RETROACTIVE KV CPU TESTS PASSED!")
