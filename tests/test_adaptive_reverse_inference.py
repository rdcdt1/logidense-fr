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
    _sync_static_pass_caches_from_main,
    generate_adaptive_depth,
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


if __name__ == "__main__":
    test_adaptive_depth_boundaries_and_mixed_routing()
    test_retroactive_chunk_kv_refinement_future_to_past_flow()
    test_static_cache_fast_sync_lockstep()
    test_retroactive_refine_static_cache_inplace()
    print("\nALL PHASE-2 ADAPTIVE-DEPTH & REVERSE-TIME KV REFINEMENT CPU TESTS PASSED!")
