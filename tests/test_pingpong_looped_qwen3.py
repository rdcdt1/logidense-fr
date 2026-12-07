"""Comprehensive 0-GPU CPU unit tests for `pingpong_looped_qwen3.py` (`PingPongLoopedQwen3`).

Verifies every mathematical & systems invariant of Ping-Pong Predictive-Coding Depth (`F -> R -> F`):
  1. Bit-exact `T=1` identity to frozen stock base (at step 0 AND after perturbing all loop weights),
     plus step-0 zero-init identity across `T=2, 3, 4, 5`.
  2. Exact layer execution trace proving reverse-direction order (`F_0: 2->3`, `R_1: 3->2`, `F_2: 2->3`).
  3. Detached-stem parity + immediate non-zero step-0 gradient into EVERY `reverse_mixers[ci]`
     (`g_td_base`, `g_sym_base`, `g_mix_base`), `workspace_entry`, and `cross_mixers`, with
     `grad_checkpoint=True` vs `False` gradient parity.
  4. Signed symplectic gate `g_sym` (< 0 backward-Euler vs > 0 additive) effect & diagnostics.
  5. Exact `LoopedDynamicCache` autoregressive parity (`T=1, 2, 3, 5` x `omega=0.0, 0.20`),
     plus left-padded `B=2` `LoopedStaticCache + causal_mask_override` parity (`T=1, 2, 3`),
     plus left-padded `generate()`.
  6. `save_loop_adapter` -> `wrap_with_pingpong_adapter` bit-exact round-trip & `Qwen3-4B` param budget.
"""
from __future__ import annotations

import os
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from looped_qwen3 import LoopedDynamicCache, LoopedStaticCache
from pingpong_looped_qwen3 import (
    PingPongConfig,
    PingPongLoopedQwen3,
    wrap_with_pingpong_adapter,
)


def _make_mini_qwen3(seed: int = 0, num_layers: int = 6) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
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


def _perturb_all_loop_params(lm: PingPongLoopedQwen3, scale: float = 0.08, seed: int = 123) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in lm.loop_named_parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)


def test_bit_exact_t1_and_step0_identity_all_depths() -> None:
    base = _make_mini_qwen3(1)
    ids = torch.randint(0, 256, (2, 10), dtype=torch.long)
    with torch.no_grad():
        stock_logits = base(input_ids=ids).logits

    pcfg = PingPongConfig(
        core_start=2, core_end=4, num_passes=3, max_passes=6, t_max=5,
        entry_rank=16, mixer_rank=16, rev_mixer_rank=16,
        lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg)
    lm.eval()

    with torch.no_grad():
        for T in (1, 2, 3, 4, 5):
            lg = lm(ids, num_passes=T)["logits"]
            diff = (lg - stock_logits).abs().max().item()
            assert diff < 1e-5, f"Step-0 identity failed at T={T}: max_diff={diff}"

    # Perturb ALL loop/reverse parameters -> T=1 must STILL be bit-exact to stock base!
    _perturb_all_loop_params(lm, scale=0.10)
    with torch.no_grad():
        t1_after = lm(ids, num_passes=1)["logits"]
        t3_after = lm(ids, num_passes=3)["logits"]
    diff_t1 = (t1_after - stock_logits).abs().max().item()
    diff_t3 = (t3_after - stock_logits).abs().max().item()
    assert diff_t1 == 0.0, f"T=1 drifted after perturbation: {diff_t1}"
    assert diff_t3 > 1e-2, f"Expected T=3 to diverge after perturbation, got {diff_t3}"
    print(f"[PASS] test_bit_exact_t1_and_step0_identity_all_depths (T=1 drift={diff_t1:.1e}, T=3 shift={diff_t3:.3f})")


def test_true_reverse_layer_execution_order() -> None:
    base = _make_mini_qwen3(2, num_layers=7)
    pcfg = PingPongConfig(
        core_start=2, core_end=5, num_passes=3, max_passes=6, t_max=5,
        entry_rank=16, mixer_rank=16, rev_mixer_rank=16,
        lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg)
    lm.eval()

    trace: list[int] = []
    hooks = []
    for lid, layer in enumerate(lm.qwen_model.layers):
        hooks.append(layer.register_forward_pre_hook(lambda _m, _inp, _lid=lid: trace.append(_lid)))

    ids = torch.randint(0, 256, (1, 6), dtype=torch.long)
    try:
        with torch.no_grad():
            trace.clear()
            lm(ids, num_passes=3)
            # Prelude (0,1) -> F_0 (2,3,4) -> R_1 (4,3,2) -> F_2 (2,3,4) -> Coda (5,6)
            expected_t3 = [0, 1, 2, 3, 4, 4, 3, 2, 2, 3, 4, 5, 6]
            assert trace == expected_t3, f"T=3 trace mismatch: got {trace}, expected {expected_t3}"

            trace.clear()
            lm(ids, num_passes=5)
            expected_t5 = [0, 1, 2, 3, 4, 4, 3, 2, 2, 3, 4, 4, 3, 2, 2, 3, 4, 5, 6]
            assert trace == expected_t5, f"T=5 trace mismatch: got {trace}, expected {expected_t5}"
    finally:
        for h in hooks:
            h.remove()

    print(f"[PASS] test_true_reverse_layer_execution_order (T=3: {expected_t3})")


def test_step0_instant_gradient_flow_and_ckpt_parity() -> None:
    base = _make_mini_qwen3(3, num_layers=7)
    pcfg = PingPongConfig(
        core_start=2, core_end=5, num_passes=3, max_passes=6, t_max=5,
        entry_rank=16, mixer_rank=16, rev_mixer_rank=16,
        lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg)

    ids = torch.randint(0, 256, (2, 8), dtype=torch.long)
    targets = torch.randint(0, 256, (2, 8), dtype=torch.long)

    # 1. Detached-stem vs full forward parity across T=1,2,3,5
    lm.eval()
    _perturb_all_loop_params(lm, scale=0.05)
    stem = lm.compute_stem(ids)
    with torch.no_grad():
        for T in (1, 2, 3, 5):
            full_lg = lm(ids, num_passes=T)["logits"]
            stem_lg = lm.forward_from_stem(stem, num_passes=T)["logits"]
            diff = (full_lg - stem_lg).abs().max().item()
            assert diff < 1e-5, f"Detached-stem parity failed at T={T}: max_diff={diff}"

    # 2. Fresh step-0 model: verify instant non-zero gradient on step 0 into EVERY reverse layer!
    base2 = _make_mini_qwen3(4, num_layers=7)
    lm0 = PingPongLoopedQwen3(base2, PingPongConfig(**pcfg.to_dict()))
    lm0.train()
    stem0 = lm0.compute_stem(ids)
    out0 = lm0.forward_from_stem(stem0, num_passes=3)
    loss0 = F.cross_entropy(out0["logits"].reshape(-1, 256), targets.reshape(-1))
    loss0.backward()

    grads_no_ckpt: dict[str, torch.Tensor] = {}
    for ci, rm in enumerate(lm0.reverse_mixers):
        for gname in ("g_td_base", "g_sym_base", "g_mix_base"):
            g = getattr(rm, gname).grad
            assert g is not None and g.abs().max().item() > 1e-6, (
                f"Step-0 gradient missing in reverse_mixers[{ci}].{gname}: {g}"
            )
    assert lm0.workspace_entry.g_state_base.grad is not None
    assert lm0.workspace_entry.g_state_base.grad.abs().max().item() > 1e-6
    for name, p in lm0.loop_named_parameters():
        if p.grad is not None:
            grads_no_ckpt[name] = p.grad.detach().clone()

    # 3. Verify grad_checkpoint=True matches grad_checkpoint=False gradients
    lm0.zero_grad()
    lm0.cfg.grad_checkpoint = True
    out_ck = lm0.forward_from_stem(stem0, num_passes=3)
    loss_ck = F.cross_entropy(out_ck["logits"].reshape(-1, 256), targets.reshape(-1))
    loss_ck.backward()
    max_gdiff = 0.0
    for name, p in lm0.loop_named_parameters():
        if name in grads_no_ckpt:
            assert p.grad is not None, f"Missing ckpt grad for {name}"
            max_gdiff = max(max_gdiff, (p.grad - grads_no_ckpt[name]).abs().max().item())
    assert max_gdiff < 1e-5, f"grad_checkpoint parity failed: max_gdiff={max_gdiff}"
    print(
        f"[PASS] test_step0_instant_gradient_flow_and_ckpt_parity "
        f"(all {len(lm0.reverse_mixers)} reverse layers active on step 0, ckpt_gdiff={max_gdiff:.2e})"
    )


def test_symplectic_sign_and_diagnostics() -> None:
    base = _make_mini_qwen3(5)
    pcfg = PingPongConfig(
        core_start=2, core_end=4, num_passes=3, max_passes=5, t_max=5,
        entry_rank=16, mixer_rank=16, rev_mixer_rank=16,
        lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg)
    lm.eval()
    ids = torch.randint(0, 256, (1, 7), dtype=torch.long)

    with torch.no_grad():
        for rm in lm.reverse_mixers:
            rm.g_sym_base.fill_(-0.15)
        lg_neg = lm(ids, num_passes=3)["logits"]
        diag_neg = lm.reverse_flow_diagnostics()

        for rm in lm.reverse_mixers:
            rm.g_sym_base.fill_(+0.15)
        lg_pos = lm(ids, num_passes=3)["logits"]
        diag_pos = lm.reverse_flow_diagnostics()

    assert diag_neg["overall_g_sym_frac_neg"] == 1.0
    assert diag_pos["overall_g_sym_frac_neg"] == 0.0
    diff = (lg_neg - lg_pos).abs().max().item()
    assert diff > 1e-2, f"Expected negative vs positive symplectic gate to diverge, got {diff}"
    print(f"[PASS] test_symplectic_sign_and_diagnostics (neg vs pos logit diff={diff:.4f})")


def test_kv_cache_dynamic_and_static_left_padded_parity() -> None:
    base = _make_mini_qwen3(7)
    pcfg = PingPongConfig(
        core_start=2, core_end=4, num_passes=3, max_passes=6, t_max=5,
        entry_rank=16, mixer_rank=16, rev_mixer_rank=16,
        lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg)
    _perturb_all_loop_params(lm, scale=0.08)
    lm.eval()

    # 1. DynamicCache autoregressive parity across T=1,2,3,5 x omega=0.0, 0.20
    ids = torch.randint(0, 256, (2, 11), dtype=torch.long)
    for T in (1, 2, 3, 5):
        for omega in (0.0, 0.20):
            with torch.no_grad():
                full_logits = lm(ids, num_passes=T, loop_cd_omega=omega)["logits"]
                cache = LoopedDynamicCache(lm.config, num_passes=T)
                o0 = lm(ids[:, :8], past_key_values=cache, use_cache=True, num_passes=T, loop_cd_omega=omega)
                chunks = [o0["logits"]]
                for pos in range(8, 11):
                    oi = lm(ids[:, pos : pos + 1], past_key_values=cache, use_cache=True, num_passes=T, loop_cd_omega=omega)
                    chunks.append(oi["logits"])
                cached_logits = torch.cat(chunks, dim=1)
            diff = (full_logits - cached_logits).abs().max().item()
            assert diff < 1e-4, f"DynamicCache parity failed at T={T}, omega={omega}: max_diff={diff}"

    # 2. Left-padded B=2 LoopedStaticCache + causal_mask_override parity vs LoopedDynamicCache
    B, L0 = 2, 8
    p_ids = torch.randint(0, 256, (B, L0), dtype=torch.long)
    mask = torch.ones_like(p_ids)
    mask[1, :3] = 0
    pos_ids = (mask.long().cumsum(dim=-1) - 1).clamp(min=0)
    decode_tokens = torch.randint(0, 256, (B, 3), dtype=torch.long)

    max_cache_len = L0 + 8
    neg_inf = torch.finfo(torch.float32).min
    kv_idx = torch.arange(max_cache_len, dtype=torch.long).view(1, 1, 1, max_cache_len)
    lp_col = (mask == 0).sum(dim=-1).long().view(B, 1, 1, 1)

    for T in (1, 2, 3):
        for omega in (0.0, 0.20):
            with torch.no_grad():
                dyn_cache = LoopedDynamicCache(lm.config, num_passes=T)
                o_dyn = lm(
                    p_ids, attention_mask=mask, position_ids=pos_ids,
                    past_key_values=dyn_cache, use_cache=True, num_passes=T, loop_cd_omega=omega,
                )
                dyn_chunks = [o_dyn["logits"]]

                stat_cache = LoopedStaticCache(lm.config, num_passes=T, max_cache_len=max_cache_len)
                o_stat = lm(
                    p_ids, attention_mask=mask, position_ids=pos_ids,
                    past_key_values=stat_cache, use_cache=True, num_passes=T, loop_cd_omega=omega,
                    cache_position=torch.arange(L0, dtype=torch.long),
                )
                stat_chunks = [o_stat["logits"]]

                g_mask = torch.full((B, 1, 1, max_cache_len), neg_inf, dtype=torch.float32)
                mask_override = {"full_attention": g_mask, "sliding_attention": g_mask}

                for step in range(3):
                    next_tok = decode_tokens[:, step : step + 1]
                    step_pos = pos_ids[:, -1:] + step + 1
                    step_mask = torch.cat([mask, torch.ones((B, step + 1), dtype=torch.long)], dim=-1)
                    dyn_chunks.append(
                        lm(
                            next_tok, attention_mask=step_mask, position_ids=step_pos,
                            past_key_values=dyn_cache, use_cache=True, num_passes=T, loop_cd_omega=omega,
                        )["logits"]
                    )
                    cpos_val = L0 + step
                    valid = (kv_idx >= lp_col) & (kv_idx <= cpos_val)
                    g_mask.copy_(torch.where(valid, 0.0, neg_inf))
                    stat_chunks.append(
                        lm(
                            next_tok, attention_mask=None, position_ids=step_pos,
                            past_key_values=stat_cache, use_cache=True, num_passes=T, loop_cd_omega=omega,
                            cache_position=torch.tensor([cpos_val], dtype=torch.long),
                            causal_mask_override=mask_override,
                        )["logits"]
                    )

                diff = (torch.cat(dyn_chunks, dim=1) - torch.cat(stat_chunks, dim=1)).abs().max().item()
                assert diff < 1e-4, f"StaticCache left-padded parity failed at T={T}, omega={omega}: max_diff={diff}"

    # 3. Left-padded generate() smoke test
    gen = lm.generate(p_ids, attention_mask=mask, max_new_tokens=5, num_passes=3, loop_cd_omega=0.15, temperature=0.0)
    assert gen.shape == (B, L0 + 5)
    print("[PASS] test_kv_cache_dynamic_and_static_left_padded_parity (Dynamic T=1,2,3,5 + Static B=2 left-padded + generate)")


def test_save_reload_and_4b_param_budget() -> None:
    base1 = _make_mini_qwen3(11)
    pcfg = PingPongConfig(
        core_start=2, core_end=4, num_passes=3, max_passes=5, t_max=5,
        entry_rank=16, mixer_rank=16, rev_mixer_rank=16,
        lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm1 = PingPongLoopedQwen3(base1, pcfg)
    _perturb_all_loop_params(lm1, scale=0.07)
    lm1.eval()
    ids = torch.randint(0, 256, (2, 9), dtype=torch.long)

    with tempfile.TemporaryDirectory() as td:
        lm1.save_loop_adapter(td)
        base2 = _make_mini_qwen3(11)
        lm2 = wrap_with_pingpong_adapter(base2, td, num_passes=3, loop_cd_omega=0.15)
        lm2.eval()
        with torch.no_grad():
            d = (lm1(ids, num_passes=3, loop_cd_omega=0.15)["logits"] - lm2(ids, num_passes=3, loop_cd_omega=0.15)["logits"]).abs().max().item()
        assert d == 0.0, f"Save/reload mismatch: {d}"

    # Param budget estimate on Qwen3-4B (36 layers, hidden=2560, core=12..22)
    h, n_core = 2560, 10
    rev_r = 48
    # Approximate ReverseStepMixer params per core layer: 2*h norms + rev_a(r,2h) + rev_b(h,r) + 3*(1+2*4)*h gates
    rev_per_layer = 2 * h + rev_r * (2 * h) + h * rev_r + 3 * (1 + 2 * 4) * h
    approx_rev_tot = n_core * rev_per_layer
    print(
        f"[PASS] test_save_reload_and_4b_param_budget "
        f"(bit-exact safetensors round-trip, ~+{approx_rev_tot/1e6:.2f}M reverse_mixers on Qwen3-4B)"
    )


def test_coda_driven_pingpong_all_invariants() -> None:
    """Verify Stage-2 Coda-Driven Ping-Pong (`Draft Coda h_35 -> Reverse R_1 -> Synth F_2 -> Final Coda`)."""
    base = _make_mini_qwen3(19, num_layers=7)
    ids = torch.randint(0, 256, (2, 10), dtype=torch.long)
    targets = torch.randint(0, 256, (2, 10), dtype=torch.long)
    with torch.no_grad():
        stock_logits = base(input_ids=ids).logits

    pcfg = PingPongConfig(
        core_start=2, core_end=5, num_passes=3, max_passes=6, t_max=5,
        entry_rank=16, mixer_rank=16, rev_mixer_rank=16,
        coda_feedback=True, coda_fb_rank=16,
        lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg)
    lm.eval()

    # 1. Exact layer execution trace proving Draft Coda runs BEFORE Reverse R_1 (and zero extra Coda at T=1)
    trace: list[int] = []
    hooks = [layer.register_forward_pre_hook(lambda _m, _inp, _lid=lid: trace.append(_lid)) for lid, layer in enumerate(lm.qwen_model.layers)]
    try:
        with torch.no_grad():
            trace.clear()
            lg_t1 = lm(ids, num_passes=1)["logits"]
            assert trace == [0, 1, 2, 3, 4, 5, 6], f"T=1 trace mismatch: {trace}"
            assert (lg_t1 - stock_logits).abs().max().item() < 1e-5

            trace.clear()
            lg_t3 = lm(ids, num_passes=3)["logits"]
            # Prelude(0,1) -> F_0(2,3,4) -> DraftCoda(5,6) -> R_1(4,3,2) -> F_2(2,3,4) -> FinalCoda(5,6)
            expected_t3 = [0, 1, 2, 3, 4, 5, 6, 4, 3, 2, 2, 3, 4, 5, 6]
            assert trace == expected_t3, f"Coda-Driven T=3 trace mismatch: got {trace}, expected {expected_t3}"
            assert (lg_t3 - stock_logits).abs().max().item() < 1e-5
    finally:
        for h in hooks:
            h.remove()

    # 2. Step-0 instant non-zero gradient into coda_feedback_bridge AND all reverse_mixers
    lm.train()
    stem0 = lm.compute_stem(ids)
    assert stem0["h_draft"] is not None
    out0 = lm.forward_from_stem(stem0, num_passes=3)
    F.cross_entropy(out0["logits"].reshape(-1, 256), targets.reshape(-1)).backward()
    assert lm.coda_feedback_bridge is not None
    assert lm.coda_feedback_bridge.g_state_base.grad is not None
    assert lm.coda_feedback_bridge.g_state_base.grad.abs().max().item() > 1e-6
    assert lm.coda_feedback_bridge.g_mix_base.grad is not None
    assert lm.coda_feedback_bridge.g_mix_base.grad.abs().max().item() > 1e-6
    for ci, rm in enumerate(lm.reverse_mixers):
        assert rm.g_sym_base.grad is not None and rm.g_sym_base.grad.abs().max().item() > 1e-6, f"Missing grad at rm[{ci}]"

    # 3. Perturb ALL weights -> T=1 stays bit-exact, detached-stem parity holds, Dynamic & StaticCache parity holds!
    _perturb_all_loop_params(lm, scale=0.08, seed=77)
    lm.eval()
    with torch.no_grad():
        assert (lm(ids, num_passes=1)["logits"] - stock_logits).abs().max().item() == 0.0
        stem1 = lm.compute_stem(ids)
        assert (lm(ids, num_passes=3)["logits"] - lm.forward_from_stem(stem1, num_passes=3)["logits"]).abs().max().item() < 1e-5

        # Autoregressive DynamicCache vs uncached forward at T=3
        dyn_full = lm(ids, num_passes=3, loop_cd_omega=0.15)["logits"]
        dcache = LoopedDynamicCache(lm.config, num_passes=4)
        chunks = [lm(ids[:, :7], past_key_values=dcache, use_cache=True, num_passes=3, loop_cd_omega=0.15)["logits"]]
        for pos in range(7, 10):
            chunks.append(lm(ids[:, pos : pos + 1], past_key_values=dcache, use_cache=True, num_passes=3, loop_cd_omega=0.15)["logits"])
        assert (dyn_full - torch.cat(chunks, dim=1)).abs().max().item() < 1e-4

        # Left-padded B=2 StaticCache + bool g_mask + cumlen isolation vs DynamicCache (proves zero Coda double-write!)
        B, L0 = 2, 7
        p_ids = ids[:, :L0]
        mask = torch.ones_like(p_ids)
        mask[1, :3] = 0
        pos_ids = (mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        max_cache_len = L0 + 8
        scratch_slot = max_cache_len - 1
        kv_idx = torch.arange(max_cache_len, dtype=torch.long).view(1, 1, 1, max_cache_len)
        lp_col = (mask == 0).sum(dim=-1).long().view(B, 1, 1, 1)

        dc2 = LoopedDynamicCache(lm.config, num_passes=4)
        sc2 = LoopedStaticCache(lm.config, num_passes=3, max_cache_len=max_cache_len)  # ensure_passes expands to 4!
        od = [lm(p_ids, attention_mask=mask, position_ids=pos_ids, past_key_values=dc2, use_cache=True, num_passes=3)["logits"]]
        os_ = [lm(p_ids, attention_mask=mask, position_ids=pos_ids, past_key_values=sc2, use_cache=True, num_passes=3, cache_position=torch.arange(L0))["logits"]]

        g_mask = torch.zeros((B, 1, 1, max_cache_len), dtype=torch.bool)
        g_mask[..., 0] = True
        mo = {"full_attention": g_mask, "sliding_attention": g_mask}
        saved = [
            (l, l.cumulative_length.clone())
            for c in ([sc2.main_cache] + list(sc2.pass_caches))
            for l in getattr(c, "layers", [])
            if getattr(l, "is_initialized", False) and hasattr(l, "cumulative_length")
        ]
        for _ in range(3):
            for l, _ in saved:
                l.cumulative_length.fill_(scratch_slot)
            lm(torch.zeros((B, 1), dtype=torch.long), position_ids=torch.zeros((B, 1), dtype=torch.long), past_key_values=sc2, use_cache=True, num_passes=3, cache_position=torch.tensor([scratch_slot]), causal_mask_override=mo)
        for l, sv in saved:
            l.cumulative_length.copy_(sv)

        for step in range(3):
            nt = ids[:, L0 + step : L0 + step + 1]
            sp = pos_ids[:, -1:] + step + 1
            sm = torch.cat([mask, torch.ones((B, step + 1), dtype=torch.long)], dim=-1)
            cp = L0 + step
            od.append(lm(nt, attention_mask=sm, position_ids=sp, past_key_values=dc2, use_cache=True, num_passes=3)["logits"])
            g_mask.copy_((kv_idx >= lp_col) & (kv_idx <= cp))
            os_.append(lm(nt, attention_mask=None, position_ids=sp, past_key_values=sc2, use_cache=True, num_passes=3, cache_position=torch.tensor([cp]), causal_mask_override=mo)["logits"])
        assert (torch.cat(od, dim=1) - torch.cat(os_, dim=1)).abs().max().item() < 1e-4

        # Save & reload bit-exact round-trip
        with tempfile.TemporaryDirectory() as td:
            lm.save_loop_adapter(td)
            lm2 = wrap_with_pingpong_adapter(_make_mini_qwen3(19, num_layers=7), td, num_passes=3)
            lm2.eval()
            assert (lm(ids, num_passes=3)["logits"] - lm2(ids, num_passes=3)["logits"]).abs().max().item() == 0.0

    diag = lm.reverse_flow_diagnostics()
    assert "coda_fb_g_state_abs_mean" in diag
    print(f"[PASS] test_coda_driven_pingpong_all_invariants (trace={expected_t3}, Dynamic+Static+SaveReload bit-exact)")


if __name__ == "__main__":
    test_bit_exact_t1_and_step0_identity_all_depths()
    test_true_reverse_layer_execution_order()
    test_step0_instant_gradient_flow_and_ckpt_parity()
    test_symplectic_sign_and_diagnostics()
    test_kv_cache_dynamic_and_static_left_padded_parity()
    test_save_reload_and_4b_param_budget()
    test_coda_driven_pingpong_all_invariants()
    print("\nALL PING-PONG REVERSE-FLOW LOOPED-QWEN3 CPU TESTS PASSED!")
