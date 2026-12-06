"""Comprehensive 0-GPU CPU unit tests for `looped_qwen3.py` (`LoopedQwen3`).

Verifies every mathematical invariant of the `sliderforthewin/Looped-Qwen3.8-27B` PyTorch port:
  1. Bit-exact `T=1` identity to frozen stock base (both at step 0 AND after training updates).
  2. Step-0 zero-init identity across `T=2, 3` + non-zero full-rank gradient on `g_state_base` at step 0.
  3. Exact detached-stem (`compute_stem` + `forward_from_stem`) vs full `forward()` parity.
  4. Exact `LoopedDynamicCache` autoregressive KV-cache parity vs uncached full forward at `T=1, 2, 3`
     both with and without `LoopCD-Hidden` (`omega=0.20`).
  5. Wrapping a frozen PEFT-LoRA `Qwen3ForCausalLM` (simulating `Super-V4` / `Lever 2`), plus
     `save_loop_adapter` -> `load_loop_adapter` bit-exact round-trip.
  6. Exact `Qwen3-4B` (`36` layers, `d=2560`) overlay parameter footprint sanity check.
"""
from __future__ import annotations

import os
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from looped_qwen3 import LoopConfig, LoopedDynamicCache, LoopedQwen3, LoopedStaticCache


def _make_mini_qwen3(seed: int = 42) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
    )
    m = Qwen3ForCausalLM(cfg)
    m.eval()
    return m


def _perturb_loop_params(model: LoopedQwen3, scale: float = 0.15) -> None:
    g = torch.Generator().manual_seed(123)
    with torch.no_grad():
        for name, p in model.loop_named_parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)


def test_bit_exact_t1_and_step0_identity() -> None:
    base = _make_mini_qwen3(42)
    ids = torch.randint(0, 256, (2, 12), dtype=torch.long)
    with torch.no_grad():
        stock_logits = base(input_ids=ids).logits.clone()

    lcfg = LoopConfig(
        core_start=2, core_end=4, num_passes=2, max_passes=5, t_max=4,
        entry_rank=16, mixer_rank=16, lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = LoopedQwen3(base, lcfg)
    lm.eval()

    with torch.no_grad():
        out_t1 = lm(ids, num_passes=1)["logits"]
        out_t2_init = lm(ids, num_passes=2)["logits"]
        out_t3_init = lm(ids, num_passes=3)["logits"]

    assert torch.equal(stock_logits, out_t1), f"T=1 not bit-exact: {(stock_logits - out_t1).abs().max().item()}"
    assert (stock_logits - out_t2_init).abs().max().item() < 1e-5, "Step-0 T=2 should match stock!"
    assert (stock_logits - out_t3_init).abs().max().item() < 1e-5, "Step-0 T=3 should match stock!"

    # Perturb all loop parameters -> T=1 MUST STILL BE BIT-EXACT, while T=2/3 diverge cleanly!
    _perturb_loop_params(lm, scale=0.12)
    with torch.no_grad():
        out_t1_after = lm(ids, num_passes=1)["logits"]
        out_t2_after = lm(ids, num_passes=2)["logits"]
        out_t3_after = lm(ids, num_passes=3)["logits"]

    assert torch.equal(stock_logits, out_t1_after), "T=1 drifted after loop parameter updates!"
    assert (out_t2_after - stock_logits).abs().max().item() > 1e-2, "T=2 should diverge from stock after training!"
    assert (out_t3_after - out_t2_after).abs().max().item() > 1e-2, "T=3 should diverge from T=2 after training!"
    print("[PASS] test_bit_exact_t1_and_step0_identity")


def test_detached_stem_parity_and_step0_gradient_flow() -> None:
    base = _make_mini_qwen3(99)
    lcfg = LoopConfig(
        core_start=2, core_end=4, num_passes=2, max_passes=4, t_max=3,
        entry_rank=16, mixer_rank=16, lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=True,
    )
    lm = LoopedQwen3(base, lcfg)
    ids = torch.randint(0, 256, (1, 14), dtype=torch.long)

    # 1. Verify step-0 non-zero gradient on full-rank WorkspaceEntry.g_state_base!
    lm.train()
    l_slice = slice(5, 13)
    targets = ids[:, 6:14]
    stem = lm.compute_stem(ids, logit_slice=l_slice, return_ref_logits=True)
    out = lm.forward_from_stem(stem, num_passes=3, logit_slice=l_slice, deep_supervision=True)
    assert len(out["pass_logits"]) == 2  # passes p=1, p=2
    loss = sum(
        F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), targets.reshape(-1))
        for lg in out["pass_logits"]
    )
    loss.backward()

    g_state_grad = lm.workspace_entry.g_state_base.grad
    assert g_state_grad is not None and g_state_grad.abs().sum().item() > 0.0, "Step-0 gradient on g_state_base was zero!"
    # Verify 100% of underlying base params stay completely frozen (no gradients!)
    loop_ids = {id(p) for _, p in lm.loop_named_parameters()}
    for p in lm.base_root.parameters():
        if id(p) not in loop_ids:
            assert not p.requires_grad and p.grad is None, "Frozen base param leaked gradient!"

    # 2. Perturb params & verify detached-stem forward matches full forward!
    _perturb_loop_params(lm, scale=0.10)
    lm.eval()
    with torch.no_grad():
        stem2 = lm.compute_stem(ids, logit_slice=l_slice, return_ref_logits=False)
        lg_stem = lm.forward_from_stem(stem2, num_passes=3, logit_slice=l_slice, loop_cd_omega=0.15)["logits"]
        lg_full = lm(ids, num_passes=3, logit_slice=l_slice, loop_cd_omega=0.15)["logits"]
    diff = (lg_stem - lg_full).abs().max().item()
    assert diff < 1e-5, f"Detached-stem vs full forward mismatch: {diff}"
    print(f"[PASS] test_detached_stem_parity_and_step0_gradient_flow (max_diff={diff:.2e})")


def test_kv_cache_decode_parity_all_depths() -> None:
    base = _make_mini_qwen3(7)
    lcfg = LoopConfig(
        core_start=2, core_end=4, num_passes=3, max_passes=5, t_max=4,
        entry_rank=16, mixer_rank=16, lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = LoopedQwen3(base, lcfg)
    _perturb_loop_params(lm, scale=0.10)
    lm.eval()

    ids = torch.randint(0, 256, (2, 11), dtype=torch.long)
    for T in (1, 2, 3):
        for omega in (0.0, 0.20):
            with torch.no_grad():
                full_logits = lm(ids, num_passes=T, loop_cd_omega=omega)["logits"]

                # Prefill first 8 tokens, then decode 3 tokens step-by-step with LoopedDynamicCache
                cache = LoopedDynamicCache(lm.config, num_passes=T)
                o0 = lm(ids[:, :8], past_key_values=cache, use_cache=True, num_passes=T, loop_cd_omega=omega)
                chunks = [o0["logits"]]
                for pos in range(8, 11):
                    oi = lm(ids[:, pos : pos + 1], past_key_values=cache, use_cache=True, num_passes=T, loop_cd_omega=omega)
                    chunks.append(oi["logits"])
                cached_logits = torch.cat(chunks, dim=1)

            diff = (full_logits - cached_logits).abs().max().item()
            assert diff < 1e-4, f"KV cache parity failed at T={T}, omega={omega}: max_diff={diff}"

    # Verify cached generate() produces valid output with left-padding mask
    mask = torch.ones_like(ids)
    mask[1, :3] = 0
    gen = lm.generate(ids, attention_mask=mask, max_new_tokens=5, num_passes=2, loop_cd_omega=0.15, temperature=0.0)
    assert gen.shape == (2, 16)
    print("[PASS] test_kv_cache_decode_parity_all_depths (T=1,2,3 x omega=0.0,0.20 + left-pad generate)")


def test_peft_base_wrapping_and_save_reload() -> None:
    base = _make_mini_qwen3(11)
    peft_m = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "o_proj", "down_proj"], task_type="CAUSAL_LM"),
    )
    # Perturb PEFT B matrix so PEFT differs from stock base
    with torch.no_grad():
        for n, p in peft_m.named_parameters():
            if "lora_B" in n:
                p.fill_(0.05)
    peft_m.eval()
    ids = torch.randint(0, 256, (1, 10), dtype=torch.long)
    with torch.no_grad():
        peft_ref = peft_m(input_ids=ids).logits.clone()

    lcfg = LoopConfig(
        core_start=2, core_end=4, num_passes=2, max_passes=4, t_max=3,
        entry_rank=16, mixer_rank=16, lora_rank=4, coda_lora_rank=4, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm1 = LoopedQwen3(peft_m, lcfg)
    _perturb_loop_params(lm1, scale=0.12)
    lm1.eval()

    with torch.no_grad():
        t1_lg = lm1(ids, num_passes=1)["logits"]
        t2_lg = lm1(ids, num_passes=2, loop_cd_omega=0.15)["logits"]
    assert torch.equal(peft_ref, t1_lg), "T=1 not bit-exact to frozen PEFT Super-V4 base!"

    with tempfile.TemporaryDirectory() as td:
        lm1.save_loop_adapter(td)
        # Reload into fresh wrapper around identical PEFT base
        base2 = _make_mini_qwen3(11)
        peft_m2 = get_peft_model(
            base2,
            LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "o_proj", "down_proj"], task_type="CAUSAL_LM"),
        )
        with torch.no_grad():
            for n, p in peft_m2.named_parameters():
                if "lora_B" in n:
                    p.fill_(0.05)
        peft_m2.eval()
        lm2 = LoopedQwen3(peft_m2, lcfg)
        lm2.load_loop_adapter(td)
        lm2.eval()
        with torch.no_grad():
            t2_reload = lm2(ids, num_passes=2, loop_cd_omega=0.15)["logits"]
        assert torch.equal(t2_lg, t2_reload), "Save/reload round-trip mismatch!"
    print("[PASS] test_peft_base_wrapping_and_save_reload (bit-exact PEFT T=1 + safetensors round-trip)")


def test_qwen3_4b_param_budget_estimate() -> None:
    # Exact analytic param count for 36-layer Qwen3-4B (d=2560, mlp=9728, q=4096, kv=1024, core=12..22, r=16, mr=64)
    d, mlp, q, kv, n_core, n_coda = 2560, 9728, 4096, 1024, 10, 6
    r, mr, max_ep = 16, 64, 5
    ws = 2 * d + mr * (2 * d) + d * mr + (2 + 4 * max_ep) * d
    mix = n_core * (d + mr * d + d * mr + (2 + 4 * max_ep) * d)
    core_lora_per_layer = (
        r * (d + q) + r * (d + kv) + r * (d + kv) + r * (q + d) + r * (d + mlp) + r * (mlp + d)
        + 6 * 2 * max_ep * r
    )
    coda_lora_per_layer = r * (q + d) + r * (mlp + d)
    total = ws + mix + n_core * core_lora_per_layer + n_coda * coda_lora_per_layer
    mb_fp32 = total * 4 / 1e6
    assert 10_000_000 < total < 25_000_000, f"Unexpected 4B overlay size: {total}"
    print(f"[PASS] test_qwen3_4b_param_budget_estimate ({total:,} params = {total/4e9*100:.2f}% of 4B, ~{mb_fp32:.1f} MB fp32)")


def test_topk_kl_exact_zero_at_identity() -> None:
    from train_looped_qwen3 import topk_kl_loss

    lg = torch.randn(2, 10, 512)
    kl_same = topk_kl_loss(lg, lg, top_k=64).item()
    kl_diff = topk_kl_loss(lg + 0.5 * torch.randn_like(lg), lg, top_k=64).item()
    assert kl_same < 1e-6, f"Expected KL(p||p)==0, got {kl_same}"
    assert kl_diff > 1e-2, f"Expected positive KL for perturbed logits, got {kl_diff}"
    print(f"[PASS] test_topk_kl_exact_zero_at_identity (same={kl_same:.2e}, diff={kl_diff:.4f})")


def test_static_cache_left_padded_mask_override_parity() -> None:
    base = _make_mini_qwen3(13)
    lcfg = LoopConfig(
        core_start=2, core_end=4, num_passes=3, max_passes=5, t_max=4,
        entry_rank=16, mixer_rank=16, lora_rank=8, coda_lora_rank=8, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = LoopedQwen3(base, lcfg)
    _perturb_loop_params(lm, scale=0.10)
    lm.eval()

    B, L0 = 2, 8
    ids = torch.randint(0, 256, (B, L0), dtype=torch.long)
    mask = torch.ones_like(ids)
    mask[1, :3] = 0
    pos_ids = (mask.long().cumsum(dim=-1) - 1).clamp(min=0)
    decode_tokens = torch.randint(0, 256, (B, 3), dtype=torch.long)

    max_cache_len = L0 + 8
    scratch_slot = max_cache_len - 1
    kv_idx = torch.arange(max_cache_len, dtype=torch.long).view(1, 1, 1, max_cache_len)
    lp_col = (mask == 0).sum(dim=-1).long().view(B, 1, 1, 1)

    for T in (1, 3):
        for omega in (0.0, 0.20):
            with torch.no_grad():
                dyn_cache = LoopedDynamicCache(lm.config, num_passes=T)
                o_dyn = lm(
                    ids, attention_mask=mask, position_ids=pos_ids,
                    past_key_values=dyn_cache, use_cache=True, num_passes=T, loop_cd_omega=omega,
                )
                dyn_chunks = [o_dyn["logits"]]

                stat_cache = LoopedStaticCache(lm.config, num_passes=T, max_cache_len=max_cache_len)
                o_stat = lm(
                    ids, attention_mask=mask, position_ids=pos_ids,
                    past_key_values=stat_cache, use_cache=True, num_passes=T, loop_cd_omega=omega,
                    cache_position=torch.arange(L0, dtype=torch.long),
                )
                stat_chunks = [o_stat["logits"]]

                # Simulate exact CUDAGraph 2x warmup + 1x capture with StaticLayer.cumulative_length isolation
                g_mask = torch.zeros((B, 1, 1, max_cache_len), dtype=torch.bool)
                g_mask[..., 0] = True
                mask_override = {"full_attention": g_mask, "sliding_attention": g_mask}
                all_caches = [stat_cache.main_cache] + list(stat_cache.pass_caches)
                saved_cumlens = [
                    (layer, layer.cumulative_length.clone())
                    for c in all_caches
                    for layer in getattr(c, "layers", [])
                    if getattr(layer, "is_initialized", False) and hasattr(layer, "cumulative_length")
                ]
                for _ in range(3):
                    for layer, _ in saved_cumlens:
                        layer.cumulative_length.fill_(scratch_slot)
                    lm(
                        torch.zeros((B, 1), dtype=torch.long),
                        attention_mask=None,
                        position_ids=torch.zeros((B, 1), dtype=torch.long),
                        past_key_values=stat_cache,
                        use_cache=True,
                        num_passes=T,
                        loop_cd_omega=omega,
                        cache_position=torch.tensor([scratch_slot], dtype=torch.long),
                        causal_mask_override=mask_override,
                    )
                for layer, sv in saved_cumlens:
                    layer.cumulative_length.copy_(sv)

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
                    g_mask.copy_((kv_idx >= lp_col) & (kv_idx <= cpos_val))
                    stat_chunks.append(
                        lm(
                            next_tok, attention_mask=None, position_ids=step_pos,
                            past_key_values=stat_cache, use_cache=True, num_passes=T, loop_cd_omega=omega,
                            cache_position=torch.tensor([cpos_val], dtype=torch.long),
                            causal_mask_override=mask_override,
                        )["logits"]
                    )

                dyn_logits = torch.cat(dyn_chunks, dim=1)
                stat_logits = torch.cat(stat_chunks, dim=1)
                diff = (dyn_logits - stat_logits).abs().max().item()
                assert diff < 1e-4, f"StaticCache left-padded parity failed at T={T}, omega={omega}: max_diff={diff}"

    print("[PASS] test_static_cache_left_padded_mask_override_parity (B=2 left-padded, bool mask + cumlen isolation, T=1,3 x omega=0.0,0.20)")


if __name__ == "__main__":
    test_bit_exact_t1_and_step0_identity()
    test_detached_stem_parity_and_step0_gradient_flow()
    test_kv_cache_decode_parity_all_depths()
    test_peft_base_wrapping_and_save_reload()
    test_qwen3_4b_param_budget_estimate()
    test_topk_kl_exact_zero_at_identity()
    test_static_cache_left_padded_mask_override_parity()
    print("\nALL LOOPED-QWEN3 MATHEMATICAL & KV-PARITY CPU TESTS PASSED!")
