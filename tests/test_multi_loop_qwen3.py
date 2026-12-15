"""Comprehensive 0-GPU CPU unit tests for `multi_loop_qwen3.py` (Track I-7: Multi-Loop & Cross-Loop).

Tests BOTH topologies on a tiny 8-layer `Qwen3ForCausalLM` (strictly CPU-only):
  - `nested_cross`:  Outer `[2..6)` (`2,3,4,5`) + Inner `[3..5)` (`3,4`), Coda `[6,7]`
  - `disjoint_dual`: Early `[1..3)` (`1,2`) + Frozen Bridge `[3]` + Late `[4..6)` (`4,5`), Coda `[6,7]`

Verifies all 7 invariants for BOTH topologies:
  1. Bit-exact `T=1` parity vs raw unwrapped `Qwen3ForCausalLM` (`max_abs_diff == 0.0` at init AND after perturbation).
  2. Zero-init low-KL startup (`KL(T=1 || T=3) < 1e-4 << 0.01`, plus `T=2` identity).
  3. Exact layer execution trace proving multi-loop sweep order (`R_outer -> F_inner -> F_outer` and
     `R_early -> F_early -> R_late -> F_late`).
  4. Non-zero step-1 gradients to ALL modules (`outer/inner/early/late` mixers, `cross_loop_bridge`,
     `coda_feedback_bridge`, `workspace_entry`, `inner_entry`/`early_entry`, `core_loras`, `coda_loras`)
     via `forward_frozen_stem` + `forward_from_stem`, plus `grad_checkpoint=True` vs `False` grad parity
     and stem-vs-full forward parity.
  5. KV-Cache decode equivalence: autoregressive `LoopedDynamicCache` vs full-sequence uncached forward
     (`max_abs_diff < 1e-4` across `T=1, 2, 3` x `omega=0.0, 0.15`), PLUS left-padded `B=2`
     `LoopedStaticCache + causal_mask_override + cumulative_length isolation` parity, PLUS `generate()`.
  6. `save_loop_adapter` -> `wrap_with_multiloop_adapter` bit-exact roundtrip (`max_abs_diff == 0.0`).
  7. Exact `Qwen3-4B` (36L, H=2560, intermediate=9728, 32Q/8KV, head_dim=128) parameter count check
     confirming BOTH topologies sit cleanly in `11-15M` params (matching `Coda-PP-v1` `13.26M`)
     and `build_optimizer_param_groups()` covers 100% of trainable params with zero frozen leakage.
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
from multi_loop_qwen3 import (
    MultiLoopConfig,
    MultiLoopPingPongQwen3,
    wrap_with_multiloop_adapter,
)


def _make_mini_qwen3(seed: int = 0, num_layers: int = 8) -> Qwen3ForCausalLM:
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


def _make_cfg(topology: str, *, grad_checkpoint: bool = False) -> MultiLoopConfig:
    if topology == "nested_cross":
        return MultiLoopConfig(
            topology="nested_cross",
            outer_start=2, outer_end=6,
            inner_start=3, inner_end=5,
            num_passes=3, max_passes=5, t_max=5,
            entry_rank=12, inner_entry_rank=12,
            mixer_rank=10, rev_mixer_rank=10, inner_mixer_rank=10,
            cross_bridge_rank=12,
            coda_feedback=True, coda_fb_rank=12,
            lora_rank=6, inner_lora_rank=6,
            coda_lora_rank=6, coda_lora_layers=2,
            grad_checkpoint=grad_checkpoint,
        )
    return MultiLoopConfig(
        topology="disjoint_dual",
        early_start=1, early_end=3,
        late_start=4, late_end=6,
        num_passes=3, max_passes=5, t_max=5,
        entry_rank=12, early_entry_rank=12,
        early_mixer_rank=10, early_rev_mixer_rank=10,
        late_mixer_rank=10, late_rev_mixer_rank=10,
        cross_bridge_rank=12,
        coda_feedback=True, coda_fb_rank=12,
        early_lora_rank=6, late_lora_rank=6,
        coda_lora_rank=6, coda_lora_layers=2,
        grad_checkpoint=grad_checkpoint,
    )


def _perturb_all_loop_params(lm: MultiLoopPingPongQwen3, scale: float = 0.08, seed: int = 123) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in lm.loop_named_parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)


def _kl_div_logits(ref_logits: torch.Tensor, stu_logits: torch.Tensor) -> float:
    p_ref = F.softmax(ref_logits.float(), dim=-1)
    log_p_ref = F.log_softmax(ref_logits.float(), dim=-1)
    log_p_stu = F.log_softmax(stu_logits.float(), dim=-1)
    kl = (p_ref * (log_p_ref - log_p_stu)).sum(dim=-1).mean()
    return float(kl.item())


def test_bit_exact_t1_and_zero_init_low_kl() -> None:
    for topo in ("nested_cross", "disjoint_dual"):
        base = _make_mini_qwen3(seed=10 if topo == "nested_cross" else 11, num_layers=8)
        ids = torch.randint(0, 256, (2, 10), dtype=torch.long)
        with torch.no_grad():
            stock_logits = base(input_ids=ids).logits

        lm = MultiLoopPingPongQwen3(base, _make_cfg(topo))
        lm.eval()

        with torch.no_grad():
            lg_t1 = lm(ids, num_passes=1)["logits"]
            lg_t2 = lm(ids, num_passes=2)["logits"]
            lg_t3 = lm(ids, num_passes=3)["logits"]

        diff_t1_init = (lg_t1 - stock_logits).abs().max().item()
        diff_t2_init = (lg_t2 - stock_logits).abs().max().item()
        diff_t3_init = (lg_t3 - stock_logits).abs().max().item()
        kl_t1_t3 = _kl_div_logits(lg_t1, lg_t3)
        kl_t1_t2 = _kl_div_logits(lg_t1, lg_t2)

        assert diff_t1_init == 0.0, f"[{topo}] Init T=1 parity failed: max_diff={diff_t1_init}"
        assert diff_t2_init < 1e-5, f"[{topo}] Init T=2 identity failed: max_diff={diff_t2_init}"
        assert diff_t3_init < 1e-5, f"[{topo}] Init T=3 identity failed: max_diff={diff_t3_init}"
        assert kl_t1_t3 < 1e-4, f"[{topo}] Init KL(T=1 || T=3) too large: {kl_t1_t3}"
        assert kl_t1_t2 < 1e-4, f"[{topo}] Init KL(T=1 || T=2) too large: {kl_t1_t2}"

        # Perturb ALL loop params -> T=1 MUST remain bit-exact (0.0), while T=3 diverges!
        _perturb_all_loop_params(lm, scale=0.10, seed=42)
        with torch.no_grad():
            t1_after = lm(ids, num_passes=1)["logits"]
            t3_after = lm(ids, num_passes=3)["logits"]
        diff_t1_after = (t1_after - stock_logits).abs().max().item()
        diff_t3_after = (t3_after - stock_logits).abs().max().item()
        assert diff_t1_after == 0.0, f"[{topo}] T=1 drifted after perturbation: {diff_t1_after}"
        assert diff_t3_after > 1e-2, f"[{topo}] Expected T=3 to diverge after perturbation, got {diff_t3_after}"

        print(
            f"[PASS] test_bit_exact_t1_and_zero_init_low_kl [{topo}] "
            f"(T=1 diff={diff_t1_after:.1e}, init KL(T1||T3)={kl_t1_t3:.2e}, perturbed T=3 shift={diff_t3_after:.3f})"
        )


def test_layer_execution_traces() -> None:
    expected_traces = {
        "nested_cross": {
            1: [0, 1, 2, 3, 4, 5, 6, 7],
            2: [0, 1, 2, 3, 4, 5, 6, 7, 5, 4, 3, 2, 6, 7],
            3: [0, 1, 2, 3, 4, 5, 6, 7, 5, 4, 3, 2, 3, 4, 2, 3, 4, 5, 6, 7],
        },
        "disjoint_dual": {
            1: [0, 1, 2, 3, 4, 5, 6, 7],
            2: [0, 1, 2, 3, 4, 5, 6, 7, 5, 4, 4, 5, 6, 7],
            3: [0, 1, 2, 3, 4, 5, 6, 7, 2, 1, 1, 2, 5, 4, 4, 5, 6, 7],
        },
    }
    ids = torch.randint(0, 256, (1, 6), dtype=torch.long)

    for topo, exp_map in expected_traces.items():
        base = _make_mini_qwen3(seed=20, num_layers=8)
        lm = MultiLoopPingPongQwen3(base, _make_cfg(topo))
        lm.eval()
        trace: list[int] = []
        hooks = [
            layer.register_forward_pre_hook(lambda _m, _inp, _lid=lid: trace.append(_lid))
            for lid, layer in enumerate(lm.qwen_model.layers)
        ]
        try:
            with torch.no_grad():
                for T, exp in exp_map.items():
                    trace.clear()
                    lm(ids, num_passes=T)
                    assert trace == exp, f"[{topo}] T={T} trace mismatch: got {trace}, expected {exp}"
        finally:
            for h in hooks:
                h.remove()
        print(f"[PASS] test_layer_execution_traces [{topo}] (T=3: {exp_map[3]})")


def test_step1_all_module_gradients_and_ckpt_parity() -> None:
    torch.manual_seed(30)
    ids = torch.randint(0, 256, (2, 8), dtype=torch.long)
    targets = torch.randint(0, 256, (2, 8), dtype=torch.long)

    required_groups = {
        "nested_cross": [
            "workspace_entry.",
            "inner_entry.",
            "cross_loop_bridge.",
            "coda_feedback_bridge.",
            "outer_rev_mixers.",
            "outer_fwd_mixers.",
            "inner_mixers.",
            "outer_loras.",
            "inner_loras.",
            "coda_loras.",
        ],
        "disjoint_dual": [
            "workspace_entry.",
            "early_entry.",
            "cross_loop_bridge.",
            "coda_feedback_bridge.",
            "early_rev_mixers.",
            "early_fwd_mixers.",
            "late_rev_mixers.",
            "late_fwd_mixers.",
            "early_loras.",
            "late_loras.",
            "coda_loras.",
        ],
    }

    for topo, prefixes in required_groups.items():
        # 1. Verify detached stem vs full forward parity on perturbed weights across T=1, 2, 3
        base_p = _make_mini_qwen3(seed=31, num_layers=8)
        lm_p = MultiLoopPingPongQwen3(base_p, _make_cfg(topo, grad_checkpoint=False))
        _perturb_all_loop_params(lm_p, scale=0.06, seed=77)
        lm_p.eval()
        stem_p = lm_p.forward_frozen_stem(ids, return_ref_logits=True, return_ref_hidden=True)
        assert stem_p["h_draft"] is not None
        assert stem_p["ref_logits"] is not None
        assert stem_p["ref_hidden"] is not None
        with torch.no_grad():
            for T in (1, 2, 3):
                full_lg = lm_p(ids, num_passes=T)["logits"]
                stem_lg = lm_p.forward_from_stem(stem_p, num_passes=T)["logits"]
                diff = (full_lg - stem_lg).abs().max().item()
                assert diff < 1e-5, f"[{topo}] Detached-stem parity failed at T={T}: max_diff={diff}"

        # 2. Fresh step-0 model: verify non-zero gradients to ALL module groups on step 1 backward!
        base0 = _make_mini_qwen3(seed=32, num_layers=8)
        lm0 = MultiLoopPingPongQwen3(base0, _make_cfg(topo, grad_checkpoint=False))
        lm0.train()
        stem0 = lm0.forward_frozen_stem(ids, return_ref_logits=False, return_ref_hidden=True)
        out0 = lm0.forward_from_stem(stem0, num_passes=3)
        loss0 = F.cross_entropy(out0["logits"].reshape(-1, 256), targets.reshape(-1))
        loss0.backward()

        named = lm0.loop_named_parameters()
        for pref in prefixes:
            matching = [(n, p) for n, p in named if n.startswith(pref)]
            assert matching, f"[{topo}] No parameters found for group {pref!r}"
            max_g = max((p.grad.abs().max().item() if p.grad is not None else 0.0) for _, p in matching)
            assert max_g > 1e-6, f"[{topo}] Zero gradient on step 1 for module group {pref!r} (max_g={max_g})"

        # Check EVERY individual mixer layer gets non-zero gradient on step 1!
        if topo == "nested_cross":
            assert lm0.outer_rev_mixers is not None and lm0.outer_fwd_mixers is not None and lm0.inner_mixers is not None
            for i, m in enumerate(lm0.outer_rev_mixers):
                for gnm in ("g_td_base", "g_sym_base", "g_mix_base"):
                    g = getattr(m, gnm).grad
                    assert g is not None and g.abs().max().item() > 1e-6, f"Missing grad outer_rev_mixers[{i}].{gnm}"
            for i, m in enumerate(lm0.outer_fwd_mixers):
                assert m.gamma.grad is not None and m.gamma.grad.abs().max().item() > 1e-6
            for i, m in enumerate(lm0.inner_mixers):
                assert m.gamma.grad is not None and m.gamma.grad.abs().max().item() > 1e-6
        else:
            assert lm0.early_rev_mixers is not None and lm0.early_fwd_mixers is not None
            assert lm0.late_rev_mixers is not None and lm0.late_fwd_mixers is not None
            for label, mlist in (("early_rev", lm0.early_rev_mixers), ("late_rev", lm0.late_rev_mixers)):
                for i, m in enumerate(mlist):
                    for gnm in ("g_td_base", "g_sym_base", "g_mix_base"):
                        g = getattr(m, gnm).grad
                        assert g is not None and g.abs().max().item() > 1e-6, f"Missing grad {label}[{i}].{gnm}"
            for label, mlist in (("early_fwd", lm0.early_fwd_mixers), ("late_fwd", lm0.late_fwd_mixers)):
                for i, m in enumerate(mlist):
                    assert m.gamma.grad is not None and m.gamma.grad.abs().max().item() > 1e-6

        grads_no_ckpt = {n: p.grad.detach().clone() for n, p in named if p.grad is not None}

        # 3. Verify grad_checkpoint=True matches grad_checkpoint=False gradients bit-closely!
        lm0.zero_grad()
        lm0.cfg.grad_checkpoint = True
        out_ck = lm0.forward_from_stem(stem0, num_passes=3)
        loss_ck = F.cross_entropy(out_ck["logits"].reshape(-1, 256), targets.reshape(-1))
        loss_ck.backward()
        max_gdiff = 0.0
        for n, p in named:
            if n in grads_no_ckpt:
                assert p.grad is not None, f"[{topo}] Missing ckpt grad for {n}"
                max_gdiff = max(max_gdiff, (p.grad - grads_no_ckpt[n]).abs().max().item())
        assert max_gdiff < 1e-5, f"[{topo}] grad_checkpoint parity failed: max_gdiff={max_gdiff}"

        # 4. Verify frozen base weights have ZERO gradients!
        loop_ids = {id(p) for _, p in named}
        for n, p in lm0.base_root.named_parameters():
            if id(p) not in loop_ids:
                assert not p.requires_grad and p.grad is None, f"[{topo}] Frozen base param leaked grad: {n}"

        print(
            f"[PASS] test_step1_all_module_gradients_and_ckpt_parity [{topo}] "
            f"(all {len(prefixes)} groups active on step 1, ckpt_gdiff={max_gdiff:.2e})"
        )


def test_kv_cache_dynamic_and_static_decode_equivalence() -> None:
    torch.manual_seed(50)
    ids = torch.randint(0, 256, (2, 11), dtype=torch.long)

    for topo in ("nested_cross", "disjoint_dual"):
        base = _make_mini_qwen3(seed=51 if topo == "nested_cross" else 52, num_layers=8)
        lm = MultiLoopPingPongQwen3(base, _make_cfg(topo))
        _perturb_all_loop_params(lm, scale=0.07, seed=88)
        lm.eval()

        # 1. Autoregressive DynamicCache vs full-sequence uncached forward across T=1, 2, 3 x omega=0.0, 0.15
        for T in (1, 2, 3):
            for omega in (0.0, 0.15):
                with torch.no_grad():
                    full_logits = lm(ids, num_passes=T, loop_cd_omega=omega)["logits"]
                    cache = LoopedDynamicCache(lm.config, num_passes=lm._needed_cache_passes(T))
                    o0 = lm(ids[:, :7], past_key_values=cache, use_cache=True, num_passes=T, loop_cd_omega=omega)
                    chunks = [o0["logits"]]
                    for pos in range(7, 11):
                        oi = lm(
                            ids[:, pos : pos + 1],
                            past_key_values=cache,
                            use_cache=True,
                            num_passes=T,
                            loop_cd_omega=omega,
                        )
                        chunks.append(oi["logits"])
                    cached_logits = torch.cat(chunks, dim=1)
                diff = (full_logits - cached_logits).abs().max().item()
                assert diff < 1e-4, f"[{topo}] DynamicCache parity failed at T={T}, omega={omega}: max_diff={diff}"

        # 2. Left-padded B=2 LoopedStaticCache + bool mask_override + cumlen isolation vs LoopedDynamicCache
        B, L0 = 2, 7
        p_ids = ids[:, :L0]
        mask = torch.ones_like(p_ids)
        mask[1, :3] = 0
        pos_ids = (mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        max_cache_len = L0 + 8
        scratch_slot = max_cache_len - 1
        kv_idx = torch.arange(max_cache_len, dtype=torch.long).view(1, 1, 1, max_cache_len)
        lp_col = (mask == 0).sum(dim=-1).long().view(B, 1, 1, 1)

        for T in (1, 2, 3):
            with torch.no_grad():
                need_p = lm._needed_cache_passes(T)
                dc = LoopedDynamicCache(lm.config, num_passes=need_p)
                sc = LoopedStaticCache(lm.config, num_passes=need_p, max_cache_len=max_cache_len)
                od = [lm(p_ids, attention_mask=mask, position_ids=pos_ids, past_key_values=dc, use_cache=True, num_passes=T)["logits"]]
                os_ = [
                    lm(
                        p_ids, attention_mask=mask, position_ids=pos_ids,
                        past_key_values=sc, use_cache=True, num_passes=T,
                        cache_position=torch.arange(L0, dtype=torch.long),
                    )["logits"]
                ]

                # Simulate CUDAGraph warmup/capture scratch-slot isolation & cumlen restore!
                g_mask = torch.zeros((B, 1, 1, max_cache_len), dtype=torch.bool)
                g_mask[..., 0] = True
                mo = {"full_attention": g_mask, "sliding_attention": g_mask}
                saved = [
                    (layer, layer.cumulative_length.clone())
                    for c in ([sc.main_cache] + list(sc.pass_caches))
                    for layer in getattr(c, "layers", [])
                    if getattr(layer, "is_initialized", False) and hasattr(layer, "cumulative_length")
                ]
                for _ in range(2):
                    for layer, _ in saved:
                        layer.cumulative_length.fill_(scratch_slot)
                    lm(
                        torch.zeros((B, 1), dtype=torch.long),
                        position_ids=torch.zeros((B, 1), dtype=torch.long),
                        past_key_values=sc,
                        use_cache=True,
                        num_passes=T,
                        cache_position=torch.tensor([scratch_slot], dtype=torch.long),
                        causal_mask_override=mo,
                    )
                for layer, sv in saved:
                    layer.cumulative_length.copy_(sv)

                for step in range(4):
                    nt = ids[:, L0 + step : L0 + step + 1]
                    sp = pos_ids[:, -1:] + step + 1
                    sm = torch.cat([mask, torch.ones((B, step + 1), dtype=torch.long)], dim=-1)
                    cp = L0 + step
                    od.append(lm(nt, attention_mask=sm, position_ids=sp, past_key_values=dc, use_cache=True, num_passes=T)["logits"])
                    g_mask.copy_((kv_idx >= lp_col) & (kv_idx <= cp))
                    os_.append(
                        lm(
                            nt, attention_mask=None, position_ids=sp,
                            past_key_values=sc, use_cache=True, num_passes=T,
                            cache_position=torch.tensor([cp], dtype=torch.long),
                            causal_mask_override=mo,
                        )["logits"]
                    )
                diff_s = (torch.cat(od, dim=1) - torch.cat(os_, dim=1)).abs().max().item()
                assert diff_s < 1e-4, f"[{topo}] StaticCache left-padded parity failed at T={T}: max_diff={diff_s}"

        # 3. Left-padded generate() smoke test
        gen = lm.generate(p_ids, attention_mask=mask, max_new_tokens=4, num_passes=3, loop_cd_omega=0.15, temperature=0.0)
        assert gen.shape == (B, L0 + 4), f"[{topo}] Unexpected generate shape: {gen.shape}"

        print(
            f"[PASS] test_kv_cache_dynamic_and_static_decode_equivalence [{topo}] "
            f"(Dynamic T=1,2,3 x omega=0,0.15 + Static B=2 left-padded + generate, need_passes@T3={lm._needed_cache_passes(3)})"
        )


def test_save_load_adapter_roundtrip() -> None:
    torch.manual_seed(60)
    ids = torch.randint(0, 256, (2, 9), dtype=torch.long)

    for topo in ("nested_cross", "disjoint_dual"):
        seed = 61 if topo == "nested_cross" else 62
        base1 = _make_mini_qwen3(seed=seed, num_layers=8)
        lm1 = MultiLoopPingPongQwen3(base1, _make_cfg(topo))
        _perturb_all_loop_params(lm1, scale=0.08, seed=99)
        lm1.eval()

        with tempfile.TemporaryDirectory() as td:
            lm1.save_loop_adapter(td)
            base2 = _make_mini_qwen3(seed=seed, num_layers=8)
            lm2 = wrap_with_multiloop_adapter(base2, td, num_passes=3, loop_cd_omega=0.15)
            lm2.eval()
            assert lm2.cfg.topology == topo
            with torch.no_grad():
                lg1 = lm1(ids, num_passes=3, loop_cd_omega=0.15)["logits"]
                lg2 = lm2(ids, num_passes=3, loop_cd_omega=0.15)["logits"]
            diff = (lg1 - lg2).abs().max().item()
            assert diff == 0.0, f"[{topo}] Save/reload bit-exact mismatch: {diff}"

            diag = lm2.multi_loop_diagnostics()
            assert diag["topology"] == topo

        print(f"[PASS] test_save_load_adapter_roundtrip [{topo}] (bit-exact reload diff={diff:.1e})")


def test_qwen3_4b_param_count_budget_and_optimizer_groups() -> None:
    """Instantiate BOTH topologies on the EXACT 36-layer Qwen3-4B config (meta device, 0 RAM / 0 GPU)."""
    qwen3_4b_cfg = Qwen3Config(
        vocab_size=151936,
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=40960,
    )

    for topo in ("nested_cross", "disjoint_dual"):
        with torch.device("meta"):
            base_meta = Qwen3ForCausalLM(qwen3_4b_cfg)
        mcfg = MultiLoopConfig(topology=topo)
        lm = MultiLoopPingPongQwen3(base_meta, mcfg)
        counts = lm.count_loop_params()
        tot = counts["total"]
        assert 11_000_000 <= tot <= 15_000_000, (
            f"[{topo}] Qwen3-4B param count {tot:,} outside 11M-15M budget! Breakdown: {counts}"
        )

        # Verify build_optimizer_param_groups covers 100% of trainable params without overlap
        groups = lm.build_optimizer_param_groups(lr_gates=2e-4, lr_lora=6e-5, weight_decay=0.01)
        opt_ids = [id(p) for g in groups for p in g["params"]]
        named_ids = [id(p) for _, p in lm.loop_named_parameters()]
        assert len(opt_ids) == len(set(opt_ids)) == len(named_ids), f"[{topo}] Optimizer param group mismatch!"
        assert set(opt_ids) == set(named_ids)

        print(
            f"[PASS] test_qwen3_4b_param_count_budget [{topo}] -> "
            f"total={tot:,} ({tot/1e6:.2f}M, ~{tot*4/1e6:.1f} MB fp32) | breakdown={counts}"
        )


def test_rlvr_chunked_update_path_and_coda_feedback_false() -> None:
    """Verify exact `train_looped_rlvr.py` (`logit_slice` + `skip_lm_head=True`) path and `coda_feedback=False`."""
    from train_looped_rlvr import chunked_token_logp_and_kl

    torch.manual_seed(70)
    ids = torch.randint(0, 256, (1, 12), dtype=torch.long)
    pl = 5
    sl = slice(pl - 1, ids.shape[1] - 1)
    tg = ids[:, pl:]

    for topo in ("nested_cross", "disjoint_dual"):
        # 1. Exact train_looped_rlvr.py detached-stem + skip_lm_head + chunked_token_logp_and_kl path
        base = _make_mini_qwen3(seed=71 if topo == "nested_cross" else 72, num_layers=8)
        lm = MultiLoopPingPongQwen3(base, _make_cfg(topo, grad_checkpoint=True))
        lm.train()
        stem = lm.compute_stem(ids, logit_slice=sl, return_ref_logits=False, return_ref_hidden=True)
        out = lm.forward_from_stem(stem, num_passes=3, logit_slice=sl, skip_lm_head=True)
        assert out["logits"] is None
        lp, kl = chunked_token_logp_and_kl(
            out["hidden"], stem["ref_hidden"], tg, lm.causallm.lm_head, top_k=32, chunk_size=4
        )
        assert float(kl.item()) < 1e-4, f"[{topo}] Step-0 RLVR chunked KL too high: {kl.item()}"
        loss = -lp + 0.08 * kl
        loss.backward()
        assert lm.cross_loop_bridge.g_mix_base.grad is not None
        assert lm.cross_loop_bridge.g_mix_base.grad.abs().max().item() > 1e-6

        # 2. Verify coda_feedback=False + StaticCache `ensure_passes` expansion from `num_passes=3`
        base2 = _make_mini_qwen3(seed=73 if topo == "nested_cross" else 74, num_layers=8)
        cfg_nofb = _make_cfg(topo, grad_checkpoint=False)
        cfg_nofb.coda_feedback = False
        lm2 = MultiLoopPingPongQwen3(base2, cfg_nofb)
        _perturb_all_loop_params(lm2, scale=0.06, seed=101)
        lm2.eval()
        with torch.no_grad():
            full_lg = lm2(ids, num_passes=3)["logits"]
            # Intentionally start with num_passes=3 so ensure_passes expands to 4 (nested) / 5 (disjoint)!
            dc = LoopedDynamicCache(lm2.config, num_passes=3)
            c0 = lm2(ids[:, :8], past_key_values=dc, use_cache=True, num_passes=3)["logits"]
            cs = [c0] + [
                lm2(ids[:, pos : pos + 1], past_key_values=dc, use_cache=True, num_passes=3)["logits"]
                for pos in range(8, 12)
            ]
            diff = (full_lg - torch.cat(cs, dim=1)).abs().max().item()
            assert diff < 1e-4, f"[{topo}] coda_feedback=False DynamicCache parity failed: {diff}"

        print(
            f"[PASS] test_rlvr_chunked_update_path_and_coda_feedback_false [{topo}] "
            f"(init_kl={kl.item():.2e}, nofb_cache_diff={diff:.2e})"
        )


if __name__ == "__main__":
    test_bit_exact_t1_and_zero_init_low_kl()
    test_layer_execution_traces()
    test_step1_all_module_gradients_and_ckpt_parity()
    test_kv_cache_dynamic_and_static_decode_equivalence()
    test_save_load_adapter_roundtrip()
    test_qwen3_4b_param_count_budget_and_optimizer_groups()
    test_rlvr_chunked_update_path_and_coda_feedback_false()
    print("\nALL MULTI-LOOP & CROSS-LOOP (TRACK I-7) CPU TESTS PASSED!")
