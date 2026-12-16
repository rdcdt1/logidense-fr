"""Comprehensive 0-GPU CPU unit tests for `layer_walker_qwen3.py` (Track D-1: Dynamic UP/DOWN/EXIT Layer-Walker).

Tests `LayerWalkerQwen3` on a tiny 8-layer `Qwen3ForCausalLM` (strictly CPU-only):
  1. Bit-exact `T=1` parity vs raw unwrapped `Qwen3ForCausalLM` (`max_abs_diff == 0.0` at init AND after perturbation).
  2. Zero-init low-KL startup (`KL(T=1 || T=3) < 1e-4` and `KL(T=1 || T=2) < 1e-4` at init!).
  3. Non-zero step-1 gradients to EVERY module — especially the UP/DOWN/EXIT side-router (`walk_controller`:
     `norm_h`, `norm_d`, `h_proj`, `draft_proj`, `step_emb`, `cursor_emb`, `mid_proj`, `action_head`),
     UP mixers (`cross_mixers`), DOWN mixers (`reverse_mixers`), `workspace_entry`, `rev_coda_bridge`,
     `coda_feedback_bridge`, block `core_loras`, and `coda_loras` — via `compute_stem` + `forward_from_stem`
     + `grad_checkpoint=True` vs `False` gradient parity (`max_gdiff < 1e-5`) + `ponder_loss` gradient check!
  4. Dynamic Routing Behavioral Test:
     - Distinct hidden inputs produce distinct `(p_UP, p_DOWN, p_EXIT)` routing distributions.
     - `walker_stats` accurately tracks `mean_p_up`, `mean_p_down`, `mean_p_exit`, `expected_steps`,
       `ponder_loss`, `cursor_probs`, and `hard_actions`.
     - `hard_exit_threshold` early-exit shortcut skips recurrent layers when all tokens exceed threshold!
     - `straight_through=True` discrete routing produces valid one-hot probabilities and non-zero gradients.
  5. KV-Cache Decode Equivalence:
     - Autoregressive token-by-token `LoopedDynamicCache` matches full-sequence uncached forward
       (`max_abs_diff < 1e-4` across `T=1, 2, 3` x `omega=0.0, 0.15`).
     - Left-padded `B=2` `LoopedStaticCache + causal_mask_override + cumulative_length isolation`
       matches `LoopedDynamicCache` (`max_abs_diff < 1e-4`), plus left-padded `generate()`.
  6. Save / Load Roundtrip (`max_abs_diff == 0.0` + `arch == "layer_walker_qwen3"`) + exact `Qwen3-4B`
     (36L, H=2560, intermediate=9728) parameter budget check (`11-15M` params) & optimizer group coverage.
  7. `train_looped_rlvr.py` detached-stem `chunked_token_logp_and_kl` + `ponder_loss` integration smoke test.
"""
from __future__ import annotations

import json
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

from layer_walker_qwen3 import (
    LayerWalkController,
    LayerWalkerConfig,
    LayerWalkerQwen3,
    wrap_with_layer_walker_adapter,
)
from looped_qwen3 import LoopedDynamicCache, LoopedStaticCache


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


def _make_cfg(*, grad_checkpoint: bool = False, coda_feedback: bool = True) -> LayerWalkerConfig:
    return LayerWalkerConfig(
        core_start=2,
        core_end=6,
        num_blocks=3,
        num_passes=3,
        max_passes=5,
        t_max=5,
        entry_rank=12,
        mixer_rank=10,
        rev_mixer_rank=10,
        lora_rank=6,
        coda_lora_rank=6,
        coda_lora_layers=2,
        coda_feedback=coda_feedback,
        coda_fb_rank=12,
        router_hidden=32,
        grad_checkpoint=grad_checkpoint,
    )


def _perturb_all_loop_params(lm: LayerWalkerQwen3, scale: float = 0.08, seed: int = 123) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in lm.loop_named_parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)


def _kl_div_logits(ref_logits: torch.Tensor, stu_logits: torch.Tensor) -> float:
    p_ref = F.softmax(ref_logits.float(), dim=-1)
    log_p_ref = F.log_softmax(ref_logits.float(), dim=-1)
    log_p_stu = F.log_softmax(stu_logits.float(), dim=-1)
    return float((p_ref * (log_p_ref - log_p_stu)).sum(dim=-1).mean().item())


def test_1_bit_exact_t1_and_2_zero_init_low_kl() -> None:
    base = _make_mini_qwen3(seed=10, num_layers=8)
    ids = torch.randint(0, 256, (2, 10), dtype=torch.long)
    with torch.no_grad():
        stock_logits = base(input_ids=ids).logits

    lm = LayerWalkerQwen3(base, _make_cfg())
    lm.eval()

    with torch.no_grad():
        out_t1 = lm(ids, num_passes=1)
        out_t2 = lm(ids, num_passes=2)
        out_t3 = lm(ids, num_passes=3)

    diff_t1_init = (out_t1["logits"] - stock_logits).abs().max().item()
    kl_t1_t2 = _kl_div_logits(out_t1["logits"], out_t2["logits"])
    kl_t1_t3 = _kl_div_logits(out_t1["logits"], out_t3["logits"])

    assert diff_t1_init == 0.0, f"Init T=1 parity failed: max_diff={diff_t1_init}"
    assert kl_t1_t2 < 1e-4, f"Init KL(T=1 || T=2) too large: {kl_t1_t2}"
    assert kl_t1_t3 < 1e-4, f"Init KL(T=1 || T=3) too large: {kl_t1_t3}"

    # Verify T=1 stays bit-exact (0.0) even after perturbing ALL loop & router params!
    _perturb_all_loop_params(lm, scale=0.10, seed=42)
    with torch.no_grad():
        t1_after = lm(ids, num_passes=1)["logits"]
        t3_after = lm(ids, num_passes=3)["logits"]
    diff_t1_after = (t1_after - stock_logits).abs().max().item()
    diff_t3_after = (t3_after - stock_logits).abs().max().item()
    assert diff_t1_after == 0.0, f"T=1 drifted after perturbation: {diff_t1_after}"
    assert diff_t3_after > 1e-2, f"Expected T=3 to diverge after perturbation, got {diff_t3_after}"

    print(
        f"[PASS] test_1_2_bit_exact_t1_and_zero_init_low_kl "
        f"(T=1 drift={diff_t1_after:.1e}, init KL(T1||T2)={kl_t1_t2:.2e}, init KL(T1||T3)={kl_t1_t3:.2e}, "
        f"perturbed T=3 shift={diff_t3_after:.3f})"
    )


def test_3_step1_all_module_gradients_and_ckpt_parity() -> None:
    torch.manual_seed(30)
    ids = torch.randint(0, 256, (2, 8), dtype=torch.long)
    targets = torch.randint(0, 256, (2, 8), dtype=torch.long)

    # 1. Detached stem vs full forward parity on perturbed weights across T=1, 2, 3
    base_p = _make_mini_qwen3(seed=31, num_layers=8)
    lm_p = LayerWalkerQwen3(base_p, _make_cfg(grad_checkpoint=False))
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
            assert diff < 1e-5, f"Detached-stem parity failed at T={T}: max_diff={diff}"

    # 2. Fresh step-0 model: verify non-zero gradients to EVERY module group on pure CE loss (ponder_w = 0)!
    base0 = _make_mini_qwen3(seed=32, num_layers=8)
    lm0 = LayerWalkerQwen3(base0, _make_cfg(grad_checkpoint=False))
    lm0.train()
    stem0 = lm0.compute_stem(ids, return_ref_logits=False, return_ref_hidden=True)
    out0 = lm0.forward_from_stem(stem0, num_passes=3)
    loss0 = F.cross_entropy(out0["logits"].reshape(-1, 256), targets.reshape(-1))
    loss0.backward()

    required_groups = [
        "walk_controller.",
        "reverse_mixers.",
        "cross_mixers.",
        "workspace_entry.",
        "rev_coda_bridge.",
        "coda_feedback_bridge.",
        "core_loras.",
        "coda_loras.",
    ]
    named = lm0.loop_named_parameters()
    for pref in required_groups:
        matching = [(n, p) for n, p in named if n.startswith(pref)]
        assert matching, f"No parameters found for group {pref!r}"
        max_g = max((p.grad.abs().max().item() if p.grad is not None else 0.0) for _, p in matching)
        assert max_g > 1e-7, f"Zero gradient on step 1 for module group {pref!r} (max_g={max_g})"

    # Explicitly verify EVERY parameter of LayerWalkController receives non-zero gradient!
    for n, p in lm0.walk_controller.named_parameters():
        assert p.grad is not None and p.grad.abs().max().item() > 1e-8, (
            f"Zero/missing gradient in walk_controller.{n}: grad={p.grad}"
        )

    # Explicitly verify EVERY individual UP & DOWN mixer layer gets non-zero gradient!
    for i, rm in enumerate(lm0.reverse_mixers):
        for gnm in ("g_td_base", "g_sym_base", "g_mix_base"):
            g = getattr(rm, gnm).grad
            assert g is not None and g.abs().max().item() > 1e-7, f"Missing grad in reverse_mixers[{i}].{gnm}"
    for i, xm in enumerate(lm0.cross_mixers):
        for gnm in ("gamma", "delta_kappa"):
            g = getattr(xm, gnm).grad
            assert g is not None and g.abs().max().item() > 1e-7, f"Missing grad in cross_mixers[{i}].{gnm}"

    # Explicitly verify ponder_loss is differentiable into walk_controller!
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
            assert p.grad is not None, f"Missing ckpt grad for {n}"
            max_gdiff = max(max_gdiff, (p.grad - grads_no_ckpt[n]).abs().max().item())
    assert max_gdiff < 1e-5, f"grad_checkpoint parity failed: max_gdiff={max_gdiff}"

    # 4. Verify ponder_loss alone drives non-zero gradient into walk_controller!
    lm0.zero_grad()
    out_p = lm0.forward_from_stem(stem0, num_passes=3)
    ploss = lm0.walker_ponder_loss(out_p)
    ploss.backward()
    assert lm0.walk_controller.action_head.bias.grad is not None
    # Increasing EXIT bias reduces expected steps -> d(ponder_loss)/d(bias_EXIT) < 0!
    assert lm0.walk_controller.action_head.bias.grad[LayerWalkController.ACTION_EXIT].item() < -1e-4, (
        f"Expected negative ponder gradient on EXIT bias, got {lm0.walk_controller.action_head.bias.grad}"
    )

    # 5. Verify frozen base weights have ZERO gradients!
    loop_ids = {id(p) for _, p in named}
    for n, p in lm0.base_root.named_parameters():
        if id(p) not in loop_ids:
            assert not p.requires_grad and p.grad is None, f"Frozen base param leaked grad: {n}"

    print(
        f"[PASS] test_3_step1_all_module_gradients_and_ckpt_parity "
        f"(all {len(required_groups)} groups + all router params active, ckpt_gdiff={max_gdiff:.2e}, "
        f"ponder_exit_bias_grad={lm0.walk_controller.action_head.bias.grad[2].item():.4f})"
    )


def test_4_dynamic_routing_behavior_and_early_exit() -> None:
    torch.manual_seed(40)
    base = _make_mini_qwen3(seed=41, num_layers=8)
    lm = LayerWalkerQwen3(base, _make_cfg(grad_checkpoint=False))
    _perturb_all_loop_params(lm, scale=0.15, seed=55)
    lm.eval()

    # 1. Distinct inputs produce distinct (p_UP, p_DOWN, p_EXIT) distributions
    ids_a = torch.randint(0, 128, (1, 8), dtype=torch.long)
    ids_b = torch.randint(128, 256, (1, 8), dtype=torch.long)
    with torch.no_grad():
        out_a = lm(ids_a, num_passes=3)
        out_b = lm(ids_b, num_passes=3)

    ws_a = out_a["walker_stats"]
    ws_b = out_b["walker_stats"]

    # Check probability conservation: p_up + p_down + p_exit == 1.0 everywhere!
    prob_sum_a = ws_a["p_up"] + ws_a["p_down"] + ws_a["p_exit"]
    assert (prob_sum_a - 1.0).abs().max().item() < 1e-5, f"Routing probs do not sum to 1: {prob_sum_a}"

    # Check token-level and input-level variation in routing probs
    diff_up = (ws_a["p_up"] - ws_b["p_up"]).abs().max().item()
    diff_down = (ws_a["p_down"] - ws_b["p_down"]).abs().max().item()
    diff_exit = (ws_a["p_exit"] - ws_b["p_exit"]).abs().max().item()
    tok_std_exit = ws_a["p_exit"][..., 0].std().item()
    assert max(diff_up, diff_down, diff_exit) > 1e-2, (
        f"Expected distinct routing distributions for distinct inputs, got diffs=({diff_up}, {diff_down}, {diff_exit})"
    )
    assert tok_std_exit > 1e-3, f"Expected per-token routing variation within sequence, got std={tok_std_exit}"

    # Verify expected_steps mathematical identity: E[steps] = sum_s (prod_{j<=s} (1 - p_exit_j))
    p_ex = ws_a["p_exit"]  # [B, L, S]
    expected_manual = torch.zeros_like(p_ex[..., 0])
    alive = torch.ones_like(expected_manual)
    for s in range(p_ex.shape[-1]):
        alive = alive * (1.0 - p_ex[..., s])
        expected_manual = expected_manual + alive
    exp_diff = (ws_a["expected_steps"] - expected_manual).abs().max().item()
    assert exp_diff < 1e-5, f"expected_steps mismatch vs manual formula: {exp_diff}"
    assert abs(ws_a["mean_p_up"] - float(ws_a["p_up"].mean().item())) < 1e-6
    assert abs(ws_a["mean_p_down"] - float(ws_a["p_down"].mean().item())) < 1e-6
    assert abs(ws_a["mean_p_exit"] - float(ws_a["p_exit"].mean().item())) < 1e-6

    # Verify cursor_probs sums to 1 across M blocks at every step
    c_sum = ws_a["cursor_probs"].sum(dim=-1)
    assert (c_sum - 1.0).abs().max().item() < 1e-5

    # 2. Verify hard_exit_threshold skips recurrent core layers completely when EXIT dominates!
    with torch.no_grad():
        saved_bias = lm.walk_controller.action_head.bias.clone()
        lm.walk_controller.action_head.bias.copy_(torch.tensor([-5.0, -5.0, +8.0]))

        trace_full: list[int] = []
        trace_early: list[int] = []
        hooks = []
        active_trace: list[int] = trace_full
        for lid, layer in enumerate(lm.qwen_model.layers):
            hooks.append(layer.register_forward_pre_hook(lambda _m, _inp, _lid=lid: active_trace.append(_lid)))
        try:
            active_trace = trace_full
            lm(ids_a, num_passes=3, hard_exit_threshold=None)
            active_trace = trace_early
            out_early = lm(ids_a, num_passes=3, hard_exit_threshold=0.90)
        finally:
            for h in hooks:
                h.remove()
            lm.walk_controller.action_head.bias.copy_(saved_bias)

    assert out_early["walker_stats"]["executed_steps"] == 0, (
        f"Expected 0 executed walk steps on high-EXIT early exit, got {out_early['walker_stats']['executed_steps']}"
    )
    assert len(trace_early) < len(trace_full), (
        f"Expected early exit to execute fewer layers: early={len(trace_early)} vs full={len(trace_full)}"
    )

    # 3. Verify straight_through=True discrete routing works and carries gradients
    lm.cfg.straight_through = True
    lm.train()
    lm.zero_grad()
    stem_st = lm.compute_stem(ids_a, return_ref_logits=False, return_ref_hidden=False)
    out_st = lm.forward_from_stem(stem_st, num_passes=3)
    ws_st = out_st["walker_stats"]
    st_stack = torch.stack([ws_st["p_up"], ws_st["p_down"], ws_st["p_exit"]], dim=-1)
    # Every entry in straight-through probs should be strictly 0 or 1
    assert torch.all((st_stack == 0.0) | (st_stack == 1.0)), "straight_through probs should be exact one-hot!"
    out_st["logits"].pow(2).mean().backward()
    assert lm.walk_controller.action_head.weight.grad is not None
    lm.cfg.straight_through = False

    diag = lm.router_diagnostics()
    assert diag["num_blocks"] == 3 and "mean_p_up" in diag and "mean_p_exit" in diag

    print(
        f"[PASS] test_4_dynamic_routing_behavior_and_early_exit "
        f"(input routing diff=({diff_up:.3f},{diff_down:.3f},{diff_exit:.3f}), "
        f"early_exit layers={len(trace_early)} vs full={len(trace_full)}, ST one-hot ok)"
    )


def test_5_kv_cache_dynamic_and_static_decode_equivalence() -> None:
    torch.manual_seed(50)
    ids = torch.randint(0, 256, (2, 11), dtype=torch.long)

    base = _make_mini_qwen3(seed=51, num_layers=8)
    lm = LayerWalkerQwen3(base, _make_cfg(grad_checkpoint=False))
    _perturb_all_loop_params(lm, scale=0.07, seed=88)
    lm.eval()

    # 1. Autoregressive DynamicCache vs uncached full-sequence forward across T=1, 2, 3 x omega=0.0, 0.15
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
            assert diff < 1e-4, f"DynamicCache parity failed at T={T}, omega={omega}: max_diff={diff}"

    # 2. Left-padded B=2 LoopedStaticCache + bool causal_mask_override + cumlen isolation vs LoopedDynamicCache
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

            # Simulate CUDAGraph warmup/capture scratch-slot isolation & cumulative_length restore!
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
            assert diff_s < 1e-4, f"StaticCache left-padded parity failed at T={T}: max_diff={diff_s}"

    # 3. Left-padded generate() smoke test
    gen = lm.generate(p_ids, attention_mask=mask, max_new_tokens=4, num_passes=3, loop_cd_omega=0.15, temperature=0.0)
    assert gen.shape == (B, L0 + 4), f"Unexpected generate shape: {gen.shape}"

    print(
        f"[PASS] test_5_kv_cache_dynamic_and_static_decode_equivalence "
        f"(Dynamic T=1,2,3 x omega=0,0.15 + Static B=2 left-padded + generate, need_passes@T3={lm._needed_cache_passes(3)})"
    )


def test_6_save_load_roundtrip_and_4b_param_budget() -> None:
    torch.manual_seed(60)
    ids = torch.randint(0, 256, (2, 9), dtype=torch.long)

    base1 = _make_mini_qwen3(seed=61, num_layers=8)
    lm1 = LayerWalkerQwen3(base1, _make_cfg(grad_checkpoint=False))
    _perturb_all_loop_params(lm1, scale=0.08, seed=99)
    lm1.eval()

    with tempfile.TemporaryDirectory() as td:
        lm1.save_loop_adapter(td)
        meta = json.load(open(os.path.join(td, "loop_config.json"), encoding="utf-8"))
        assert meta["arch"] == "layer_walker_qwen3", f"Unexpected arch in metadata: {meta}"

        base2 = _make_mini_qwen3(seed=61, num_layers=8)
        lm2 = wrap_with_layer_walker_adapter(base2, td, num_passes=3, loop_cd_omega=0.15)
        lm2.eval()
        with torch.no_grad():
            o1 = lm1(ids, num_passes=3, loop_cd_omega=0.15)
            o2 = lm2(ids, num_passes=3, loop_cd_omega=0.15)
        diff = (o1["logits"] - o2["logits"]).abs().max().item()
        assert diff == 0.0, f"Save/reload bit-exact mismatch: {diff}"

    # Exact Qwen3-4B (36L, H=2560, intermediate=9728, 32Q/8KV, head_dim=128) param budget check on meta device!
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
    with torch.device("meta"):
        base_meta = Qwen3ForCausalLM(qwen3_4b_cfg)
    lm_4b = LayerWalkerQwen3(base_meta, LayerWalkerConfig())
    counts = lm_4b.count_loop_params()
    tot = counts["total"]
    assert 11_000_000 <= tot <= 15_000_000, (
        f"Qwen3-4B param count {tot:,} outside 11M-15M budget! Breakdown: {counts}"
    )

    # Verify build_optimizer_param_groups covers 100% of trainable params without overlap
    groups = lm_4b.build_optimizer_param_groups(lr_gates=2e-4, lr_lora=6e-5, weight_decay=0.01)
    opt_ids = [id(p) for g in groups for p in g["params"]]
    named_ids = [id(p) for _, p in lm_4b.loop_named_parameters()]
    assert len(opt_ids) == len(set(opt_ids)) == len(named_ids), "Optimizer param group mismatch!"
    assert set(opt_ids) == set(named_ids)

    print(
        f"[PASS] test_6_save_load_roundtrip_and_4b_param_budget "
        f"(reload diff={diff:.1e}, Qwen3-4B total={tot:,} ({tot/1e6:.2f}M, ~{tot*4/1e6:.1f} MB fp32) | breakdown={counts})"
    )


def test_7_rlvr_chunked_path_and_coda_feedback_false() -> None:
    """Verify exact `train_looped_rlvr.py` (`logit_slice` + `skip_lm_head=True` + `ponder_loss`) & `coda_feedback=False`."""
    from train_looped_rlvr import chunked_token_logp_and_kl

    torch.manual_seed(70)
    ids = torch.randint(0, 256, (1, 12), dtype=torch.long)
    pl = 5
    sl = slice(pl - 1, ids.shape[1] - 1)
    tg = ids[:, pl:]

    base = _make_mini_qwen3(seed=71, num_layers=8)
    lm = LayerWalkerQwen3(base, _make_cfg(grad_checkpoint=True, coda_feedback=True))
    lm.train()
    stem = lm.compute_stem(ids, logit_slice=sl, return_ref_logits=False, return_ref_hidden=True)
    out = lm.forward_from_stem(stem, num_passes=3, logit_slice=sl, skip_lm_head=True)
    assert out["logits"] is None
    lp, kl = chunked_token_logp_and_kl(
        out["hidden"], stem["ref_hidden"], tg, lm.causallm.lm_head, top_k=32, chunk_size=4
    )
    assert float(kl.item()) < 1e-4, f"Step-0 RLVR chunked KL too high: {kl.item()}"
    loss = -lp + 0.08 * kl + 0.01 * out["walker_stats"]["ponder_loss"]
    loss.backward()
    assert lm.walk_controller.action_head.weight.grad is not None
    assert lm.walk_controller.action_head.weight.grad.abs().max().item() > 1e-6

    # Verify coda_feedback=False + DynamicCache ensure_passes expansion
    base2 = _make_mini_qwen3(seed=72, num_layers=8)
    lm2 = LayerWalkerQwen3(base2, _make_cfg(grad_checkpoint=False, coda_feedback=False))
    _perturb_all_loop_params(lm2, scale=0.06, seed=101)
    lm2.eval()
    with torch.no_grad():
        full_lg = lm2(ids, num_passes=3)["logits"]
        dc = LoopedDynamicCache(lm2.config, num_passes=3)  # auto-expands to 5!
        c0 = lm2(ids[:, :8], past_key_values=dc, use_cache=True, num_passes=3)["logits"]
        cs = [c0] + [
            lm2(ids[:, pos : pos + 1], past_key_values=dc, use_cache=True, num_passes=3)["logits"]
            for pos in range(8, 12)
        ]
        diff = (full_lg - torch.cat(cs, dim=1)).abs().max().item()
        assert diff < 1e-4, f"coda_feedback=False DynamicCache parity failed: {diff}"

    print(
        f"[PASS] test_7_rlvr_chunked_path_and_coda_feedback_false "
        f"(init_kl={kl.item():.2e}, ponder={out['walker_stats']['ponder_loss'].item():.3f}, nofb_cache_diff={diff:.2e})"
    )


if __name__ == "__main__":
    test_1_bit_exact_t1_and_2_zero_init_low_kl()
    test_3_step1_all_module_gradients_and_ckpt_parity()
    test_4_dynamic_routing_behavior_and_early_exit()
    test_5_kv_cache_dynamic_and_static_decode_equivalence()
    test_6_save_load_roundtrip_and_4b_param_budget()
    test_7_rlvr_chunked_path_and_coda_feedback_false()
    print("\nALL DYNAMIC UP/DOWN/EXIT LAYER-WALKER (TRACK D-1) CPU TESTS PASSED!")
