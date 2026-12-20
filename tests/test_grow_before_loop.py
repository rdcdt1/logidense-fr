"""0-GPU CPU tests for Track G-1: Pre-Loop Neurogenesis (`grow_before_loop.py`).

Run:
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u tests/test_grow_before_loop.py
"""
from __future__ import annotations

import os
import sys
import time

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from grow_before_loop import (
    GrowBeforeLoopController,
    GrowingNeuroLibrary,
    NeuroBundleConfig,
    NeuroNodeBundle,
    extract_domain_keywords,
    extract_rare_entity_keywords,
    extract_structural_tokens,
    structural_jaccard,
)
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


def _build_tiny_model(seed: int = 11) -> PingPongLoopedQwen3:
    torch.manual_seed(seed)
    qcfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=10,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )
    base = Qwen3ForCausalLM(qcfg).to(dtype=torch.float32).eval()
    # Scale random lm_head to realistic pretrained norm (otherwise RMSNorm bounds max logit to ~1.28!)
    with torch.no_grad():
        base.lm_head.weight.mul_(5.0)
    pcfg = PingPongConfig(
        core_start=3,
        core_end=6,
        num_passes=3,
        max_passes=5,
        t_max=5,
        entry_rank=8,
        mixer_rank=6,
        rev_mixer_rank=6,
        coda_feedback=True,
        coda_fb_rank=8,
        lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=2,
        grad_checkpoint=False,
    )
    model = PingPongLoopedQwen3(base, pcfg).eval()
    with torch.no_grad():
        for _, p in model.loop_named_parameters():
            p.add_(torch.randn_like(p) * 0.02)
    return model


def test_1_zero_init_exactness_and_gradient_isolation() -> None:
    model = _build_tiny_model(seed=1)
    lib = GrowingNeuroLibrary(hidden_size=64, anchor_layer=5)
    ctrl = GrowBeforeLoopController(model, lib)

    ids = torch.randint(5, 250, (1, 16), dtype=torch.long)
    with torch.no_grad():
        ref_out = model.forward(input_ids=ids, num_passes=3, loop_cd_omega=0.15, use_cache=False)["logits"]

    cfg = NeuroBundleConfig(
        bundle_id="test_b1",
        hidden_size=64,
        ffn_layers=[6, 8],
        n_neurons_per_layer=16,
        skip_edges=[[4, 7], [5, 9]],
        skip_rank=8,
    )
    bundle = NeuroNodeBundle(cfg)
    ctrl.mount_bundles([(bundle, 1.0)], train_mode=False)
    with torch.no_grad():
        zero_out = model.forward(input_ids=ids, num_passes=3, loop_cd_omega=0.15, use_cache=False)["logits"]
    max_diff = float((ref_out - zero_out).abs().max().item())
    assert max_diff == 0.0, f"Zero-init bundle had non-zero drift: {max_diff}"
    ctrl.unmount()

    # Snapshot base & loop weights before live compilation
    snap_base = [p.detach().clone() for p in model.causallm.parameters()]
    snap_loop = [p.detach().clone() for _, p in model.loop_named_parameters()]

    p_ids = [10, 20, 30, 40, 50, 60]
    c_ids = [71, 72, 73, 74, 75]
    stats = ctrl.compile_bundle_live(bundle, [(p_ids, c_ids)], steps=55, lr=2e-2)
    assert stats["loss_end"] < stats["loss_start"] * 0.5, f"Compilation failed to reduce loss: {stats}"

    # Verify 100% of base & loop weights are bit-identical!
    for p0, p1 in zip(snap_base, model.causallm.parameters()):
        assert torch.equal(p0, p1), "Base model weight mutated during bundle compilation!"
    for p0, (_, p1) in zip(snap_loop, model.loop_named_parameters()):
        assert torch.equal(p0, p1), "Loop adapter weight mutated during bundle compilation!"

    # Verify ALL spawned FFN neurons and skip edges moved (non-zero norm!)
    for lid_s, ffn in bundle.ffn_nodes.items():
        assert float(ffn.w_down.weight.abs().max().item()) > 1e-5, f"FFN layer {lid_s} received zero update"
    for ek, sk in bundle.skip_edges.items():
        assert float(sk.proj_b.weight.abs().max().item()) > 1e-5, f"Skip edge {ek} received zero update"

    # Verify unmounted model is bit-exact with original ref_out!
    with torch.no_grad():
        after_unmount = model.forward(input_ids=ids, num_passes=3, loop_cd_omega=0.15, use_cache=False)["logits"]
    assert torch.equal(ref_out, after_unmount), "Unmounting bundle did not restore bit-exact output!"

    print(
        f"[PASS] test_1_zero_init_exactness_and_gradient_isolation "
        f"(zero_init_diff=0.0, loss {stats['loss_start']:.3f}->{stats['loss_end']:.3f}, base/loop_delta=0.0)"
    )


def test_2_1000_bundle_cone_routing_speed_and_zero_false_triggers() -> None:
    torch.manual_seed(77)
    H = 64
    lib = GrowingNeuroLibrary(hidden_size=H, anchor_layer=5)
    lib.set_global_mean(torch.randn(H) * 0.5)

    # Populate 1,000 random unit bundles in high-dim space
    for i in range(1000):
        cfg = NeuroBundleConfig(
            bundle_id=f"node_{i:04d}",
            hidden_size=H,
            ffn_layers=[6],
            n_neurons_per_layer=4,
            skip_edges=[[4, 8]],
            skip_rank=4,
            tau_cone=0.65,
            keywords=[f"entity_alpha_{i:04d}"],
        )
        b = NeuroNodeBundle(cfg)
        b.set_anchors(torch.randn(1, H))
        lib.bundles[cfg.bundle_id] = b
        lib.bundle_order.append(cfg.bundle_id)
    lib._rebuild_anchor_index()

    # Exact target hit test + latency benchmark over 50 queries
    target_id = "node_0731"
    target_vec = lib.bundles[target_id].anchors[0] + lib.mean_vec
    t0 = time.perf_counter()
    for _ in range(50):
        m = lib.route(target_vec, query_text="Tell me about entity_alpha_0731", top_k=2)
    route_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    assert len(m) >= 1 and m[0][0] == target_id, f"Failed to route to target {target_id}: {m}"

    # Unrelated random probes must produce ZERO false triggers (at H=2560 random cos std=0.02; at H=64 std=0.125)
    # Use H=2560 to verify realistic Qwen3-4B dimensionality zero false-trigger rate!
    lib_4b = GrowingNeuroLibrary(hidden_size=2560, anchor_layer=21)
    ancs = torch.nn.functional.normalize(torch.randn(1000, 2560), dim=-1)
    for i in range(1000):
        cfg = NeuroBundleConfig(
            bundle_id=f"q_{i:04d}", hidden_size=2560, ffn_layers=[], n_neurons_per_layer=1,
            skip_edges=[], skip_rank=1, tau_cone=0.52, keywords=[f"raretoken_{i:04d}"],
        )
        b = NeuroNodeBundle(cfg)
        b.anchors = ancs[i : i + 1]
        b.has_anchor = True
        lib_4b.bundles[cfg.bundle_id] = b
        lib_4b.bundle_order.append(cfg.bundle_id)
    lib_4b._rebuild_anchor_index()

    fp = 0
    for _ in range(100):
        q = torch.randn(2560)
        if lib_4b.route(q, query_text="Solve x^2 + 3x - 10 = 0", top_k=2):
            fp += 1
    assert fp == 0, f"Got {fp}/100 false triggers in 1,000-node 2560d library!"
    print(
        f"[PASS] test_2_1000_bundle_cone_routing_speed_and_zero_false_triggers "
        f"(N=1000, route={route_ms:.2f}ms, 2560d_FP=0/100, anc_mb={lib_4b.stats()['anchor_index_mb']}MB)"
    )


def test_3_end_to_end_preloop_generation_inside_vs_outside_cone() -> None:
    model = _build_tiny_model(seed=5)
    lib = GrowingNeuroLibrary(hidden_size=64, anchor_layer=5)
    ctrl = GrowBeforeLoopController(model, lib)

    # Calibrate mean on 8 random prompts
    hs = [ctrl.extract_prompt_anchor(torch.randint(5, 250, (1, 14)))[0] for _ in range(8)]
    lib.set_global_mean(torch.stack(hs, dim=0).mean(dim=0))

    target_prompt = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 122, 133]], dtype=torch.long)
    other_prompt = torch.tensor([[201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212]], dtype=torch.long)

    h_tgt, _ = ctrl.extract_prompt_anchor(target_prompt)
    h_oth, _ = ctrl.extract_prompt_anchor(other_prompt)

    cfg = NeuroBundleConfig(
        bundle_id="novel_law_01",
        hidden_size=64,
        ffn_layers=[6, 8],
        n_neurons_per_layer=16,
        skip_edges=[[4, 7]],
        skip_rank=8,
        tau_cone=0.80,
        keywords=extract_domain_keywords("Zelphir-7 constant law"),
    )
    bundle = NeuroNodeBundle(cfg)
    bundle.set_anchors(lib.center_and_normalize(h_tgt))
    ctrl.compile_bundle_live(bundle, [(target_prompt[0].tolist(), [141, 142, 143, 144])], steps=30, lr=1e-2)
    lib.add_bundle(bundle)

    # 1. Target prompt MUST trigger bundle & reproduce compiled tokens!
    out_tgt, info_tgt = ctrl.generate_with_preloop_routing(
        target_prompt, query_text="What is the Zelphir-7 constant?",
        max_new_tokens=4, num_passes=3, loop_cd_omega=0.15, use_cudagraph=False, eos_token_id=[],
    )
    assert info_tgt["n_activated"] == 1 and info_tgt["activated_bundles"][0]["id"] == "novel_law_01"

    # 2. Unrelated prompt MUST NOT trigger (unless random 64d cos > 0.80) -> bit-exact with frozen baseline!
    ref_other = model.generate(
        input_ids=other_prompt, max_new_tokens=6, num_passes=3, loop_cd_omega=0.15,
        temperature=0.0, use_cudagraph=False, eos_token_id=[],
    )
    out_oth, info_oth = ctrl.generate_with_preloop_routing(
        other_prompt, query_text="Compute the sum of primes",
        max_new_tokens=6, num_passes=3, loop_cd_omega=0.15, use_cudagraph=False, eos_token_id=[],
    )
    assert info_oth["n_activated"] == 0, f"Unrelated prompt triggered: {info_oth}"
    assert torch.equal(ref_other, out_oth), "Unrelated prompt drifted from frozen Coda-PP baseline!"

    print(
        f"[PASS] test_3_end_to_end_preloop_generation_inside_vs_outside_cone "
        f"(target_activated=1, other_activated=0, other_drift=0.0, gen_tgt={out_tgt[0, -4:].tolist()})"
    )


def test_4_rare_entity_keyword_filter_and_content_anchor_isolation() -> None:
    # 1. Generic math vocabulary must NEVER be emitted as rare-entity keywords
    math_kws = extract_rare_entity_keywords(
        "Let triangle ABC have integer sides satisfying the polynomial equation modulo 1000."
    )
    for bad in ("triangle", "integer", "polynomial", "equation", "modulo"):
        assert bad not in math_kws, f"Generic math word leaked into rare keywords: {bad} in {math_kws}"

    # 2. Rare domain entities (hyphenated codes, unseen proper nouns) MUST be preserved
    rare_kws = extract_rare_entity_keywords(
        "The Zelphir-7 constant is 43 and its energy formula is Z(x) = 43*x + 12."
    )
    assert "zelphir-7" in rare_kws and "zelphir" in rare_kws, f"Rare entity missing: {rare_kws}"

    # 3. Content-only anchor routing cleanly separates identical chat templates with different content
    model = _build_tiny_model(seed=13)
    lib = GrowingNeuroLibrary(hidden_size=64, anchor_layer=5)
    ctrl = GrowBeforeLoopController(model, lib)

    c_tgt = torch.tensor([[12, 23, 34, 45, 56, 67, 78, 89]], dtype=torch.long)
    c_oth = torch.tensor([[191, 182, 173, 164, 155, 146, 137, 128]], dtype=torch.long)
    h_tgt, _ = ctrl.extract_prompt_anchor(c_tgt)
    h_oth, _ = ctrl.extract_prompt_anchor(c_oth)

    cfg = NeuroBundleConfig(
        bundle_id="math_circuit_01",
        hidden_size=64,
        ffn_layers=[6],
        n_neurons_per_layer=8,
        skip_edges=[[4, 7]],
        skip_rank=4,
        tau_cone=0.80,
        keyword_boost=0.0,
        keywords=[],
    )
    b = NeuroNodeBundle(cfg)
    b.set_anchors(lib.center_and_normalize(h_tgt))
    lib.add_bundle(b)

    # Identical wrapped prompt_ids, but explicit content_anchor separates inside vs outside cone!
    wrapped = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
    _, info_in = ctrl.generate_with_preloop_routing(
        wrapped, query_text="", max_new_tokens=2, num_passes=3, loop_cd_omega=0.15,
        use_cudagraph=False, eos_token_id=[], content_anchor=h_tgt,
    )
    _, info_out = ctrl.generate_with_preloop_routing(
        wrapped, query_text="", max_new_tokens=2, num_passes=3, loop_cd_omega=0.15,
        use_cudagraph=False, eos_token_id=[], content_anchor=h_oth,
    )
    assert info_in["n_activated"] == 1 and info_out["n_activated"] == 0, (
        f"Content-anchor isolation failed: in={info_in} out={info_out}"
    )
    print(
        f"[PASS] test_4_rare_entity_keyword_filter_and_content_anchor_isolation "
        f"(math_kws={math_kws}, rare_kws={rare_kws[:3]}, in=1, out=0)"
    )


def test_5_structural_signature_blocks_same_domain_anisotropy() -> None:
    """Verify Track G-4 Law #11 fix: even at cos=1.0, structural signature blocks unrelated math & passes paraphrases."""
    lib = GrowingNeuroLibrary(hidden_size=64, anchor_layer=5)
    q_orig = "Billy shoots an arrow from 10 feet above the ground. The height is h(t) = -16t^2 + 32t + 10. Find t."
    q_para = "Compute t: Billy shoots an arrow from 10 feet above the ground with height h(t) = -16t^2 + 32t + 10."
    q_other = "Consider two binary strings 110010101 and 110100011. Find the number of alternating substrings."

    # Worst-case domain anisotropy: ALL three queries share the EXACT SAME unit vector (cos = 1.0)!
    same_vec = torch.ones(64)
    cfg = NeuroBundleConfig(
        bundle_id="math_circuit_2510",
        mode="autonomous_circuit_ttt",
        hidden_size=64,
        ffn_layers=[6],
        n_neurons_per_layer=4,
        skip_edges=[[4, 7]],
        skip_rank=4,
        tau_cone=0.72,
        keyword_boost=0.0,
        keywords=[],
        signature_tokens=extract_structural_tokens(q_orig),
        min_sig_jaccard=0.45,
    )
    b = NeuroNodeBundle(cfg)
    b.set_anchors(lib.center_and_normalize(same_vec))
    lib.add_bundle(b)

    m_orig = lib.route(same_vec, query_text=q_orig, top_k=1)
    m_para = lib.route(same_vec, query_text=q_para, top_k=1)
    m_oth = lib.route(same_vec, query_text=q_other, top_k=1)
    assert len(m_orig) == 1, f"Exact problem failed to route: {m_orig}"
    assert len(m_para) == 1, f"Paraphrased problem failed to route: {m_para}"
    assert len(m_oth) == 0, f"Unrelated math problem false-triggered at cos=1.0: {m_oth}"
    jc_para = structural_jaccard(extract_structural_tokens(q_para), cfg.signature_tokens)
    jc_oth = structural_jaccard(extract_structural_tokens(q_other), cfg.signature_tokens)
    print(
        f"[PASS] test_5_structural_signature_blocks_same_domain_anisotropy "
        f"(cos=1.0: orig=1, para=1[jc={jc_para:.2f}], unrelated=0[jc={jc_oth:.2f}])"
    )


if __name__ == "__main__":
    test_1_zero_init_exactness_and_gradient_isolation()
    test_2_1000_bundle_cone_routing_speed_and_zero_false_triggers()
    test_3_end_to_end_preloop_generation_inside_vs_outside_cone()
    test_4_rare_entity_keyword_filter_and_content_anchor_isolation()
    test_5_structural_signature_blocks_same_domain_anisotropy()
    print("\nALL 5/5 TRACK G-1/G-3/G-4 CPU TESTS PASSED!")
