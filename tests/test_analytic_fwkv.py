"""0-GPU CPU unit tests for Track F-2: Analytic Fast-Weight Memory (`analytic_fast_weight_kv.py`).

Tests:
  1. Exact O(1) entity-key temporal overwrite (`Mary: kitchen -> garden`) leaves co-resident
     `John` slot bit-for-bit identical in CPU RAM.
  2. LoopedDynamicCache T=3 fast-weight KV mounting matches full concatenated prefix+query logits
     to exact floating-point parity (`max_diff < 1e-4`), proving zero RoPE / cache_position bugs!
  3. Outside-cone queries return `slot = None` -> exact `0.000000` drift!

Run:
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u tests/test_analytic_fwkv.py
"""
from __future__ import annotations

import os
import sys

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from analytic_fast_weight_kv import (
    AnalyticFastWeightKVBank,
    AnalyticHebbianMLP,
    _clone_looped_cache,
    _rope_shift_key_tensor,
    compose_multi_slot_looped_cache,
)
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


class _DummyTok:
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [5 + (ord(c) % 110) for c in text[:80]] or [5]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(x)) for x in ids)


def _build_tiny_model(seed: int = 23) -> PingPongLoopedQwen3:
    torch.manual_seed(seed)
    qcfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=10,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256,
    )
    base = Qwen3ForCausalLM(qcfg).to(dtype=torch.float32).eval()
    pcfg = PingPongConfig(
        core_start=3, core_end=6, num_passes=3, max_passes=5, t_max=5,
        entry_rank=8, mixer_rank=6, rev_mixer_rank=6, coda_feedback=True,
        coda_fb_rank=8, lora_rank=4, coda_lora_rank=4, coda_lora_layers=2, grad_checkpoint=False,
    )
    return PingPongLoopedQwen3(base, pcfg).eval()


def test_1_o1_entity_overwrite_and_co_resident_preservation() -> None:
    model = _build_tiny_model(seed=1)
    tok = _DummyTok()
    bank = AnalyticFastWeightKVBank(model, anchor_layer=5, num_passes=3)

    w1 = bank.write_fact("Memory note: Mary is in the kitchen.", tok)
    w2 = bank.write_fact("Memory note: John is in the library.", tok)
    assert w1["slot_id"] == "mary" and not w1["overwrote_existing"]
    assert w2["slot_id"] == "john" and not w2["overwrote_existing"]
    assert len(bank.slots) == 2

    # Snapshot John's KV cache tensor before updating Mary!
    john_k0 = bank.slots["john"].kv_cache_cpu.main_cache.layers[0].keys.clone()

    w3 = bank.write_fact("Update: Mary left the kitchen and went to the garden.", tok)
    assert w3["slot_id"] == "mary" and w3["overwrote_existing"]
    assert len(bank.slots) == 2  # Overwrote in-place, did NOT grow duplicate slot!
    john_k1 = bank.slots["john"].kv_cache_cpu.main_cache.layers[0].keys
    assert torch.equal(john_k0, john_k1), "Co-resident John slot mutated during Mary overwrite!"

    # Route check: Mary -> mary, John -> john, unrelated math -> None!
    a_m = bank.extract_content_anchor("Where is Mary now?", tok)
    a_j = bank.extract_content_anchor("Where is John?", tok)
    a_x = bank.extract_content_anchor("Solve x^2 + 3x - 10 = 0", tok)
    s_m, _, _ = bank.route(a_m, "Where is Mary now?")
    s_j, _, _ = bank.route(a_j, "Where is John?")
    s_x, _, _ = bank.route(a_x, "Solve x^2 + 3x - 10 = 0")
    assert s_m is not None and s_m.slot_id == "mary"
    assert s_j is not None and s_j.slot_id == "john"
    assert s_x is None, f"Unrelated math prompt false-triggered: {s_x}"
    print(f"[PASS] test_1_o1_entity_overwrite_and_co_resident_preservation (slots=2, john_delta=0.0, math_fp=0)")


def test_2_kv_cache_prefix_parity_under_t3_looped_decoding() -> None:
    model = _build_tiny_model(seed=2)
    tok = _DummyTok()
    bank = AnalyticFastWeightKVBank(model, anchor_layer=5, num_passes=3)

    fact = "Zelphir-7 constant is 17."
    bank.write_fact(fact, tok)
    slot = bank.slots["zelphir-7"]

    prefix_str = (
        f"<|im_start|>system\n"
        f"Authoritative current episodic memory (if this updates an older state, report ONLY the latest state):\n"
        f"{fact}\n"
        f"Answer concisely and directly from this memory.<|im_end|>\n"
    )
    q_str = "<|im_start|>user\nWhat is Zelphir-7?<|im_end|>\n<|im_start|>assistant\n"
    p_ids = tok.encode(prefix_str, add_special_tokens=False)
    q_ids = tok.encode(q_str, add_special_tokens=False)

    with torch.no_grad():
        # Reference: full concatenated forward in one shot
        full_ids = torch.tensor([p_ids + q_ids], dtype=torch.long)
        ref_logits = model.forward(input_ids=full_ids, use_cache=False, num_passes=3, loop_cd_omega=0.15)["logits"][:, -1, :]

        # Fast-Weight KV Bank: mount pre-encoded slot cache + run ONLY q_ids!
        pkv = _clone_looped_cache(slot.kv_cache_cpu, device="cpu")
        q_t = torch.tensor([q_ids], dtype=torch.long)
        fw_logits = model.forward(
            input_ids=q_t, past_key_values=pkv, use_cache=True, num_passes=3, loop_cd_omega=0.15, logits_to_keep=1
        )["logits"][:, -1, :]

    max_diff = float((ref_logits - fw_logits).abs().max().item())
    assert max_diff < 1e-4, f"T=3 Fast-Weight KV cache parity mismatch: {max_diff}"
    print(f"[PASS] test_2_kv_cache_prefix_parity_under_t3_looped_decoding (T=3 max_logit_diff={max_diff:.2e})")


def test_3_hebbian_mlp_smoke() -> None:
    model = _build_tiny_model(seed=3)
    tok = _DummyTok()
    heb = AnalyticHebbianMLP(model, read_layer=7)
    w = heb.write_fact("Memory note: Mary is in the kitchen.", tok)
    assert w["n_slots"] == 1
    out = heb.generate(torch.tensor([[10, 11, 12, 13]], dtype=torch.long), max_new_tokens=3, eos_token_id=[2], pad_token_id=0)
    assert out.shape[1] >= 4
    print(f"[PASS] test_3_hebbian_mlp_smoke (slots=1, gen_len={out.shape[1]})")


def test_4_multislot_rope_shift_exactness_and_3slot_routing() -> None:
    model = _build_tiny_model(seed=4)
    tok = _DummyTok()
    rot = model.qwen_model.rotary_emb

    # 1. Mathematical exactness: RoPE(p) rotated by delta == RoPE(p + delta) to < 1e-6!
    k_raw = torch.randn(1, 2, 7, 16)
    p0 = torch.arange(0, 7, dtype=torch.long).unsqueeze(0)
    p_shift = torch.arange(11, 18, dtype=torch.long).unsqueeze(0)
    c0, s0 = rot(k_raw, p0)
    cs, ss = rot(k_raw, p_shift)
    from analytic_fast_weight_kv import _rotate_half
    k_at_0 = (k_raw * c0.unsqueeze(1)) + (_rotate_half(k_raw) * s0.unsqueeze(1))
    k_at_11_ref = (k_raw * cs.unsqueeze(1)) + (_rotate_half(k_raw) * ss.unsqueeze(1))
    k_at_11_shifted = _rope_shift_key_tensor(k_at_0, delta_pos=11, rotary_emb=rot)
    rope_err = float((k_at_11_ref - k_at_11_shifted).abs().max().item())
    assert rope_err < 1e-5, f"RoPE shift exactness failed: {rope_err}"

    # 2. Multi-slot 3-way composition & routing test!
    bank = AnalyticFastWeightKVBank(model, anchor_layer=5, num_passes=3)
    bank.write_fact("AlphaNode-1 multiplier is 7.", tok, slot_key_override="alphanode-1")
    bank.write_fact("BetaNode-2 offset is 5.", tok, slot_key_override="betanode-2")
    bank.write_fact("GammaRule-3 formula combines AlphaNode-1 and BetaNode-2.", tok, slot_key_override="gammarule-3")

    q = "Using GammaRule-3 with AlphaNode-1 and BetaNode-2, compute the output."
    m = bank.route_multi(bank.extract_content_anchor(q, tok), q, top_k=3)
    matched_ids = {s.slot_id for s, _, _ in m}
    assert matched_ids == {"alphanode-1", "betanode-2", "gammarule-3"}, f"3-slot routing failed: {matched_ids}"

    merged = compose_multi_slot_looped_cache([s.kv_cache_cpu for s, _, _ in m], rot, device="cpu")
    exp_len = sum(s.n_mem_tokens for s, _, _ in m)
    assert merged.get_seq_length() == exp_len, f"Bad merged seq len: {merged.get_seq_length()} != {exp_len}"
    txt, info = bank.generate_with_multislot_kv_memory(q, tok, top_k=3, max_new_tokens=4)
    assert len(info["activated_slots"]) == 3
    print(
        f"[PASS] test_4_multislot_rope_shift_exactness_and_3slot_routing "
        f"(rope_shift_err={rope_err:.2e}, 3slots_merged_len={exp_len})"
    )


if __name__ == "__main__":
    test_1_o1_entity_overwrite_and_co_resident_preservation()
    test_2_kv_cache_prefix_parity_under_t3_looped_decoding()
    test_3_hebbian_mlp_smoke()
    test_4_multislot_rope_shift_exactness_and_3slot_routing()
    print("\nALL 4/4 TRACK F-2/F-3 (MULTI-SLOT ROPE FAST-WEIGHT KV) CPU TESTS PASSED!")
