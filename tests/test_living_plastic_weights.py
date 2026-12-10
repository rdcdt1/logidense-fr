"""0-GPU CPU unit tests for `living_plastic_weights.py` and `eval_living_memory_bench.py`."""
from __future__ import annotations

import os
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from living_plastic_weights import LivingPlasticConfig, LivingPlasticOverlay, format_symbolic_atom
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


def _make_mini_pingpong(seed: int = 7) -> PingPongLoopedQwen3:
    torch.manual_seed(seed)
    base = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=256,
    )).eval()
    with torch.no_grad():
        base.lm_head.weight.mul_(10.0)  # Match realistic pretrained lm_head logit scale (~10-20 vs 0.02 random init!)
    pcfg = PingPongConfig(
        core_start=2, core_end=4, num_passes=3, max_passes=5, t_max=5,
        entry_rank=8, mixer_rank=8, rev_mixer_rank=8, coda_feedback=True, coda_fb_rank=8,
        lora_rank=4, coda_lora_rank=4, coda_lora_layers=1, grad_checkpoint=False,
    )
    m = PingPongLoopedQwen3(base, pcfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_step0_bit_exact_zero_drift() -> None:
    """Before any live usage updates, `LivingPlasticOverlay` MUST produce 0.00e+00 logit drift."""
    m = _make_mini_pingpong(11)
    ids = torch.randint(1, 120, (1, 10), dtype=torch.long)
    with torch.no_grad():
        ref_t1 = m(ids, num_passes=1)["logits"].clone()
        ref_t3 = m(ids, num_passes=3)["logits"].clone()

    overlay = LivingPlasticOverlay(m, LivingPlasticConfig(rank=4, alpha=8.0, layer_start=2, layer_end=5))
    assert overlay.total_delta_norm() == 0.0
    with torch.no_grad():
        cur_t1 = m(ids, num_passes=1)["logits"]
        cur_t3 = m(ids, num_passes=3)["logits"]
    assert (cur_t1 - ref_t1).abs().max().item() == 0.0
    assert (cur_t3 - ref_t3).abs().max().item() == 0.0


def test_online_memorize_overwrite_and_kl_rollback() -> None:
    """Verify real weight learning, belief overwrite, and automatic KL rollback on poisoned update."""
    m = _make_mini_pingpong(23)
    overlay = LivingPlasticOverlay(
        m, LivingPlasticConfig(rank=8, alpha=16.0, layer_start=2, layer_end=6, lr=8e-3, beta_kl=0.2, max_kl_anchor=0.60)
    )
    probes = [torch.randint(1, 120, (1, 8), dtype=torch.long) for _ in range(2)]
    overlay.register_anchor_probes(probes, top_k=32, num_passes=1)

    # 1. Memorize two novel sequences -> CE drops sharply and ΔW norm > 0 while KL <= max_kl_anchor
    ex1 = (torch.tensor([[10, 20, 30, 40, 50, 61, 62]], dtype=torch.long), 5)
    ex2 = (torch.tensor([[11, 21, 31, 41, 51, 71, 72]], dtype=torch.long), 5)
    log1 = overlay.online_memorize_examples([ex1, ex2], steps=40, num_passes=1)
    assert not log1["rolled_back"], f"Unexpected rollback: {log1}"
    assert log1["ce_after"] < log1["ce_before"] * 0.5
    assert log1["delta_norm"] > 1e-3
    assert log1["kl_after"] <= 0.60

    # 2. Verify live overwrite (same prompt [10..50] -> new target [88, 89])
    ex1_new = (torch.tensor([[10, 20, 30, 40, 50, 88, 89]], dtype=torch.long), 5)
    log2 = overlay.online_memorize_examples([ex1_new, ex2], steps=50, num_passes=1)
    assert not log2["rolled_back"]
    with torch.no_grad():
        pred_tok = int(m(ex1_new[0][:, :5], num_passes=1)["logits"][0, -1].argmax().item())
    assert pred_tok == 88, f"Expected overwritten target 88, got {pred_tok}"

    # 3. Adversarial poisoned update (huge LR, 0 KL penalty, tight gate) -> MUST auto-rollback cleanly!
    snap_before_poison = overlay.snapshot_state()
    poison = (torch.tensor([[12, 22, 32, 42, 52, 99, 100]], dtype=torch.long), 5)
    log_p = overlay.online_memorize_examples([poison], steps=10, lr=0.8, beta_kl=0.0, max_kl_anchor=0.05, enforce_rollback=True)
    assert log_p["rolled_back"], f"Poisoned update should have triggered rollback! {log_p}"
    for k, v in snap_before_poison.items():
        name, suf = k.rsplit(".", 1)
        cur_p = overlay.plastic_modules[name].plastic_a if suf == "a" else overlay.plastic_modules[name].plastic_b
        assert torch.equal(cur_p, v), f"Rollback failed to restore exact tensor {k}"


def test_compile_pivots_and_int8_archive_roundtrip() -> None:
    """Verify self-speculative pivot compilation + active FP32 -> cold INT8 archive compression round-trip."""
    m = _make_mini_pingpong(37)
    overlay = LivingPlasticOverlay(
        m, LivingPlasticConfig(rank=4, alpha=8.0, layer_start=2, layer_end=5, lr=2e-2, beta_kl=0.5, max_kl_anchor=0.50)
    )
    probes = [torch.randint(1, 120, (1, 8), dtype=torch.long)]
    overlay.register_anchor_probes(probes, top_k=32, num_passes=1)

    seq = torch.tensor([[5, 15, 25, 35, 45, 55, 65, 75]], dtype=torch.long)
    clog = overlay.compile_self_speculative_pivots(seq, pivot_positions=[4, 6], steps=10, lr=5e-3)
    assert not clog["rolled_back"]
    assert clog["ce_after"] < clog["ce_before"]

    with torch.no_grad():
        logits_fp32 = m(seq, num_passes=1)["logits"].clone()

    with tempfile.TemporaryDirectory() as td:
        meta = overlay.save_int8_archive(td)
        assert meta["compression_vs_fp32"] > 3.0
        assert meta["compression_vs_bf16"] > 1.5
        overlay.reset_plastic_weights()
        assert overlay.total_delta_norm() == 0.0
        overlay.load_int8_archive(td)
        with torch.no_grad():
            logits_int8 = m(seq, num_passes=1)["logits"]
        max_diff = (logits_fp32 - logits_int8).abs().max().item()
        assert max_diff < 5e-2, f"INT8 archive round-trip logit error too large: {max_diff}"


def test_qr_svd_compaction_and_symbolic_atoms() -> None:
    """Verify exact O(r^2) QR-SVD sleep compaction AND scoped symbolic memory atom formatting."""
    # 1. Scoped symbolic atom preserves qualifiers cleanly
    a_stg = format_symbolic_atom("kestrel", "port", "9103", scope="staging", prev_value="8421")
    a_prd = format_symbolic_atom("kestrel", "port", "4430", scope="prod")
    assert a_stg == "kestrel.port[staging] := 9103 (prev != 8421)"
    assert a_prd == "kestrel.port[prod] := 4430"

    # 2. Exact full-rank QR-SVD reconstruction matches ΔW to < 1e-5; truncated rank drops tail noise!
    m = _make_mini_pingpong(53)
    overlay = LivingPlasticOverlay(m, LivingPlasticConfig(rank=8, alpha=16.0, layer_start=2, layer_end=5))
    with torch.no_grad():
        for mod in overlay.plastic_modules.values():
            # Construct a matrix with 2 strong signal directions + 6 tiny noise directions
            u = torch.randn(mod.out_features, 8)
            v = torch.randn(8, mod.in_features)
            s = torch.tensor([3.0, 2.0, 0.05, 0.04, 0.03, 0.02, 0.01, 0.005])
            mod.plastic_b.copy_(u * s.sqrt().unsqueeze(0))
            mod.plastic_a.copy_(s.sqrt().unsqueeze(1) * v)

    # Full-rank SVD must be bit-exact (<1e-5)
    snap_w = {k: (mod.plastic_b @ mod.plastic_a).clone() for k, mod in overlay.plastic_modules.items()}
    st_full = overlay.compact_all_svd(keep_rank=8, energy_threshold=1.0)
    assert st_full["mean_rel_err"] < 1e-5
    for k, mod in overlay.plastic_modules.items():
        err = (mod.plastic_b @ mod.plastic_a - snap_w[k]).norm() / snap_w[k].norm()
        assert err.item() < 1e-5

    # Energy-98% compaction must strip the 6 tiny noise directions down to rank ~2-3 while keeping >98% energy!
    st_comp = overlay.compact_all_svd(energy_threshold=0.98)
    assert st_comp["mean_rank_after"] <= 3.0, f"Expected rank <=3 after denoising, got {st_comp}"
    assert st_comp["mean_energy_retained"] >= 0.98
