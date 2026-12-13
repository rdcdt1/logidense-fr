"""0-GPU CPU unit tests for `step_jepa.py` (arXiv:2611.40377) and `eval_step_jepa_bench.py`."""
from __future__ import annotations

import os
import random
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_step_jepa_bench import EOS_ID, VOCAB_SIZE, sample_multihop_batch
from step_jepa import (
    StepJEPAConfig,
    StepJEPAModel,
    StepJEPAQwen3Probe,
    latent_effective_rank,
    sigreg_loss,
)


def test_sigreg_distinguishes_isotropic_gaussian_from_collapsed() -> None:
    """Verify SIGReg penalizes collapsed/low-rank representations sharply while staying ~0 on N(0, I)."""
    torch.manual_seed(42)
    z_iso = torch.randn(512, 64)
    z_collapsed = torch.zeros(512, 64) + 0.02 * torch.randn(512, 64)
    z_rank1 = torch.randn(512, 1) @ torch.randn(1, 64)

    l_iso = float(sigreg_loss(z_iso, num_slices=128).item())
    l_col = float(sigreg_loss(z_collapsed, num_slices=128).item())
    l_r1 = float(sigreg_loss(z_rank1, num_slices=128).item())

    assert l_iso < 0.05, f"Expected tiny SIGReg on isotropic Gaussian, got {l_iso}"
    assert l_col > l_iso * 10.0, f"Expected large SIGReg on collapsed z: {l_col} vs {l_iso}"
    assert l_r1 > l_iso * 5.0, f"Expected large SIGReg on rank-1 z: {l_r1} vs {l_iso}"


def test_step_jepa_train_both_modes_and_adaptive_halting() -> None:
    """Verify StepJEPA teacher-forced + on-manifold rollout training, finite grads, and adaptive inference."""
    torch.manual_seed(17)
    rng = random.Random(17)
    cfg = StepJEPAConfig(vocab_size=VOCAB_SIZE, hidden_size=64, num_layers=2, num_heads=4, block_size=2)
    model = StepJEPAModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    batch = sample_multihop_batch(rng, batch_size=12, depth=3, device=torch.device("cpu"))

    # Both teacher-forced (rollout_prob=0.0) and on-manifold rollout (rollout_prob=1.0) must backprop cleanly!
    for rp in (0.0, 1.0):
        opt.zero_grad(set_to_none=True)
        out = model.forward_train_batch(batch["q_ids"], batch["step_ids"], batch["ans_ids"], rollout_prob=rp)
        assert torch.isfinite(out["loss"]).all()
        out["loss"].backward()
        grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
        assert grad_norm > 0.0
        opt.step()

    # Adaptive inference executes cleanly and honors max_latent_steps
    inf = model.infer_adaptive(batch["q_ids"][:1], max_latent_steps=6, halt_threshold=0.5, max_ans_tokens=3, eos_id=EOS_ID)
    assert 1 <= inf["latent_steps"] <= 6
    assert len(inf["p_dones"]) == inf["latent_steps"]
    assert len(inf["answer_ids"]) >= 1


def test_step_jepa_qwen3_probe_sigreg_preserves_rank() -> None:
    """Verify StepJEPAQwen3Probe trains cleanly and preserves spectral rank under SIGReg."""
    torch.manual_seed(23)
    probe = StepJEPAQwen3Probe(hidden_size=128, latent_dim=32, num_heads=4)
    x = torch.randn(16, 4, 128)
    out = probe.forward_loss(x, sigreg_weight=0.25)
    assert torch.isfinite(out["loss"]).all()
    out["loss"].backward()
    assert out["z_stats"]["effective_rank"] > 8.0
