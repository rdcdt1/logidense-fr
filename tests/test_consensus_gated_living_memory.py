"""0-GPU CPU verification for `ConsensusLivingMemoryGate` (`consensus_gated_living_memory.py`)."""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from consensus_gated_living_memory import ConsensusLivingMemoryGate
from living_plastic_weights import LivingPlasticConfig, LivingPlasticOverlay
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


def test_consensus_gate_opens_on_memory_and_zero_drifts_on_math() -> None:
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(31)
    base = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )).eval()
    pcfg = PingPongConfig(
        core_start=2, core_end=4, num_passes=3, max_passes=5, t_max=5,
        entry_rank=8, mixer_rank=8, rev_mixer_rank=8,
        coda_feedback=True, coda_fb_rank=8,
        lora_rank=4, coda_lora_rank=4, coda_lora_layers=1,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg).eval()
    ov = LivingPlasticOverlay(lm, LivingPlasticConfig(rank=4, layer_start=2, layer_end=5))

    # Perturb plastic weights strongly so any accidental activation on math would produce huge logit drift!
    with torch.no_grad():
        for p in ov.plastic_parameters():
            p.add_(torch.randn_like(p) * 0.15)

    gate = ConsensusLivingMemoryGate(lm, tok, ov, core_probe_idx=1, gate_threshold=0.50)

    mem_ids = tok("What port does Project Kestrel run on in staging?", return_tensors="pt", add_special_tokens=False)["input_ids"]
    math_ids = tok("Solve step by step: compute the integral of x^3 from 0 to 4.", return_tensors="pt", add_special_tokens=False)["input_ids"]
    bg_ids = [
        tok("Explain binary search complexity.", return_tensors="pt", add_special_tokens=False)["input_ids"],
        tok("What is conservation of momentum?", return_tensors="pt", add_special_tokens=False)["input_ids"],
    ]
    gate.calibrate_background_mean(bg_ids)
    gate.register_memory_views([mem_ids])

    s_mem, act_mem = gate.score_prompt(mem_ids)
    s_math, act_math = gate.score_prompt(math_ids)
    assert act_mem and s_mem > 0.90, (s_mem, act_mem)
    assert (not act_math) and s_math < 0.35, (s_math, act_math)

    # Verify bit-exact 0.00e+00 logit drift on math when gated vs untouched baseline!
    ov.set_active(False)
    with torch.no_grad():
        ref_math_lg = lm(math_ids, num_passes=3)["logits"]
    _, act_m2 = gate.score_prompt(math_ids)
    ov.set_active(act_m2)
    with torch.no_grad():
        gated_math_lg = lm(math_ids, num_passes=3)["logits"]
    drift = float((gated_math_lg - ref_math_lg).abs().max().item())
    assert drift == 0.0, f"Expected 0.00e+00 math drift, got {drift}"

    print(
        f"[PASS] test_consensus_gate_opens_on_memory_and_zero_drifts_on_math "
        f"(mem_cons={s_mem:.3f} [ON], math_cons={s_math:.3f} [OFF], math_drift={drift:.1e})"
    )


if __name__ == "__main__":
    test_consensus_gate_opens_on_memory_and_zero_drifts_on_math()
    print("\nALL CONSENSUS-GATED LIVING MEMORY CPU TESTS PASSED!")
