"""CPU-only parity & integration tests for LoopedQwen3 inside InlineBatchedExtractor, eval_v4_frontier_k4, and logidense_infer."""
from __future__ import annotations

import os
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from looped_qwen3 import LoopConfig, LoopedQwen3, resolve_loop_cd_omega, wrap_with_loop_adapter
from stopper_lab.stopper_v2 import InlineBatchedExtractor
from train_halting import load_tiny_smoke_model, resolve_halting_tokens


def _make_tiny_qwen3(vocab_size: int) -> Qwen3ForCausalLM:
    torch.manual_seed(1234)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    return Qwen3ForCausalLM(cfg).eval()


def test_resolve_loop_cd_omega() -> None:
    assert resolve_loop_cd_omega("auto", is_code=True) == 0.0
    assert resolve_loop_cd_omega("auto", is_code=False) == 0.15
    assert resolve_loop_cd_omega("0.25", is_code=True) == 0.25
    assert resolve_loop_cd_omega(0.10, is_code=False) == 0.10
    assert resolve_loop_cd_omega(None, is_code=False) == 0.0
    print("[PASS] test_resolve_loop_cd_omega")


def test_inline_extractor_t1_bit_exact_and_t2_loopcd() -> None:
    _, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
    htoks = resolve_halting_tokens(tok)
    base_q = _make_tiny_qwen3(len(tok))

    prompts = [
        "Solve: 3 + 4 = ?\nSTEP 1:",
        "Check if 12 is even.\nSTEP 1:",
    ]

    # 1. Stock InlineBatchedExtractor on bare Qwen3ForCausalLM
    ext_base = InlineBatchedExtractor(base_q, tok)
    res_base = ext_base.generate_fresh_batch_with_features(
        prompts, prompts, [12, 12], htoks, temp=0.0, use_alu=False
    )

    # 2. Wrap in LoopedQwen3 with NON-ZERO perturbed loop weights -> T=1 MUST STILL BE BIT-EXACT!
    lcfg = LoopConfig(
        core_start=2, core_end=4, coda_lora_layers=1,
        entry_rank=4, mixer_rank=4, lora_rank=4, coda_lora_rank=4,
        num_passes=2, loop_cd_omega=0.15,
    )
    looped = LoopedQwen3(base_q, cfg=lcfg).eval()
    with torch.no_grad():
        for name, p in looped.loop_named_parameters():
            if "norm" not in name:
                p.add_(torch.randn_like(p) * 0.05)

    ext_loop = InlineBatchedExtractor(looped, tok, num_passes=1, loop_cd_omega=0.15)
    res_t1 = ext_loop.generate_fresh_batch_with_features(
        prompts, prompts, [12, 12], htoks, temp=0.0, use_alu=False
    )

    for rb, r1 in zip(res_base, res_t1):
        assert rb["raw_text"] == r1["raw_text"], (rb["raw_text"], r1["raw_text"])
        assert abs(rb["h1_q_t"] - r1["h1_q_t"]) < 1e-6, (rb["h1_q_t"], r1["h1_q_t"])
        assert torch.allclose(rb["feats"]["prompt_h"].float(), r1["feats"]["prompt_h"].float(), atol=1e-4)
        assert torch.allclose(rb["feats"]["step_h"].float(), r1["feats"]["step_h"].float(), atol=1e-4)
        assert torch.allclose(rb["feats"]["win_h"].float(), r1["feats"]["win_h"].float(), atol=1e-4)

    # 3. T=2 + LoopCD-Hidden + cached_prompt_h reuse (exact K=4 Pass 1 & Pass 2 path)
    res_t2 = ext_loop.generate_fresh_batch_with_features(
        prompts, prompts, [12, 12], htoks, temp=0.0, use_alu=False,
        num_passes=2, loop_cd_omega=0.15,
    )
    cached_ph = [r["feats"]["prompt_h"] for r in res_t2]
    res_t2_k = ext_loop.generate_fresh_batch_with_features(
        prompts, prompts, [12, 12], htoks, temp=0.70, use_alu=False,
        cached_prompt_h=cached_ph, num_passes=2, loop_cd_omega=0.15,
    )
    assert len(res_t2) == 2 and len(res_t2_k) == 2
    for r in res_t2 + res_t2_k:
        assert r["feats"]["step_h"].ndim == 3 and r["feats"]["step_h"].shape[1] == ext_loop.n_taps
        assert r["feats"]["prompt_h"].ndim == 2 and r["feats"]["prompt_h"].shape[1] == 64

    # 4. Verify save + wrap_with_loop_adapter roundtrip
    with tempfile.TemporaryDirectory() as td:
        looped.save_loop_adapter(td)
        base_q2 = _make_tiny_qwen3(len(tok))
        reloaded = wrap_with_loop_adapter(base_q2, loop_adapter_dir=td, num_passes=2, loop_cd_omega=0.15)
        ext_re = InlineBatchedExtractor(reloaded, tok, num_passes=2, loop_cd_omega=0.15)
        res_re = ext_re.generate_fresh_batch_with_features(
            prompts, prompts, [12, 12], htoks, temp=0.0, use_alu=False
        )
        for r_a, r_b in zip(res_t2, res_re):
            assert r_a["raw_text"] == r_b["raw_text"]
            assert abs(r_a["h1_q_t"] - r_b["h1_q_t"]) < 1e-5
    print("[PASS] test_inline_extractor_t1_bit_exact_and_t2_loopcd")


if __name__ == "__main__":
    test_resolve_loop_cd_omega()
    test_inline_extractor_t1_bit_exact_and_t2_loopcd()
    print("ALL LOOPED INLINE STOPPER TESTS PASSED!")
