"""0-GPU CPU unit tests for `marlin_qwen3.py` (Marlin INT4 packing, autograd, and PingPong integration)."""
from __future__ import annotations

import os
import sys
import tempfile

import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from looped_qwen3 import LoopConfig, LoopedQwen3, load_raw_4bit_base
from marlin_qwen3 import (
    MarlinLinear,
    dequantize_marlin_weight_nk,
    pack_marlin_weights_4bit,
    pack_marlin_zero_points_4bit,
    permute_marlin_scales,
    quantize_linear_weight_to_marlin,
    quantize_qwen3_to_marlin,
)
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


def test_pack_unpack_bit_exact() -> None:
    torch.manual_seed(42)
    K, N = 256, 128
    w = torch.randn(N, K, dtype=torch.bfloat16) * 0.05
    for has_zp in (True, False):
        for gs in (32, 64, 128):
            qw, sc, qz, w_ref_kn = quantize_linear_weight_to_marlin(
                w, group_size=gs, has_zp=has_zp, mse_grid=4, scale_dtype=torch.bfloat16
            )
            dq_nk = dequantize_marlin_weight_nk(qw, sc, qz, K, N, gs, has_zp, torch.bfloat16)
            diff = (dq_nk - w_ref_kn.T).abs().max().item()
            assert diff == 0.0, f"Roundtrip mismatch (has_zp={has_zp}, gs={gs}): max_diff={diff}"
    print("[PASS] test_pack_unpack_bit_exact (asym & sym, gs=32/64/128 -> 0.0 exact diff)")


def test_matches_vllm_marlin_utils_if_installed() -> None:
    try:
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_permute_scales,
            marlin_zero_points,
        )
        from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
            get_weight_perm,
            marlin_weights,
        )
    except ImportError:
        print("[SKIP] test_matches_vllm_marlin_utils_if_installed (vllm not installed in this env)")
        return

    torch.manual_seed(7)
    K, N, gs = 256, 128, 64
    q_kn = torch.randint(0, 16, (K, N), dtype=torch.int32)
    s_gn = torch.randn(K // gs, N, dtype=torch.bfloat16).abs() + 0.01
    zp_gn = torch.randint(0, 16, (K // gs, N), dtype=torch.int32)

    our_qw = pack_marlin_weights_4bit(q_kn, K, N)
    ref_qw = marlin_weights(q_kn, K, N, 4, get_weight_perm(4))
    assert torch.equal(our_qw, ref_qw), "qweight differs from vLLM marlin_weights!"

    our_s = permute_marlin_scales(s_gn, K, N, gs)
    ref_s = marlin_permute_scales(s_gn, K, N, gs)
    assert torch.equal(our_s, ref_s), "scales differ from vLLM marlin_permute_scales!"

    our_zp = pack_marlin_zero_points_4bit(zp_gn, K // gs, N)
    ref_zp = marlin_zero_points(zp_gn, K // gs, N, 4)
    assert torch.equal(our_zp, ref_zp), "qzeros differ from vLLM marlin_zero_points!"
    print("[PASS] test_matches_vllm_marlin_utils_if_installed (100% bit-identical to vLLM!)")


def test_marlin_linear_autograd_exact() -> None:
    torch.manual_seed(123)
    for has_zp in (True, False):
        lin = nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
        ml = MarlinLinear.from_linear(lin, group_size=64, has_zp=has_zp, mse_grid=4, scale_dtype=torch.bfloat16)

        x1 = torch.randn(2, 5, 128, dtype=torch.bfloat16, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        dy = torch.randn(2, 5, 256, dtype=torch.bfloat16)

        y_ml = ml(x1)
        y_ref = F.linear(x2, ml.dequantize_weight(torch.bfloat16), None)
        assert (y_ml - y_ref).abs().max().item() == 0.0, "Forward output mismatch!"

        (y_ml * dy).sum().backward()
        (y_ref * dy).sum().backward()
        assert x1.grad is not None and x2.grad is not None
        g_diff = (x1.grad - x2.grad).abs().max().item()
        assert g_diff == 0.0, f"Backward grad_x mismatch (has_zp={has_zp}): {g_diff}"
    print("[PASS] test_marlin_linear_autograd_exact (forward & backward dX 0.0 exact diff)")


def test_qwen3_marlin_checkpoint_and_pingpong_rlvr_flow() -> None:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(99)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
        torch_dtype="bfloat16",
    )
    tiny = Qwen3ForCausalLM(cfg).to(torch.bfloat16)

    with tempfile.TemporaryDirectory() as tmp:
        src_dir = os.path.join(tmp, "src_bf16")
        marlin_dir = os.path.join(tmp, "dst_marlin")
        os.makedirs(src_dir, exist_ok=True)
        cfg.save_pretrained(src_dir)
        # Write a minimal dummy tokenizer? Instead call load_marlin_4bit_base with AutoTokenizer mocked or save_pretrained
        # Match HF Qwen3 checkpoint layout (store embed_tokens.weight, omit tied lm_head.weight)
        sd = {k: v.detach().cpu().contiguous() for k, v in tiny.state_dict().items() if k != "lm_head.weight"}
        st.save_file(sd, os.path.join(src_dir, "model.safetensors"))

        meta = quantize_qwen3_to_marlin(
            src_dir, marlin_dir, group_size=64, has_zp=True, mse_grid=4, dtype_str="bfloat16", verbose=False
        )
        assert meta["num_quantized_layers"] == 8 * 7
        assert meta["mean_snr_db"] > 18.0

        # Test direct model skeleton load without tokenizer (replace tokenizer call with tiny stub check)
        from marlin_qwen3 import replace_qwen3_linears_with_marlin

        with torch.device("meta"):
            reloaded = Qwen3ForCausalLM(cfg)
        n_rep = replace_qwen3_linears_with_marlin(reloaded, group_size=64, has_zp=True, dtype=torch.bfloat16)
        assert n_rep == 8 * 7
        state = st.load_file(os.path.join(marlin_dir, "model.safetensors"), device="cpu")
        reloaded.load_state_dict(state, strict=False, assign=True)
        reloaded.lm_head.weight = reloaded.model.embed_tokens.weight
        reloaded.model.rotary_emb = type(reloaded.model.rotary_emb)(config=cfg).to(torch.device("cpu"))
        for p in reloaded.parameters():
            p.requires_grad = False
        reloaded.config.use_cache = False
        reloaded.enable_input_require_grads()

        pp_cfg = PingPongConfig(
            core_start=2,
            core_end=5,
            num_passes=3,
            max_passes=5,
            t_max=3,
            entry_rank=16,
            mixer_rank=16,
            lora_rank=4,
            lora_alpha=8.0,
            coda_lora_rank=4,
            coda_lora_layers=2,
            grad_checkpoint=False,
            coda_feedback=True,
        )
        pp = PingPongLoopedQwen3(reloaded, cfg=pp_cfg)

        ids = torch.randint(1, 200, (2, 10))
        mask = torch.ones_like(ids)

        # 1. Step-0 identity check: T=1 == T=3
        with torch.no_grad():
            o1 = pp(input_ids=ids, attention_mask=mask, num_passes=1)["logits"]
            o3 = pp(input_ids=ids, attention_mask=mask, num_passes=3)["logits"]
            assert (o1 - o3).abs().max().item() < 1e-4, f"Step-0 T1/T3 drift: {(o1 - o3).abs().max().item()}"

        # 2. Full RLVR stem + forward_from_stem + backward gradient flow through frozen Marlin layers!
        stem = pp.compute_stem(ids, mask)
        out = pp.forward_from_stem(stem, num_passes=3)
        loss = F.cross_entropy(out["logits"][:, :-1, :].float().reshape(-1, 256), ids[:, 1:].reshape(-1))
        loss.backward()

        nz_params = [n for n, p in pp.loop_named_parameters() if p.grad is not None and p.grad.abs().sum().item() > 0]
        assert any("coda_feedback_bridge" in n for n in nz_params), "No grad on coda_feedback_bridge!"
        assert any("reverse_mixer" in n for n in nz_params), "No grad on reverse_mixer!"
        assert any("lora_b" in n for n in nz_params), "No grad on PassGatedLoRALinear!"
        # Frozen Marlin buffers remain grad-free
        for m in reloaded.modules():
            if isinstance(m, MarlinLinear):
                assert not m.qweight.requires_grad and not m.scales.requires_grad

        # 3. Cached generate() check
        pp.eval()
        gen = pp.generate(input_ids=ids[:1, :6], attention_mask=mask[:1, :6], max_new_tokens=4, num_passes=3, temperature=0.0)
        assert gen.shape == (1, 10)

    print(
        f"[PASS] test_qwen3_marlin_checkpoint_and_pingpong_rlvr_flow "
        f"(56 Marlin layers, SNR={meta['mean_snr_db']:.2f} dB, {len(nz_params)} loop tensors w/ non-zero grads)"
    )


if __name__ == "__main__":
    test_pack_unpack_bit_exact()
    test_matches_vllm_marlin_utils_if_installed()
    test_marlin_linear_autograd_exact()
    test_qwen3_marlin_checkpoint_and_pingpong_rlvr_flow()
    print("ALL MARLIN_QWEN3 CPU TESTS PASSED!")
