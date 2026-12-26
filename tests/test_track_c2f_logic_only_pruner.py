"""100% CPU Unit Tests for Stage D-5 (`Track C-2f`: Knowledge-Cleaned Logic-Only Tiny Model for
Compression — Attention-Preserving MLP Trimming + Closed-Form Ridge Subspace Repair +
Zero-VRAM Suffix-Hash Mixing) (`tests/test_track_c2f_logic_only_pruner.py`).

Tests (strictly CPU-only, zero CUDA):
  1. Exact `Qwen3.5-4B` physical parameter & MB/GB footprint accounting across all 5 `keep_ratio`
     levels (`1.00, 0.75, 0.50, 0.25, 0.15`), logic-backbone invariance, and break-even corpus math.
  2. `LogicOnlyMLPPruner` + Closed-Form Ridge Subspace Repair (`primal` & `Woodbury dual`) on
     synthetic multi-layer SwiGLU MLPs + CPU `MarlinLinear` weight extraction:
     - `ridge_repaired` achieves strictly lower held-out output MSE than `raw_pruned`
     - `logic_wanda` achieves strictly lower held-out output MSE than `random` pruning control
       at BOTH `50%` and `25%` keep ratios
     - Physically sliced `PhysicallySlicedSwiGLUMLP` (`[k, d]` & `[d, k]`) matches
       `LogicPrunedMLPWrapper` bit-for-bit (`atol=1e-5`) for BOTH `raw_pruned` and `ridge_repaired`
     - `restore_original_mlps()` restores exact unpruned outputs.
  3. End-to-end Mock Tiny SwiGLU LM lossless bit-exact `SHA-256 == EXACT` round-trip using a
     `50%`-pruned Logic-Only model + `CausalOnlineTemperature` + `CausalSuffixMatchMixer`, PLUS
     exact bit agreement of `measure_dual_raw_and_temp_suffix_bits` vs `measure_streaming_code_bits_v2`.
  4. Exp 1 probes (`12` factual + `12` in-context logic), calibration disjointness, atomic merged
     JSON, `py_compile`, `--help`, and `--only part0` CLI smoke check (`CUDA_VISIBLE_DEVICES=''`).
"""
from __future__ import annotations

import hashlib
import json
import os
import py_compile
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from eval_track_c2f_logic_only_compressor import (  # noqa: E402
    _match_probe_prediction,
    _save_merged_atomic,
    build_exp1_knowledge_and_logic_probes,
    build_logic_calibration_corpus,
    evaluate_probe_suite,
    measure_dual_raw_and_temp_suffix_bits,
)
from marlin_qwen3 import MarlinLinear, quantize_linear_weight_to_marlin  # noqa: E402
from qwen35_logic_only_pruner import (  # noqa: E402
    LogicOnlyMLPPruner,
    LogicPrunedMLPWrapper,
    PhysicallySlicedSwiGLUMLP,
    compute_breakeven_metrics,
    compute_pruned_qwen35_footprint,
    extract_linear_weight_fp32,
    fit_ridge_mlp_repair,
)
from qwen35_o1_neural_compressor import StreamingKVConfig  # noqa: E402
from qwen35_o1_neural_compressor_v2 import (  # noqa: E402
    CompressionV2Config,
    Qwen35O1ArithmeticCoderV2,
    measure_streaming_code_bits_v2,
)


# ---------------------------------------------------------------------------
# Fast Lossless Byte/Char Tokenizer & Synthetic SwiGLU Tiny CausalLM (CPU)
# ---------------------------------------------------------------------------


class _ByteTokenizer:
    """Lossless byte-level tokenizer (vocab=260) for fast deterministic CPU round-trip tests."""

    def __init__(self) -> None:
        self.bos_token_id = 256
        self.eos_token_id = 257
        self.vocab_size = 260

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        bs = bytes(int(t) for t in token_ids if 0 <= int(t) < 256)
        return bs.decode("utf-8", errors="ignore")


class _MockSwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _MockKVLayer:
    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys = k
        self.values = v
        self.is_initialized = True


class _MockCache:
    def __init__(self, num_layers: int) -> None:
        self.layers = [_MockKVLayer(torch.empty(0), torch.empty(0)) for _ in range(num_layers)]

    def get_seq_length(self) -> int:
        for lyr in self.layers:
            if isinstance(lyr.keys, torch.Tensor) and lyr.keys.ndim == 4 and lyr.keys.numel() > 0:
                return int(lyr.keys.shape[-2])
        return 0


class _MockDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int = 2) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.mlp = _MockSwiGLUMLP(self.hidden_size, intermediate_size)
        self.norm1 = nn.LayerNorm(self.hidden_size)
        self.norm2 = nn.LayerNorm(self.hidden_size)

    def forward(self, h: torch.Tensor, layer_cache: _MockKVLayer | None = None) -> torch.Tensor:
        B, T, D = h.shape
        x = self.norm1(h)
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        if layer_cache is not None:
            if layer_cache.keys.ndim == 4 and layer_cache.keys.numel() > 0:
                k = torch.cat([layer_cache.keys, k], dim=-2)
                v = torch.cat([layer_cache.values, v], dim=-2)
            layer_cache.keys = k
            layer_cache.values = v
        # Causal attention over cached keys
        kv_len = k.shape[-2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        q_pos = torch.arange(kv_len - T, kv_len, device=h.device).view(1, 1, T, 1)
        k_pos = torch.arange(kv_len, device=h.device).view(1, 1, 1, kv_len)
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        h = h + self.o_proj(ctx)
        h = h + self.mlp(self.norm2(h))
        return h


class _MockTinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, intermediate_size: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [_MockDecoderLayer(hidden_size, intermediate_size) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Any = None,
        position_ids: Any = None,
        past_key_values: _MockCache | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        h = self.embed_tokens(input_ids)
        pkv = past_key_values
        if use_cache and pkv is None:
            pkv = _MockCache(len(self.layers))
        for i, lyr in enumerate(self.layers):
            h = lyr(h, layer_cache=(pkv.layers[i] if pkv is not None else None))
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h, past_key_values=pkv)


class _MockTinySwiGLUCausalLM(nn.Module):
    """Compact deterministic CPU SwiGLU CausalLM mirroring `Qwen3_5ForCausalLM`'s API."""

    def __init__(
        self,
        *,
        vocab_size: int = 260,
        hidden_size: int = 32,
        intermediate_size: int = 96,
        num_layers: int = 4,
        seed: int = 1234,
    ) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
        )
        self.model = _MockTinyBackbone(vocab_size, hidden_size, intermediate_size, num_layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self._inject_structured_logic_vs_knowledge_neurons(seed=seed)

    @torch.no_grad()
    def _inject_structured_logic_vs_knowledge_neurons(self, seed: int) -> None:
        """Create clear separation between active logic neurons (with correlated redundancy for
        Ridge repair!) and low-activity knowledge neurons so pruning & repair effects are crisp."""
        g = torch.Generator().manual_seed(seed + 77)
        for lyr in self.model.layers:
            d = lyr.mlp.hidden_size
            m = lyr.mlp.intermediate_size
            n_primary = m // 4          # 25% strong primary logic neurons
            n_redundant = m // 4        # 25% correlated redundant logic neurons (repairable!)
            n_dormant = m - n_primary - n_redundant  # 50% low-energy dormant "knowledge" neurons

            w_gate_p = torch.randn((n_primary, d), generator=g) * 0.45
            w_up_p = torch.randn((n_primary, d), generator=g) * 0.45
            # Correlated redundant neurons: linear noisy combos of primary neurons
            mix = torch.randn((n_redundant, n_primary), generator=g) * (1.0 / (n_primary ** 0.5))
            w_gate_r = mix @ w_gate_p + 0.05 * torch.randn((n_redundant, d), generator=g)
            w_up_r = mix @ w_up_p + 0.05 * torch.randn((n_redundant, d), generator=g)
            # Dormant knowledge neurons (tiny projections on calibration stream)
            w_gate_k = torch.randn((n_dormant, d), generator=g) * 0.04
            w_up_k = torch.randn((n_dormant, d), generator=g) * 0.04

            lyr.mlp.gate_proj.weight.copy_(torch.cat([w_gate_p, w_gate_r, w_gate_k], dim=0))
            lyr.mlp.up_proj.weight.copy_(torch.cat([w_up_p, w_up_r, w_up_k], dim=0))

            w_down_p = torch.randn((d, n_primary), generator=g) * 0.30
            w_down_r = torch.randn((d, n_redundant), generator=g) * 0.25
            w_down_k = torch.randn((d, n_dormant), generator=g) * 0.05
            lyr.mlp.down_proj.weight.copy_(torch.cat([w_down_p, w_down_r, w_down_k], dim=1))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Any = None,
        position_ids: Any = None,
        past_key_values: _MockCache | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(out.last_hidden_state)
        return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


# ---------------------------------------------------------------------------
# Test 1: Exact Qwen3.5-4B Physical Parameter & Disk-Size Accounting
# ---------------------------------------------------------------------------


def test_qwen35_physical_footprint_accounting() -> None:
    ratios = (1.00, 0.75, 0.50, 0.25, 0.15)
    fps = [compute_pruned_qwen35_footprint(r) for r in ratios]

    # Exact verified Qwen3.5-4B parameter counts at keep_ratio=1.00
    fp100 = fps[0]
    assert fp100["d_ff_orig"] == 9216
    assert fp100["d_ff_kept"] == 9216
    assert fp100["params"]["embed_tokens_tied"] == 635_699_200
    assert fp100["params"]["gdn_24_layers"] == 1_011_356_160
    assert fp100["params"]["full_attn_8_layers"] == 293_605_376
    assert fp100["params"]["norms_and_misc"] == 166_400
    assert fp100["params"]["logic_backbone_total"] == 1_305_127_936
    assert fp100["params"]["mlp_32_layers"] == 2_264_924_160
    assert fp100["params"]["non_embed_body"] == 3_570_052_096
    assert fp100["params"]["total_tied"] == 4_205_751_296
    assert fp100["params"]["mlp_share_of_body_pct"] == pytest.approx(63.44, abs=0.05)

    # Expected kept neuron counts: 9216 -> 6912 -> 4608 -> 2304 -> 1382
    assert [fp["d_ff_kept"] for fp in fps] == [9216, 6912, 4608, 2304, 1382]

    # Logic backbone stays 100% invariant across all pruning levels!
    for fp in fps:
        assert fp["params"]["logic_backbone_total"] == 1_305_127_936
        assert fp["disk_size"]["logic_backbone_int4_mb"] == fp100["disk_size"]["logic_backbone_int4_mb"]

    # Strict monotonic decrease in MLP params & all physical disk sizes
    for prev, nxt in zip(fps[:-1], fps[1:]):
        assert nxt["params"]["mlp_32_layers"] < prev["params"]["mlp_32_layers"]
        assert nxt["params"]["non_embed_body"] < prev["params"]["non_embed_body"]
        assert nxt["disk_size"]["body_int4_mb"] < prev["disk_size"]["body_int4_mb"]
        assert nxt["disk_size"]["total_w4_body_w8_head_gb"] < prev["disk_size"]["total_w4_body_w8_head_gb"]
        assert nxt["disk_size"]["total_w4_all_gb"] < prev["disk_size"]["total_w4_all_gb"]

    # Break-even corpus calculation sanity checks
    be_full = compute_breakeven_metrics(
        raw_bytes=100_000,
        nn_compressed_bytes=10_000,
        ref_compressed_bytes=30_000,
        model_bytes=fp100["disk_size"]["total_w4_body_w8_head_bytes"],
    )
    be_half = compute_breakeven_metrics(
        raw_bytes=100_000,
        nn_compressed_bytes=10_000,
        ref_compressed_bytes=30_000,
        model_bytes=fps[2]["disk_size"]["total_w4_body_w8_head_bytes"],
    )
    assert be_full["beats_ref"] is True
    assert be_half["beats_ref"] is True
    assert be_half["breakeven_corpus_mb"] < be_full["breakeven_corpus_mb"]

    be_loss = compute_breakeven_metrics(
        raw_bytes=100_000,
        nn_compressed_bytes=35_000,
        ref_compressed_bytes=30_000,
        model_bytes=fps[2]["disk_size"]["total_w4_body_w8_head_bytes"],
    )
    assert be_loss["beats_ref"] is False
    assert be_loss["breakeven_corpus_mb"] is None


# ---------------------------------------------------------------------------
# Test 2: Closed-Form Ridge Repair + LogicOnlyMLPPruner + Physical Slicing + Marlin
# ---------------------------------------------------------------------------


def test_ridge_repair_primal_and_woodbury_equivalence() -> None:
    """Verify exact mathematical identity between primal `[k, k]` and Woodbury dual `[N, N]` solves."""
    torch.manual_seed(42)
    N, d_ff, d_model = 48, 80, 24
    A = torch.randn((N, d_ff), dtype=torch.float32)
    W = torch.randn((d_model, d_ff), dtype=torch.float32)

    # Case 1: k <= N -> primal_kk
    idx_small = torch.arange(0, 32, dtype=torch.long)
    w_p, m_p = fit_ridge_mlp_repair(A, W, idx_small, ridge_alpha=0.05)
    assert m_p["solver"] == "primal_kk"
    assert w_p.shape == (d_model, 32)
    assert m_p["mse_repaired"] < m_p["mse_raw"]

    # Case 2: k > N -> woodbury_nn, explicitly cross-checked against brute-force primal with SAME lam!
    idx_big = torch.arange(0, 64, dtype=torch.long)
    w_w, m_w = fit_ridge_mlp_repair(A, W, idx_big, ridge_alpha=0.05)
    assert m_w["solver"] == "woodbury_nn"
    assert w_w.shape == (d_model, 64)
    assert m_w["mse_repaired"] < m_w["mse_raw"]

    # Cross-check Woodbury against direct primal solve using exact m_w["lam"]
    A_K = A[:, idx_big]
    idx_d = torch.arange(64, d_ff, dtype=torch.long)
    R = A[:, idx_d] @ W[:, idx_d].T
    lam = m_w["lam"]
    G = A_K.T @ A_K + lam * torch.eye(64)
    delta_primal = torch.linalg.solve(G, A_K.T @ R)
    w_expected = W[:, idx_big] + delta_primal.T
    assert torch.allclose(w_w, w_expected, atol=1e-4, rtol=1e-4)


def test_logic_pruner_beats_raw_and_random_and_matches_physical_slice() -> None:
    """Verify on synthetic 4-layer SwiGLU model at 50% and 25% keep ratios:
      1. `ridge_repaired` achieves strictly lower held-out MSE than `raw_pruned`.
      2. `logic_wanda` achieves strictly lower held-out MSE than `random` pruning control.
      3. Physically sliced `PhysicallySlicedSwiGLUMLP` matches `LogicPrunedMLPWrapper` (`atol=1e-5`).
      4. `restore_original_mlps()` restores exact bit-identical outputs.
    """
    model = _MockTinySwiGLUCausalLM(vocab_size=260, hidden_size=32, intermediate_size=96, num_layers=4, seed=2026)
    model.eval()
    tok = _ByteTokenizer()

    # Calibration stream & held-out evaluation stream (disjoint!)
    calib_txt = ('{"service":"calib","op":"ADD","reg":12,"ok":true}\n' * 30)
    eval_txt = ('{"service":"eval","op":"MUL","reg":77,"ok":false}\n' * 12)
    calib_ids = tok.encode(calib_txt)
    eval_ids = torch.tensor([tok.encode(eval_txt)[:192]], dtype=torch.long)

    with torch.no_grad():
        ref_logits = model(input_ids=eval_ids, use_cache=False).logits.clone()
        # Capture reference per-layer MLP inputs & outputs on held-out eval
        eval_mlp_inputs: list[torch.Tensor] = []
        eval_mlp_outputs: list[torch.Tensor] = []
        hooks = []
        for lyr in model.model.layers:
            def _cap(_m, args, out):
                eval_mlp_inputs.append(args[0].detach().clone())
                eval_mlp_outputs.append(out.detach().clone())
            hooks.append(lyr.mlp.register_forward_hook(_cap))
        _ = model(input_ids=eval_ids, use_cache=False)
        for h in hooks:
            h.remove()

    pruner = LogicOnlyMLPPruner(model)
    calib_info = pruner.calibrate(calib_ids, chunk_size=128, max_ridge_samples=512)
    assert calib_info["num_layers"] == 4
    assert calib_info["calib_tokens"] == len(calib_ids)
    assert calib_info["mean_top50_output_energy_share"] > 0.70

    def _mean_heldout_mlp_mse() -> float:
        mses = []
        with torch.no_grad():
            for lidx, lyr in enumerate(model.model.layers):
                y_hat = lyr.mlp(eval_mlp_inputs[lidx])
                mses.append(float(F.mse_loss(y_hat, eval_mlp_outputs[lidx]).item()))
        return sum(mses) / len(mses)

    for kr in (0.50, 0.25):
        # 1. Logic-calibrated raw_pruned
        pruner.apply_pruning(kr, repair_mode="raw_pruned", selection_mode="logic_wanda")
        mse_logic_raw = _mean_heldout_mlp_mse()

        # Verify physically sliced layer matches LogicPrunedMLPWrapper bit-for-bit (raw_pruned)
        with torch.no_grad():
            for lidx in range(4):
                sliced_raw = pruner.export_physically_sliced_layer(
                    lidx, kr, repair_mode="raw_pruned", selection_mode="logic_wanda"
                )
                assert sliced_raw.gate_proj.weight.shape == (int(round(kr * 96)), 32)
                assert sliced_raw.up_proj.weight.shape == (int(round(kr * 96)), 32)
                assert sliced_raw.down_proj.weight.shape == (32, int(round(kr * 96)))
                y_wrap = model.model.layers[lidx].mlp(eval_mlp_inputs[lidx])
                y_phys = sliced_raw(eval_mlp_inputs[lidx])
                assert torch.allclose(y_wrap, y_phys, atol=1e-5, rtol=1e-5), (
                    f"Physical slice mismatch (raw_pruned, kr={kr}, L{lidx})"
                )

        # 2. Logic-calibrated ridge_repaired
        rep_info = pruner.apply_pruning(kr, repair_mode="ridge_repaired", selection_mode="logic_wanda", ridge_alpha=0.05)
        mse_logic_ridge = _mean_heldout_mlp_mse()
        assert rep_info["mean_mse_repaired"] < rep_info["mean_mse_raw"]
        assert mse_logic_ridge < mse_logic_raw, (
            f"Expected ridge_repaired MSE ({mse_logic_ridge:.6f}) < raw_pruned MSE ({mse_logic_raw:.6f}) at kr={kr}"
        )

        # Verify physically sliced layer matches LogicPrunedMLPWrapper bit-for-bit (ridge_repaired)
        with torch.no_grad():
            for lidx in range(4):
                sliced_rep = pruner.export_physically_sliced_layer(
                    lidx, kr, repair_mode="ridge_repaired", selection_mode="logic_wanda", ridge_alpha=0.05
                )
                assert isinstance(sliced_rep, PhysicallySlicedSwiGLUMLP)
                y_wrap = model.model.layers[lidx].mlp(eval_mlp_inputs[lidx])
                y_phys = sliced_rep(eval_mlp_inputs[lidx])
                assert torch.allclose(y_wrap, y_phys, atol=1e-5, rtol=1e-5), (
                    f"Physical slice mismatch (ridge_repaired, kr={kr}, L{lidx})"
                )

        # 3. Random-pruning control (raw & ridge)
        pruner.apply_pruning(kr, repair_mode="raw_pruned", selection_mode="random", seed=99)
        mse_rand_raw = _mean_heldout_mlp_mse()
        pruner.apply_pruning(kr, repair_mode="ridge_repaired", selection_mode="random", ridge_alpha=0.05, seed=99)
        mse_rand_ridge = _mean_heldout_mlp_mse()

        assert mse_logic_raw < mse_rand_raw, (
            f"Expected logic_wanda raw MSE ({mse_logic_raw:.6f}) < random raw MSE ({mse_rand_raw:.6f}) at kr={kr}"
        )
        assert mse_logic_ridge < mse_rand_ridge, (
            f"Expected logic_wanda ridge MSE ({mse_logic_ridge:.6f}) < random ridge MSE ({mse_rand_ridge:.6f}) at kr={kr}"
        )

    # 4. Restore original MLPs -> bit-identical unpruned logits!
    pruner.restore_original_mlps()
    with torch.no_grad():
        restored_logits = model(input_ids=eval_ids, use_cache=False).logits
    assert torch.equal(restored_logits, ref_logits)


def test_marlin_linear_weight_extraction_cpu() -> None:
    """Verify `extract_linear_weight_fp32` works cleanly on CPU-quantized `MarlinLinear` layers."""
    torch.manual_seed(7)
    in_f, out_f, gs = 128, 64, 64
    w_orig = torch.randn((out_f, in_f), dtype=torch.float32) * 0.1
    ml = MarlinLinear(in_f, out_f, group_size=gs, has_zp=True, has_bias=False, dtype=torch.bfloat16)
    qw, sc, qz, w_ref_kn = quantize_linear_weight_to_marlin(
        w_orig.to(torch.bfloat16), group_size=gs, has_zp=True, mse_grid=4, scale_dtype=torch.bfloat16
    )
    ml.qweight.copy_(qw)
    ml.scales.copy_(sc)
    ml.qzeros.copy_(qz)

    w_ext = extract_linear_weight_fp32(ml, device="cpu")
    assert w_ext.shape == (out_f, in_f)
    # w_ref_kn is rounded in bfloat16 (`(q - zp).bf16 * s.bf16`), while w_ext multiplies in FP32
    assert torch.equal(w_ext.to(torch.bfloat16), w_ref_kn.T)
    assert torch.allclose(w_ext, w_ref_kn.T.float(), atol=1e-3, rtol=1e-2)

    # Forward consistency check on CPU fallback
    x = torch.randn((2, 5, in_f), dtype=torch.float32)
    assert torch.allclose(ml(x), F.linear(x, w_ext), atol=1e-5)


# ---------------------------------------------------------------------------
# Test 3: End-to-End 50%-Pruned Logic-Only Bit-Exact SHA-256 Round-Trip
# ---------------------------------------------------------------------------


def test_end_to_end_pruned50_lossless_roundtrip_and_dual_scorer() -> None:
    """End-to-end CPU lossless SHA-256 == EXACT round-trip using a 50%-pruned Logic-Only model +
    `CausalOnlineTemperature` + `CausalSuffixMatchMixer`, PLUS exact dual-scorer bit agreement!
    """
    tok = _ByteTokenizer()
    model = _MockTinySwiGLUCausalLM(vocab_size=260, hidden_size=32, intermediate_size=96, num_layers=3, seed=77)
    model.eval()

    calib_text = ('{"k":"calib","v":123,"ok":true}\n' * 25)
    pruner = LogicOnlyMLPPruner(model)
    pruner.calibrate(tok.encode(calib_text), chunk_size=128, max_ridge_samples=256)
    pruner.apply_pruning(0.50, repair_mode="ridge_repaired", selection_mode="logic_wanda", ridge_alpha=0.05)

    # Verify all layers are wrapped with 50%-kept ridge_repaired wrappers
    for lyr in model.model.layers:
        assert isinstance(lyr.mlp, LogicPrunedMLPWrapper)
        assert lyr.mlp.mode == "ridge_repaired"
        assert lyr.mlp.d_ff_kept == 48

    sample_text = (
        '{"event":"deploy","service":"edge-a","status":200,"latency_ms":12.4}\n'
        '{"event":"deploy","service":"edge-b","status":200,"latency_ms":14.1}\n'
        '{"event":"deploy","service":"edge-a","status":200,"latency_ms":12.4}\n'
        "def verify_checksum(data: bytes) -> int:\n"
        "    return sum(data) % 65521\n"
    )
    orig_sha = hashlib.sha256(sample_text.encode("utf-8")).hexdigest()

    kv_cfg = StreamingKVConfig(mode="full_kv")
    v2_cfg = CompressionV2Config(
        use_causal_temp=True,
        temp_update_every=32,
        use_suffix_mixer=True,
        use_cache_bias=False,
        use_postnorm_ttt=False,
    )
    coder = Qwen35O1ArithmeticCoderV2(
        model, tok, kv_bank=None, kv_cfg=kv_cfg, v2_cfg=v2_cfg, freq_bits=18, is_hybrid_qwen35=False
    )

    bitstream, enc_stats = coder.compress_text(sample_text)
    dec_text, dec_stats = coder.decompress_text(bitstream)
    dec_sha = hashlib.sha256(dec_text.encode("utf-8")).hexdigest()

    assert dec_text == sample_text
    assert dec_sha == orig_sha
    assert enc_stats["n_tokens"] == dec_stats["n_tokens"] == len(tok.encode(sample_text))
    assert len(bitstream) < len(sample_text.encode("utf-8"))  # Suffix mixer + temp compress repetitive JSON!

    # Cross-check single-pass dual scorer against separate measure_streaming_code_bits_v2 calls
    tids = tok.encode(sample_text)
    raw_len = len(sample_text.encode("utf-8"))
    dual = measure_dual_raw_and_temp_suffix_bits(
        model,
        [tids],
        raw_bytes_len=raw_len,
        kv_cfg=kv_cfg,
        kv_bank=None,
        bos_token_id=tok.bos_token_id,
        prefill_chunk=64,
        freq_bits=18,
        is_hybrid_qwen35=False,
        temp_update_every=32,
    )
    ref_pure = measure_streaming_code_bits_v2(
        model,
        tids,
        raw_bytes_len=raw_len,
        kv_cfg=kv_cfg,
        kv_bank=None,
        v2_cfg=CompressionV2Config(
            use_causal_temp=False, use_suffix_mixer=False, use_cache_bias=False, use_postnorm_ttt=False
        ),
        bos_token_id=tok.bos_token_id,
        prefill_chunk=64,
        freq_bits=18,
        is_hybrid_qwen35=False,
    )
    ref_mix = measure_streaming_code_bits_v2(
        model,
        tids,
        raw_bytes_len=raw_len,
        kv_cfg=kv_cfg,
        kv_bank=None,
        v2_cfg=v2_cfg,
        bos_token_id=tok.bos_token_id,
        prefill_chunk=64,
        freq_bits=18,
        is_hybrid_qwen35=False,
    )
    assert dual["pure_llm"]["shannon_bits"] == pytest.approx(ref_pure["shannon_bits"], abs=1e-2)
    assert dual["plus_temp_suffix"]["shannon_bits"] == pytest.approx(ref_mix["shannon_bits"], abs=1e-2)
    assert dual["plus_temp_suffix"]["est_compressed_bytes"] == ref_mix["est_compressed_bytes"]
    assert dual["plus_temp_suffix"]["shannon_bits"] < dual["pure_llm"]["shannon_bits"]


# ---------------------------------------------------------------------------
# Test 4: Probes, Calibration Disjointness, Atomic JSON, py_compile & --help
# ---------------------------------------------------------------------------


def test_probes_calibration_disjointness_and_cli_smoke() -> None:
    # 1. Probes well-formed & matcher works
    know_p, logic_p = build_exp1_knowledge_and_logic_probes()
    assert len(know_p) == 12
    assert len(logic_p) == 12
    assert _match_probe_prediction("Astana\n", ["Astana"]) is True
    assert _match_probe_prediction("W", ["W"]) is True
    assert _match_probe_prediction("Water", ["W"]) is False
    assert _match_probe_prediction("KX-492", ["KX-492"]) is True

    # Run evaluate_probe_suite on tiny CPU mock model (smoke test!)
    tok = _ByteTokenizer()
    model = _MockTinySwiGLUCausalLM(vocab_size=260, hidden_size=16, intermediate_size=32, num_layers=2, seed=9)
    model.eval()
    k_res = evaluate_probe_suite(model, tok, know_p[:2], max_new_tokens=4, is_hybrid_qwen35=False)
    assert k_res["total"] == 2
    assert k_res["mean_answer_nll_per_tok"] > 0.0

    # 2. Calibration corpus builder & disjointness
    cal_txt, cal_ids, cal_prov = build_logic_calibration_corpus(tok, root=ROOT, target_tokens=2048)
    assert len(cal_ids) == 2048
    assert cal_prov["verified_disjoint_from_eval"] is True
    assert "auth-gateway" not in cal_txt
    assert "pricing_engine.py" not in cal_txt

    # 3. Atomic merged JSON checkpointing
    with tempfile.TemporaryDirectory() as td:
        jp = os.path.join(td, "track_c2f_test.json")
        _save_merged_atomic(jp, "part0", {"ok": True})
        _save_merged_atomic(jp, "exp1", {"hits": 11})
        with open(jp, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data["part0"] == {"ok": True}
        assert data["exp1"] == {"hits": 11}
        assert "last_updated" in data

        # 4. py_compile on all 3 Track C-2f files
        for rel in (
            "qwen35_logic_only_pruner.py",
            "eval_track_c2f_logic_only_compressor.py",
            os.path.join("tests", "test_track_c2f_logic_only_pruner.py"),
        ):
            py_compile.compile(os.path.join(ROOT, rel), doraise=True)

        # 5. CLI --help AND --only part0 smoke run (strictly CPU-only!)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        res_help = subprocess.run(
            [sys.executable, os.path.join(ROOT, "eval_track_c2f_logic_only_compressor.py"), "--help"],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        assert res_help.returncode == 0, res_help.stderr
        assert "--keep-ratios" in res_help.stdout

        part0_out = os.path.join(td, "part0_only.json")
        res_p0 = subprocess.run(
            [
                sys.executable,
                os.path.join(ROOT, "eval_track_c2f_logic_only_compressor.py"),
                "--only",
                "part0",
                "--out",
                part0_out,
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        assert res_p0.returncode == 0, res_p0.stderr
        with open(part0_out, "r", encoding="utf-8") as f:
            p0_data = json.load(f)
        assert "part0_physical_footprint" in p0_data
        assert set(p0_data["part0_physical_footprint"]["by_keep_ratio"].keys()) == {
            "1.00",
            "0.75",
            "0.50",
            "0.25",
            "0.15",
        }
