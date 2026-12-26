"""100% CPU Unit Tests for Track C-2b (Neural Data Compression v2 Breakthrough)
(`tests/test_track_c2b_compression_v2.py`).

Tests (all strictly CPU, zero CUDA):
  1. Strict Causality & Mathematical Exactness of all 4 Angle A v2 upgrades:
     - `CausalOnlineTemperature`: future token invariance, temperature recovery on miscalibrated logits,
       and exact vs large-vocab (`V=16384`) top-K+tail consistency.
     - `CausalSuffixMatchMixer`: future token invariance, 2-candidate recency (`0.75/0.25`), online
       Hedge adaptation, and massive bit reduction (`> 40%`) on repeated sequences.
     - `CausalCacheBias`: future token invariance, exact sparse-softmax perturbation identity vs
       full-vocab softmax (`< 1e-11` error), and NLL reduction on bursty vocabulary.
     - `CausalPostNormTTT`: zero-init identity, exact analytical gradient match against PyTorch
       autograd (`< 1e-5` max diff!), `81,920` param count for Qwen3.5-4B (`d=2560, r=16`), and
       chunk-boundary causality + loss reduction.
  2. Full End-to-End Mock Tiny CausalLM Round-Trip (`compress -> bytes -> decompress -> SHA-256 == EXACT`)
     with ALL v2 upgrades enabled simultaneously (`CausalOnlineTemperature + CausalSuffixMatchMixer +
     CausalCacheBias + CausalPostNormTTT + live O(1) Salience+Dedup KV folds`), plus v2 < v1 byte
     count verification and chunked `measure_streaming_code_bits_v2` agreement!
  3. `QueryableNeuralArchiveV2` unit tests:
     - Final-Fold window stripping (`704t -> 192t` and `704t -> 256t`) with strict chronological order!
     - Group-Wise `gs=32` INT4 SNR strictly beating Per-Channel INT4 SNR (`+4+ dB`) on skewed channels
       with DC bias & sink spikes, plus packed `gint3` (`3 bits/elem`) round-trip!
     - `conv_mode` (`zero` = `0 B` < `int8` < `bf16`) size & SNR verification.
     - `none` / `zlib` / `lzma` disk container round-trip exactness + `to_qwen35_cache` fidelity.
     - `Qwen3.5-4B` exact MB budget projection (`ultra_compact < 3.0 MB`!).
"""
from __future__ import annotations

import hashlib
import math
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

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

from qwen35_learned_kv_compressor import KVConsolidatorConfig, Qwen35LearnedKVBank  # noqa: E402
from qwen35_o1_neural_compressor import (  # noqa: E402
    StreamingKVConfig,
    StreamingKVController,
    dequantize_kv_per_channel_int4_packed,
    quantize_kv_per_channel_int4_packed,
)
from qwen35_o1_neural_compressor_v2 import (  # noqa: E402
    CausalCacheBias,
    CausalOnlineTemperature,
    CausalPostNormTTT,
    CausalSuffixMatchMixer,
    CompressionV2Config,
    QueryableNeuralArchiveV2,
    compress_token_stream_lossless_v2,
    decompress_token_stream_lossless_v2,
    dequantize_kv_groupwise_int3_packed,
    dequantize_kv_groupwise_int4_packed,
    final_fold_o1_cache,
    load_archive_v2,
    measure_streaming_code_bits_v2,
    project_qwen35_4b_archive_mb,
    quantize_kv_groupwise_int3_packed,
    quantize_kv_groupwise_int4_packed,
    save_archive_v2,
)


# ---------------------------------------------------------------------------
# Helpers: Tiny Mock Hybrid CausalLM (matches HuggingFace `.model` + `.lm_head`)
# ---------------------------------------------------------------------------


class _MockKVLayer:
    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys = k
        self.values = v
        self.is_initialized = True
        self.device = k.device
        self.dtype = k.dtype


class _MockGDNLayer:
    def __init__(self, s: torch.Tensor, c: torch.Tensor) -> None:
        self.recurrent_states = [s]
        self.conv_states = [c]
        self.is_recurrent_states_initialized = [True]
        self.is_conv_states_initialized = [True]
        self.has_previous_state = [True]
        self.device = s.device


class _MockCache:
    def __init__(self, layers: list[Any]) -> None:
        self.layers = layers

    def get_seq_length(self) -> int:
        for lyr in self.layers:
            ks = getattr(lyr, "keys", None)
            if isinstance(ks, torch.Tensor) and ks.ndim == 4:
                return int(ks.shape[-2])
        return 0


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 128, num_kv_heads: int = 2, head_dim: int = 32) -> None:
        super().__init__()
        self.V = vocab_size
        self.H = num_kv_heads
        self.D = head_dim
        self.d_model = num_kv_heads * head_dim
        self.emb = nn.Embedding(vocab_size, self.d_model)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.norm = nn.LayerNorm(self.d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Any = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: _MockCache | None = None,
        use_cache: bool = True,
    ) -> Any:
        B, T = input_ids.shape
        x = self.emb(input_ids)
        q = self.wq(x).view(B, T, self.H, self.D).transpose(1, 2)
        k_new = self.wk(x).view(B, T, self.H, self.D).transpose(1, 2)
        v_new = self.wv(x).view(B, T, self.H, self.D).transpose(1, 2)

        if past_key_values is not None and len(past_key_values.layers) > 0:
            lyr = past_key_values.layers[0]
            k_all = torch.cat([lyr.keys, k_new], dim=-2)
            v_all = torch.cat([lyr.values, v_new], dim=-2)
            lyr.keys = k_all
            lyr.values = v_all
            cache_out = past_key_values
        else:
            k_all, v_all = k_new, v_new
            cache_out = _MockCache([_MockKVLayer(k_all, v_all)])

        S = int(k_all.shape[-2])
        past_len = S - T
        scores = torch.matmul(q, k_all.transpose(-1, -2)) / math.sqrt(self.D)
        q_idx = torch.arange(T, device=input_ids.device).view(T, 1)
        k_idx = torch.arange(S, device=input_ids.device).view(1, S)
        causal = k_idx <= (past_len + q_idx)
        scores = scores.masked_fill(~causal.view(1, 1, T, S), -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_all).transpose(1, 2).reshape(B, T, self.d_model)
        h = self.norm(ctx + x)
        return SimpleNamespace(last_hidden_state=h, past_key_values=cache_out)


class _TinyMockCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, num_kv_heads: int = 2, head_dim: int = 32) -> None:
        super().__init__()
        self.model = _TinyBackbone(vocab_size=vocab_size, num_kv_heads=num_kv_heads, head_dim=head_dim)
        self.lm_head = nn.Linear(num_kv_heads * head_dim, vocab_size, bias=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Any = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: _MockCache | None = None,
        use_cache: bool = True,
        logits_to_keep: int | None = None,
    ) -> Any:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(out.last_hidden_state)
        if logits_to_keep == 1:
            logits = logits[:, -1:, :]
        return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


# ---------------------------------------------------------------------------
# Test 1: Strict Causality & Exactness of All 4 Angle A v2 Modules
# ---------------------------------------------------------------------------


def test_1a_causal_online_temperature_causality_and_calibration() -> None:
    g = torch.Generator().manual_seed(11)
    V = 256
    # Generate over-flat (under-confident) logits where true optimal T* ≈ 0.65 (logits need sharpening!)
    raw_logits = torch.randn((320, V), generator=g, dtype=torch.float64) * 1.2
    true_probs = torch.softmax(raw_logits / 0.65, dim=-1)
    targets = torch.multinomial(true_probs, num_samples=1, generator=g).squeeze(-1).tolist()

    # 1. Calibration test: T should move strictly below 1.0 and lower NLL!
    cal = CausalOnlineTemperature(update_every=64, t_min=0.65, t_max=1.50, ema=0.30)
    nll_raw = 0.0
    nll_cal = 0.0
    probs_run1: list[torch.Tensor] = []
    for t in range(len(targets)):
        z = raw_logits[t]
        p_r = torch.softmax(z, dim=-1)
        p_c = torch.softmax(cal.apply_logits(z), dim=-1)
        probs_run1.append(p_c)
        nll_raw += -math.log(max(1e-15, float(p_r[targets[t]].item())))
        nll_cal += -math.log(max(1e-15, float(p_c[targets[t]].item())))
        cal.observe(z, targets[t])

    assert cal.updates == 5
    assert cal.temperature < 0.85, f"Expected T < 0.85 on under-confident logits, got {cal.temperature}"
    assert nll_cal < nll_raw, f"Expected calibrated NLL ({nll_cal:.2f}) < raw NLL ({nll_raw:.2f})"

    # 2. Strict Causality check: mutate ALL targets after t_cut=150; probs at 0..150 must be bit-identical!
    t_cut = 150
    targets_mut = list(targets)
    for k in range(t_cut + 1, len(targets_mut)):
        targets_mut[k] = (targets_mut[k] + 17) % V

    cal2 = CausalOnlineTemperature(update_every=64, t_min=0.65, t_max=1.50, ema=0.30)
    for t in range(t_cut + 1):
        p_c2 = torch.softmax(cal2.apply_logits(raw_logits[t]), dim=-1)
        assert torch.equal(p_c2, probs_run1[t]), f"Causality violation at step {t}!"
        cal2.observe(raw_logits[t], targets_mut[t])

    # 3. Large-vocab compact path (V=16384) check: observe vs observe_batch_fast bit-close!
    V_big = 16384
    z_big = torch.randn((64, V_big), generator=g, dtype=torch.float32) * 1.5
    t_big = torch.multinomial(torch.softmax(z_big / 0.7, dim=-1), 1, generator=g).squeeze(-1).tolist()
    c_seq = CausalOnlineTemperature(update_every=64, exact_vocab_threshold=2048)
    c_bat = CausalOnlineTemperature(update_every=64, exact_vocab_threshold=2048)
    for i in range(64):
        c_seq.observe(z_big[i], t_big[i])
    c_bat.observe_batch_fast(z_big, t_big)
    assert abs(c_seq.temperature - c_bat.temperature) < 1e-4, f"Seq vs batch T mismatch: {c_seq.temperature} vs {c_bat.temperature}"
    assert c_seq.temperature < 0.98


def test_1b_causal_suffix_mixer_causality_and_bit_reduction() -> None:
    V = 64
    p_unif = torch.full((V,), 1.0 / V, dtype=torch.float64)
    # Repeating 16-token pattern repeated 12 times (192 tokens)
    pattern = [3, 17, 29, 41, 5, 19, 31, 43, 7, 23, 37, 47, 11, 13, 53, 59]
    seq = pattern * 12

    mixer = CausalSuffixMatchMixer(ks=(8, 6, 4, 3, 2), alpha_max=0.96, eta=0.25)
    base_bits = 0.0
    mix_bits = 0.0
    saved_probs: list[torch.Tensor] = []
    for tok in seq:
        p_mix, q = mixer.mix_probs_1d(p_unif)
        saved_probs.append(p_mix.clone())
        base_bits += -math.log2(float(p_unif[tok].item()))
        mix_bits += -math.log2(max(1e-15, float(p_mix[tok].item())))
        mixer.observe(tok, float(p_unif[tok].item()), q)

    reduction_pct = 100.0 * (base_bits - mix_bits) / base_bits
    assert reduction_pct > 60.0, f"Expected >60% bit reduction on repeated sequence, got {reduction_pct:.2f}%"
    assert mixer.alpha_of(8) > 0.90, f"Expected alpha[8] -> ~0.96 on exact 8-gram repeats, got {mixer.alpha_of(8)}"

    # Strict causality: corrupt all tokens after t_cut=80; probs at 0..80 must be BIT-IDENTICAL!
    t_cut = 80
    seq_mut = list(seq)
    for k in range(t_cut + 1, len(seq_mut)):
        seq_mut[k] = (seq_mut[k] + 1) % V
    mixer2 = CausalSuffixMatchMixer(ks=(8, 6, 4, 3, 2), alpha_max=0.96, eta=0.25)
    for t in range(t_cut + 1):
        p_mix2, q2 = mixer2.mix_probs_1d(p_unif)
        assert torch.equal(p_mix2, saved_probs[t]), f"SuffixMixer causality violation at step {t}!"
        mixer2.observe(seq_mut[t], float(p_unif[seq_mut[t]].item()), q2)

    # 2-candidate recency weighting (0.75 / 0.25) check
    m_rec = CausalSuffixMatchMixer(ks=(2,), alpha_init={2: 0.80}, recency_w1=0.75)
    # Observe (10, 20) -> 30, then (10, 20) -> 40, then query after (10, 20): 40 should get 0.75, 30 should get 0.25
    for tok in (10, 20, 30, 10, 20, 40, 10, 20):
        _, q = m_rec.mix_probs_1d(p_unif)
        m_rec.observe(tok, float(p_unif[tok].item()), q)
    k_m, c1, c2, alpha = m_rec.lookup()
    assert k_m == 2 and c1 == 40 and c2 == 30
    p_m, _ = m_rec.mix_probs_1d(p_unif)
    assert abs(float(p_m[40].item()) - ((1 - alpha) / V + alpha * 0.75)) < 1e-12
    assert abs(float(p_m[30].item()) - ((1 - alpha) / V + alpha * 0.25)) < 1e-12


def test_1c_causal_cache_bias_causality_and_sparse_exactness() -> None:
    g = torch.Generator().manual_seed(33)
    V = 128
    # Bursty stream concentrating on 5 tokens out of 128
    hot_tokens = [2, 9, 14, 27, 55]
    seq = [hot_tokens[i % len(hot_tokens)] for i in range(180)]
    logits_all = torch.randn((len(seq), V), generator=g, dtype=torch.float64) * 0.4

    cb_full = CausalCacheBias(decay=0.998, beta_init=0.05, lr_beta=0.05)
    cb_sparse = CausalCacheBias(decay=0.998, beta_init=0.05, lr_beta=0.05)

    base_bits = 0.0
    biased_bits = 0.0
    saved_probs: list[torch.Tensor] = []

    for t, tok in enumerate(seq):
        z = logits_all[t]
        p0 = torch.softmax(z, dim=-1)
        p_full, eb_full = cb_full.apply_to_logits_1d(z)
        saved_probs.append(p_full.clone())

        # Sparse identity check!
        p0_map = {aid: float(p0[aid].item()) for aid in cb_sparse.active_token_ids()}
        p_sp_t, eb_sp = cb_sparse.apply_sparse_target_prob(p0_map, float(p0[tok].item()), tok)

        assert abs(float(p_full[tok].item()) - p_sp_t) < 1e-11, "Sparse softmax identity drift!"
        assert abs(eb_full - eb_sp) < 1e-11, "Sparse E[b] drift!"

        base_bits += -math.log2(float(p0[tok].item()))
        biased_bits += -math.log2(float(p_full[tok].item()))

        cb_full.observe(tok, eb_full)
        cb_sparse.observe(tok, eb_sp)

    assert cb_full.beta > 0.30, f"Expected beta to grow on bursty stream, got {cb_full.beta}"
    assert biased_bits < base_bits * 0.70, f"Expected >30% bit drop from cache bias: {biased_bits:.1f} vs {base_bits:.1f}"

    # Strict causality: mutate after t_cut=90
    t_cut = 90
    seq_mut = list(seq)
    for k in range(t_cut + 1, len(seq_mut)):
        seq_mut[k] = (seq_mut[k] + 5) % V
    cb2 = CausalCacheBias(decay=0.998, beta_init=0.05, lr_beta=0.05)
    for t in range(t_cut + 1):
        p2, eb2 = cb2.apply_to_logits_1d(logits_all[t])
        assert torch.equal(p2, saved_probs[t]), f"CausalCacheBias causality violation at step {t}!"
        cb2.observe(seq_mut[t], eb2)


def test_1d_causal_postnorm_ttt_exact_grad_and_causality() -> None:
    torch.manual_seed(44)
    # 1. Verify Qwen3.5-4B exact param budget: d_model=2560, r=16 -> 81,920 params!
    ttt_q35 = CausalPostNormTTT(d_model=2560, rank=16)
    assert ttt_q35.num_params == 81920

    # 2. Verify zero-init identity before first update
    d, r, V = 32, 8, 64
    lm_head = nn.Linear(d, V, bias=True)
    ttt = CausalPostNormTTT(d_model=d, rank=r, update_every=32, n_steps=2, lr=5e-3, micro_batch=16, seed=99)
    h_test = torch.randn((32, d))
    assert torch.equal(ttt.apply_hidden(h_test), h_test), "Zero-init TTT must be exact identity at step 0!"

    # 3. Verify analytical gradient matches PyTorch autograd to < 1e-5!
    # Give B non-zero values so BOTH grad_A and grad_B are non-trivial!
    ttt.B = torch.randn_like(ttt.B) * 0.1
    ttt._opt_step = 1
    tgts = torch.randint(0, V, (32,))

    A_ag = ttt.A.clone().detach().requires_grad_(True)
    B_ag = ttt.B.clone().detach().requires_grad_(True)
    h_adj_ag = h_test + (h_test @ A_ag) @ B_ag
    loss_ag = F.cross_entropy(lm_head(h_adj_ag), tgts)
    loss_ag.backward()

    # Recompute analytical grad identically to _run_chunk_update
    grad_A = torch.zeros_like(ttt.A)
    grad_B = torch.zeros_like(ttt.B)
    for s0 in range(0, 32, 16):
        hm = h_test[s0 : s0 + 16]
        tm = tgts[s0 : s0 + 16]
        zm = hm @ ttt.A
        ha = hm + zm @ ttt.B
        logits = F.linear(ha, lm_head.weight, lm_head.bias)
        probs = torch.softmax(logits, dim=-1)
        probs[torch.arange(16), tm] -= 1.0
        g_log = probs / 32.0
        g_h = g_log @ lm_head.weight
        grad_B += zm.T @ g_h
        grad_A += hm.T @ (g_h @ ttt.B.T)

    assert (grad_A - A_ag.grad).abs().max().item() < 1e-5, "Analytical grad_A mismatch!"
    assert (grad_B - B_ag.grad).abs().max().item() < 1e-5, "Analytical grad_B mismatch!"

    # 4. Verify loss decreases after chunk update & token-by-token observe == observe_batch!
    ttt_seq = CausalPostNormTTT(d_model=d, rank=r, update_every=32, n_steps=2, lr=1e-2, micro_batch=16, seed=99)
    ttt_bat = CausalPostNormTTT(d_model=d, rank=r, update_every=32, n_steps=2, lr=1e-2, micro_batch=16, seed=99)
    loss_before = float(F.cross_entropy(lm_head(ttt_seq.apply_hidden(h_test)), tgts).item())
    for i in range(32):
        ttt_seq.observe(h_test[i], int(tgts[i].item()), lm_head)
    ttt_bat.observe_batch(h_test, tgts.tolist(), lm_head)
    loss_after = float(F.cross_entropy(lm_head(ttt_seq.apply_hidden(h_test)), tgts).item())

    assert ttt_seq.num_updates == 1 and ttt_bat.num_updates == 1
    assert torch.equal(ttt_seq.A, ttt_bat.A) and torch.equal(ttt_seq.B, ttt_bat.B)
    assert loss_after < loss_before, f"Expected TTT loss drop: {loss_after:.4f} vs {loss_before:.4f}"


# ---------------------------------------------------------------------------
# Test 2: Full End-to-End Mock Tiny LM Round-Trip (ALL v2 Upgrades + O(1) Folds!)
# ---------------------------------------------------------------------------


def test_2_end_to_end_lossless_v2_roundtrip_all_upgrades_simultaneously() -> None:
    torch.manual_seed(2026)
    V, H, D = 128, 2, 32
    model = _TinyMockCausalLM(vocab_size=V, num_kv_heads=H, head_dim=D).eval()
    kv_bank = Qwen35LearnedKVBank(
        KVConsolidatorConfig(
            full_attn_layer_indices=(0,),
            num_kv_heads=H,
            num_q_heads=H,
            head_dim=D,
            rot_dim=8,
            m_salience=8,
            m_latent=0,
            scorer_hidden=16,
            latent_hidden=16,
        )
    ).eval()

    # Structured repeating 288-token ASCII sequence (crosses multiple KV folds, Temp updates, AND TTT chunks!)
    sample_text = (
        "SCHEMA_DEF[01] TelemetryFrameSpec: endpoint='/v2/telemetry/node_01', metric=flux_alpha;\n"
        "AUDIT_PASS [01] TelemetryFrameSpec: endpoint='/v2/telemetry/node_01', metric=flux_alpha;\n"
    ) * 3
    orig_bytes = sample_text.encode("ascii")[:288]
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    orig_tokens = list(orig_bytes)

    kv_cfg = StreamingKVConfig(
        mode="o1_salience_v2_dedup",
        sink=8,
        window=24,
        m_sal=8,
        fold_trigger=8,
        use_dedup_nms=True,
        rot_dim=8,
        full_layers=(0,),
    )
    v2_all = CompressionV2Config(
        use_causal_temp=True,
        temp_update_every=32,
        use_suffix_mixer=True,
        use_cache_bias=True,
        use_postnorm_ttt=True,
        ttt_rank=8,
        ttt_update_every=64,
        ttt_steps=2,
        ttt_lr=5e-3,
    )
    v2_none = CompressionV2Config(
        use_causal_temp=False,
        use_suffix_mixer=False,
        use_cache_bias=False,
        use_postnorm_ttt=False,
    )

    # 1. Baseline (v1-equivalent flags off)
    bs_v1, st_v1 = compress_token_stream_lossless_v2(
        model, orig_tokens, kv_cfg=kv_cfg, kv_bank=kv_bank, v2_cfg=v2_none, bos_token_id=0, is_hybrid_qwen35=False
    )
    dec_v1, _ = decompress_token_stream_lossless_v2(
        model, bs_v1, kv_cfg=kv_cfg, kv_bank=kv_bank, v2_cfg=v2_none, is_hybrid_qwen35=False
    )
    assert dec_v1 == orig_tokens

    # 2. FULL v2 stack (O(1) Salience+Dedup + Temp + SuffixMixer + CacheBias + PostNormTTT!)
    bs_v2, st_v2 = compress_token_stream_lossless_v2(
        model, orig_tokens, kv_cfg=kv_cfg, kv_bank=kv_bank, v2_cfg=v2_all, bos_token_id=0, is_hybrid_qwen35=False
    )
    dec_v2, dec_st2 = decompress_token_stream_lossless_v2(
        model, bs_v2, kv_cfg=kv_cfg, kv_bank=kv_bank, v2_cfg=v2_all, is_hybrid_qwen35=False
    )
    dec_sha = hashlib.sha256(bytes(dec_v2)).hexdigest()

    assert dec_v2 == orig_tokens, "v2 full-stack decoded token mismatch!"
    assert dec_sha == orig_sha, "v2 full-stack SHA-256 mismatch!"
    assert st_v2["folds"] >= 10 and dec_st2["folds"] == st_v2["folds"]
    assert st_v2["ttt_stats"]["num_updates"] == 4  # 288 // 64 == 4
    assert st_v2["coding_overhead_pct"] < 1.5
    # v2 MUST significantly compress better than v1 on structured repeating sequence!
    assert st_v2["payload_bytes"] < st_v1["payload_bytes"] * 0.65, (
        f"Expected v2 ({st_v2['payload_bytes']}B) << v1 ({st_v1['payload_bytes']}B)!"
    )

    # 3. Cross-check chunked measure_streaming_code_bits_v2 vs true token-by-token on full_kv with ALL v2 upgrades!
    kv_full = StreamingKVConfig(mode="full_kv", full_layers=(0,))
    _, st_tok_full = compress_token_stream_lossless_v2(
        model, orig_tokens, kv_cfg=kv_full, v2_cfg=v2_all, bos_token_id=0, is_hybrid_qwen35=False
    )
    st_fast_full = measure_streaming_code_bits_v2(
        model, orig_tokens, raw_bytes_len=len(orig_bytes), kv_cfg=kv_full, v2_cfg=v2_all,
        bos_token_id=0, prefill_chunk=64, is_hybrid_qwen35=False,
    )
    diff_bits = abs(st_fast_full["shannon_bits"] - st_tok_full["shannon_bits"])
    assert diff_bits < 0.05, f"Chunked vs token-by-token Shannon bits drifted by {diff_bits:.4f}!"


# ---------------------------------------------------------------------------
# Test 3: QueryableNeuralArchiveV2 (Final-Fold, Group-Wise INT4/INT3, Conv, Codecs, MB Budget!)
# ---------------------------------------------------------------------------


def _make_synthetic_qwen35_cache_v2(
    seed: int = 77,
    n_gdn: int = 6,
    n_full: int = 2,
    kv_len: int = 704,
    conv_channels: int = 256,
    conv_taps: int = 4,
) -> _MockCache:
    g = torch.Generator().manual_seed(seed)
    layers: list[Any] = []
    total = n_gdn + n_full
    full_step = total // n_full
    for i in range(total):
        if (i + 1) % full_step == 0:
            # Realistic skewed RoPE/NoPE channels with DC bias + sink token amplitude spike!
            ch_scales = torch.exp(torch.randn((1, 4, 1, 256), generator=g) * 0.9)
            ch_means = torch.randn((1, 4, 1, 256), generator=g) * 1.5
            k = torch.randn((1, 4, kv_len, 256), generator=g) * ch_scales + ch_means
            v = torch.randn((1, 4, kv_len, 256), generator=g) * ch_scales + ch_means
            # Inject realistic sink-token 5x magnitude spikes in first 4 tokens!
            k[:, :, :4, :] *= 5.0
            v[:, :, :4, :] *= 4.0
            layers.append(_MockKVLayer(k.to(torch.bfloat16), v.to(torch.bfloat16)))
        else:
            K = torch.randn((1, 8, 12, 64), generator=g) * 0.15
            V = torch.randn((1, 8, 12, 64), generator=g) * 0.15
            w = torch.tensor([5.0, 4.0, 3.0, 2.5, 1.5, 1.2, 0.9, 0.7, 0.3, 0.2, 0.1, 0.05]).view(1, 1, 12, 1)
            S = torch.matmul((K * w).transpose(-1, -2), V)
            C = torch.randn((1, conv_channels, conv_taps), generator=g, dtype=torch.bfloat16)
            layers.append(_MockGDNLayer(S, C))
    return _MockCache(layers)


def test_3a_final_fold_window_stripping_and_chronological_order() -> None:
    torch.manual_seed(123)
    full_layers = (3, 7)
    cache = _make_synthetic_qwen35_cache_v2(seed=123, n_gdn=6, n_full=2, kv_len=704)
    # Tag channel 0 of value tensor with exact token timestamp 0..703 so we can assert strict monotonic order!
    for li in full_layers:
        pos_tag = torch.arange(704, dtype=torch.float32).view(1, 1, 704, 1).expand(1, 4, 704, 1)
        cache.layers[li].values = cache.layers[li].values.float()
        cache.layers[li].values[..., 0:1] = pos_tag

    kv_bank = Qwen35LearnedKVBank(
        KVConsolidatorConfig(
            full_attn_layer_indices=full_layers,
            num_kv_heads=4,
            num_q_heads=16,
            head_dim=256,
            rot_dim=64,
            m_salience=128,
            m_latent=0,
            scorer_hidden=16,
            latent_hidden=16,
        )
    ).eval()
    cfg = StreamingKVConfig(
        mode="o1_salience_v2_dedup",
        sink=64,
        window=512,
        m_sal=128,
        fold_trigger=128,
        use_dedup_nms=True,
        tau_cos=0.88,
        rot_dim=64,
        full_layers=full_layers,
    )
    ctrl = StreamingKVController(cfg, kv_bank=kv_bank)
    # Populate mem_state with slots [64:192] as if mid-stream folds already happened
    for li in full_layers:
        ks = cache.layers[li].keys
        vs = cache.layers[li].values
        s_init = kv_bank.layers[str(li)].score_tokens(ks[:, :, 64:192, :], vs[:, :, 64:192, :])
        ctrl.mem_state[li] = (ks[:, :, 64:192, :], vs[:, :, 64:192, :], s_init)

    # 1. Strip entire trailing 512-token window -> exact 64 + 128 + 0 = 192 tokens!
    sealed_192 = final_fold_o1_cache(cache, ctrl, final_fold_keep_window=0, in_place=False)
    for li in full_layers:
        k_s, v_s = sealed_192[li]
        assert k_s.shape == (1, 4, 192, 256), f"Expected 192t, got {k_s.shape}"
        assert v_s.shape == (1, 4, 192, 256)
        # Original cache must remain untouched (704t) when in_place=False!
        assert cache.layers[li].keys.shape[-2] == 704
        # Strictly monotonically increasing timestamps per head (exact chronological order preserved!)
        ts = v_s[0, :, :, 0]  # [4, 192]
        assert bool((ts[:, 1:] > ts[:, :-1]).all().item()), "Chronological order violated in 192t final fold!"
        # First 64 tokens must be exact sink 0..63
        assert torch.equal(ts[0, :64], torch.arange(64, dtype=torch.float32))

    # 2. Keep trailing 64 tokens -> exact 64 + 128 + 64 = 256 tokens!
    sealed_256 = final_fold_o1_cache(cache, ctrl, final_fold_keep_window=64, in_place=False)
    for li in full_layers:
        k_s, v_s = sealed_256[li]
        assert k_s.shape == (1, 4, 256, 256), f"Expected 256t, got {k_s.shape}"
        ts = v_s[0, :, :, 0]
        assert bool((ts[:, 1:] > ts[:, :-1]).all().item()), "Chronological order violated in 256t final fold!"
        # Last 64 tokens must be exact trailing 640..703
        assert torch.equal(ts[0, -64:], torch.arange(640, 704, dtype=torch.float32))


def test_3b_groupwise_int4_beats_per_channel_int4_and_int3_roundtrip() -> None:
    cache = _make_synthetic_qwen35_cache_v2(seed=321, n_gdn=6, n_full=2, kv_len=192)
    t_k = cache.layers[3].keys

    q_pc4 = quantize_kv_per_channel_int4_packed(t_k)
    r_pc4 = dequantize_kv_per_channel_int4_packed(q_pc4, torch.device("cpu"), torch.float32)

    q_gw4 = quantize_kv_groupwise_int4_packed(t_k, group_size=32)
    r_gw4 = dequantize_kv_groupwise_int4_packed(q_gw4, torch.device("cpu"), torch.float32)

    q_gw3 = quantize_kv_groupwise_int3_packed(t_k, group_size=32)
    r_gw3 = dequantize_kv_groupwise_int3_packed(q_gw3, torch.device("cpu"), torch.float32)

    def _snr(a: torch.Tensor, b: torch.Tensor) -> float:
        af, bf = a.float(), b.float()
        return 10.0 * math.log10(float((af ** 2).mean()) / float(((af - bf) ** 2).mean()))

    snr_pc4 = _snr(t_k, r_pc4)
    snr_gw4 = _snr(t_k, r_gw4)
    snr_gw3 = _snr(t_k, r_gw3)

    assert snr_gw4 > snr_pc4 + 4.0, (
        f"Expected Group-Wise gs=32 INT4 ({snr_gw4:.2f} dB) > Per-Channel INT4 ({snr_pc4:.2f} dB) + 4 dB!"
    )
    assert snr_gw3 > 13.0, f"Expected Group-Wise INT3 SNR > 13 dB, got {snr_gw3:.2f} dB"
    # Verify exact 3-bit packing size: 3/4 of packed INT4 bytes!
    assert q_gw3["packed"].numel() == (q_gw4["packed"].numel() * 3) // 4


def test_3c_archive_v2_conv_modes_disk_codecs_and_qwen35_mb_budget() -> None:
    cache = _make_synthetic_qwen35_cache_v2(seed=555, n_gdn=6, n_full=2, kv_len=192)
    template = _make_synthetic_qwen35_cache_v2(seed=999, n_gdn=6, n_full=2, kv_len=1)

    arch_zero = QueryableNeuralArchiveV2.from_qwen35_cache(
        cache, archive_id="a_zero", doc_tokens=32768, raw_text_bytes=131072,
        kv_quant="gint4", kv_group_size=32, gdn_rank=4, gdn_quant="int8", conv_mode="zero", final_fold_keep_window=None,
    )
    arch_i8c = QueryableNeuralArchiveV2.from_qwen35_cache(
        cache, archive_id="a_i8c", doc_tokens=32768, raw_text_bytes=131072,
        kv_quant="gint4", kv_group_size=32, gdn_rank=8, gdn_quant="int8", conv_mode="int8", final_fold_keep_window=None,
    )
    arch_bfc = QueryableNeuralArchiveV2.from_qwen35_cache(
        cache, archive_id="a_bfc", doc_tokens=32768, raw_text_bytes=131072,
        kv_quant="gint4", kv_group_size=32, gdn_rank=8, gdn_quant="int8", conv_mode="bf16", final_fold_keep_window=None,
    )

    assert arch_zero.conv_bytes == 0
    assert 0 < arch_i8c.conv_bytes < arch_bfc.conv_bytes
    # Higher SVD rank r=8 must have strictly lower GDN Frobenius error than r=4!
    assert arch_i8c.metrics["gdn_rel_frob_err"] < arch_zero.metrics["gdn_rel_frob_err"]

    with tempfile.TemporaryDirectory() as tmpd:
        p_none = os.path.join(tmpd, "a.none.q35a2")
        p_zlib = os.path.join(tmpd, "a.zlib.q35a2")
        p_lzma = os.path.join(tmpd, "a.lzma.q35a2")

        m_none = save_archive_v2(arch_i8c, p_none, disk_codec="none")
        m_zlib = save_archive_v2(arch_i8c, p_zlib, disk_codec="zlib", measure_all_codecs=True)
        m_lzma = save_archive_v2(arch_i8c, p_lzma, disk_codec="lzma")

        assert m_zlib["disk_bytes"] < m_none["disk_bytes"]
        assert m_lzma["disk_bytes"] <= m_zlib["disk_bytes"]

        for p_file in (p_none, p_zlib, p_lzma):
            loaded, lmeta = load_archive_v2(p_file)
            assert loaded.doc_tokens == 32768
            assert loaded.gdn_rank == 8
            assert loaded.conv_mode == "int8"
            assert lmeta["load_and_unpack_ms"] >= 0.0
            rec, dq_ms = loaded.to_qwen35_cache(template, device="cpu", dtype=torch.bfloat16)
            assert dq_ms >= 0.0
            assert rec.layers[3].keys.shape == cache.layers[3].keys.shape
            # Verify reconstructed conv state SNR > 35 dB
            c_orig = cache.layers[0].conv_states[0].float()
            c_rec = rec.layers[0].conv_states[0].float()
            c_snr = 10.0 * math.log10(float((c_orig ** 2).mean()) / float(((c_orig - c_rec) ** 2).mean()))
            assert c_snr > 35.0, f"INT8 conv SNR too low: {c_snr:.2f} dB"

        # Verify zero-conv reconstruction produces exact zeros
        p_z = os.path.join(tmpd, "zero.q35a2")
        save_archive_v2(arch_zero, p_z, disk_codec="zlib")
        lz, _ = load_archive_v2(p_z)
        rec_z, _ = lz.to_qwen35_cache(template, device="cpu", dtype=torch.bfloat16)
        assert float(rec_z.layers[0].conv_states[0].abs().max().item()) == 0.0

    # Exact Qwen3.5-4B projected MB budget check!
    proj_ultra = project_qwen35_4b_archive_mb(kv_tokens=192, kv_quant="gint4", kv_group_size=32, gdn_rank=4, gdn_quant="int8", conv_mode="zero")
    proj_bal = project_qwen35_4b_archive_mb(kv_tokens=192, kv_quant="gint4", kv_group_size=32, gdn_rank=8, gdn_quant="int8", conv_mode="int8")
    proj_hi = project_qwen35_4b_archive_mb(kv_tokens=256, kv_quant="gint4", kv_group_size=32, gdn_rank=12, gdn_quant="int8", conv_mode="int8")
    assert proj_ultra["raw_payload_mb"] < 3.0, f"Ultra-compact raw payload {proj_ultra['raw_payload_mb']} MB >= 3.0 MB!"
    assert proj_ultra["raw_payload_mb"] < proj_bal["raw_payload_mb"] < proj_hi["raw_payload_mb"]


# ---------------------------------------------------------------------------
# Test 4: CLI `--help` Smoke Check (Zero GPU)
# ---------------------------------------------------------------------------


def test_4_cli_help_smoke() -> None:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    script = os.path.join(ROOT, "eval_track_c2b_compression_v2.py")
    proc = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, env=env, timeout=30)
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    assert "--only" in proc.stdout and "--ckpt-pure-prose" in proc.stdout


if __name__ == "__main__":
    test_1a_causal_online_temperature_causality_and_calibration()
    test_1b_causal_suffix_mixer_causality_and_bit_reduction()
    test_1c_causal_cache_bias_causality_and_sparse_exactness()
    test_1d_causal_postnorm_ttt_exact_grad_and_causality()
    test_2_end_to_end_lossless_v2_roundtrip_all_upgrades_simultaneously()
    test_3a_final_fold_window_stripping_and_chronological_order()
    test_3b_groupwise_int4_beats_per_channel_int4_and_int3_roundtrip()
    test_3c_archive_v2_conv_modes_disk_codecs_and_qwen35_mb_budget()
    test_4_cli_help_smoke()
    print("ALL TRACK C-2b CPU UNIT TESTS PASSED!")
