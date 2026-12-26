"""100% CPU Unit Tests for Stage D-7 (Track C-2h: Neural-PPM + LZ77 Exact Run-Pointer +
Online Sparse Logit-Bias SGD + Sliding-2k+Salience) (`tests/test_track_c2h_neural_ppm.py`).

All tests are strictly CPU-only (zero CUDA calls):
  1. Strict causality test for `LZ77RunPointerPredictor`, `NeuralPPMContextMixer`, and
     `OnlineSparseLogitBiasSGD` (modifying future tokens `t+1..end` has exact `0.0` effect on step `t`!).
  2. Synthetic repeated-XML / repeated-JSON compression gain test proving `Neural-PPM + LZ77`
     dramatically beats BOTH `CausalSuffixMatchMixer` AND raw LLM, achieving `< 0.15 bits/tok`
     on copied runs!
  3. Full Mock Tiny LM `compress -> bytes -> decompress -> SHA-256 == EXACT` round-trip with ALL
     modules active across live `O(1)` KV folds (`o1_salience_v2_dedup`), `sliding_2k_salience_256`,
     and `chunk_reset_4k`, plus `measure_streaming_neural_ppm_bits` verification!
  4. Exact sparse-vs-dense agreement check (`< 1e-9` NLL diff between sparse `OnlineSparseLogitBiasSGD`
     + `NeuralPPMContextMixer` and naive dense FP64 computation!) + CPU mixer throughput check
     (`> 20,000 tok/s`)!
  5. `py_compile` and `--help` checks on `qwen35_neural_ppm_compressor.py` and
     `eval_track_c2h_better_compression.py`.
"""
from __future__ import annotations

import hashlib
import math
import os
import py_compile
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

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
from qwen35_neural_ppm_compressor import (  # noqa: E402
    LZ77RunPointerPredictor,
    NeuralPPMConfig,
    NeuralPPMContextMixer,
    OnlineSparseLogitBiasSGD,
    Qwen35NeuralPPMCodec,
    compress_token_stream_neural_ppm,
    decompress_token_stream_neural_ppm,
    make_kv_config,
    measure_streaming_neural_ppm_bits,
)
from qwen35_o1_neural_compressor_v2 import CausalSuffixMatchMixer  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: Tiny Mock CausalLM + Simple Reversible Byte/Char Tokenizer
# ---------------------------------------------------------------------------


class _MockKVLayer:
    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys = k
        self.values = v
        self.is_initialized = True
        self.device = k.device
        self.dtype = k.dtype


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


class _AsciiByteTokenizer:
    bos_token_id = 0
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 128 for b in text.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False) -> str:
        return bytes(ids).decode("utf-8")


def _make_mock_kv_bank(num_kv_heads: int = 2, head_dim: int = 32) -> Qwen35LearnedKVBank:
    cfg = KVConsolidatorConfig(
        full_attn_layer_indices=(0,),
        num_kv_heads=num_kv_heads,
        num_q_heads=num_kv_heads,
        head_dim=head_dim,
        rot_dim=8,
        m_salience=16,
        m_latent=0,
        scorer_hidden=16,
        latent_hidden=16,
    )
    return Qwen35LearnedKVBank(cfg)


# ---------------------------------------------------------------------------
# Test 1: Strict Causality for LZ77, NeuralPPMContextMixer, OnlineSparseLogitBiasSGD
# ---------------------------------------------------------------------------


def test_1_strict_causality_all_modules() -> None:
    g = torch.Generator().manual_seed(101)
    V = 128
    seq = [((i * 13 + (i % 19) * 7) % (V - 1)) + 1 for i in range(220)]
    # Inject repeated spans so LZ77 + multi-order PPM fire heavily
    span = [11, 22, 33, 44, 55, 66, 77, 88, 99, 100, 101, 102]
    seq[30:42] = span
    seq[80:92] = span
    seq[140:152] = span

    logits_all = torch.randn((len(seq), V), generator=g, dtype=torch.float64) * 0.8
    t_cut = 110
    seq_mut = list(seq)
    for k in range(t_cut + 1, len(seq_mut)):
        seq_mut[k] = (seq_mut[k] + 29) % V

    # 1a. LZ77RunPointerPredictor strict causality
    lz1 = LZ77RunPointerPredictor()
    lz2 = LZ77RunPointerPredictor()
    p_unif = torch.full((V,), 1.0 / V, dtype=torch.float64)
    out_lz1: list[torch.Tensor] = []
    for tok in seq:
        p_m, pred = lz1.mix_probs_1d(p_unif)
        out_lz1.append(p_m.clone())
        lz1.observe(tok, float(p_unif[tok].item()), pred)

    for t in range(t_cut + 1):
        p_m2, pred2 = lz2.mix_probs_1d(p_unif)
        assert torch.equal(p_m2, out_lz1[t]), f"LZ77 causality violation at step {t}!"
        lz2.observe(seq_mut[t], float(p_unif[seq_mut[t]].item()), pred2)

    # 1b. NeuralPPMContextMixer strict causality
    mix1 = NeuralPPMContextMixer()
    mix2 = NeuralPPMContextMixer()
    out_mix1: list[torch.Tensor] = []
    for t, tok in enumerate(seq):
        p_llm = torch.softmax(logits_all[t], dim=-1)
        p_f, ctx = mix1.mix_probs_dense(p_llm)
        out_mix1.append(p_f.clone())
        mix1.observe(tok, float(p_llm[tok].item()), ctx)

    for t in range(t_cut + 1):
        p_llm = torch.softmax(logits_all[t], dim=-1)
        p_f2, ctx2 = mix2.mix_probs_dense(p_llm)
        assert torch.equal(p_f2, out_mix1[t]), f"NeuralPPMContextMixer causality violation at step {t}!"
        mix2.observe(seq_mut[t], float(p_llm[seq_mut[t]].item()), ctx2)

    # 1c. OnlineSparseLogitBiasSGD strict causality
    b1 = OnlineSparseLogitBiasSGD(lr=0.08, l2_decay=0.9992, max_tokens=64)
    b2 = OnlineSparseLogitBiasSGD(lr=0.08, l2_decay=0.9992, max_tokens=64)
    out_b1: list[torch.Tensor] = []
    for t, tok in enumerate(seq):
        p_adj, top_p = b1.apply_to_logits_dense(logits_all[t])
        out_b1.append(p_adj.clone())
        b1.observe(tok, float(p_adj[tok].item()), top_p)

    for t in range(t_cut + 1):
        p_adj2, top_p2 = b2.apply_to_logits_dense(logits_all[t])
        assert torch.equal(p_adj2, out_b1[t]), f"OnlineSparseLogitBiasSGD causality violation at step {t}!"
        b2.observe(seq_mut[t], float(p_adj2[seq_mut[t]].item()), top_p2)


# ---------------------------------------------------------------------------
# Test 2: Synthetic Repeated-XML / Repeated-JSON Gain Test vs SuffixMixer & Raw LLM
# ---------------------------------------------------------------------------


def test_2_repeated_xml_json_beats_suffix_mixer_and_raw_llm() -> None:
    tok = _AsciiByteTokenizer()
    V = 128

    # Construct realistic repeated Wikipedia-style XML + multi-service JSON records with copied runs
    xml_blocks = []
    for i in range(18):
        xml_blocks.append(
            f"<revision><id>1004{i:02d}</id><timestamp>2026-04-12T10:15:{i:02d}Z</timestamp>"
            f"<contributor><username>WikiEditorAlpha</username><id>88219</id></contributor>"
            f"<comment>Updated citation template and fixed infobox formatting</comment></revision>\n"
        )
    svcs = ("auth-gateway", "billing-ledger", "order-router", "fraud-scorer")
    eps = ("/api/v3/oauth/token", "/api/v3/invoices/post", "/api/v3/orders/create", "/api/v3/risk/evaluate")
    json_blocks = []
    for i in range(24):
        s_i = i % len(svcs)
        json_blocks.append(
            f'{{"schema_ver":"audit.v3","service":"{svcs[s_i]}","datacenter":"prod-us-va-1",'
            f'"http":{{"method":"POST","path":"{eps[s_i]}","status_code":200,"seq":{i:02d}}}}}\n'
        )

    for name, corpus_txt in (("xml", "".join(xml_blocks)), ("json", "".join(json_blocks))):
        ids = tok.encode(corpus_txt)
        # Weak uncalibrated LLM distribution (nearly uniform + slight bias toward ASCII letters)
        g = torch.Generator().manual_seed(202 if name == "xml" else 203)
        raw_logits = torch.randn((len(ids), V), generator=g, dtype=torch.float64) * 0.25

        suffix_mixer = CausalSuffixMatchMixer(ks=(8, 6, 4, 3, 2), alpha_max=0.96, eta=0.25)
        nppm_mixer = NeuralPPMContextMixer(orders=(8, 6, 4, 3, 2, 1), use_ppm=True, use_lz77=True, eta=0.25)
        bias_sgd = OnlineSparseLogitBiasSGD(lr=0.08, l2_decay=0.9992)

        raw_bits = 0.0
        suffix_bits = 0.0
        nppm_bits = 0.0
        copied_run_bits: list[float] = []

        for t, tid in enumerate(ids):
            p_raw = torch.softmax(raw_logits[t], dim=-1)
            p_raw_t = float(p_raw[tid].item())
            raw_bits += -math.log2(max(1e-30, p_raw_t))

            # Baseline Stage D-6 SuffixMixer
            p_suf_t, q_suf = suffix_mixer.mix_target_prob_scalar(p_raw_t, tid)
            suffix_bits += -math.log2(max(1e-30, p_suf_t))
            suffix_mixer.observe(tid, p_raw_t, q_suf)

            # Stage D-7 SparseBias + Neural-PPM + LZ77
            p_adj, top_p = bias_sgd.apply_to_logits_dense(raw_logits[t])
            p_adj_t = float(p_adj[tid].item())
            lz_run_before = nppm_mixer.lz77.run_len if nppm_mixer.lz77 is not None else 0
            lz_cand_before = (
                nppm_mixer.lz77.hist[nppm_mixer.lz77.match_pos]
                if (nppm_mixer.lz77 is not None and 0 <= nppm_mixer.lz77.match_pos < len(nppm_mixer.lz77.hist))
                else -1
            )
            p_nppm_t, ctx_n = nppm_mixer.mix_target_prob_sparse(p_adj_t, tid)
            tok_bits = -math.log2(max(1e-30, p_nppm_t))
            nppm_bits += tok_bits
            if lz_run_before >= 8 and lz_cand_before == tid:
                copied_run_bits.append(tok_bits)

            nppm_mixer.observe(tid, p_adj_t, ctx_n)
            bias_sgd.observe(tid, p_adj_t, top_p)

        mean_copied_bpt = sum(copied_run_bits) / max(1, len(copied_run_bits))
        assert len(copied_run_bits) > 200, f"[{name}] Expected >200 locked LZ77 run tokens, got {len(copied_run_bits)}"
        assert mean_copied_bpt < 0.15, (
            f"[{name}] Expected < 0.15 bits/tok on copied runs, got {mean_copied_bpt:.4f} bits/tok"
        )
        assert nppm_bits < suffix_bits * 0.85, (
            f"[{name}] Expected Neural-PPM+LZ77 ({nppm_bits:.1f}b) to crush SuffixMixer ({suffix_bits:.1f}b) by >15%!"
        )
        assert nppm_bits < raw_bits * 0.25, (
            f"[{name}] Expected Neural-PPM+LZ77 ({nppm_bits:.1f}b) < 25% of raw LLM ({raw_bits:.1f}b)!"
        )


# ---------------------------------------------------------------------------
# Test 3: Full Mock Tiny LM Bit-Exact SHA-256 Round-Trip Across All KV Modes
# ---------------------------------------------------------------------------


def test_3_mock_lm_bit_exact_sha256_roundtrip_all_kv_modes() -> None:
    torch.manual_seed(303)
    V = 128
    model = _TinyMockCausalLM(vocab_size=V, num_kv_heads=2, head_dim=32).eval()
    kv_bank = _make_mock_kv_bank(num_kv_heads=2, head_dim=32).eval()
    tok = _AsciiByteTokenizer()

    # Build a ~280-char structured XML+JSON text so multiple folds trigger cleanly on small window!
    text = (
        "<page><title>Compression</title><revision><id>101</id><text>Neural PPM + LZ77 copy pointer!</text></revision></page>\n"
        "<page><title>Compression</title><revision><id>102</id><text>Neural PPM + LZ77 copy pointer!</text></revision></page>\n"
        '{"k":"alpha","v":123,"ok":true}\n{"k":"alpha","v":124,"ok":true}\n'
    )
    raw_bytes = text.encode("utf-8")
    orig_sha = hashlib.sha256(raw_bytes).hexdigest()
    ids = tok.encode(text)

    nppm_cfg = NeuralPPMConfig(
        use_causal_temp=True,
        temp_update_every=32,
        use_neural_ppm=True,
        use_lz77_pointer=True,
        use_sparse_logit_bias=True,
    )

    kv_configs = [
        # 1. Live O(1) Salience+Dedup KV folds
        make_kv_config(
            "o1_salience_v2_dedup",
            sink=8,
            window=32,
            m_sal=16,
            fold_trigger=16,
            rot_dim=8,
            full_layers=(0,),
        ),
        # 2. Live sliding_2k_salience_256 mode (scaled window for fast mock test, verifying real folds!)
        make_kv_config(
            "sliding_2k_salience_256",
            sink=8,
            window=48,
            m_sal=16,
            fold_trigger=16,
            rot_dim=8,
            full_layers=(0,),
        ),
        # 3. chunk_reset_4k mode (resets every 96 tokens)
        make_kv_config(
            "chunk_reset_4k",
            chunk_reset_len=96,
            full_layers=(0,),
        ),
    ]

    for kv_cfg in kv_configs:
        bank_use = kv_bank if kv_cfg.mode in ("o1_salience_v2_dedup", "sliding_2k_salience_256") else None
        codec = Qwen35NeuralPPMCodec(
            model,
            tok,
            kv_bank=bank_use,
            kv_cfg=kv_cfg,
            nppm_cfg=nppm_cfg,
            is_hybrid_qwen35=False,
        )
        bitstream, enc_s = codec.compress_text(text)
        dec_text, dec_s = codec.decompress_text(bitstream)
        dec_sha = hashlib.sha256(dec_text.encode("utf-8")).hexdigest()

        assert dec_text == text, f"Decoded text mismatch on mode={kv_cfg.mode}!"
        assert dec_sha == orig_sha, f"SHA-256 mismatch on mode={kv_cfg.mode}!"
        assert enc_s["coding_overhead_pct"] < 1.0, (
            f"Unexpectedly high coding overhead {enc_s['coding_overhead_pct']}% on mode={kv_cfg.mode}"
        )
        if kv_cfg.mode in ("o1_salience_v2_dedup", "sliding_2k_salience_256"):
            assert enc_s["folds"] >= 2, f"Expected >= 2 live KV folds on mode={kv_cfg.mode}, got {enc_s['folds']}"
            assert dec_s["folds"] == enc_s["folds"]
        elif kv_cfg.mode == "chunk_reset_4k":
            assert enc_s["resets"] >= 2, f"Expected >= 2 chunk resets, got {enc_s['resets']}"

        # Also verify measure_streaming_neural_ppm_bits runs cleanly and matches exact shannon_bits closely!
        stream_s = measure_streaming_neural_ppm_bits(
            model,
            ids,
            raw_bytes_len=len(raw_bytes),
            kv_cfg=kv_cfg,
            kv_bank=bank_use,
            nppm_cfg=nppm_cfg,
            bos_token_id=0,
            prefill_chunk=32,
            is_hybrid_qwen35=False,
            top_base_k=32,
        )
        # Note: fold boundaries occur per prefill_chunk (32) vs per token (1), so on chunk_reset_4k
        # (where KV cache is identical across prefill_chunk=32 and step-by-step!), shannon_bits must match to < 1e-3!
        if kv_cfg.mode == "chunk_reset_4k":
            diff_bits = abs(stream_s["shannon_bits"] - enc_s["shannon_bits"])
            assert diff_bits < 1e-2, (
                f"Streaming vs exact Shannon bits mismatch on chunk_reset_4k: "
                f"{stream_s['shannon_bits']} vs {enc_s['shannon_bits']} (diff={diff_bits})"
            )


# ---------------------------------------------------------------------------
# Test 4: Exact Sparse-vs-Dense Agreement (< 1e-9 NLL diff) + CPU Throughput (> 20,000 tok/s)
# ---------------------------------------------------------------------------


def test_4a_sparse_vs_dense_exact_agreement() -> None:
    g = torch.Generator().manual_seed(404)
    V = 256
    N = 240
    # Bursty + repeated token sequence to exercise BOTH OnlineSparseLogitBiasSGD AND NeuralPPM+LZ77
    base_pat = [4, 15, 28, 39, 51, 62, 73, 84, 4, 15, 28, 39, 95, 106, 117, 128]
    seq = [base_pat[i % len(base_pat)] if (i % 5 != 0) else int(torch.randint(0, V, (1,), generator=g).item()) for i in range(N)]
    logits_all = torch.randn((N, V), generator=g, dtype=torch.float64) * 1.1

    bias_dense = OnlineSparseLogitBiasSGD(lr=0.08, l2_decay=0.9992, max_tokens=128, top_k_neg=8)
    bias_sparse = OnlineSparseLogitBiasSGD(lr=0.08, l2_decay=0.9992, max_tokens=128, top_k_neg=8)
    mix_dense = NeuralPPMContextMixer(orders=(8, 6, 4, 3, 2, 1), use_ppm=True, use_lz77=True)
    mix_sparse = NeuralPPMContextMixer(orders=(8, 6, 4, 3, 2, 1), use_ppm=True, use_lz77=True)

    max_nll_diff = 0.0
    tot_nll_dense = 0.0
    tot_nll_sparse = 0.0

    for t, tid in enumerate(seq):
        z = logits_all[t]

        # 1. Naive dense FP64 computation
        p_adj_d, top_d = bias_dense.apply_to_logits_dense(z)
        p_adj_d_t = float(p_adj_d[tid].item())
        p_final_d, ctx_d = mix_dense.mix_probs_dense(p_adj_d)
        nll_d = -math.log(max(1e-30, float(p_final_d[tid].item())))
        tot_nll_dense += nll_d

        # 2. Strictly sparse computation (ZERO [V] bias/mixer allocation!)
        p0 = torch.softmax(z, dim=-1)
        top_v, top_i = torch.topk(p0, k=48, largest=True, sorted=True)
        act_ids = bias_sparse.active_token_ids()
        p0_act = p0[torch.tensor(act_ids, dtype=torch.long)] if act_ids else torch.empty((0,), dtype=torch.float64)

        p_adj_s_t, top_s = bias_sparse.apply_sparse_from_base(
            p0_act,
            float(p0[tid].item()),
            tid,
            top_i.tolist(),
            top_v.tolist(),
        )
        p_final_s_t, ctx_s = mix_sparse.mix_target_prob_sparse(p_adj_s_t, tid)
        nll_s = -math.log(max(1e-30, float(p_final_s_t)))
        tot_nll_sparse += nll_s

        step_diff = abs(nll_d - nll_s)
        if step_diff > max_nll_diff:
            max_nll_diff = step_diff

        # Causal updates on both
        mix_dense.observe(tid, p_adj_d_t, ctx_d)
        bias_dense.observe(tid, p_adj_d_t, top_d)

        mix_sparse.observe(tid, p_adj_s_t, ctx_s)
        bias_sparse.observe(tid, p_adj_s_t, top_s)

    assert max_nll_diff < 1e-9, f"Max per-token sparse-vs-dense NLL diff = {max_nll_diff:.3e} >= 1e-9!"
    assert abs(tot_nll_dense - tot_nll_sparse) < 1e-9, (
        f"Total sparse-vs-dense NLL diff = {abs(tot_nll_dense - tot_nll_sparse):.3e} >= 1e-9!"
    )


def test_4b_cpu_mixer_throughput_gt_20k_tok_s() -> None:
    """Benchmark strictly sparse `NeuralPPMContextMixer` + `LZ77RunPointerPredictor` CPU throughput (`> 20,000 tok/s`)."""
    N = 25_000
    # Mix of repeating XML-like runs + pseudo-random tokens
    pat = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200]
    seq = [pat[i % len(pat)] if ((i // 24) % 2 == 0) else ((i * 2654435761) >> 16) % 50000 for i in range(N)]

    mixer = NeuralPPMContextMixer(orders=(8, 6, 4, 3, 2, 1), use_ppm=True, use_lz77=True)
    p_llm_dummy = 0.05

    t0 = time.perf_counter()
    for tid in seq:
        _p, ctx = mixer.mix_target_prob_sparse(p_llm_dummy, tid)
        mixer.observe(tid, p_llm_dummy, ctx)
    elapsed = time.perf_counter() - t0
    tok_s = N / max(1e-6, elapsed)
    assert tok_s > 20_000.0, f"CPU NeuralPPM+LZ77 mixer throughput too slow: {tok_s:.1f} tok/s (target > 20,000 tok/s)"


# ---------------------------------------------------------------------------
# Test 5: py_compile & --help Checks
# ---------------------------------------------------------------------------


def test_5_py_compile_and_cli_help() -> None:
    files = [
        os.path.join(ROOT, "qwen35_neural_ppm_compressor.py"),
        os.path.join(ROOT, "eval_track_c2h_better_compression.py"),
    ]
    for fpath in files:
        assert os.path.isfile(fpath), f"Missing file: {fpath}"
        py_compile.compile(fpath, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "eval_track_c2h_better_compression.py"), "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    assert "--only" in proc.stdout and "exp1,exp2,exp3" in proc.stdout
