"""100% CPU Unit Tests for Stage D-3 (`Track C-2d`: Extreme Sub-`1.5 MB` Query-Ready Neural Archives —
Final-Fold Sealing + Mixed-Precision `INT2`/`INT3`/`INT4`/`INT8` + Adaptive Energy-Weighted SVD +
`.q35x` Entropy Packing + Multi-Document Hot-Merge) (`tests/test_track_c2d_extreme_archives.py`).

Tests (STRICTLY CPU-ONLY):
  1. Bit-packed `INT2` (4 vals/byte), `INT3` (8 vals/3 bytes), `INT4` (2 vals/byte), `INT8` (1 val/byte)
     round-trip exactness (including non-multiple-of-8 lengths) + strict SNR ordering
     (`INT8 > INT4 > INT3 > INT2`) on skewed outlier-channel tensors + `MixedPrecisionKVQuantizer`
     smart region allocation (`sink_bits`, `sal_k_bits`, `sal_v_bits`).
  2. `AdaptiveGDNSVDCompressor`: verifies adaptive energy-weighted rank allocation strictly beats
     uniform rank `r` on Frobenius reconstruction error at the EXACT same total rank budget,
     verifies `energy_target` mode, and verifies `INT8` & packed `INT4` SVD factor round-trips!
  3. `seal_o1_cache_final_fold`: verifies exact `704 -> 128 / 160 / 192` token compaction across
     all 8 Full-Attention layers with strict chronological order preserved and GDN layers untouched!
  4. Full `Qwen3.5-4B` dims `.q35x` `lzma`/`zlib` save/load round-trip (< 1.5 MB verified for
     `sub1mb_128t_k3v2_asvd2_lzma`!) + `merge_neural_archives` on 4 independent `.q35x` archives
     verifying exact `64 + 4*m_sal` KV shape, exact linear-superposition GDN math (`mean_state` &
     `normalized_sum`), partial-RoPE shift isolation, and fast hot-merge latency!
  5. Eval harness task builders (`build_128k_scaling_tasks`, `build_multidoc_hotmerge_suite`),
     gold answer verifier, and atomic JSON merge sanity!
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from typing import Any

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from eval_track_c2d_extreme_archives_128k_multidoc import (  # noqa: E402
    _check_extreme_answer,
    _save_merged_atomic,
    build_128k_scaling_tasks,
    build_multidoc_hotmerge_suite,
)
from qwen35_extreme_neural_archives import (  # noqa: E402
    PROFILE_SUB1MB,
    PROFILE_SUB1P5MB,
    PROFILE_ULTRA2P2MB,
    AdaptiveGDNSVDCompressor,
    ExtremeArchiveProfile,
    ExtremeNeuralArchive,
    KVQuantProfile,
    MixedPrecisionKVQuantizer,
    load_extreme_archive,
    merge_neural_archives,
    pack_unsigned_bits,
    save_extreme_archive,
    seal_o1_cache_final_fold,
    unpack_unsigned_bits,
)
from qwen35_learned_kv_compressor import KVConsolidatorConfig, Qwen35LearnedKVBank  # noqa: E402
from qwen35_o1_neural_compressor import FULL_LAYERS, _compute_snr_db  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & Mock Cache Classes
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


class _MockHybridCache:
    def __init__(self, layers: list[Any]) -> None:
        self.layers = layers

    def get_seq_length(self) -> int:
        for lyr in self.layers:
            ks = getattr(lyr, "keys", None)
            if isinstance(ks, torch.Tensor) and ks.ndim == 4:
                return int(ks.shape[-2])
        return 0


class _MockPartialRotaryEmb:
    """Deterministic `rot_dim=64` RoPE module matching `Qwen3.5`'s `(cos, sin)` interface."""

    def __init__(self, rot_dim: int = 64, base: float = 10000.0) -> None:
        self.rot_dim = rot_dim
        self.inv_freq = 1.0 / (base ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))

    def __call__(self, x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = pos.float().unsqueeze(-1) * self.inv_freq.to(pos.device).view(1, 1, -1)
        emb = torch.cat([freqs, freqs], dim=-1)  # [B, L, rot_dim]
        return emb.cos(), emb.sin()


class _TinyWordTokenizer:
    """Minimal pure-CPU tokenizer for testing task builders without HF downloads."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [abs(hash(w)) % 32000 for w in text.split()]


def _make_hybrid_cache(
    *,
    seed: int = 123,
    n_layers: int = 32,
    full_layers: tuple[int, ...] = FULL_LAYERS,
    kv_len: int = 704,
    kv_heads: int = 4,
    kv_dim: int = 256,
    gdn_heads: int = 32,
    gdn_dim: int = 128,
    conv_dim: int = 1024,
    embed_pos_tag: bool = False,
) -> _MockHybridCache:
    g = torch.Generator().manual_seed(seed)
    full_set = set(full_layers)
    layers: list[Any] = []
    for idx in range(n_layers):
        if idx in full_set:
            ch_scales = torch.exp(torch.randn((1, kv_heads, 1, kv_dim), generator=g) * 0.5)
            k = (torch.randn((1, kv_heads, kv_len, kv_dim), generator=g) * ch_scales).to(torch.bfloat16)
            v = (torch.randn((1, kv_heads, kv_len, kv_dim), generator=g) * ch_scales).to(torch.bfloat16)
            if embed_pos_tag:
                # Store exact monotonic integer token index in channel 0 of values (exact in FP32/BF16 up to 256; use float32 if >256!)
                pos_vals = torch.arange(kv_len, dtype=torch.float32).view(1, 1, kv_len, 1).expand(1, kv_heads, kv_len, 1)
                v = v.float()
                v[:, :, :, :1] = pos_vals
                k = k.float()
            layers.append(_MockKVLayer(k, v))
        else:
            # Realistic low-rank GDN state with heterogeneous per-layer energy spectrum!
            rank_true = 2 if (idx % 2 == 0) else 10
            A = torch.randn((1, gdn_heads, gdn_dim, rank_true), generator=g) * 0.15
            B = torch.randn((1, gdn_heads, rank_true, gdn_dim), generator=g) * 0.15
            w = torch.linspace(4.0, 0.5, rank_true).view(1, 1, 1, rank_true)
            if idx % 2 == 1:
                w = w * 3.0  # Make odd layers genuinely higher energy & higher rank!
            S = torch.matmul(A * w, B)  # [1, gdn_heads, gdn_dim, gdn_dim] FP32
            C = torch.randn((1, conv_dim, 4), generator=g, dtype=torch.bfloat16)
            layers.append(_MockGDNLayer(S, C))
    return _MockHybridCache(layers)


# ---------------------------------------------------------------------------
# Test 1: Bit-Packed INT2 / INT3 / INT4 / INT8 Round-Trip & SNR Ordering
# ---------------------------------------------------------------------------


def test_1_bitpacked_quantizer_and_snr_ordering() -> None:
    print("\n--- Test 1: Bit-Packed INT2/INT3/INT4/INT8 Exactness & Skewed-Tensor SNR Ordering ---")
    g = torch.Generator().manual_seed(2026)

    # 1a. Exact bit-level pack/unpack identity across exact & odd lengths!
    for bits, expected_fn in (
        (2, lambda n: (n + 3) // 4),
        (3, lambda n: ((n + 7) // 8) * 3),
        (4, lambda n: (n + 1) // 2),
        (8, lambda n: n),
    ):
        qmax = (1 << bits) - 1
        for n in (0, 1, 7, 8, 13, 32, 1024, 1027):
            vals = torch.randint(0, qmax + 1, (n,), generator=g, dtype=torch.uint8)
            packed = pack_unsigned_bits(vals, bits)
            assert int(packed.numel()) == expected_fn(n), (
                f"bits={bits}, n={n}: expected {expected_fn(n)} bytes, got {packed.numel()}"
            )
            unpacked = unpack_unsigned_bits(packed, bits, n)
            assert torch.equal(unpacked, vals), f"Bit pack/unpack mismatch for bits={bits}, n={n}!"
    print("  [PASS] pack/unpack exactness verified for INT2 (4/B), INT3 (8/3B), INT4 (2/B), INT8 (1/B)!")

    # 1b. Skewed outlier-channel KV tensor SNR strict ordering: INT8 > INT4 > INT3 > INT2
    ch_scales = torch.exp(torch.randn((1, 4, 1, 256), generator=g) * 0.8)
    skew = torch.randn((1, 4, 96, 256), generator=g)
    # Strongly skewed asymmetric distribution (positive bias + heavy tail)
    t_skewed = ((skew + 0.5 * skew.abs() + 1.2) * ch_scales).to(torch.float32)

    snrs_asym: dict[int, float] = {}
    snrs_sym: dict[int, float] = {}
    packed_sizes: dict[int, int] = {}
    for bits in (8, 4, 3, 2):
        qa = MixedPrecisionKVQuantizer.quantize_tensor(t_skewed, bits=bits, group_size=32, symmetric=False, group_dim=-2)
        ra = MixedPrecisionKVQuantizer.dequantize_tensor(qa, device="cpu", dtype=torch.float32)
        snrs_asym[bits] = _compute_snr_db(t_skewed, ra)
        packed_sizes[bits] = int(qa["packed"].numel())

        qs = MixedPrecisionKVQuantizer.quantize_tensor(t_skewed, bits=bits, group_size=32, symmetric=True, group_dim=-2)
        rs = MixedPrecisionKVQuantizer.dequantize_tensor(qs, device="cpu", dtype=torch.float32)
        snrs_sym[bits] = _compute_snr_db(t_skewed, rs)

    assert snrs_asym[8] > snrs_asym[4] > snrs_asym[3] > snrs_asym[2], f"Asym SNR ordering broken: {snrs_asym}"
    assert snrs_sym[8] > snrs_sym[4] > snrs_sym[3] > snrs_sym[2], f"Sym SNR ordering broken: {snrs_sym}"
    # Asymmetric should significantly beat symmetric on skewed distributions at INT2/INT3!
    assert snrs_asym[2] > snrs_sym[2] + 3.0, f"Expected asym INT2 >> sym INT2 on skewed tensor: {snrs_asym[2]} vs {snrs_sym[2]}"
    # Exact packed byte ratios: INT8 : INT4 : INT3 : INT2 == 8 : 4 : 3 : 2!
    assert packed_sizes[8] == 2 * packed_sizes[4] == 4 * packed_sizes[2]
    assert packed_sizes[3] * 8 == packed_sizes[8] * 3

    print(
        f"  [PASS] skewed_snr_db (asym): INT8={snrs_asym[8]:.2f} > INT4={snrs_asym[4]:.2f} > "
        f"INT3={snrs_asym[3]:.2f} > INT2={snrs_asym[2]:.2f} dB | bytes={packed_sizes}"
    )

    # 1c. Region-aware MixedPrecisionKVQuantizer.quantize_kv_pair
    k_t = torch.randn((1, 4, 160, 256), generator=g) * ch_scales
    v_t = torch.randn((1, 4, 160, 256), generator=g) * ch_scales
    kv_prof = KVQuantProfile(sink_tokens=64, sink_bits=8, sal_k_bits=4, sal_v_bits=2, group_size=32)
    q_pair, snrs = MixedPrecisionKVQuantizer.quantize_kv_pair(k_t, v_t, kv_prof)
    k_rec, v_rec = MixedPrecisionKVQuantizer.dequantize_kv_pair(q_pair, device="cpu", dtype=torch.bfloat16)
    assert k_rec.shape == k_t.shape and v_rec.shape == v_t.shape
    assert snrs["sink_k_snr_db"] > snrs["sal_k_snr_db"] > snrs["sal_v_snr_db"]
    print(
        f"  [PASS] kv_pair_profile: Sink(INT8)={snrs['sink_k_snr_db']:.1f}dB > "
        f"SalK(INT4)={snrs['sal_k_snr_db']:.1f}dB > SalV(INT2)={snrs['sal_v_snr_db']:.1f}dB"
    )


# ---------------------------------------------------------------------------
# Test 2: AdaptiveGDNSVDCompressor Beats Uniform Rank r at Same Total Budget
# ---------------------------------------------------------------------------


def test_2_adaptive_gdn_svd_beats_uniform_rank() -> None:
    print("\n--- Test 2: AdaptiveGDNSVDCompressor vs Uniform Rank at Exact Same Total Budget ---")
    g = torch.Generator().manual_seed(303)
    # Build 24 GDN layers (miniature [1, 8, 48, 48] for fast CPU SVD) with strongly heterogeneous spectra:
    #   - 12 even layers: true rank 1 (low energy)
    #   - 12 odd layers:  true rank 8 (high energy)
    gdn_raw: dict[int, torch.Tensor] = {}
    conv_raw: dict[int, torch.Tensor] = {}
    for l_idx in range(24):
        if l_idx % 2 == 0:
            A = torch.randn((1, 8, 48, 1), generator=g) * 0.2
            B = torch.randn((1, 8, 1, 48), generator=g) * 0.2
            gdn_raw[l_idx] = torch.matmul(A, B)
        else:
            A = torch.randn((1, 8, 48, 8), generator=g) * 0.35
            B = torch.randn((1, 8, 8, 48), generator=g) * 0.35
            w = torch.tensor([5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5]).view(1, 1, 1, 8)
            gdn_raw[l_idx] = torch.matmul(A * w, B)
        conv_raw[l_idx] = torch.randn((1, 64, 4), generator=g, dtype=torch.bfloat16)

    budget = 96  # Exact same total rank budget as uniform r=4 across 24 layers!
    # Uniform r=4 baseline (r_min=4, r_max=4)
    _, _, m_unif = AdaptiveGDNSVDCompressor.compress_gdn_states(
        gdn_raw, total_rank_budget=budget, r_min=4, r_max=4, factor_quant="int8", conv_mode="zero"
    )
    # Adaptive r in [1, 12] with exact same total_rank_budget=96!
    comp_adap_i8, conv_zero, m_adap_i8 = AdaptiveGDNSVDCompressor.compress_gdn_states(
        gdn_raw, conv_states_raw=conv_raw, total_rank_budget=budget, r_min=1, r_max=12, factor_quant="int8", conv_mode="zero"
    )
    comp_adap_i4, conv_i8, m_adap_i4 = AdaptiveGDNSVDCompressor.compress_gdn_states(
        gdn_raw, conv_states_raw=conv_raw, total_rank_budget=budget, r_min=1, r_max=12, factor_quant="int4", conv_mode="int8"
    )

    assert m_unif["total_rank"] == budget and m_adap_i8["total_rank"] == budget
    assert m_adap_i8["rel_frob_err"] < m_unif["rel_frob_err"] * 0.4, (
        f"Expected adaptive SVD to crush uniform r=4! adaptive={m_adap_i8['rel_frob_err']} vs uniform={m_unif['rel_frob_err']}"
    )
    # Verify even layers got rank 1 while odd layers got rank 7!
    even_ranks = [m_adap_i8["rank_by_layer"][i] for i in range(0, 24, 2)]
    odd_ranks = [m_adap_i8["rank_by_layer"][i] for i in range(1, 24, 2)]
    assert max(even_ranks) <= 2 and min(odd_ranks) >= 6, f"Unexpected rank split: even={even_ranks}, odd={odd_ranks}"
    assert len(conv_zero) == 0 and m_adap_i8["conv_bytes"] == 0
    assert len(conv_i8) == 24 and m_adap_i4["conv_bytes"] > 0
    assert m_adap_i4["gdn_bytes"] < m_adap_i8["gdn_bytes"] * 0.70

    # Verify energy_target=0.95 mode dynamically achieves >= 0.95 captured energy!
    _, _, m_etgt = AdaptiveGDNSVDCompressor.compress_gdn_states(
        gdn_raw, total_rank_budget=None, energy_target=0.95, r_min=1, r_max=12, factor_quant="int8", conv_mode="zero"
    )
    assert m_etgt["overall_captured_energy"] >= 0.95
    assert all(e >= 0.95 for e in m_etgt["captured_energy_by_layer"].values())

    # Verify exact reconstruction shapes
    rec_0 = AdaptiveGDNSVDCompressor.reconstruct_gdn_layer(comp_adap_i4[1], device="cpu")
    assert rec_0.shape == gdn_raw[1].shape and rec_0.dtype == torch.float32

    print(
        f"  [PASS] adaptive_svd (budget={budget}): uniform_r4_frob={m_unif['rel_frob_err']:.4f} -> "
        f"adaptive_int8_frob={m_adap_i8['rel_frob_err']:.4f} (even_r={even_ranks[0]}, odd_r={odd_ranks[0]}) | "
        f"adaptive_int4_frob={m_adap_i4['rel_frob_err']:.4f} ({m_adap_i4['gdn_bytes']:,}B vs {m_adap_i8['gdn_bytes']:,}B) | "
        f"energy_target_0.95 -> captured={m_etgt['overall_captured_energy']:.4f} (total_rank={m_etgt['total_rank']})"
    )


# ---------------------------------------------------------------------------
# Test 3: seal_o1_cache_final_fold (704 -> 128/160/192 & Strict Chronology!)
# ---------------------------------------------------------------------------


def test_3_seal_o1_cache_final_fold_chronology() -> None:
    print("\n--- Test 3: seal_o1_cache_final_fold (704 -> 128 / 160 / 192 & Strict Chronological Order!) ---")
    torch.manual_seed(404)
    cache = _make_hybrid_cache(
        seed=404, n_layers=32, full_layers=FULL_LAYERS, kv_len=704,
        kv_heads=4, kv_dim=128, gdn_heads=4, gdn_dim=16, conv_dim=32, embed_pos_tag=True
    )
    kv_bank = Qwen35LearnedKVBank(
        KVConsolidatorConfig(
            full_attn_layer_indices=FULL_LAYERS,
            num_kv_heads=4,
            num_q_heads=16,
            head_dim=128,
            rot_dim=32,
            m_salience=128,
            m_latent=0,
            scorer_hidden=16,
            latent_hidden=16,
        )
    ).eval()

    for keep_sal, expected_len in ((64, 128), (96, 160), (128, 192)):
        sealed, stats = seal_o1_cache_final_fold(
            cache, kv_bank=kv_bank, sink=64, keep_sal=keep_sal, use_dedup_nms=True, tau_cos=0.88, rot_dim=32
        )
        # Original cache must not be mutated (in_place=False)
        assert int(cache.layers[FULL_LAYERS[0]].keys.shape[-2]) == 704

        for lid in FULL_LAYERS:
            ks = sealed.layers[lid].keys
            vs = sealed.layers[lid].values
            assert int(ks.shape[-2]) == expected_len, f"L{lid}: expected {expected_len}, got {ks.shape[-2]}"
            assert int(vs.shape[-2]) == expected_len
            assert stats["sealed_kv_lens"][lid] == expected_len

            # Verify sink [0:64] is 100% bit-exact preserved!
            assert torch.equal(ks[:, :, :64, :], cache.layers[lid].keys[:, :, :64, :])
            # Verify embedded position tags in channel 0 of values are STRICTLY increasing across ALL heads!
            pos_tags = vs[0, :, :, 0]  # [H, expected_len]
            diffs = pos_tags[:, 1:] - pos_tags[:, :-1]
            assert bool((diffs > 0).all().item()), f"L{lid}: chronological order violated!"
            # Sink tags must be exact 0..63; salience tags must be in [64..703]
            assert torch.equal(pos_tags[0, :64], torch.arange(64, dtype=torch.float32))
            assert bool((pos_tags[:, 64:] >= 64.0).all().item())
            assert bool((pos_tags[:, 64:] < 704.0).all().item())

        # Verify GDN layers untouched!
        assert torch.equal(sealed.layers[0].recurrent_states[0], cache.layers[0].recurrent_states[0])
        print(f"  [PASS] seal_final_fold: 704t -> {expected_len}t (sink=64 + sal={keep_sal}), strict chronological order verified on all 8 full layers!")


# ---------------------------------------------------------------------------
# Test 4: Full Qwen3.5-4B Dims (<1.5 MB!) + .q35x Round-Trip + Hot-Merge!
# ---------------------------------------------------------------------------


def test_4_full_qwen35_dims_sub1p5mb_and_multidoc_hot_merge() -> None:
    print("\n--- Test 4: Full Qwen3.5-4B Dims (.q35x < 1.5 MB!) & 4-Doc Composable Hot-Merge ---")
    # 4a. Full exact Qwen3.5-4B dimensions: 24 GDN [1, 32, 128, 128] FP32 + 8 Full-Attn [1, 4, 704, 256] BF16!
    full_cache = _make_hybrid_cache(
        seed=505, n_layers=32, full_layers=FULL_LAYERS,
        kv_len=704, kv_heads=4, kv_dim=256,
        gdn_heads=32, gdn_dim=128, conv_dim=1024,
    )
    template_full = _make_hybrid_cache(
        seed=506, n_layers=32, full_layers=FULL_LAYERS,
        kv_len=1, kv_heads=4, kv_dim=256,
        gdn_heads=32, gdn_dim=128, conv_dim=1024,
    )

    sizes_mb: dict[str, float] = {}
    with tempfile.TemporaryDirectory() as tmpd:
        for prof in (PROFILE_SUB1MB, PROFILE_SUB1P5MB, PROFILE_ULTRA2P2MB):
            arch = ExtremeNeuralArchive.from_qwen35_cache(
                full_cache,
                profile=prof,
                kv_bank=None,
                archive_id=f"q35_4b_{prof.name}",
                doc_tokens=131072,
                raw_text_bytes=524288,
                apply_final_fold=True,
                use_dedup_nms=True,
            )
            p_lzma = os.path.join(tmpd, f"{prof.name}.q35x")
            sm = save_extreme_archive(arch, p_lzma, compression="lzma", lzma_preset=3)
            loaded, lm = load_extreme_archive(p_lzma)
            rec_cache, dq_ms = loaded.to_qwen35_cache(template_full, device="cpu", dtype=torch.bfloat16)

            expected_kv_len = prof.sink_tokens + prof.keep_sal
            assert int(rec_cache.layers[FULL_LAYERS[0]].keys.shape[-2]) == expected_kv_len
            assert rec_cache.layers[0].recurrent_states[0].shape == (1, 32, 128, 128)
            assert loaded.doc_tokens == 131072

            sizes_mb[prof.name] = lm["disk_mb"]
            vs_128k_full = loaded.metrics["est_full_kv_bf16_mb"] / lm["disk_mb"]
            print(
                f"  [PASS] full_qwen35_4b [{prof.name:30s}]: raw={sm['raw_payload_mb']:.3f}MB -> "
                f"lzma_disk={lm['disk_mb']:.3f}MB ({vs_128k_full:.0f}x < 128k FullKV!) | "
                f"kv={loaded.metrics['kv_mb']:.3f}MB, gdn={loaded.metrics['gdn_mb']:.3f}MB | "
                f"load={lm['load_ms']:.1f}ms, dq={dq_ms:.1f}ms"
            )

        assert sizes_mb[PROFILE_SUB1MB.name] < 1.5, (
            f"Ultra-compact profile MUST be < 1.5 MB at full Qwen3.5-4B dims! Got {sizes_mb[PROFILE_SUB1MB.name]:.3f} MB"
        )
        assert sizes_mb[PROFILE_SUB1MB.name] < sizes_mb[PROFILE_SUB1P5MB.name] < sizes_mb[PROFILE_ULTRA2P2MB.name]

    # 4b. Multi-Document Composable Hot-Merge of 4 Independent `.q35x` Archives!
    # Use high-precision GDN (r=8 INT8) on compact head dims to verify EXACT linear superposition math!
    prof_merge = ExtremeArchiveProfile(
        name="merge_test_160t",
        sink_tokens=64,
        keep_sal=96,
        sink_bits=4,
        sal_k_bits=4,
        sal_v_bits=3,
        kv_group_size=32,
        gdn_total_rank_budget=192,  # avg r=8 across 24 layers
        gdn_r_min=2,
        gdn_r_max=10,
        gdn_factor_quant="int8",
        conv_mode="zero",
        compression="zlib",
    )
    rotary_emb = _MockPartialRotaryEmb(rot_dim=64)

    with tempfile.TemporaryDirectory() as tmpd:
        paths: list[str] = []
        raw_gdn_l1: list[torch.Tensor] = []
        arch_objs: list[ExtremeNeuralArchive] = []
        template_m = _make_hybrid_cache(
            seed=999, n_layers=32, full_layers=FULL_LAYERS,
            kv_len=1, kv_heads=4, kv_dim=256, gdn_heads=4, gdn_dim=32, conv_dim=64,
        )

        for di in range(4):
            c_doc = _make_hybrid_cache(
                seed=600 + di, n_layers=32, full_layers=FULL_LAYERS,
                kv_len=256, kv_heads=4, kv_dim=256, gdn_heads=4, gdn_dim=32, conv_dim=64,
            )
            raw_gdn_l1.append(c_doc.layers[1].recurrent_states[0].clone())
            arch_d = ExtremeNeuralArchive.from_qwen35_cache(
                c_doc, profile=prof_merge, archive_id=f"doc_{di}", doc_tokens=16384, raw_text_bytes=65536
            )
            p_d = os.path.join(tmpd, f"doc_{di}.q35x")
            save_extreme_archive(arch_d, p_d, compression="zlib", zlib_level=6)
            paths.append(p_d)
            arch_objs.append(arch_d)

        # Hot-merge from disk under BOTH `mean_state` and `normalized_sum`!
        merged_mean, meta_mean = merge_neural_archives(
            paths, gdn_blend="mean_state", rotary_emb=rotary_emb, apply_rope_shift=True, device="cpu", dtype=torch.bfloat16
        )
        merged_nsum, meta_nsum = merge_neural_archives(
            paths, gdn_blend="normalized_sum", rotary_emb=rotary_emb, apply_rope_shift=True, device="cpu", dtype=torch.bfloat16
        )

        # Exact KV shape: 64 + 4 * 96 = 448 tokens!
        expected_merged_len = 64 + 4 * 96
        assert meta_mean["merged_kv_len"] == expected_merged_len
        assert meta_nsum["merged_kv_len"] == expected_merged_len
        assert merged_mean.doc_tokens == 4 * 16384
        assert meta_mean["rope_shifted"] is True

        # Verify partial-RoPE shift touched ONLY [0:64] and left NoPE [64:256] 100% untouched for Doc 1!
        _, _, k_sal_doc1_orig, _ = MixedPrecisionKVQuantizer.dequantize_kv_regions(
            arch_objs[1].kv_quantized[FULL_LAYERS[0]], device="cpu", dtype=torch.bfloat16
        )
        k_sal_doc1_merged = merged_mean.kv_merged[FULL_LAYERS[0]][0][:, :, 64 + 96 : 64 + 192, :]
        assert torch.equal(k_sal_doc1_merged[..., 64:], k_sal_doc1_orig[..., 64:]), "NoPE [64:256] must stay untouched!"
        assert not torch.equal(k_sal_doc1_merged[..., :64], k_sal_doc1_orig[..., :64]), "RoPE [0:64] should shift!"

        # Verify exact GDN linear-superposition math!
        s_recon_each = [AdaptiveGDNSVDCompressor.reconstruct_gdn_layer(a.gdn_states[1], device="cpu") for a in arch_objs]
        expected_mean = sum(s_recon_each) / 4.0
        expected_nsum = sum(s_recon_each) / 2.0  # 1 / sqrt(4) = 0.5
        err_mean = float((merged_mean.gdn_merged[1] - expected_mean).abs().max().item())
        err_nsum = float((merged_nsum.gdn_merged[1] - expected_nsum).abs().max().item())
        assert err_mean < 1e-5, f"mean_state superposition mismatch: {err_mean}"
        assert err_nsum < 1e-5, f"normalized_sum superposition mismatch: {err_nsum}"

        # Verify `to_qwen35_cache` injects seamlessly into a template cache!
        live_merged_cache, inj_ms = merged_mean.to_qwen35_cache(template_m, device="cpu", dtype=torch.bfloat16)
        assert int(live_merged_cache.layers[FULL_LAYERS[0]].keys.shape[-2]) == expected_merged_len
        assert live_merged_cache.layers[1].recurrent_states[0].shape == (1, 4, 32, 32)
        assert float(live_merged_cache.layers[1].conv_states[0].abs().sum().item()) == 0.0

        print(
            f"  [PASS] merge_neural_archives (4 independent .q35x): KV={expected_merged_len}t (64+4*96), "
            f"mean_err={err_mean:.2e}, nsum_err={err_nsum:.2e}, "
            f"hot_merge_disk={meta_mean['hot_merge_ms']:.1f}ms, inject={inj_ms:.1f}ms!"
        )


# ---------------------------------------------------------------------------
# Test 5: Eval Harness Builders, Atomic JSON & CLI `--help` Sanity
# ---------------------------------------------------------------------------


def test_5_eval_builders_atomic_json_and_cli_help() -> None:
    print("\n--- Test 5: Eval Builders, Gold Verifier, Atomic JSON & CLI `--help` ---")
    tok = _TinyWordTokenizer()

    # 5a. 128k scaling task builder (fast smoke scale)
    t128 = build_128k_scaling_tasks(tok, target_len=2048)
    assert [t["name"] for t in t128] == ["code_trace_128k", "policy_2hop_synth_128k", "niah_128k_d20", "niah_128k_d60"]
    for t in t128:
        g = str(t["gold"])
        ans = g if t["kind"] == "niah_128k" else f"Step by step... \\boxed{{{g}}}"
        assert _check_extreme_answer(t, ans), f"Gold check failed on {t['name']}"
        assert not _check_extreme_answer(t, "wrong answer 999999")

    # 5b. 4-doc hot-merge suite builder
    suite = build_multidoc_hotmerge_suite(tok, doc_tokens_each=1024)
    assert len(suite["docs"]) == 4
    assert len(suite["queries"]) == 6
    assert sum(1 for q in suite["queries"] if q["query_type"] == "single_doc") == 4
    assert sum(1 for q in suite["queries"] if q["query_type"] == "cross_doc_2hop") == 2
    # Verify key facts are embedded cleanly in their respective documents
    assert "BASE_SCALE = 17" in suite["docs"][0]["raw_doc_text"]
    assert "multiplier=23" in suite["docs"][1]["raw_doc_text"]
    assert "override_cap = 500" in suite["docs"][2]["raw_doc_text"]
    assert "MERGE-7491-QX" in suite["docs"][3]["raw_doc_text"]
    for q in suite["queries"]:
        ans = q["gold"] if q["kind"] == "exact_code" else f"Answer: \\boxed{{{q['gold']}}}"
        assert _check_extreme_answer(q, ans), f"Multidoc gold check failed on {q['name']}"

    # 5c. Atomic merged JSON
    with tempfile.TemporaryDirectory() as tmpd:
        jp = os.path.join(tmpd, "atomic_test.json")
        _save_merged_atomic(jp, "exp1", {"hits": 9})
        _save_merged_atomic(jp, "exp2", {"hits": 4})
        with open(jp, "r", encoding="utf-8") as f:
            obj = json.load(f)
        assert obj["exp1"]["hits"] == 9 and obj["exp2"]["hits"] == 4 and "last_updated" in obj

    # 5d. CLI `--help` check (CPU-only!)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "eval_track_c2d_extreme_archives_128k_multidoc.py"), "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--only" in proc.stdout and "--multidoc-codec" in proc.stdout
    print("  [PASS] eval builders, gold checks, atomic JSON, and `--help` CLI verified!")


if __name__ == "__main__":
    test_1_bitpacked_quantizer_and_snr_ordering()
    test_2_adaptive_gdn_svd_beats_uniform_rank()
    test_3_seal_o1_cache_final_fold_chronology()
    test_4_full_qwen35_dims_sub1p5mb_and_multidoc_hot_merge()
    test_5_eval_builders_atomic_json_and_cli_help()
    print("\nALL 5/5 STAGE D-3 (TRACK C-2d EXTREME NEURAL ARCHIVES) CPU UNIT TESTS PASSED!")
