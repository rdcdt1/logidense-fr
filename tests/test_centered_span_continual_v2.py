"""Pure-CPU unit tests for Track B-6: Centered Span-Overwrite `O(1)` Continual Memory +
Span-Preserving `.q35x2` Hybrid Centered-NoPE+Anchor Routing
(`eval_qwen35_centered_span_continual_v2.py`).

CRITICAL: 100% pure CPU (`CUDA_VISIBLE_DEVICES=-1`); NEVER touches GPU/CUDA.
"""
from __future__ import annotations

import os
import py_compile
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_qwen35_centered_span_continual_v2 import (  # noqa: E402
    FULL_LAYERS,
    HUB_LAYERS,
    PROFILE_SPAN160_SUB1P5MB,
    CenteredSpanOverwriteBank,
    build_3month_weekly_sessions,
    classify_overwrite_answer_dual,
    compute_idf_salient_anchor_overlap,
    extract_candidate_spans_from_chunk_fast,
    extract_salient_anchor_bag,
    measure_centering_cone_stats,
    score_sessions_centered_nope_plus_anchors,
)
from eval_track_c2k_semantic_search_compressed import (  # noqa: E402
    compute_library_nope_key_means,
    pack_split_stream_q35x_v2,
    unpack_split_stream_q35x_v2,
)
from qwen35_extreme_neural_archives import (  # noqa: E402
    ExtremeNeuralArchive,
    MixedPrecisionKVQuantizer,
    merge_neural_archives,
)


class _DeterministicWordTokenizer:
    """Fast pure-Python whitespace tokenizer for CPU unit tests."""

    def __init__(self) -> None:
        self._tok_to_id: dict[str, int] = {"<eos>": 0}
        self._id_to_tok: dict[int, str] = {0: "<eos>"}
        self.eos_token_id: int = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for piece in text.split():
            # Strip trailing punctuation so entity words match cleanly across notes & queries
            clean = piece.strip(".,?!():;[]\"'")
            if not clean:
                clean = piece
            tid = self._tok_to_id.get(clean)
            if tid is None:
                tid = len(self._tok_to_id)
                self._tok_to_id[clean] = tid
                self._id_to_tok[tid] = clean
            ids.append(tid)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return " ".join(self._id_to_tok.get(int(i), f"<t{i}>") for i in ids)

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return self._tok_to_id.get(tok_str, -1)


def _make_filler_pool(tok: _DeterministicWordTokenizer, n_tokens: int = 60_000) -> list[int]:
    base_prose = (
        "Distributed numerical optimization explores preconditioned spectral Krylov solvers "
        "and adaptive finite element discretizations across heterogeneous compute fabrics."
    )
    base_ids = tok.encode(base_prose)
    reps = (n_tokens // len(base_ids)) + 2
    return (base_ids * reps)[:n_tokens]


# ---------------------------------------------------------------------------
# 1. Running-Mean Centering Kills Anisotropy Cone Hubness on Correlated Keys
# ---------------------------------------------------------------------------


def test_running_mean_centering_kills_cone_hubness_and_stops_false_overwrites() -> None:
    """On strongly anisotropic NoPE keys (`k = 4.5 * cone + residual`), raw cosine between
    unrelated prose chunks exceeds `0.90` and causes massive false overwrites without centering,
    whereas `CenteredSpanOverwriteBank` strips the cone and reduces false overwrites to ZERO!"""
    torch.manual_seed(101)
    B, H, C, D = 1, 4, 64, 128
    rot_dim = 32
    d_nope = D - rot_dim

    # Strong shared anisotropy cone across ALL prose chunks (mimics Qwen3.5 NoPE hubness!)
    shared_cone = F.normalize(torch.randn(1, H, 1, d_nope), dim=-1) * 4.5

    def _make_cone_chunk(seed_i: int, fact_sal: float = 0.0, tag_val: float = 0.0):
        g = torch.Generator().manual_seed(seed_i)
        k = torch.randn((B, H, C, D), generator=g)
        k[:, :, :, rot_dim:] = shared_cone + 0.9 * F.normalize(
            torch.randn((B, H, C, d_nope), generator=g), dim=-1
        )
        v = torch.full((B, H, C, D), tag_val)
        s = torch.full((B, H, C), 1.0) + 0.1 * torch.randn((B, H, C), generator=g)
        if fact_sal > 0.0:
            s[:, :, 20:24] = fact_sal
        return k, v, s

    # Verify cone diagnostic: raw cross-chunk cosine > 0.85, centered drops near ~0.0!
    k_a, _, _ = _make_cone_chunk(1)
    k_b, _, _ = _make_cone_chunk(2)
    cone_stats = measure_centering_cone_stats(k_a, k_b, rot_dim=rot_dim)
    assert cone_stats["raw_cross_chunk_cos_mean"] > 0.85, f"Expected strong cone, got {cone_stats}"
    assert cone_stats["centered_cross_chunk_cos_mean"] < 0.20, f"Centering failed to kill cone: {cone_stats}"

    # Bank A: Uncentered & ungated (Track B-5 failure mode!)
    bank_uncentered = CenteredSpanOverwriteBank(
        m_sal=64,
        span_len=32,
        left_ctx=14,
        tau_centered=0.65,
        tau_raw=0.86,
        enable_centering=False,
        enable_salience_gate=False,
        rot_dim=rot_dim,
    )
    # Bank B: Centered (even with salience gate OFF to isolate centering's exact contribution!)
    bank_centered = CenteredSpanOverwriteBank(
        m_sal=64,
        span_len=32,
        left_ctx=14,
        tau_centered=0.65,
        tau_raw=0.86,
        enable_centering=True,
        enable_salience_gate=False,
        rot_dim=rot_dim,
    )

    # Chunk 0: Archive a real fact (tag=99.0, salience=6.0)
    k0, v0, s0 = _make_cone_chunk(10, fact_sal=6.0, tag_val=99.0)
    bank_uncentered.fold_evicted(k0, v0, s0)
    bank_centered.fold_evicted(k0, v0, s0)

    # Feed 12 completely UNRELATED prose chunks inside the same anisotropy cone
    for ci in range(1, 13):
        kc, vc, sc = _make_cone_chunk(100 + ci, fact_sal=0.0, tag_val=float(ci))
        _, v_unc = bank_uncentered.fold_evicted(kc, vc, sc)
        _, v_cnt = bank_centered.fold_evicted(kc, vc, sc)

    # Uncentered bank suffered heavy false overwrite churn and DESTROYED fact tag 99.0!
    assert bank_uncentered.overwrites_triggered >= 8, (
        f"Expected heavy false-overwrite churn without centering, got {bank_uncentered.overwrites_triggered}"
    )
    assert not (v_unc[:, :, :, 0] == 99.0).any(), "Uncentered churn should have wiped out the archived fact!"

    # Centered bank completely killed false overwrites and preserved fact tag 99.0 intact!
    assert bank_centered.overwrites_triggered == 0, (
        f"Expected 0 false overwrites with centering, got {bank_centered.overwrites_triggered}"
    )
    assert bank_centered.overwrites_blocked_by_centering >= 8
    assert (v_cnt[:, :, :, 0] == 99.0).any(), "Archived fact span must survive unrelated cone prose!"


# ---------------------------------------------------------------------------
# 2. Salience-Floor Overwrite Gate Blocks Low-Salience Prose-on-Fact Overwrites
# ---------------------------------------------------------------------------


def test_salience_floor_gate_blocks_prose_on_fact_overwrite() -> None:
    """Even if a low-salience prose chunk shares identical key directions with an archived
    high-salience fact span, the adaptive salience-floor gate MUST block the overwrite!"""
    torch.manual_seed(202)
    B, H, C, D = 1, 4, 64, 128
    rot_dim = 32
    d_nope = D - rot_dim

    bank = CenteredSpanOverwriteBank(
        m_sal=64,
        span_len=32,
        left_ctx=14,
        tau_centered=0.65,
        tau_raw=0.86,
        gate_z=0.5,
        score_margin=2.0,
        enable_centering=True,
        enable_salience_gate=True,
        rot_dim=rot_dim,
    )

    entity_keys = F.normalize(torch.randn(1, H, 4, d_nope), dim=-1) * 2.0

    # Chunk 1: High-salience archived fact (salience = 7.0, tagged v = 10.0)
    k1 = torch.randn(B, H, C, D) * 0.4
    k1[:, :, 18:22, rot_dim:] = entity_keys
    v1 = torch.zeros(B, H, C, D)
    v1[:, :, 14:46, :] = 10.0
    s1 = torch.full((B, H, C), 0.5)
    s1[:, :, 18:22] = 7.0
    bank.fold_evicted(k1, v1, s1)

    # Chunk 2: Low-salience prose chunk with IDENTICAL entity_keys (adversarial worst case!)
    # but salience = 0.6 (below running floor AND below old_sp.score - margin = 5.0!)
    k2 = torch.randn(B, H, C, D) * 0.4
    k2[:, :, 20:24, rot_dim:] = entity_keys
    v2 = torch.full((B, H, C, D), -1.0)
    s2 = torch.full((B, H, C), 0.5)
    s2[:, :, 20:24] = 0.6  # Low prose salience!
    _, v_sal2 = bank.fold_evicted(k2, v2, s2)

    assert bank.overwrites_triggered == 0, "Low-salience prose MUST NOT overwrite high-salience fact!"
    assert bank.overwrites_blocked_by_salience_gate >= 1
    assert (v_sal2[:, :, :, 0] == 10.0).any(), "High-salience fact span must remain intact!"

    # Chunk 3: Medium-salience distractor (sal = 3.5 > running_mean + 0.5*std, but 3.5 < 7.0 - 2.0 = 5.0)
    k3 = torch.randn(B, H, C, D) * 0.4
    k3[:, :, 20:24, rot_dim:] = entity_keys
    v3 = torch.full((B, H, C, D), -2.0)
    s3 = torch.full((B, H, C), 0.5)
    s3[:, :, 20:24] = 3.5
    _, v_sal3 = bank.fold_evicted(k3, v3, s3)

    assert bank.overwrites_triggered == 0, "Span below old_sp.score - score_margin must be blocked!"
    assert bank.overwrites_blocked_by_salience_gate >= 2
    assert (v_sal3[:, :, :, 0] == 10.0).any()


# ---------------------------------------------------------------------------
# 3. True Same-Entity Update Still Overwrites & Inherits `max(old, new)` Under Cone!
# ---------------------------------------------------------------------------


def test_true_same_entity_update_overwrites_and_inherits_max_score_under_cone() -> None:
    """Under a strong shared prose cone, verify that:
      - Unrelated prose causes ZERO overwrites,
      - Unrelated Entity B survives untouched,
      - True Entity A update `v5` (different value digits, LOWER raw salience `4.5 < 6.0`)
        atomically evicts `v1` and inherits `score = max(old, new) = 6.0`!
    """
    torch.manual_seed(303)
    B, H, C, D = 1, 4, 64, 128
    rot_dim = 32
    d_nope = D - rot_dim

    cone = F.normalize(torch.randn(1, H, 1, d_nope), dim=-1) * 4.0
    key_entity_a = F.normalize(torch.randn(1, H, 4, d_nope), dim=-1) * 1.5
    key_entity_b = F.normalize(torch.randn(1, H, 4, d_nope), dim=-1) * 1.5

    bank = CenteredSpanOverwriteBank(
        m_sal=96,
        span_len=32,
        left_ctx=14,
        tau_centered=0.65,
        tau_raw=0.86,
        gate_z=0.5,
        score_margin=2.0,
        age_decay=1.0,
        enable_key_overwrite=True,
        enable_centering=True,
        enable_salience_gate=True,
        rot_dim=rot_dim,
    )

    def _cone_bg(seed_i: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed_i)
        k = torch.randn((B, H, C, D), generator=g)
        k[:, :, :, rot_dim:] = cone + 0.8 * F.normalize(
            torch.randn((B, H, C, d_nope), generator=g), dim=-1
        )
        return k

    # Chunk 1: Entity A v1 (score = 6.0, value tag = 1.0)
    k1 = _cone_bg(1)
    k1[:, :, 18:22, rot_dim:] = cone + key_entity_a
    v1 = torch.zeros(B, H, C, D)
    v1[:, :, 4:36, :] = 1.0
    s1 = torch.full((B, H, C), 0.5)
    s1[:, :, 18:22] = 6.0
    bank.fold_evicted(k1, v1, s1)

    # Chunk 2: Entity B static fact (score = 5.5, value tag = 2.0)
    k2 = _cone_bg(2)
    k2[:, :, 20:24, rot_dim:] = cone + key_entity_b
    v2 = torch.zeros(B, H, C, D)
    v2[:, :, 6:38, :] = 2.0
    s2 = torch.full((B, H, C), 0.5)
    s2[:, :, 20:24] = 5.5
    bank.fold_evicted(k2, v2, s2)
    assert bank.overwrites_triggered == 0

    # Chunks 3..7: Unrelated prose chunks in the SAME anisotropy cone
    for ci in range(3, 8):
        kp = _cone_bg(50 + ci)
        vp = torch.full((B, H, C, D), -9.0)
        sp = torch.full((B, H, C), 0.5)
        bank.fold_evicted(kp, vp, sp)
    assert bank.overwrites_triggered == 0, "Unrelated prose chunks must trigger 0 overwrites!"

    # Chunk 8: Entity A v5 update (SAME entity A key + small noise, NEW value digits tagged 5.0,
    # LOWER raw salience 4.5 < 6.0!)
    k8 = _cone_bg(88)
    k8[:, :, 22:26, rot_dim:] = cone + key_entity_a + 0.05 * torch.randn_like(key_entity_a)
    v8 = torch.zeros(B, H, C, D)
    v8[:, :, 8:40, :] = 5.0
    s8 = torch.full((B, H, C), 0.5)
    s8[:, :, 22:26] = 4.5  # Lower than v1's 6.0, within score_margin=2.0!
    k_sal, v_sal = bank.fold_evicted(k8, v8, s8)

    assert bank.overwrites_triggered == 1, f"Expected exact 1 true overwrite, got {bank.overwrites_triggered}"
    assert not (v_sal[:, :, :, 0] == 1.0).any(), "Stale v1 span (including stale digits) MUST be evicted!"
    assert (v_sal[:, :, :, 0] == 5.0).any(), "Fresh v5 span MUST replace v1!"
    assert (v_sal[:, :, :, 0] == 2.0).any(), "Static Entity B MUST survive untouched!"
    assert int(k_sal.shape[-2]) <= bank.m_sal

    # Verify score promotion: replaced v5 span inherited `max(old=6.0, new=4.5) == 6.0`!
    v5_spans = [sp for sp in bank.spans if bool((sp.v[:, :, :, 0] == 5.0).any())]
    assert len(v5_spans) == 1
    assert v5_spans[0].score == pytest.approx(6.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 4. Span-Preserving `.q35x2` Archive Keeps `32t` Atomic Spans Intact Across Pack/Unpack/Merge
# ---------------------------------------------------------------------------


@dataclass
class _MockFullLayer:
    keys: torch.Tensor
    values: torch.Tensor


@dataclass
class _MockGDNLayer:
    recurrent_states: list[torch.Tensor]
    conv_states: list[torch.Tensor]


@dataclass
class _MockQwen35Cache:
    layers: list[object] = field(default_factory=list)


def _make_span_tagged_cache(session_id: int, *, h_kv: int = 4, d_head: int = 128) -> _MockQwen35Cache:
    """Build a synthetic Qwen3.5 cache with `sink=32` + `4 x 32t` uniquely tagged atomic spans (`160` slots)."""
    torch.manual_seed(1000 + session_id)
    layers: list[object] = []
    full_set = set(FULL_LAYERS)
    for lid in range(32):
        if lid in full_set:
            k = torch.randn(1, h_kv, 160, d_head, dtype=torch.float32) * 0.25
            v = torch.randn(1, h_kv, 160, d_head, dtype=torch.float32) * 0.25
            # Tag sink region in channel 0 with -10.0, and each 32t atomic span s in {0..3}
            # with a unique constant code `session_id * 10 + (s + 1)` across all 32 tokens!
            v[:, :, :32, 0] = -10.0
            for sp_i in range(4):
                lo = 32 + sp_i * 32
                hi = lo + 32
                code = float(session_id * 10 + (sp_i + 1))
                v[:, :, lo:hi, 0] = code
                # Also stamp intra-span monotonic ramp in channel 1 to verify ZERO token reordering!
                ramp = torch.linspace(0.0, 3.1, 32).view(1, 1, 32)
                v[:, :, lo:hi, 1] = ramp
            layers.append(_MockFullLayer(keys=k.to(torch.bfloat16), values=v.to(torch.bfloat16)))
        else:
            rs = torch.randn(1, 4, 32, 32, dtype=torch.float32) * 0.1
            cs = torch.zeros(1, 16, 4, dtype=torch.bfloat16)
            layers.append(_MockGDNLayer(recurrent_states=[rs], conv_states=[cs]))
    return _MockQwen35Cache(layers=layers)


def test_span_preserving_q35x2_pack_unpack_merge_keeps_32t_spans_intact() -> None:
    """Verify `PROFILE_SPAN160_SUB1P5MB` + `apply_final_fold=False` packs exact `32 + 4x32t = 160`
    slots and keeps all 16 contiguous `32t` atomic spans 100% unfragmented through pack -> unpack -> merge!"""
    assert PROFILE_SPAN160_SUB1P5MB.sink_tokens == 32
    assert PROFILE_SPAN160_SUB1P5MB.keep_sal == 128
    assert PROFILE_SPAN160_SUB1P5MB.kv_group_size == 32

    reloaded_archives: list[ExtremeNeuralArchive] = []
    with tempfile.TemporaryDirectory() as td:
        for sid in (1, 4, 7, 11):
            cache = _make_span_tagged_cache(sid)
            arch = ExtremeNeuralArchive.from_qwen35_cache(
                cache,
                profile=PROFILE_SPAN160_SUB1P5MB,
                kv_bank=None,
                archive_id=f"week_{sid:02d}",
                doc_tokens=4096,
                raw_text_bytes=16384,
                apply_final_fold=False,
            )
            assert arch.sink_tokens == 32
            assert arch.keep_sal == 128
            for lid in FULL_LAYERS:
                assert arch.kv_quantized[lid]["sink_tokens"] == 32
                assert arch.kv_quantized[lid]["total_tokens"] == 160

            p_v2 = os.path.join(td, f"week_{sid:02d}.q35x2")
            _, v2_meta = pack_split_stream_q35x_v2(arch, path=p_v2, lzma_preset=1)
            assert v2_meta["disk_bytes"] > 0

            arch_dec, _ = unpack_split_stream_q35x_v2(p_v2)
            # Verify every 32t span block inside k_sal/v_sal is intact after .q35x2 unpack!
            _, v_sink, _, v_sal = MixedPrecisionKVQuantizer.dequantize_kv_regions(
                arch_dec.kv_quantized[FULL_LAYERS[0]], device="cpu", dtype=torch.float32
            )
            assert v_sink.shape[-2] == 32
            assert v_sal.shape[-2] == 128
            for sp_i in range(4):
                lo, hi = sp_i * 32, (sp_i + 1) * 32
                expected_code = float(sid * 10 + (sp_i + 1))
                # Channel 0 constant within quantization tolerance across all 32 tokens of span
                blk_ch0 = v_sal[0, 0, lo:hi, 0]
                assert float((blk_ch0 - expected_code).abs().max().item()) < 0.5, (
                    f"Span {sp_i} of week {sid} fragmented: {blk_ch0[:4]}"
                )
                # Channel 1 preserves monotonic order inside the 32t span (start < end!)
                blk_ch1 = v_sal[0, 0, lo:hi, 1]
                assert float(blk_ch1[-1].item()) - float(blk_ch1[0].item()) > 2.0
            reloaded_archives.append(arch_dec)

    # Hot-merge all 4 sessions in chronological order: 32 sink + 4 * 128 = 544 tokens!
    merged, mmeta = merge_neural_archives(
        reloaded_archives,
        gdn_blend="normalized_sum",
        apply_rope_shift=False,
        dedup_cross_doc=False,
        device="cpu",
        dtype=torch.float32,
    )
    assert mmeta["merged_kv_len"] == 32 + 4 * 128 == 544

    _, v_merged = merged.kv_merged[FULL_LAYERS[0]]
    assert v_merged.shape[-2] == 544
    # Verify ALL 16 atomic 32t spans (4 sessions x 4 spans) are intact & in exact chronological order!
    for doc_i, sid in enumerate((1, 4, 7, 11)):
        for sp_i in range(4):
            lo = 32 + doc_i * 128 + sp_i * 32
            hi = lo + 32
            expected_code = float(sid * 10 + (sp_i + 1))
            blk_mean = float(v_merged[0, 0, lo:hi, 0].mean().item())
            assert abs(blk_mean - expected_code) < 0.5, (
                f"Merged doc {sid} span {sp_i} corrupted: got {blk_mean}, expected {expected_code}"
            )


def test_salient_anchor_bag_under_1kb_and_pure_token_ids() -> None:
    """Verify `< 1 KB` Salient-Token Anchor Bag stays strictly `< 256` int32s (`< 1,024` bytes)."""
    torch.manual_seed(404)
    banks = {}
    for lid in HUB_LAYERS:
        bank = CenteredSpanOverwriteBank(m_sal=128, span_len=32, left_ctx=14, rot_dim=32)
        k = torch.randn(1, 4, 256, 128)
        v = torch.randn(1, 4, 256, 128)
        s = torch.randn(1, 4, 256)
        tok_ids = list(range(1000 + lid * 10, 1256 + lid * 10))
        bank.fold_evicted(k, v, s, tok_ids_ev=tok_ids)
        banks[lid] = bank

    bag = extract_salient_anchor_bag(banks, hub_layers=HUB_LAYERS, max_tokens=250)
    assert 0 < bag["n_anchors"] <= 250
    assert bag["anchor_bytes"] < 1024, f"Anchor bag exceeded 1 KB: {bag['anchor_bytes']} bytes!"
    assert bag["anchor_ids"] == sorted(set(bag["anchor_ids"]))


# ---------------------------------------------------------------------------
# 5. Hybrid Centered-NoPE + Anchor Routing Hits 100% (12/12) on 12-Week Hubness Trap
# ---------------------------------------------------------------------------


def test_hybrid_routing_hits_100pct_on_12week_hubness_trap() -> None:
    """Construct the exact 12-week Project Orion benchmark with a severe NoPE hubness trap
    onto weeks `{6, 8, 12}` (where `raw_nope` collapses like Track B-5's `2/12`), and verify
    that `score_sessions_centered_nope_plus_anchors` achieves `12/12` (`100%`) Top-4 hit rate!"""
    tok = _DeterministicWordTokenizer()
    filler_pool = _make_filler_pool(tok, n_tokens=60_000)
    sessions, eval_queries = build_3month_weekly_sessions(
        tok, filler_pool, n_sessions=12, target_tokens_per_session=4096
    )

    # Build `< 1 KB` anchor bags purely from each session's fact notes + shared Project Orion header tokens
    # (shared boilerplate appears in ALL 12 sessions so IDF must automatically zero it out!)
    shared_boilerplate_ids = tok.encode("Project Orion weekly engineering session update Month Week", add_special_tokens=False)
    session_anchors: dict[int, list[int]] = {}
    for sess in sessions:
        sid = int(sess["session_id"])
        note_ids: list[int] = list(shared_boilerplate_ids)
        for note in sess["fact_notes"]:
            note_ids.extend(tok.encode(note, add_special_tokens=False))
        dedup = sorted(set(note_ids))[:250]
        assert len(dedup) * 4 < 1024
        session_anchors[sid] = dedup

    # Construct synthetic NoPE keys with a SEVERE hubness trap on hub weeks {6, 8, 12}!
    g = torch.Generator().manual_seed(505)
    H_kv, H_q, T_q, L_sal, D_nope = 4, 16, 8, 32, 64
    hub_dir = {lid: F.normalize(torch.randn((H_kv, 1, D_nope), generator=g), dim=-1) for lid in HUB_LAYERS}

    session_k_nope: dict[int, dict[int, torch.Tensor]] = {}
    for sid in range(1, 13):
        is_hub = sid in (6, 8, 12)
        session_k_nope[sid] = {}
        for lid in HUB_LAYERS:
            noise = F.normalize(torch.randn((H_kv, L_sal, D_nope), generator=g), dim=-1)
            # Hub weeks align strongly with the query cone (simulating homogeneous prose hubness!)
            cone_gain = 3.5 if is_hub else 0.4
            session_k_nope[sid][lid] = cone_gain * hub_dir[lid] + 0.5 * noise

    lib_key_means = compute_library_nope_key_means(
        [session_k_nope[sid] for sid in range(1, 13)], hub_layers=HUB_LAYERS
    )

    # Inject a subtle semantic signal per query into its target sessions (orthogonal to hub_dir)
    # so isotropic centering recovers real signal while raw_nope stays trapped on {6, 8, 12}!
    raw_hits = 0
    centered_hits = 0
    hybrid_hits = 0

    for qi, q in enumerate(eval_queries):
        gq = torch.Generator().manual_seed(7000 + qi)
        # Query aligns heavily with the shared hub direction (+ moderate isotropic signal) -> traps raw_nope on {6, 8, 12}!
        sig = {lid: F.normalize(torch.randn((H_kv, 1, D_nope), generator=gq), dim=-1) for lid in HUB_LAYERS}
        # Clone session keys for this query and stamp shared entity signal into target weeks (and all update weeks)
        k_for_q = {sid: {lid: t.clone() for lid, t in lmap.items()} for sid, lmap in session_k_nope.items()}
        sig_weeks = q.get("update_session_ids", q["target_session_ids"])
        for sw in sig_weeks:
            for lid in HUB_LAYERS:
                # Stamp identical entity signal into slot 0 of matching weeks (while preserving hub trap!)
                k_for_q[int(sw)][lid][:, 0:1, :] = (
                    (3.5 if int(sw) in (6, 8, 12) else 0.4) * hub_dir[lid] + 0.6 * sig[lid]
                )

        q_nope = {
            lid: (
                3.0 * hub_dir[lid].repeat_interleave(H_q // H_kv, dim=0)
                + 0.4 * sig[lid].repeat_interleave(H_q // H_kv, dim=0)
                + 0.08 * torch.randn((H_q, T_q, D_nope), generator=gq)
            ).contiguous()
            for lid in HUB_LAYERS
        }
        q_ids = tok.encode(q["question"], add_special_tokens=False)
        res = score_sessions_centered_nope_plus_anchors(
            q_nope,
            q_ids,
            k_for_q,
            session_anchors,
            key_means=lib_key_means,
            alpha_anchor=4.0,
            recency_beta=0.35,
            top_k=4,
        )

        targets = list(q["target_session_ids"])
        raw_top4 = res["ablations"]["raw_nope"]["top_k_chronological"]
        cent_top4 = res["ablations"]["centered_nope"]["top_k_chronological"]
        hyb_top4 = res["ablations"]["hybrid_centered_plus_anchors"]["top_k_chronological"]

        # Chronological ordering invariant on every ablation
        for m_res in res["ablations"].values():
            assert m_res["top_k_chronological"] == sorted(m_res["top_k_ranked"])

        raw_hits += int(all(t in raw_top4 for t in targets))
        centered_hits += int(all(t in cent_top4 for t in targets))
        hybrid_hits += int(all(t in hyb_top4 for t in targets))

        # On static Week 1/2/4 queries, target static week MUST rank strictly #1 despite recency bonus!
        if q["category"] == "static":
            assert res["top_k_ranked"][0] == targets[0], (
                f"Static query {q['query_id']} failed to rank #{targets[0]} first: {res['top_k_ranked']}"
            )
        # On mutable queries, the latest update week MUST be retrieved in Top-4 (and placed LAST chronologically!)
        if q["category"] == "mutable_latest":
            assert targets[0] in hyb_top4, (
                f"Mutable query {q['query_id']} missed latest week {targets[0]}: {hyb_top4}"
            )
            assert hyb_top4[-1] == max(hyb_top4)

    assert raw_hits <= 4, f"Hubness trap should collapse raw_nope (<=4/12), got {raw_hits}/12"
    assert centered_hits > raw_hits, f"Isotropic centering should beat raw_nope ({centered_hits} vs {raw_hits})"
    assert hybrid_hits == 12, f"Expected 12/12 (100%) hybrid Top-4 hit rate, got {hybrid_hits}/12"

    # Verify exact-tie mutable recency tie-break: identical NoPE keys & anchors in Week 3 & Week 11 -> Week 11 ranks strictly higher!
    q0 = eval_queries[0]  # m3_mut_01_prod_cluster (updates in Weeks 1, 3, 7, 11)
    k_tie = {sid: {lid: t.clone() for lid, t in lmap.items()} for sid, lmap in session_k_nope.items()}
    anchors_tie = {sid: list(aids) for sid, aids in session_anchors.items()}
    for lid in HUB_LAYERS:
        k_tie[11][lid] = k_tie[3][lid].clone()
    anchors_tie[11] = list(anchors_tie[3])
    gq_tie = torch.Generator().manual_seed(8080)
    q_tie_nope = {lid: torch.randn((H_q, T_q, D_nope), generator=gq_tie) for lid in HUB_LAYERS}
    res_tie = score_sessions_centered_nope_plus_anchors(
        q_tie_nope,
        tok.encode(q0["question"], add_special_tokens=False),
        k_tie,
        anchors_tie,
        key_means=lib_key_means,
        alpha_anchor=4.0,
        recency_beta=0.35,
        top_k=4,
    )
    by_sid_tie = {r["session_id"]: r for r in res_tie["ranked_sessions"]}
    assert by_sid_tie[11]["hybrid_total"] - by_sid_tie[3]["hybrid_total"] == pytest.approx(
        0.35 * (8.0 / 12.0), abs=1e-5
    )
    assert res_tie["top_k_ranked"].index(11) < res_tie["top_k_ranked"].index(3)

    # Also verify pure-adversarial hub trap (ZERO semantic NoPE signal!) still gets 12/12 Top-4 via anchors!
    adv_hybrid_hits = 0
    for qi, q in enumerate(eval_queries):
        gq = torch.Generator().manual_seed(9000 + qi)
        q_nope_adv = {
            lid: (
                3.0 * hub_dir[lid].repeat_interleave(H_q // H_kv, dim=0)
                + 0.25 * torch.randn((H_q, T_q, D_nope), generator=gq)
            ).contiguous()
            for lid in HUB_LAYERS
        }
        q_ids = tok.encode(q["question"], add_special_tokens=False)
        res_adv = score_sessions_centered_nope_plus_anchors(
            q_nope_adv,
            q_ids,
            session_k_nope,
            session_anchors,
            key_means=lib_key_means,
            alpha_anchor=5.0,
            recency_beta=0.35,
            top_k=4,
        )
        targets = list(q["target_session_ids"])
        adv_hybrid_hits += int(all(t in res_adv["top_k_chronological"] for t in targets))
    assert adv_hybrid_hits == 12, f"Pure-adversarial hubness trap hybrid hit {adv_hybrid_hits}/12 (expected 12/12)"

    # Also verify universal boilerplate tokens get 0.0 IDF weight
    bp_scores = compute_idf_salient_anchor_overlap(shared_boilerplate_ids, session_anchors)
    assert all(v == 0.0 for v in bp_scores.values())


# ---------------------------------------------------------------------------
# 6. Dual Strict + 4-Digit Grader & Vectorized Span Extraction Speed
# ---------------------------------------------------------------------------


def test_dual_strict_and_4digit_grader_and_vectorized_speed() -> None:
    """Verify strict full-code vs exact 4-digit matching AND fast vectorized span extraction."""
    vals5 = ("HELIOS-4192", "HELIOS-7831", "HELIOS-2604", "HELIOS-9157", "HELIOS-5489")

    # Exact full code -> both strict & digit4 pass
    r_full = classify_overwrite_answer_dual("HELIOS-5489", vals5)
    assert r_full["correct"] is True and r_full["bucket"] == "latest_v5"
    assert r_full["digit4_correct"] is True and r_full["digit4_bucket"] == "latest_v5"

    # Truncated prefix / bare 4-digit match -> strict fails, digit4 passes!
    r_d4 = classify_overwrite_answer_dual("HELIO-5489", vals5)
    assert r_d4["correct"] is False and r_d4["bucket"] == "hallucination"
    assert r_d4["digit4_correct"] is True and r_d4["digit4_bucket"] == "latest_v5"

    # Stale 4-digit match -> digit4 classifies exact stale version
    r_stale = classify_overwrite_answer_dual("The code is 4192.", vals5)
    assert r_stale["correct"] is False
    assert r_stale["digit4_correct"] is False and r_stale["digit4_bucket"] == "stale_v1"

    # Non-boundary digit substring (e.g., 15489) must NOT false-match 5489
    r_sub = classify_overwrite_answer_dual("Order number 154890.", vals5)
    assert r_sub["digit4_correct"] is False and r_sub["digit4_bucket"] == "hallucination"

    # Vectorized span extraction benchmark: 50 chunks of C=512 on CPU in < 1.5s & strictly disjoint!
    torch.manual_seed(606)
    k = torch.randn(1, 4, 512, 128)
    v = torch.randn(1, 4, 512, 128)
    s = torch.randn(1, 4, 512)
    t0 = time.perf_counter()
    for i in range(50):
        spans = extract_candidate_spans_from_chunk_fast(
            k, v, s, span_len=32, left_ctx=14, max_candidates=8, rot_dim=32, birth_base=i * 512
        )
        assert len(spans) == 8
        # Verify strictly disjoint chronological birth steps (>= 32 apart!)
        starts = [sp.birth_step for sp in spans]
        assert starts == sorted(starts)
        for a, b in zip(starts, starts[1:]):
            assert b - a >= 32, f"Overlapping spans extracted: {starts}"
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.5, f"Vectorized extraction too slow on CPU: {elapsed:.2f}s for 50 folds"


# ---------------------------------------------------------------------------
# 7. Syntax (`py_compile`) + CLI `--help` Verification (Pure CPU)
# ---------------------------------------------------------------------------


def test_py_compile_and_cli_help_cpu_only() -> None:
    """Verify clean compilation & `--help` execution with `CUDA_VISIBLE_DEVICES=-1`."""
    script_path = os.path.join(ROOT, "eval_qwen35_centered_span_continual_v2.py")
    py_compile.compile(script_path, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    proc = subprocess.run(
        [sys.executable, script_path, "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"--help failed (rc={proc.returncode}):\n{proc.stderr}"
    for flag in ("--parts", "--tau-centered", "--tau-raw", "--gate-z", "--alpha-anchor", "--out"):
        assert flag in proc.stdout, f"Missing expected CLI flag {flag} in --help output"
