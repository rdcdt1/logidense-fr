"""Pure-CPU unit tests for Track B-5: Long-Horizon Continual Overwrite +
3-Month Hierarchical `.q35x` Sleep-Consolidation Benchmark
(`eval_qwen35_long_horizon_continual_overwrite.py`)."""
from __future__ import annotations

import os
import py_compile
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_qwen35_long_horizon_continual_overwrite import (  # noqa: E402
    HUB_LAYERS,
    PART_A_MUTABLE_SPECS,
    PART_A_STATIC_SPECS,
    build_3month_weekly_sessions,
    build_long_horizon_multifact_stream,
    classify_versioned_answer,
    compute_50b_hierarchical_scaling_table,
    grade_3month_query,
    score_sessions_recency_weighted_nope,
)


class _DeterministicWordTokenizer:
    """Fast pure-Python reversible whitespace/token mock tokenizer for CPU unit tests."""

    def __init__(self) -> None:
        self._tok_to_id: dict[str, int] = {}
        self._id_to_tok: dict[int, str] = {}
        self.eos_token_id: int = 0
        self._tok_to_id["<eos>"] = 0
        self._id_to_tok[0] = "<eos>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for piece in text.split():
            tid = self._tok_to_id.get(piece)
            if tid is None:
                tid = len(self._tok_to_id)
                self._tok_to_id[piece] = tid
                self._id_to_tok[tid] = piece
            ids.append(tid)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return " ".join(self._id_to_tok.get(int(i), f"<t{i}>") for i in ids)

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return self._tok_to_id.get(tok_str, -1)


def _make_filler_pool(tok: _DeterministicWordTokenizer, n_tokens: int = 120_000) -> list[int]:
    base_prose = (
        "Numerical linear algebra investigates structured matrix factorizations and spectral stability "
        "under finite precision arithmetic across iterative Krylov subspaces and adaptive meshes."
    )
    base_ids = tok.encode(base_prose)
    reps = (n_tokens // len(base_ids)) + 2
    return (base_ids * reps)[:n_tokens]


# ---------------------------------------------------------------------------
# 1. Part A: Multi-Fact Interleaved Prompt Builder & Version Classifier
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ctx_len", [8192, 102400])
def test_part_a_multifact_interleaved_builder_and_window_margin(ctx_len: int) -> None:
    """Verify all 8 simultaneous facts (4 static at 10-25% + 4 mutable x 4 revisions interleaved up to 85%)
    are strictly outside the final 512-token rolling window and follow the exact mutation schedule."""
    tok = _DeterministicWordTokenizer()
    filler_pool = _make_filler_pool(tok, n_tokens=ctx_len + 4096)

    stream_ids, meta = build_long_horizon_multifact_stream(
        tok,
        filler_pool,
        context_len=ctx_len,
        min_window_margin=512,
    )

    assert stream_ids.ndim == 2 and stream_ids.shape[0] == 1
    assert int(stream_ids.shape[1]) == int(meta["context_len_actual"])
    assert meta["n_static_facts"] == 4
    assert meta["n_mutable_facts"] == 4
    assert meta["n_total_facts"] == 8
    assert meta["n_total_events"] == 20  # 4 static + 4*4 mutable
    assert len(meta["query_specs"]) == 8

    events = meta["events"]
    # Strictly chronological token positions
    starts = [e["token_start"] for e in events]
    assert starts == sorted(starts) and len(set(starts)) == len(starts)

    # ALL 20 events (all 8 facts) strictly outside the final 512-token window!
    assert meta["min_dist_from_end"] > 512
    for ev in events:
        assert ev["dist_from_end"] > 512, f"Event {ev} breached 512t window!"

    # Static facts stated once early in [0.10, 0.25]
    static_evs = [e for e in events if e["kind"] == "static"]
    assert len(static_evs) == 4
    for ev in static_evs:
        assert 0.10 <= ev["fraction"] <= 0.25
        assert ev["revision"] == 1 and ev["n_revisions"] == 1

    # Mutable facts: 4 mutations each (v1 -> v2 -> v3 -> v4), strictly <= 0.85, strictly interleaved!
    mut_evs = [e for e in events if e["kind"] == "mutable"]
    assert len(mut_evs) == 16
    by_fact: dict[str, list[dict]] = {}
    for ev in mut_evs:
        assert ev["fraction"] <= 0.85 + 1e-9
        by_fact.setdefault(ev["fact_id"], []).append(ev)

    assert len(by_fact) == 4
    for fid, flist in by_fact.items():
        assert [e["revision"] for e in flist] == [1, 2, 3, 4], f"Bad revision sequence for {fid}"
        pos_list = [e["token_start"] for e in flist]
        assert pos_list == sorted(pos_list)

    # Verify genuine interleaving: consecutive mutable events must alternate entities (round-robin waves)
    mut_order = [e["fact_id"] for e in mut_evs]
    for a, b in zip(mut_order, mut_order[1:]):
        assert a != b, f"Mutable updates were not interleaved: {mut_order}"

    # Verify every fact value string actually appears in the decoded stream
    decoded = tok.decode(stream_ids[0].tolist())
    for sp in PART_A_STATIC_SPECS:
        assert sp["gold"] in decoded
    for sp in PART_A_MUTABLE_SPECS:
        for val in sp["values"]:
            assert val in decoded


def test_classify_versioned_answer_static_and_4version_mutable() -> None:
    """Verify exact bucket classification for 1-version static & 4-version mutable answers."""
    vals4 = ("SHARD-6241", "SHARD-1589", "SHARD-9037", "SHARD-4726")
    r_v4 = classify_versioned_answer("The latest code is SHARD-4726.", vals4)
    assert r_v4["correct"] is True and r_v4["bucket"] == "latest_v4"

    r_v2 = classify_versioned_answer("SHARD-1589", vals4)
    assert r_v2["correct"] is False and r_v2["bucket"] == "stale_v2"

    r_hall = classify_versioned_answer("SHARD-9999", vals4)
    assert r_hall["correct"] is False and r_hall["bucket"] == "hallucination"

    # Multi-mention resolves to final stated answer
    r_multi = classify_versioned_answer("Was SHARD-6241, now updated to SHARD-4726.", vals4)
    assert r_multi["correct"] is True and r_multi["bucket"] == "latest_v4"

    # Static 1-version fact
    r_stat_ok = classify_versioned_answer("HELIOS-4192", ("HELIOS-4192",))
    assert r_stat_ok["correct"] is True and r_stat_ok["bucket"] == "static_correct"
    r_stat_bad = classify_versioned_answer("HELIOS-0000", ("HELIOS-4192",))
    assert r_stat_bad["correct"] is False and r_stat_bad["bucket"] == "hallucination"


# ---------------------------------------------------------------------------
# 2. Part B: 12-Week 3-Month Session Builder & Chronological Ordering
# ---------------------------------------------------------------------------


def test_part_b_12week_3month_session_builder_and_queries() -> None:
    """Verify 12 weekly sessions (~4,096t each = ~49,152t), strict chronological ordering,
    Week 3/7/11 updates, Week 1 & Week 4 static facts, and exact 12 evaluation queries."""
    tok = _DeterministicWordTokenizer()
    filler_pool = _make_filler_pool(tok, n_tokens=60_000)

    sessions, eval_queries = build_3month_weekly_sessions(
        tok,
        filler_pool,
        n_sessions=12,
        target_tokens_per_session=4096,
    )

    assert len(sessions) == 12
    assert [s["session_id"] for s in sessions] == list(range(1, 13))
    assert [s["month"] for s in sessions] == [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]

    total_tokens = sum(s["n_tokens"] for s in sessions)
    assert 48_000 <= total_tokens <= 50_500, f"Unexpected 12-week total tokens: {total_tokens}"
    for s in sessions:
        assert 3900 <= s["n_tokens"] <= 4250

    # Verify exact 12 evaluation queries: 6 mutable_latest + 4 static + 2 cross_month_2hop
    assert len(eval_queries) == 12
    cats = [q["category"] for q in eval_queries]
    assert cats.count("mutable_latest") == 6
    assert cats.count("static") == 4
    assert cats.count("cross_month_2hop") == 2

    # Verify updates explicitly touch Weeks 3, 7, and 11, and static facts include Week 1 & Week 4!
    all_mut_update_weeks = {w for q in eval_queries if q["category"] == "mutable_latest" for w in q["update_session_ids"]}
    assert {3, 7, 11}.issubset(all_mut_update_weeks)

    static_weeks = {q["target_session_ids"][0] for q in eval_queries if q["category"] == "static"}
    assert {1, 4}.issubset(static_weeks)

    # Verify cross-month 2-hop queries span Month 1 (<=4) AND Month 3 (>=9)
    for q in eval_queries:
        if q["category"] == "cross_month_2hop":
            t_sids = q["target_session_ids"]
            assert len(t_sids) == 2
            assert min(t_sids) <= 4 and max(t_sids) >= 9

    # Verify every session contains its expected fact tokens in decoded text
    decoded_by_sid = {s["session_id"]: tok.decode(s["session_prefix_ids"]) for s in sessions}
    for q in eval_queries:
        if q["category"] == "mutable_latest":
            for wk, val in zip(q["update_session_ids"], q["all_versions"]):
                assert val in decoded_by_sid[wk], f"Missing {val} in Week {wk}"
        elif q["category"] == "static":
            wk = q["target_session_ids"][0]
            assert q["gold"] in decoded_by_sid[wk], f"Missing static gold {q['gold']} in Week {wk}"
            # Static fact must NOT be duplicated in later weeks
            for other_wk in range(1, 13):
                if other_wk != wk:
                    assert q["gold"] not in decoded_by_sid[other_wk]

    # Verify grader across all 3 categories
    q_mut = next(q for q in eval_queries if q["category"] == "mutable_latest")
    assert grade_3month_query(q_mut, q_mut["gold"])["correct"] is True
    assert grade_3month_query(q_mut, q_mut["all_versions"][0])["bucket"] == "stale_v1"

    q_stat = next(q for q in eval_queries if q["category"] == "static")
    assert grade_3month_query(q_stat, q_stat["gold"])["correct"] is True

    q_xhop = next(q for q in eval_queries if q["category"] == "cross_month_2hop")
    assert grade_3month_query(q_xhop, f"Total is \\boxed{{{q_xhop['gold']}}}.")["correct"] is True
    assert grade_3month_query(q_xhop, "\\boxed{999999}")["correct"] is False


# ---------------------------------------------------------------------------
# 3. Recency-Weighted NoPE MaxSim Scoring & Chronological Top-K Ordering
# ---------------------------------------------------------------------------


def _make_synthetic_session_nope(
    seed: int,
    *,
    n_sessions: int = 12,
    h_kv: int = 4,
    l_sal: int = 16,
    d_nope: int = 64,
) -> dict[int, dict[int, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    out: dict[int, dict[int, torch.Tensor]] = {}
    for sid in range(1, n_sessions + 1):
        out[sid] = {
            lid: F.normalize(torch.randn((h_kv, l_sal, d_nope), generator=g), dim=-1)
            for lid in HUB_LAYERS
        }
    return out


def test_recency_weighted_nope_favors_newer_session_on_equal_match_and_preserves_older_static() -> None:
    """Verify:
      (a) On IDENTICAL NoPE key match across Week 3 and Week 11, recency tie-breaker strictly favors Week 11!
      (b) On an older static fact present ONLY in Week 1, Week 1 cleanly beats Week 12 despite recency bonus!
      (c) Returned `top_k_chronological` is ALWAYS strictly sorted ascending (`session_1 < session_2 < ...`).
    """
    H_kv, H_q, T_q, D_nope = 4, 16, 6, 64
    session_k = _make_synthetic_session_nope(seed=42, n_sessions=12, h_kv=H_kv, l_sal=16, d_nope=D_nope)

    # Create a dedicated unit signal key per hub layer
    g_sig = torch.Generator().manual_seed(999)
    sig_k = {lid: F.normalize(torch.randn((H_kv, 1, D_nope), generator=g_sig), dim=-1) for lid in HUB_LAYERS}

    # --- Case (a): Equal key match in Week 3 and Week 11 (same mutable entity updated!) ---
    for lid in HUB_LAYERS:
        # Place IDENTICAL NoPE key banks in Week 3 and Week 11 with strong signal at slot 0
        shared_bank = session_k[3][lid].clone()
        shared_bank[:, 0:1, :] = sig_k[lid]
        session_k[3][lid] = shared_bank.clone()
        session_k[11][lid] = shared_bank.clone()

    # Query aligns with sig_k across all GQA query heads (H_q = 16 = 4 * 4)
    q_mut = {
        lid: sig_k[lid].repeat_interleave(H_q // H_kv, dim=0).expand(H_q, T_q, D_nope).contiguous()
        for lid in HUB_LAYERS
    }
    res_mut = score_sessions_recency_weighted_nope(
        q_mut, session_k, key_means=None, recency_beta=0.015, top_k=4
    )
    # Week 11 MUST rank strictly #1 ahead of Week 3 on equal NoPE similarity!
    assert res_mut["top_k_ranked"][0] == 11
    assert 3 in res_mut["top_k_ranked"][:2]
    # Chronological list must be strictly sorted ascending!
    assert res_mut["top_k_chronological"] == sorted(res_mut["top_k_ranked"])
    assert len(res_mut["top_k_chronological"]) == 4
    # Verify exact recency bonus delta: beta * (11 - 3) / 12
    by_sid = {r["session_id"]: r for r in res_mut["ranked_sessions"]}
    assert by_sid[11]["nope_sim"] == pytest.approx(by_sid[3]["nope_sim"], abs=1e-5)
    assert by_sid[11]["total_score"] - by_sid[3]["total_score"] == pytest.approx(0.015 * (8.0 / 12.0), abs=1e-5)

    # --- Case (b): Older static fact present ONLY in Week 1 (absent from Week 12!) ---
    g_stat = torch.Generator().manual_seed(2026)
    stat_sig = {lid: F.normalize(torch.randn((H_kv, 1, D_nope), generator=g_stat), dim=-1) for lid in HUB_LAYERS}
    for lid in HUB_LAYERS:
        session_k[1][lid][:, 0:1, :] = stat_sig[lid]

    q_stat = {
        lid: stat_sig[lid].repeat_interleave(H_q // H_kv, dim=0).expand(H_q, T_q, D_nope).contiguous()
        for lid in HUB_LAYERS
    }
    res_stat = score_sessions_recency_weighted_nope(
        q_stat, session_k, key_means=None, recency_beta=0.015, top_k=4
    )
    assert res_stat["top_k_ranked"][0] == 1, f"Expected Week 1 static fact to rank #1, got {res_stat['top_k_ranked']}"
    assert res_stat["top_k_chronological"][0] == 1
    assert res_stat["top_k_chronological"] == sorted(res_stat["top_k_chronological"])


# ---------------------------------------------------------------------------
# 4. 50B-Token Hierarchical Scaling Table Math & Monotonicity
# ---------------------------------------------------------------------------


def test_50b_hierarchical_scaling_table_math_and_monotonicity() -> None:
    """Verify exact 10M/100M/1B/10B/50B scaling law math, flat 22 MiB GPU VRAM,
    ~617 GB NVMe vs 6.4 PB raw FP16 KV (~10,370x reduction), sub-second latency, and monotonicity."""
    table = compute_50b_hierarchical_scaling_table()
    rows = table["rows"]

    assert [r["scale_label"] for r in rows] == ["10M", "100M", "1B", "10B", "50B"]
    assert [r["tokens"] for r in rows] == [10_000_000, 100_000_000, 1_000_000_000, 10_000_000_000, 50_000_000_000]

    # Constant O(1) active GPU KV VRAM (22.0 MiB) + sub-second hierarchical retrieval across ALL scales!
    for r in rows:
        assert r["active_gpu_kv_mib"] == pytest.approx(22.0, abs=1e-6)
        assert r["sub_second"] is True
        assert r["total_hierarchical_retrieval_and_merge_ms"] < 1000.0
        assert r["reduction_vs_dense_fp16_kv"] > 10_000.0
        assert r["reduction_vs_hybrid_fp16_kv"] > 2_500.0

    # Strict monotonicity across increasing token scales
    for prev, nxt in zip(rows, rows[1:]):
        assert nxt["tokens"] > prev["tokens"]
        assert nxt["n_consolidated_epochs_128k"] > prev["n_consolidated_epochs_128k"]
        assert nxt["q35x_disk_gb"] > prev["q35x_disk_gb"]
        assert nxt["raw_dense_fp16_kv_gb"] > prev["raw_dense_fp16_kv_gb"]
        assert nxt["raw_hybrid_fp16_kv_gb"] > prev["raw_hybrid_fp16_kv_gb"]
        assert nxt["header_index_ram_gb"] > prev["header_index_ram_gb"]
        assert nxt["tree_depth"] >= prev["tree_depth"]
        assert nxt["total_hierarchical_retrieval_and_merge_ms"] >= prev["total_hierarchical_retrieval_and_merge_ms"]

    # Exact 50B-token headline figures
    row_50b = rows[-1]
    assert row_50b["n_consolidated_epochs_128k"] == 390_625
    assert 617.0 <= row_50b["q35x_disk_gb"] <= 617.5  # 390,625 * 1.58 MB = 617.1875 GB
    assert row_50b["raw_dense_fp16_kv_pb"] == pytest.approx(6.4, rel=1e-4)
    assert 10_360.0 <= row_50b["reduction_vs_dense_fp16_kv"] <= 10_380.0  # ~10,370x reduction!
    assert row_50b["header_index_ram_gb"] == pytest.approx(1.0203, abs=0.01)


# ---------------------------------------------------------------------------
# 5. Syntax (`py_compile`) + `--help` CLI Verification (CPU-Only)
# ---------------------------------------------------------------------------


def test_py_compile_and_cli_help_cpu_only() -> None:
    """Verify clean Python compilation and `--help` execution with `CUDA_VISIBLE_DEVICES=-1`."""
    script_path = os.path.join(ROOT, "eval_qwen35_long_horizon_continual_overwrite.py")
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
    assert "--lengths" in proc.stdout
    assert "--recency-beta" in proc.stdout
    assert "--out" in proc.stdout
