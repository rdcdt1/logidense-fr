"""100% CPU-ONLY unit tests for Paper B Reviewer Controls v2 (`eval_paper_b_reviewer_controls_b2.py`).

Verifies:
  1. Control B-1 Zero-Needle Pure-Prose dataset disjointness from Stage 2b 4-doc 8k eval split
     AND zero synthetic needle / passcode / template / verified_logic strings.
  2. Control B-2a Equalized-Budget Table 1 exact slot accounting (`total_kv_slots == 640` across all 6 arms,
     exact `kv_mib_for_slots` formula, and `M_lat=64` latent-only folding).
  3. Control B-2b Fine-grained `block_size=8` `DeltaS` block-selection (`m_sal=64` -> 8 distinct 8-token blocks;
     `m_sal=128` -> 16 distinct 8-token blocks; temporal order & recursive folding) + exact GDN drift math.
  4. Atomic merged JSON persistence, `py_compile`, and `--help` CLI smoke test.
"""
from __future__ import annotations

import json
import os
import py_compile
import subprocess
import sys
from pathlib import Path

# Enforce strictly CPU-only execution before torch operations
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import eval_paper_b_reviewer_controls_b2 as b2
from qwen35_learned_kv_compressor import KVConsolidatorConfig, LayerKVConsolidator


class _WhitespaceCPUStubTokenizer:
    """Fast deterministic CPU tokenizer stub for testing dataset assembly without loading model weights."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = text.split()
        return [(abs(hash(w)) % 100_000) + 1 for w in toks]


def test_1_zero_needle_prose_dataset_disjointness_and_purity() -> None:
    data_path = os.path.join(ROOT, "data", "authentic_mix.jsonl")
    assert os.path.exists(data_path), f"Expected authentic_mix.jsonl at {data_path}"

    # 1. Verify exact 4 Stage 2b eval docs load with all 41 reserved record IDs
    eval_docs = b2.load_stage2b_eval_doc_records(data_path)
    assert len(eval_docs) == 4
    eval_ids = {rid for d in eval_docs for rid in d["record_ids"]}
    assert eval_ids == set(b2.STAGE2B_RESERVED_RECORD_ID_SET)
    assert len(eval_ids) == 41

    # 2. Build pure-prose training chunks (real data/authentic_mix.jsonl, zero GPU!)
    tok = _WhitespaceCPUStubTokenizer()
    chunks, meta = b2.build_zero_needle_pure_prose_chunks(
        tok, data_path, n_chunks=16, target_toks=2048, min_start_row=128
    )
    assert len(chunks) == 16
    for ch in chunks:
        assert ch.shape == (1, 2048)
        assert ch.dtype == torch.long

    # 3. Verify strict disjointness from the 4 unseen 8k eval docs
    train_ids = {rid for grp in meta["chunk_record_ids"] for rid in grp}
    assert len(train_ids) > 0
    assert eval_ids.isdisjoint(train_ids), f"Overlap found: {eval_ids & train_ids}"
    assert meta["eval_record_overlap"] == 0
    assert meta["verified_zero_needle_strings"] is True

    # 4. Verify ONLY authentic natural prose categories (ZERO synthetic verified_logic!)
    assert set(meta["category_record_counts"].keys()).issubset(b2.ALLOWED_PURE_PROSE_CATEGORIES)
    assert "verified_logic" not in meta["category_record_counts"]
    assert meta["skipped_synthetic_rows"] > 0

    # 5. Re-verify every selected training record directly from disk: row_idx >= 128 & zero forbidden strings
    checked = 0
    with open(data_path, "r", encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            rid = str(obj.get("id", ""))
            if rid in train_ids:
                assert row_idx >= 128, f"Train record {rid} came from row {row_idx} < 128"
                assert str(obj.get("category", "")) in b2.ALLOWED_PURE_PROSE_CATEGORIES
                assert "synthetic" not in str(obj.get("meta", {}).get("origin", "")).lower()
                txt = b2.extract_record_text(obj, include_system=False)
                assert b2.find_forbidden_needle_matches(txt) == [], f"Forbidden match in {rid}"
                checked += 1
    assert checked == len(train_ids)

    # 6. Negative test: ensure forbidden detector actually catches synthetic needles & QA templates
    assert len(b2.find_forbidden_needle_matches("CRITICAL VAULT RECORD: The secret override passcode is ABL-3100-VK.")) >= 3
    assert len(b2.find_forbidden_needle_matches("MODULE pricing_engine.py: def compute_fee(units, tier):")) >= 2
    assert len(b2.find_forbidden_needle_matches("SAFETY DIRECTIVE 7A ... Valve V-4")) >= 2


def test_2_equalized_budget_table1_slot_accounting_and_kv_mib() -> None:
    audit = b2.validate_equalized_table1_specs(b2.TABLE1_EQUALIZED_ARMS, expected_total_slots=640)
    assert audit["n_arms"] == 6
    assert audit["equalized_total_slots_per_layer"] == 640
    assert audit["equalized_steady_kv_mib"] == 20.0
    assert audit["equalized_prefold_cap_kv_mib"] == 24.0

    expected_arms = {
        "naive_rolling":         (64, 576, 0,  0),
        "heuristic_kv_norm":     (64, 512, 64, 0),
        "heuristic_h2o_snapkv":  (64, 512, 64, 0),
        "learned_latent_only":   (64, 512, 0,  64),
        "learned_dual_channel":  (64, 512, 32, 32),
        "learned_salience_only": (64, 512, 64, 0),
    }
    actual_by_name = {s.arm: s for s in b2.TABLE1_EQUALIZED_ARMS}
    assert set(actual_by_name.keys()) == set(expected_arms.keys())

    for name, (s_exp, w_exp, ms_exp, ml_exp) in expected_arms.items():
        spec = actual_by_name[name]
        assert (spec.sink, spec.window, spec.m_sal, spec.m_lat) == (s_exp, w_exp, ms_exp, ml_exp)
        assert spec.total_kv_slots == 640
        assert spec.steady_kv_mib == b2.kv_mib_for_slots(640) == 20.0
        assert spec.max_prefold_kv_mib == b2.kv_mib_for_slots(640 + spec.fold_trigger) == 24.0

    # Verify exact Track A-1c / Paper B MiB formula (32 KiB per slot across 8 full-attn layers BF16)
    assert b2.kv_mib_for_slots(640) == 20.0
    assert round(b2.kv_mib_for_slots(678), 2) == 21.19  # 640 + 37 remainder + 1 decode token on 4,133t NIAH!
    assert round(b2.kv_mib_for_slots(614), 2) == 19.19  # Old unequal naive_rolling (576 + 38)
    assert round(b2.kv_mib_for_slots(646), 2) == 20.19  # Old unequal M=32 arm (608 + 38)

    # Verify validator catches unequal slot budgets
    bad_specs = (
        b2.EqualizedArmSpec("naive_rolling", sink=64, window=512, m_sal=0, m_lat=0),  # 576 != 640
    )
    with pytest.raises(ValueError, match="total_kv_slots=576"):
        b2.validate_equalized_table1_specs(bad_specs, expected_total_slots=640)

    # CPU forward + backward check on matched M_lat=64 latent-only folding
    torch.manual_seed(11)
    cfg = KVConsolidatorConfig(num_kv_heads=4, num_q_heads=16, head_dim=64, rot_dim=16, m_salience=0, m_latent=64)
    mod = LayerKVConsolidator(cfg)
    k_ev = torch.randn(1, 4, 128, 64)
    v_ev = torch.randn(1, 4, 128, 64)
    k_lat1, v_lat1 = b2.fold_latent_only_chunk(mod, k_ev, v_ev)
    assert k_lat1.shape == (1, 4, 64, 64) and v_lat1.shape == (1, 4, 64, 64)
    k_lat2, v_lat2 = b2.fold_latent_only_chunk(mod, k_ev, v_ev, k_lat_prev=k_lat1, v_lat_prev=v_lat1)
    assert k_lat2.shape == (1, 4, 64, 64)
    loss = (k_lat2.pow(2).mean() + v_lat2.pow(2).mean())
    loss.backward()
    assert mod.lat_queries.grad is not None and torch.isfinite(mod.lat_queries.grad).all()
    assert mod.scorer_fc1.weight.grad is None  # Salience scorer untouched in latent-only mode!


def test_3_deltas_block8_selection_and_gdn_drift_exactness() -> None:
    torch.manual_seed(42)
    B, H, D = 1, 4, 16
    blk_sz = 8
    n_blocks = 32  # 256 tokens total, global positions 64..319 (block IDs 8..39)
    L_pool = n_blocks * blk_sz

    pos_pool = torch.arange(64, 64 + L_pool, dtype=torch.long)
    # Assign distinct deterministic scores per 8-token block (non-monotonic so sorting matters!)
    block_scores = [((i * 17 + 5) % n_blocks) * 0.1 + 0.01 for i in range(n_blocks)]
    s_pool = torch.tensor([sc for sc in block_scores for _ in range(blk_sz)], dtype=torch.float32)
    # Encode global position directly into K[:, :, :, 0] so we verify exact K/V gathering!
    k_pool = torch.randn(B, H, L_pool, D)
    v_pool = torch.randn(B, H, L_pool, D)
    k_pool[:, :, :, 0] = pos_pool.float().view(1, 1, L_pool)
    v_pool[:, :, :, 0] = -pos_pool.float().view(1, 1, L_pool)

    # Expected top-K block IDs (global block_id = 8 + i)
    ranked_bids = [8 + i for i in sorted(range(n_blocks), key=lambda i: block_scores[i], reverse=True)]

    # (a) m_sal = 64 -> EXACTLY 8 distinct 8-token blocks in strictly ascending temporal order!
    k64, v64, s64, p64 = b2.select_deltas_topk_blocks(k_pool, v_pool, s_pool, pos_pool, m_sal=64, block_size=8)
    assert k64.shape == (B, H, 64, D)
    assert v64.shape == (B, H, 64, D)
    assert s64.shape == (64,)
    assert p64.shape == (64,)
    assert torch.all(p64[1:] > p64[:-1]), "Temporal order must be strictly ascending"
    kept_bids_64 = [int(p.item()) // 8 for p in p64]
    distinct_bids_64 = sorted(set(kept_bids_64))
    assert len(distinct_bids_64) == 8, f"Expected 8 distinct 8-token blocks, got {len(distinct_bids_64)}"
    assert distinct_bids_64 == sorted(ranked_bids[:8])
    for bid in distinct_bids_64:
        assert kept_bids_64.count(bid) == 8, f"Block {bid} was partially split!"
    assert torch.equal(k64[0, 0, :, 0].long(), p64)
    assert torch.equal(v64[0, 0, :, 0].long(), -p64)

    # (b) m_sal = 128 -> EXACTLY 16 distinct 8-token blocks in strictly ascending temporal order!
    k128, v128, s128, p128 = b2.select_deltas_topk_blocks(k_pool, v_pool, s_pool, pos_pool, m_sal=128, block_size=8)
    assert k128.shape == (B, H, 128, D)
    assert p128.shape == (128,)
    assert torch.all(p128[1:] > p128[:-1])
    kept_bids_128 = [int(p.item()) // 8 for p in p128]
    distinct_bids_128 = sorted(set(kept_bids_128))
    assert len(distinct_bids_128) == 16, f"Expected 16 distinct 8-token blocks, got {len(distinct_bids_128)}"
    assert distinct_bids_128 == sorted(ranked_bids[:16])
    for bid in distinct_bids_128:
        assert kept_bids_128.count(bid) == 8

    # (c) Recursive fold preservation: merge kept 8 blocks with 16 new blocks -> select m_sal=64 again!
    pos_new = torch.arange(64 + L_pool, 64 + L_pool + 128, dtype=torch.long)
    s_new = torch.full((128,), 0.05, dtype=torch.float32)
    s_new[16:24] = 99.0  # One super-salient 8-token block (block_id = (64+256+16)//8 = 42)
    k_new = torch.randn(B, H, 128, D)
    v_new = torch.randn(B, H, 128, D)
    k_rec, v_rec, s_rec, p_rec = b2.select_deltas_topk_blocks(
        torch.cat([k64, k_new], dim=-2),
        torch.cat([v64, v_new], dim=-2),
        torch.cat([s64, s_new], dim=0),
        torch.cat([p64, pos_new], dim=0),
        m_sal=64,
        block_size=8,
    )
    assert k_rec.shape == (B, H, 64, D)
    assert torch.all(p_rec[1:] > p_rec[:-1])
    bids_rec = [int(p.item()) // 8 for p in p_rec]
    assert len(set(bids_rec)) == 8
    assert 42 in set(bids_rec) and bids_rec.count(42) == 8

    # (d) Exact GDN block_size=8 drift math vs reference recurrent gated delta rule!
    B_g, L_g, H_g, Dk, Dv = 1, 32, 4, 8, 8
    q_g = torch.randn(B_g, L_g, H_g, Dk)
    k_g = torch.randn(B_g, L_g, H_g, Dk)
    v_g = torch.randn(B_g, L_g, H_g, Dv) * 0.1
    v_g[:, 16:24] = torch.randn(B_g, 8, H_g, Dv) * 15.0  # Strong state shock in block 2 (tokens 16..23)
    g_g = -torch.rand(B_g, L_g, H_g) * 0.2
    beta_g = torch.sigmoid(torch.randn(B_g, L_g, H_g))
    init_s = torch.randn(B_g, H_g, Dk, Dv) * 0.5

    drifts, final_s = b2.compute_gdn_block_drifts(
        k_g, v_g, g_g, beta_g, initial_state=init_s, block_size=8, use_qk_l2norm=True
    )
    assert drifts.shape == (L_g,)
    assert torch.isfinite(drifts).all()
    # Every 8-token block has identical drift across all 8 tokens
    for b_idx in range(4):
        sl = drifts[b_idx * 8 : (b_idx + 1) * 8]
        assert torch.allclose(sl, sl[0].expand_as(sl))
    # Block 2 (large value shock) strictly has the highest drift!
    assert float(drifts[16].item()) > float(drifts[0].item()) * 5.0
    assert float(drifts[16].item()) > float(drifts[8].item()) * 5.0
    assert float(drifts[16].item()) > float(drifts[24].item()) * 2.0

    # Compare final_state directly against transformers' torch_recurrent_gated_delta_rule
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

    _, ref_s = torch_recurrent_gated_delta_rule(
        q_g, k_g, v_g, g=g_g, beta=beta_g, initial_state=init_s,
        output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    assert torch.allclose(final_s, ref_s.float(), atol=1e-5, rtol=1e-5), (
        f"GDN state mismatch: max_diff={(final_s - ref_s.float()).abs().max().item():.2e}"
    )


def test_4_atomic_save_merged_py_compile_and_cli_help(tmp_path: Path) -> None:
    # 1. Atomic merged JSON write
    out_json = tmp_path / "nested" / "reviewer_v2.json"
    b2._save_merged_atomic(str(out_json), "control_b1", {"hits": 12})
    b2._save_merged_atomic(str(out_json), "control_b2", {"equalized_slots": 640})
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["control_b1"] == {"hits": 12}
    assert loaded["control_b2"] == {"equalized_slots": 640}
    assert "last_updated" in loaded
    leftover_tmps = list(out_json.parent.glob("*.tmp.*"))
    assert leftover_tmps == []

    # 2. py_compile passes cleanly
    script_path = os.path.join(ROOT, "eval_paper_b_reviewer_controls_b2.py")
    py_compile.compile(script_path, doraise=True)

    # 3. CLI --help runs cleanly on CPU
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, script_path, "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"--help failed: stderr={proc.stderr}"
    assert "--only" in proc.stdout
    assert "--ckpt-b1-out" in proc.stdout
    assert "--deltas-block-size" in proc.stdout
