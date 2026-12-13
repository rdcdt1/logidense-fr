"""0-GPU CPU unit tests for `eval_3month_memory_bench.py` (3-Month Multi-Session Memory Consolidation)."""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_3month_memory_bench import (
    build_3month_conversation_corpus,
    compact_weekly_digest,
    extract_recurring_core_facts,
    score_prediction,
)
from infinite_stream_engine import extract_symbolic_bindings


def _load_tok():
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def test_90day_corpus_high_entropy_and_zero_regex_leakage() -> None:
    """Verify (1) >= 1,200 unique content tokens at 90 days and (2) ZERO regex leakage on eval items."""
    tok = _load_tok()
    # Use 120K tokens across 90 days in unit test for fast CPU tokenization while exercising full 90-day vocabulary!
    corpus = build_3month_conversation_corpus(tok, n_days=90, target_tokens=120_000, seed=2026, tiny_smoke=False)
    stats = corpus["corpus_stats"]
    full_text = corpus["full_corpus_text"]
    eval_items = corpus["eval_items"]
    absent_probes = corpus["absent_probes"]

    assert stats["n_days"] == 90
    assert stats["n_weeks"] == 12
    assert stats["working_start_day"] == 84
    assert stats["unique_content_tokens"] >= 1_200, (
        f"Expected >= 1,200 unique content tokens at 90 days, got {stats['unique_content_tokens']}"
    )
    assert stats["unique_alpha_vocab"] >= 1_200, (
        f"Expected >= 1,200 pure-alphabetic content words at 90 days, got {stats['unique_alpha_vocab']}"
    )

    # Confirm all 4 challenge categories + 4 absent probes exist with exact required counts
    cats = [it["category"] for it in eval_items]
    assert cats.count("evolution") == 6
    assert cats.count("synthesis") == 4
    assert cats.count("distractor") == 4
    assert cats.count("core") == 4
    assert len(absent_probes) == 4
    for it in eval_items:
        if it["category"] == "distractor":
            assert it["n_distractor_days"] >= 15, f"Expected >= 15 distractor days for {it['id']}"

    # Confirm EVERY evidence substring genuinely appears in the natural prose corpus
    fl = full_text.lower()
    for it in eval_items:
        for ev in it["evidence_substrings"]:
            assert ev.lower() in fl, f"Missing evidence substring {ev!r} for {it['id']}"

    # Confirm absent negative probes NEVER appear in the corpus
    for ap in absent_probes:
        for forb in ap["forbidden_substrings"]:
            assert forb.lower() not in fl, f"Absent probe leaked {forb!r} into corpus!"

    # Zero regex cheating: `extract_symbolic_bindings` must score 0 on all eval items!
    regex_hits = extract_symbolic_bindings(full_text)
    regex_vals = " ".join(f"{k} {v}".lower() for k, v in regex_hits)
    for it in eval_items:
        checks = list(it["expected_all"]) if it.get("expected_all") else [it["expected"]]
        checks.extend(it["evidence_substrings"])
        for c in checks:
            assert c.lower() not in regex_vals, f"Regex cheated on eval item {it['id']} ({c!r})!"


def test_layer2_weekly_compaction_zero_oracle_and_compression() -> None:
    """Verify Layer 2 weekly compaction compresses raw text >= 5x WITHOUT reading ground-truth `eval_items`."""
    # Structural zero-oracle guarantee: compact_weekly_digest cannot even accept eval_items or queries!
    sig = inspect.signature(compact_weekly_digest)
    param_names = set(sig.parameters.keys())
    assert param_names == {"daily_logs", "tok", "target_ratio"}, f"Unexpected params: {param_names}"

    tok = _load_tok()
    corpus = build_3month_conversation_corpus(tok, n_days=90, target_tokens=120_000, seed=2026, tiny_smoke=False)
    working_start = corpus["corpus_stats"]["working_start_day"]
    l2_days = [d for d in corpus["daily_logs"] if d["day"] < working_start]

    digest = compact_weekly_digest(l2_days, tok, target_ratio=10.0)
    assert digest["compression_ratio"] >= 5.0, (
        f"Expected >= 5.0x weekly compression, got {digest['compression_ratio']}x"
    )
    assert digest["digest_tokens"] > 0
    assert digest["digest_tokens"] * 5 <= digest["raw_tokens"]

    # Post-hoc check: critical older-month facts should survive automated zero-oracle compaction!
    dl = digest["digest_text"].lower()
    older_ev = []
    for it in corpus["eval_items"]:
        if all(d < working_start for d in it["days"]):
            older_ev.extend(it["evidence_substrings"])
    retained = sum(1 for ev in older_ev if ev.lower() in dl)
    assert retained >= int(len(older_ev) * 0.8), (
        f"Zero-oracle weekly compaction retained too few older evidence strings: {retained}/{len(older_ev)}"
    )

    # Verify Layer 3 recurring core extractor is also strictly zero-oracle and bounded <= 12 facts
    core_cands = extract_recurring_core_facts(digest["entries"], max_facts=12)
    assert 1 <= len(core_cands) <= 12
    core_joined = " ".join(c["text"].lower() for c in core_cands)
    core_items = [it for it in corpus["eval_items"] if it["category"] == "core"]
    surfaced = sum(1 for it in core_items if all(ev.lower() in core_joined for ev in it["evidence_substrings"]))
    assert surfaced >= 3, f"Expected zero-oracle L3 core extractor to surface >=3/4 core rules, got {surfaced}/4"


def test_score_prediction_handles_currency_and_evolution_diffs() -> None:
    """Verify scoring normalization for latest-state, stale errors, currency, and Month 1 -> Month 3 diffs."""
    ok, stale = score_prediction(
        {"expected": "79400", "expected_all": None, "stale_values": ["48000", "62500"]},
        "The current quarterly GPU compute budget cap is $79,400.",
    )
    assert ok and not stale

    ok2, stale2 = score_prediction(
        {"expected": "79400", "expected_all": None, "stale_values": ["48000", "62500"]},
        "It is currently $62,500.",
    )
    assert (not ok2) and stale2

    ok3, stale3 = score_prediction(
        {"expected": "Frankfurt to Zurich", "expected_all": ["Frankfurt", "Zurich"], "stale_values": []},
        "It moved from Frankfurt eu-central in Month 1 to Zurich ch-north in Month 3.",
    )
    assert ok3 and not stale3


def test_tiny_smoke_end_to_end_cpu() -> None:
    """Verify `--tiny-smoke` executes all 4 arms end-to-end on CPU with exit code 0."""
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "bench_3month_smoke.json")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-u", os.path.join(ROOT, "eval_3month_memory_bench.py"), "--tiny-smoke", "--out", out_path],
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        assert proc.returncode == 0, f"tiny-smoke failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert os.path.exists(out_path)
        data = json.load(open(out_path, encoding="utf-8"))
        assert data["tiny_smoke"] is True
        for arm_key in (
            "arm_a1_flat_rag",
            "arm_a2_rag_sentence_rerank",
            "arm_b_3layer_consolidated",
            "arm_c_pure_weights_0ctx",
        ):
            assert data[arm_key] is not None, f"Missing arm {arm_key} in output JSON"
            assert "overall_pos_acc" in data[arm_key]
            assert "by_category" in data[arm_key]
            assert "ram_footprint_mb" in data[arm_key]
        assert data["arm_b_3layer_consolidated"]["layer2_weekly_digest"]["weekly_compression_ratio"] >= 5.0
        assert len(data["comparison_table"]) == 4


if __name__ == "__main__":
    test_90day_corpus_high_entropy_and_zero_regex_leakage()
    print("PASS: test_90day_corpus_high_entropy_and_zero_regex_leakage", flush=True)
    test_layer2_weekly_compaction_zero_oracle_and_compression()
    print("PASS: test_layer2_weekly_compaction_zero_oracle_and_compression", flush=True)
    test_score_prediction_handles_currency_and_evolution_diffs()
    print("PASS: test_score_prediction_handles_currency_and_evolution_diffs", flush=True)
    test_tiny_smoke_end_to_end_cpu()
    print("PASS: test_tiny_smoke_end_to_end_cpu", flush=True)
    print("ALL TESTS PASSED!", flush=True)
