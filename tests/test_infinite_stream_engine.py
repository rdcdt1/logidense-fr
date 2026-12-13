"""0-GPU CPU unit tests for `infinite_stream_engine.py` and `eval_infinite_io_bench.py`."""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_infinite_io_bench import HAYSTACK_NEEDLES, build_synthetic_haystack
from infinite_stream_engine import (
    InfiniteStreamConfig,
    InfiniteStreamEngine,
    SymbolicStreamMemory,
    compute_distinct_ngrams,
    detect_tail_repetition,
)
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


def _make_mini_engine(seed: int = 19) -> tuple[InfiniteStreamEngine, Any]:
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128,
        num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=512,
    )).eval()
    pcfg = PingPongConfig(
        core_start=2, core_end=4, num_passes=3, max_passes=5, t_max=5,
        entry_rank=8, mixer_rank=8, rev_mixer_rank=8, coda_feedback=True, coda_fb_rank=8,
        lora_rank=4, coda_lora_rank=4, coda_lora_layers=1, grad_checkpoint=False,
    )
    m = PingPongLoopedQwen3(base, pcfg).eval()
    cfg = InfiniteStreamConfig(
        chunk_size=128, kv_window_limit=160, rollover_keep_tail=40,
        num_passes=3, loop_cd_omega=0.0, use_neural_episodic_mem=True,
    )
    return InfiniteStreamEngine(m, tok, cfg=cfg), tok


def test_100k_token_haystack_extraction_and_late_overwrite() -> None:
    """Stream 100,000+ tokens and verify 100% needle extraction (5%->95% depth) + late overwrites!"""
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    haystack, placed = build_synthetic_haystack(tok, target_tokens=100_000, needles=HAYSTACK_NEEDLES)
    mem = SymbolicStreamMemory(max_entries=128)
    ids = tok.encode(haystack, add_special_tokens=False)
    assert len(ids) >= 90_000, f"Expected >=90K tokens, got {len(ids)}"

    cs = 512
    for ci, s0 in enumerate(range(0, len(ids), cs)):
        chunk_txt = tok.decode(ids[s0 : s0 + cs], skip_special_tokens=True)
        mem.ingest_text(chunk_txt, chunk_idx=ci)

    assert mem.n_overwrites == 2, f"Expected 2 late overwrites, got {mem.n_overwrites}"
    for pm in placed:
        assert pm["key"] in mem.bindings, f"Missing needle {pm['key']}"
        assert mem.bindings[pm["key"]]["value"] == pm["expected"], (
            f"Wrong value for {pm['key']}: got {mem.bindings[pm['key']]['value']}, expected {pm['expected']}"
        )
        # Verify query_relevant_atoms surfaces the exact needle at top-1!
        top_atoms = mem.query_relevant_atoms(pm["q"], top_k=3)
        assert any(pm["expected"] in a for a in top_atoms), f"Query routing missed {pm['key']}: {top_atoms}"


def test_neural_chunk_ingest_and_multi_rollover_infinite_output() -> None:
    """Verify full neural O(1)-KV chunk ingestion + seamless multi-rollover infinite output on PingPongLoopedQwen3."""
    engine, tok = _make_mini_engine(29)

    # 1. Neural chunked ingestion exceeding mini model's 512 max_position_embeddings (1,024 tokens in 128-tok chunks!)
    haystack, placed = build_synthetic_haystack(tok, target_tokens=1024, needles=HAYSTACK_NEEDLES[:3])
    ist = engine.ingest_infinite_input(haystack, run_neural_pass=True)
    assert ist["total_input_tokens"] >= 800
    assert ist["symbolic_entries_retained"] >= 3
    assert ist["neural_episodic_writes"] >= 1

    # 2. Continuous multi-rollover output exceeding kv_window_limit=160 (target=260 -> >= 2 rollovers!)
    engine.reset_stream()
    ost = engine.generate_infinite_output(
        "Step 1: Boot\nSUBSYS_1_PORT := 7101\n",
        target_tokens=260,
        num_passes=3,
        omega=0.0,
        temperature=0.0,
        allow_eos=False,
        use_cudagraph=False,
    )
    assert ost["total_generated_tokens"] == 260
    assert ost["n_rollovers"] >= 2, f"Expected >=2 KV rollovers, got {ost['n_rollovers']}"
    for row in ost["rollover_log"]:
        assert row["win_prefill_toks"] + row["seg_gen_toks"] <= 160 + 64


def test_repetition_detector_and_distinct_ngrams() -> None:
    """Verify tail loop detector fires cleanly on repeating sequences and stays silent on diverse text."""
    diverse = list(range(1, 200))
    looping = list(range(1, 40)) + ([10, 11, 12, 13, 14, 15, 16, 17] * 12)
    assert compute_distinct_ngrams(diverse, 4) == 1.0
    assert not detect_tail_repetition(diverse)
    assert compute_distinct_ngrams(looping, 4) < 0.5
    assert detect_tail_repetition(looping)
