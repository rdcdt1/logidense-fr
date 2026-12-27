"""Pure CPU Unit Tests for Stage D-10 (`Track C-2k`): Zero-Decompression Compressed-Domain
Semantic Search & Split-Stream `.q35x` v2 (`tests/test_track_c2k_semantic_search.py`).

Tests (STRICTLY CPU-ONLY — zero CUDA calls!):
  1. Split-Stream `.q35x` v2 exact tensor round-trip (`torch.equal` on mixed FP16+BF16+FP32+uint8+int8
     dict AND realistic `ExtremeNeuralArchive` via `benchmark_split_stream_vs_v1`).
  2. NoPE MaxSim (`score_nope_maxsim_q35x`) & standalone `~2.5 KB` `.q35t` NoPE Header
     (`extract_q35t_nope_header_2p5kb` / `score_q35t_header_2p5kb`) exact top-1 recovery (`24/24`)
     on synthetic multi-doc keys with `Qwen3.5-4B` GQA dimensions + hook extraction test on CPU mock model.
  3. Classical raw-text baselines (`BM25Index`, `TfIdfCharWordIndex`), `compute_retrieval_metrics`,
     and `check_rag_answer` sanity.
  4. All 24 doc specs (8 domains x 3 docs), 48 queries (24 lexical + 24 paraphrase), and 8 RAG QA
     specs well-formed, with strict automated zero-keyword-overlap verification on all 24 paraphrases.
  5. `py_compile` + `--help` CLI smoke test with `CUDA_VISIBLE_DEVICES='-1'`.
"""
from __future__ import annotations

import os
import py_compile
import subprocess
import sys
import tempfile
from collections import Counter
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

import eval_track_c2k_semantic_search_compressed as m  # noqa: E402
from qwen35_extreme_neural_archives import (  # noqa: E402
    PROFILE_SUB1P5MB,
    ExtremeNeuralArchive,
)
from qwen35_o1_neural_compressor import FULL_LAYERS  # noqa: E402


# ---------------------------------------------------------------------------
# Pure-CPU Mock Helpers
# ---------------------------------------------------------------------------


class _WordTokenizer:
    """Deterministic pure-CPU whitespace tokenizer for testing library builders without HF."""

    def __init__(self) -> None:
        self._w2i: dict[str, int] = {}
        self._i2w: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for w in text.split():
            idx = self._w2i.get(w)
            if idx is None:
                idx = len(self._i2w)
                self._w2i[w] = idx
                self._i2w.append(w)
            ids.append(idx)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False) -> str:
        return " ".join(self._i2w[i] for i in ids if 0 <= i < len(self._i2w))


class _MockKVLayer:
    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys = k
        self.values = v


class _MockGDNLayer:
    def __init__(self, s: torch.Tensor, c: torch.Tensor) -> None:
        self.recurrent_states = [s]
        self.conv_states = [c]


class _MockHybridCache:
    def __init__(self, layers: list[Any]) -> None:
        self.layers = layers


class _MockQwen35Attn(nn.Module):
    """Minimal CPU mock matching `Qwen3_5Attention`'s `q_norm` / `k_norm` hook surface."""

    def __init__(self, hidden: int = 32, n_q: int = 16, n_kv: int = 4, head_dim: int = 256) -> None:
        super().__init__()
        self.n_q = n_q
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden, n_q * head_dim * 2, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.q_norm = nn.LayerNorm(head_dim)
        self.k_norm = nn.LayerNorm(head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q_raw, _gate = torch.chunk(self.q_proj(x).view(B, T, self.n_q, self.head_dim * 2), 2, dim=-1)
        _q = self.q_norm(q_raw)
        _k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv, self.head_dim))
        return x


class _MockQwen35Layer(nn.Module):
    def __init__(self, is_full: bool, hidden: int = 32) -> None:
        super().__init__()
        self.self_attn = _MockQwen35Attn(hidden=hidden) if is_full else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.self_attn is not None:
            return self.self_attn(x)
        return x


class _MockQwen35Base(nn.Module):
    def __init__(self, n_layers: int = 24, hidden: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(2048, hidden)
        hub_set = set(m.HUB_LAYERS)
        self.layers = nn.ModuleList([_MockQwen35Layer(i in hub_set, hidden=hidden) for i in range(n_layers)])

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        x = self.embed(input_ids % 2048)
        for lyr in self.layers:
            x = lyr(x)
        return x


class _MockQwen35Wrapper(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _MockQwen35Base()


# ---------------------------------------------------------------------------
# Test 1: Split-Stream .q35x v2 Bit-Exact Tensor Round-Trip
# ---------------------------------------------------------------------------


def test_split_stream_q35x_v2_mixed_dict_bit_exact():
    g = torch.Generator().manual_seed(2026)
    mixed = {
        "scales_fp16": torch.randn((4, 32, 16), generator=g).to(torch.float16),
        "zeros_bf16": torch.randn((4, 32, 16), generator=g).to(torch.bfloat16),
        "singular_fp32": torch.randn((32, 12), generator=g, dtype=torch.float32),
        "packed_u8": torch.randint(0, 256, (1024,), generator=g, dtype=torch.uint8),
        "weights_i8": torch.randint(-127, 127, (512, 3), generator=g, dtype=torch.int8),
        "idx_i16": torch.randint(-1000, 1000, (77,), generator=g, dtype=torch.int16),
        "empty_fp16": torch.empty((0, 4), dtype=torch.float16),
        "nested": {
            3: (torch.randn((8, 8), generator=g).to(torch.float16), torch.randint(0, 16, (33,), generator=g, dtype=torch.uint8)),
            7: {"meta": "ok", "count": 42},
        },
    }

    blob, enc_meta = m.pack_split_stream_q35x_v2(mixed, lzma_preset=6)
    assert blob[:4] == m.Q35X_V2_MAGIC
    assert enc_meta["float16_raw_bytes"] > 0
    assert enc_meta["float32_raw_bytes"] > 0
    assert enc_meta["int_raw_bytes"] > 0

    restored, dec_meta = m.unpack_split_stream_q35x_v2(blob)
    ok, n_tensors = m.verify_tensors_bit_exact(mixed, restored)
    assert ok is True
    assert n_tensors == 9
    assert dec_meta["disk_bytes"] == len(blob)

    # Also test disk round-trip
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "mixed.q35x2")
        blob2, _ = m.pack_split_stream_q35x_v2(mixed, path=p, lzma_preset=6)
        assert os.path.isfile(p)
        restored2, _ = m.unpack_split_stream_q35x_v2(p)
        ok2, n_t2 = m.verify_tensors_bit_exact(mixed, restored2)
        assert ok2 is True and n_t2 == 9
        assert blob2 == blob


def test_split_stream_q35x_v2_extreme_archive_roundtrip():
    g = torch.Generator().manual_seed(99)
    full_set = set(FULL_LAYERS)
    layers: list[Any] = []
    # Smaller dims than full 4B so CPU unit test executes in < 1s
    for idx in range(16):
        if idx in full_set:
            k = torch.randn((1, 4, 180, 64), generator=g).to(torch.bfloat16)
            v = torch.randn((1, 4, 180, 64), generator=g).to(torch.bfloat16)
            layers.append(_MockKVLayer(k, v))
        else:
            s = torch.randn((1, 4, 16, 16), generator=g, dtype=torch.float32)
            c = torch.randn((1, 16, 4), generator=g).to(torch.bfloat16)
            layers.append(_MockGDNLayer(s, c))

    cache = _MockHybridCache(layers)
    arch = ExtremeNeuralArchive.from_qwen35_cache(
        cache,
        profile=PROFILE_SUB1P5MB,
        kv_bank=None,
        archive_id="synth_doc_0",
        doc_tokens=4096,
        raw_text_bytes=16384,
        apply_final_fold=True,
        use_dedup_nms=False,
    )
    cmp = m.benchmark_split_stream_vs_v1(arch, lzma_preset_v2=6)
    assert cmp["v2_split_stream_lzma9"]["bit_exact"] is True
    assert cmp["v2_split_stream_lzma9"]["n_tensors_verified"] > 20
    assert cmp["v2_split_stream_lzma9"]["disk_bytes"] < cmp["v1_raw_none"]["disk_bytes"]


# ---------------------------------------------------------------------------
# Test 2: NoPE MaxSim & ~2.5 KB .q35t Header Exact Top-1 Recovery + Hook Capture
# ---------------------------------------------------------------------------


def test_nope_maxsim_and_2p5kb_header_exact_top1_recovery():
    g = torch.Generator().manual_seed(777)
    n_docs = 24
    H_kv, H_q, L_sal, D_nope = 4, 16, 96, 192
    G = H_q // H_kv
    T_q = 12

    # Shared anisotropic bias vector per layer/head to verify mean-centering handles DC drift!
    shared_bias = {lid: torch.randn((H_kv, 1, D_nope), generator=g) * 2.5 for lid in m.HUB_LAYERS}

    doc_signatures: list[dict[int, torch.Tensor]] = []
    doc_k_nope_list: list[dict[int, torch.Tensor]] = []
    headers_unpacked: list[dict[str, Any]] = []
    header_sizes: list[int] = []

    for di in range(n_docs):
        sig_by_layer: dict[int, torch.Tensor] = {}
        k_by_layer: dict[int, torch.Tensor] = {}
        for lid in m.HUB_LAYERS:
            # Distinct semantic direction for doc `di` implanted into 12 salient key slots
            sig = torch.nn.functional.normalize(torch.randn((H_kv, D_nope), generator=g), dim=-1)
            sig_by_layer[lid] = sig
            bg = torch.randn((H_kv, L_sal, D_nope), generator=g) * 0.45
            # Implant strong doc-specific semantic cluster into 12 salient positions
            for pos in range(10, 22):
                bg[:, pos, :] = sig * 2.2 + torch.randn((H_kv, D_nope), generator=g) * 0.12
            k_by_layer[lid] = (bg + shared_bias[lid]).contiguous()
        doc_signatures.append(sig_by_layer)
        doc_k_nope_list.append(k_by_layer)

        hdr_bytes, hdr_meta = m.extract_q35t_nope_header_2p5kb(
            k_by_layer, hub_layers=m.HUB_LAYERS, n_prototypes=8, d_sub=16
        )
        header_sizes.append(len(hdr_bytes))
        assert hdr_meta["header_bytes"] == len(hdr_bytes)
        headers_unpacked.append(m.unpack_q35t_nope_header_2p5kb(hdr_bytes))

    # Exact ~2.5 KB header size check (2,612 bytes = 2.55 KB for 4 layers x 9 vecs x 4 heads x 16d int8 + FP16 scales)
    assert all(2200 <= sz <= 2800 for sz in header_sizes), f"Unexpected header sizes: {set(header_sizes)}"

    lib_k_means = m.compute_library_nope_key_means(doc_k_nope_list, hub_layers=m.HUB_LAYERS)
    lib_h_means = m.compute_library_header_means(headers_unpacked, hub_layers=m.HUB_LAYERS)

    q35x_hits = 0
    hdr_hits = 0
    for tgt_idx in range(n_docs):
        # Build synthetic GQA query [H_q=16, T_q=12, D_nope=192]: 4 content tokens align with doc `tgt_idx`
        q_nope: dict[int, torch.Tensor] = {}
        for lid in m.HUB_LAYERS:
            q_mat = torch.randn((H_kv, G, T_q, D_nope), generator=g) * 0.3
            sig = doc_signatures[tgt_idx][lid]  # [H_kv, D_nope]
            for qt in (3, 5, 7, 10):
                q_mat[:, :, qt, :] = sig[:, None, :] * 1.8 + torch.randn((H_kv, G, D_nope), generator=g) * 0.15
            q_nope[lid] = q_mat.reshape(H_q, T_q, D_nope).contiguous()

        scores_q35x = [
            m.score_nope_maxsim_q35x(q_nope, doc_k_nope_list[j], key_means=lib_k_means) for j in range(n_docs)
        ]
        scores_hdr = [
            m.score_q35t_header_2p5kb(q_nope, headers_unpacked[j], key_means_proj=lib_h_means) for j in range(n_docs)
        ]
        if int(max(range(n_docs), key=lambda j: scores_q35x[j])) == tgt_idx:
            q35x_hits += 1
        if int(max(range(n_docs), key=lambda j: scores_hdr[j])) == tgt_idx:
            hdr_hits += 1

    assert q35x_hits == n_docs, f"Expected 24/24 MaxSim Recall@1, got {q35x_hits}/{n_docs}"
    assert hdr_hits == n_docs, f"Expected 24/24 2.5KB Header Recall@1, got {hdr_hits}/{n_docs}"


def test_extract_query_nope_states_cpu_mock_hooks():
    mock_model = _MockQwen35Wrapper().eval()
    tok = _WordTokenizer()
    q_nope, k_nope, enc_ms = m.extract_query_nope_states(
        mock_model,
        tok,
        "How tightly do opposing mirrors confine infrared light?",
        hub_layers=m.HUB_LAYERS,
        rot_dim=64,
        device="cpu",
    )
    assert enc_ms >= 0.0
    assert set(q_nope.keys()) == set(m.HUB_LAYERS)
    assert set(k_nope.keys()) == set(m.HUB_LAYERS)
    for lid in m.HUB_LAYERS:
        assert q_nope[lid].shape == (16, 8, 192)
        assert k_nope[lid].shape == (4, 8, 192)
        # Verify hooks were completely cleaned up!
        attn = mock_model.model.layers[lid].self_attn
        assert len(attn.q_norm._forward_hooks) == 0
        assert len(attn.k_norm._forward_hooks) == 0


# ---------------------------------------------------------------------------
# Test 3: BM25 & TF-IDF Baseline Sanity + Metrics & Answer Checker
# ---------------------------------------------------------------------------


def test_bm25_tfidf_baselines_and_metrics_sanity():
    tok = _WordTokenizer()
    docs, queries = m.build_24doc_library(tok, target_tokens_per_doc=420)
    assert len(docs) == 24
    assert len(queries) == 48

    doc_ids = [d["doc_id"] for d in docs]
    doc_texts = [d["raw_doc_text"] for d in docs]
    bm25 = m.BM25Index().fit(doc_ids, doc_texts)
    tfidf = m.TfIdfCharWordIndex().fit(doc_ids, doc_texts)

    lex_qs = [q for q in queries if q["query_type"] == "lexical"]
    para_qs = [q for q in queries if q["query_type"] == "paraphrase"]

    bm25_lex = m.compute_retrieval_metrics([[x[0] for x in bm25.score_all(q["query_text"])] for q in lex_qs], [q["target_doc_id"] for q in lex_qs])
    bm25_par = m.compute_retrieval_metrics([[x[0] for x in bm25.score_all(q["query_text"])] for q in para_qs], [q["target_doc_id"] for q in para_qs])
    tf_lex = m.compute_retrieval_metrics([[x[0] for x in tfidf.score_all(q["query_text"])] for q in lex_qs], [q["target_doc_id"] for q in lex_qs])
    tf_par = m.compute_retrieval_metrics([[x[0] for x in tfidf.score_all(q["query_text"])] for q in para_qs], [q["target_doc_id"] for q in para_qs])

    # Lexical queries must be easily retrieved by BM25 & TF-IDF
    assert bm25_lex["recall_at_1"] >= 0.85, f"BM25 lexical R@1 unexpectedly low: {bm25_lex}"
    assert tf_lex["recall_at_1"] >= 0.85, f"TF-IDF lexical R@1 unexpectedly low: {tf_lex}"
    # Zero-keyword paraphrase queries must genuinely challenge BM25 & TF-IDF!
    assert bm25_par["recall_at_1"] < bm25_lex["recall_at_1"] - 0.35, f"BM25 paraphrase R@1 too high: {bm25_par}"
    assert tf_par["recall_at_1"] < tf_lex["recall_at_1"] - 0.25, f"TF-IDF paraphrase R@1 too high: {tf_par}"

    # Answer checker sanity
    assert m.check_rag_answer("48200", "The measured finesse is \\boxed{48,200}.") is True
    assert m.check_rag_answer("152", "4 * 38 = 152.") is True
    assert m.check_rag_answer("6110", "Final answer: \\boxed{6110}") is True
    assert m.check_rag_answer("6110", "Final answer: \\boxed{5999}") is False


# ---------------------------------------------------------------------------
# Test 4: All 24 Doc Specs, 48 Queries, 8 RAG Questions & Zero-Keyword-Overlap
# ---------------------------------------------------------------------------


def test_24_docs_48_queries_8_rag_and_zero_keyword_overlap():
    specs = m.LIBRARY_DOC_SPECS
    assert len(specs) == 24

    doc_ids = [s["doc_id"] for s in specs]
    assert len(set(doc_ids)) == 24

    domain_counts = Counter(s["domain"] for s in specs)
    assert len(domain_counts) == 8, f"Expected 8 domains, got {len(domain_counts)}"
    assert all(c == 3 for c in domain_counts.values()), f"Expected 3 docs/domain, got {domain_counts}"

    for s in specs:
        assert len(s["spec_block"].strip()) >= 250
        # Lexical query must share >= 3 domain content tokens with target spec_block
        lex_overlap = m.extract_content_words(s["lexical_query"]) & m.extract_content_words(s["spec_block"])
        assert len(lex_overlap) >= 3, f"{s['doc_id']} lexical query has too few shared terms: {lex_overlap}"

        # Paraphrase query MUST have strictly ZERO content-word overlap with its target spec_block!
        ok_zero, overlap = m.verify_zero_keyword_overlap(s["paraphrase_query"], s["spec_block"])
        assert ok_zero, f"{s['doc_id']} paraphrase query leaked spec keywords: {sorted(overlap)}"
        assert len(m.extract_content_words(s["paraphrase_query"])) >= 7

    # Verify all 8 Part C RAG questions (4 single-doc + 4 two-doc cross-reference)
    rag = m.RAG_QA_SPECS
    assert len(rag) == 8
    single = [r for r in rag if r["query_type"] == "single_doc"]
    cross = [r for r in rag if r["query_type"] == "cross_doc_2hop"]
    assert len(single) == 4
    assert len(cross) == 4
    valid_ids = set(doc_ids)
    for r in single:
        assert len(r["target_doc_ids"]) == 1 and r["target_doc_ids"][0] in valid_ids
        assert r["gold"].isdigit()
    for r in cross:
        assert len(r["target_doc_ids"]) == 2 and set(r["target_doc_ids"]).issubset(valid_ids)
        assert r["target_doc_ids"][0] != r["target_doc_ids"][1]
        assert r["gold"].isdigit()


# ---------------------------------------------------------------------------
# Test 5: py_compile + --help Smoke Test (CPU-Only)
# ---------------------------------------------------------------------------


def test_py_compile_and_cli_help():
    script_path = os.path.join(ROOT, "eval_track_c2k_semantic_search_compressed.py")
    py_compile.compile(script_path, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    proc = subprocess.run(
        [sys.executable, script_path, "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    assert "Stage D-10" in proc.stdout
    assert "--out" in proc.stdout
