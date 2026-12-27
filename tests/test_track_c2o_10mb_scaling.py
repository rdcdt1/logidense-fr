"""Pure-CPU unit tests for Stage D-14 (`Track C-2o`): Multi-Megabyte (`10 MB`, `~2.7M`-Token)
Scaling, Flat `O(1)` VRAM Drift Audit & Throughput Extrapolation
(`tests/test_track_c2o_10mb_scaling.py`).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES='-1'`, zero CUDA calls):
  1. Deterministic `10 MB` (`10,000,000 B`) multi-domain mega-stream builder produces exact
     `10,000,000` valid UTF-8 bytes with all 5 real domains, clean per-MB UTF-8 boundaries,
     distinct non-repeating blocks, and exact repeatability.
  2. Classical baselines (`gzip -9`, `bz2 -9`, `lzma -9` 64 MiB dict + per-MB `lzma -9`) on a
     `100 KB` slice verify `SHA-256 == EXACT`, ratios, bpb, and timing.
  3. 2-slice CPU mock streaming checkpointing (`chunk_reset_4k` & `o1_salience_v2_dedup` with
     `lm_head_slice` projection) matches `measure_streaming_neural_ppm_bits`, logs all required
     drift/memory/ratio fields, and passes mid-arm exact-state `--resume`, cold-fallback `--resume`,
     and already-complete `--resume` checks.
  4. `py_compile`, `--help`, and `--classical-only` + `--resume` CLI end-to-end smoke checks.
"""
from __future__ import annotations

import hashlib
import json
import os
import py_compile
import subprocess
import sys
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

import eval_track_c2o_10mb_scaling_drift as m  # noqa: E402
from qwen35_learned_kv_compressor import KVConsolidatorConfig, Qwen35LearnedKVBank  # noqa: E402
from qwen35_neural_ppm_compressor import (  # noqa: E402
    NeuralPPMConfig,
    make_kv_config,
    measure_streaming_neural_ppm_bits,
)


# ---------------------------------------------------------------------------
# Pure-CPU Tiny Mock Split Causal LM (`model.model` + `model.lm_head`)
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
    def __init__(self, vocab_size: int = 128, num_kv_heads: int = 2, head_dim: int = 16) -> None:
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

        # Exact causal scaled dot-product attention
        L_kv = int(k_all.shape[-2])
        past_len = L_kv - T
        scores = torch.matmul(q, k_all.transpose(-1, -2)) / (self.D ** 0.5)
        q_idx = torch.arange(T, device=x.device).view(1, 1, T, 1)
        k_idx = torch.arange(L_kv, device=x.device).view(1, 1, 1, L_kv)
        causal_mask = k_idx <= (past_len + q_idx)
        scores = scores.masked_fill(~causal_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_all).transpose(1, 2).contiguous().view(B, T, self.d_model)
        h = self.norm(x + ctx)
        return SimpleNamespace(last_hidden_state=h, past_key_values=cache_out)


class _TinySplitCausalLM(nn.Module):
    """Split `.model` + `.lm_head` mock LM exercising the `lm_head_slice` codepath on CPU."""

    def __init__(self, vocab_size: int = 128, num_kv_heads: int = 2, head_dim: int = 16, seed: int = 20261226) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.model = _TinyBackbone(vocab_size=vocab_size, num_kv_heads=num_kv_heads, head_dim=head_dim)
        self.lm_head = nn.Linear(self.model.d_model, vocab_size, bias=True)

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
        h = out.last_hidden_state
        if logits_to_keep == 1:
            h = h[:, -1:, :]
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


def _make_mock_kv_bank(num_kv_heads: int = 2, head_dim: int = 16) -> Qwen35LearnedKVBank:
    torch.manual_seed(4242)
    cfg = KVConsolidatorConfig(
        full_attn_layer_indices=(0,),
        num_kv_heads=num_kv_heads,
        num_q_heads=num_kv_heads,
        head_dim=head_dim,
        rot_dim=8,
        m_salience=8,
        m_latent=0,
        scorer_hidden=16,
        latent_hidden=16,
    )
    bank = Qwen35LearnedKVBank(cfg)
    bank.eval()
    return bank


# ---------------------------------------------------------------------------
# 1. Deterministic 10 MB Multi-Domain Mega-Stream Builder Tests
# ---------------------------------------------------------------------------


def test_10mb_megastream_deterministic_exact_utf8_and_diverse():
    raw1, man1 = m.build_multi_domain_megastream(ROOT, target_bytes=10_000_000, bytes_per_mb=1_000_000)
    raw2, man2 = m.build_multi_domain_megastream(ROOT, target_bytes=10_000_000, bytes_per_mb=1_000_000)

    # Exact 10,000,000 bytes & 100% deterministic
    assert len(raw1) == 10_000_000
    assert raw1 == raw2
    assert man1["sha256"] == man2["sha256"] == hashlib.sha256(raw1).hexdigest()
    assert man1["num_milestones"] == 10
    assert man1["valid_utf8"] is True

    # Valid UTF-8 globally AND on every single 1 MB slice!
    full_text = raw1.decode("utf-8")
    assert len(full_text) > 9_500_000

    mb_shas: set[str] = set()
    for mbm in man1["per_mb_manifest"]:
        s, e = mbm["byte_start"], mbm["byte_end"]
        sl = raw1[s:e]
        assert len(sl) == 1_000_000
        sl.decode("utf-8")
        sha_sl = hashlib.sha256(sl).hexdigest()
        assert sha_sl == mbm["sha256"]
        mb_shas.add(sha_sl)
    assert len(mb_shas) == 10  # Every MB is unique!

    # All 5 domains represented with exact expected byte budgets
    by_dom = {s["domain"]: s for s in man1["sections"]}
    assert set(by_dom.keys()) == {
        "enwik8_wikipedia_xml",
        "authentic_mix_math_code_science",
        "repo_python_markdown_source",
        "multi_service_json_telemetry",
        "observability_csv_metrics",
    }
    assert by_dom["enwik8_wikipedia_xml"]["bytes"] == 1_000_000
    assert by_dom["authentic_mix_math_code_science"]["bytes"] == 5_000_000
    assert by_dom["repo_python_markdown_source"]["bytes"] == 1_500_000
    assert by_dom["multi_service_json_telemetry"]["bytes"] == 1_500_000
    assert by_dom["observability_csv_metrics"]["bytes"] == 1_000_000
    assert sum(s["bytes"] for s in man1["sections"]) == 10_000_000

    # Non-repeating check: 100 evenly-spaced 256-byte windows must all be distinct
    windows = {raw1[i : i + 256] for i in range(0, 10_000_000 - 256, 100_000)}
    assert len(windows) == 100


def test_scaled_megastream_proportional_domains():
    raw, man = m.build_multi_domain_megastream(ROOT, target_bytes=200_000, bytes_per_mb=100_000)
    assert len(raw) == 200_000
    raw.decode("utf-8")
    assert man["num_milestones"] == 2
    assert len(man["sections"]) == 5
    for sm in man["sections"]:
        assert sm["bytes"] > 0


# ---------------------------------------------------------------------------
# 2. Classical Baselines on 100 KB Slice (`gzip -9`, `bz2 -9`, `lzma -9` 64MB dict)
# ---------------------------------------------------------------------------


def test_classical_baselines_100kb_slice():
    raw, man = m.build_multi_domain_megastream(ROOT, target_bytes=100_000, bytes_per_mb=50_000)
    cls_res = m.benchmark_classical_10mb(
        raw,
        per_mb_manifest=man["per_mb_manifest"],
        compute_per_mb_lzma=True,
    )
    assert cls_res["raw_bytes"] == 100_000
    assert cls_res["sha256"] == hashlib.sha256(raw).hexdigest()

    for name in ("gzip_9", "bz2_9", "lzma_9"):
        entry = cls_res[name]
        assert entry["sha256_exact"] is True
        assert 0 < entry["compressed_bytes"] < 100_000
        assert entry["compression_ratio"] > 1.5
        assert 0.0 < entry["bits_per_byte"] < 6.0
        assert entry["encode_s"] >= 0.0
        assert entry["decode_s"] >= 0.0

    assert cls_res["lzma_9"]["dict_size_mb"] == 64
    assert cls_res["lzma_9"]["dict_size_bytes"] == 64 * 1024 * 1024

    # Per-MB cumulative & marginal lzma-9 baselines present and consistent
    per_mb = cls_res["per_mb_lzma9"]
    assert set(per_mb.keys()) == {"MB_1", "MB_2"}
    assert per_mb["MB_1"]["lzma9_cumulative_bytes"] == per_mb["MB_1"]["lzma9_marginal_bytes"]
    assert per_mb["MB_2"]["lzma9_cumulative_bytes"] == cls_res["lzma_9"]["compressed_bytes"]


# ---------------------------------------------------------------------------
# 3. 2-Slice CPU Mock Streaming Checkpointing & `--resume` Continuity
# ---------------------------------------------------------------------------


def _make_2slice_mock_inputs() -> tuple[list[dict[str, Any]], list[int], str]:
    # Deterministic 2-slice token stream (160 tokens per slice = 320 tokens total, vocab < 128)
    s1 = [(10 + (i * 7 + (i // 5)) % 95) for i in range(160)]
    s2 = [(10 + ((i + 160) * 7 + ((i + 160) // 5)) % 95) for i in range(160)]
    # Add realistic repeating motifs so LZ77 + Neural-PPM + SparseBias + KV folding all engage
    for k in range(32, 80):
        s2[k] = s1[k]
    slices = [
        {
            "mb_index": 1,
            "milestone_key": "MB_1",
            "raw_bytes_len": 640,
            "token_ids": s1,
            "domains": [{"domain": "mock_prose", "bytes": 640, "share_pct": 100.0}],
            "lzma9_marginal_bytes": 240,
            "lzma9_cumulative_bytes": 240,
        },
        {
            "mb_index": 2,
            "milestone_key": "MB_2",
            "raw_bytes_len": 640,
            "token_ids": s2,
            "domains": [{"domain": "mock_code", "bytes": 640, "share_pct": 100.0}],
            "lzma9_marginal_bytes": 220,
            "lzma9_cumulative_bytes": 420,
        },
    ]
    return slices, s1 + s2, "mock_sha_2slice_001"


def test_2slice_streaming_matches_reference_and_resumes_cleanly(tmp_path):
    model = _TinySplitCausalLM(vocab_size=128, num_kv_heads=2, head_dim=16)
    model.eval()
    kv_bank = _make_mock_kv_bank(num_kv_heads=2, head_dim=16)
    slices, all_tokens, corpus_sha = _make_2slice_mock_inputs()
    nppm_cfg = NeuralPPMConfig(
        use_causal_temp=True,
        temp_update_every=16,
        use_neural_ppm=True,
        use_lz77_pointer=True,
        use_sparse_logit_bias=True,
    )

    configs = [
        (
            "chunk_reset_4k_neural_ppm",
            make_kv_config("chunk_reset_4k", chunk_reset_len=64, full_layers=(0,)),
            None,
        ),
        (
            "o1_salience_v2_dedup_neural_ppm",
            make_kv_config(
                "o1_salience_v2_dedup",
                sink=8,
                window=32,
                m_sal=8,
                fold_trigger=8,
                use_dedup_nms=True,
                tau_cos=0.88,
                rot_dim=8,
                full_layers=(0,),
            ),
            kv_bank,
        ),
    ]

    for arm_name, kv_cfg, bank in configs:
        # Reference single-call measure_streaming_neural_ppm_bits over full concatenated stream
        ref = measure_streaming_neural_ppm_bits(
            model,
            all_tokens,
            raw_bytes_len=1280,
            kv_cfg=kv_cfg,
            kv_bank=bank,
            nppm_cfg=nppm_cfg,
            bos_token_id=1,
            prefill_chunk=32,
            is_hybrid_qwen35=False,
        )

        # Full uninterrupted 2-slice run with per-milestone atomic JSON callbacks
        out_full = str(tmp_path / f"{arm_name}_full.json")
        cb_keys: list[str] = []

        def _cb_full(mkey: str, _entry: dict[str, Any], all_ms: dict[str, Any]) -> None:
            cb_keys.append(mkey)
            m._save_merged_atomic(out_full, arm_name, all_ms)

        full_res = m.stream_neural_ppm_milestones(
            model,
            slices,
            kv_cfg=kv_cfg,
            kv_bank=bank,
            nppm_cfg=nppm_cfg,
            bos_token_id=1,
            prefill_chunk=32,
            lm_head_slice=16,
            is_hybrid_qwen35=False,
            corpus_sha256=corpus_sha,
            on_milestone_done=_cb_full,
            verbose=False,
        )

        # 1. Exact callback firing and JSON persistence after EVERY milestone
        assert cb_keys == ["MB_1", "MB_2"]
        saved = json.loads((tmp_path / f"{arm_name}_full.json").read_text(encoding="utf-8"))
        assert set(saved[arm_name].keys()) == {"MB_1", "MB_2"}

        # 2. Exact mathematical equivalence to measure_streaming_neural_ppm_bits!
        fin = full_res["final"]
        assert abs(fin["shannon_bits_cumulative"] - ref["shannon_bits"]) < 1e-2
        assert abs(fin["quant_cdf_bits_cumulative"] - ref["quant_cdf_bits"]) < 1e-2
        assert fin["est_compressed_bytes_cumulative"] == ref["est_compressed_bytes"]
        assert fin["folds_total"] == ref["folds"]
        assert fin["resets_total"] == ref["resets"]
        if kv_cfg.mode == "o1_salience_v2_dedup":
            assert fin["folds_total"] > 0
        else:
            assert fin["resets_total"] > 0

        # 3. Verify all required audit/checkpoint fields exist and are healthy
        for mkey in ("MB_1", "MB_2"):
            ms = full_res["milestones"][mkey]
            for req in (
                "cumulative_bpb",
                "marginal_bpb",
                "peak_vram_mb",
                "live_kv_mb",
                "tok_s",
                "folds_total",
                "ratio_vs_lzma9",
            ):
                assert req in ms and ms[req] is not None
            assert ms["numerical_health"]["all_finite"] is True
            assert ms["peak_vram_mb"] == 0.0  # Pure CPU test: zero CUDA VRAM
        assert full_res["drift_audit"]["all_milestones_finite"] is True
        assert full_res["drift_audit"]["vram_under_4500mb"] is True
        assert "10MB" in full_res["throughput_extrapolation"]["scale_projections"]

        # 4. Mid-arm exact-state --resume: run MB_1 only (persisting sidecar), then resume MB_2!
        sidecar_p = str(tmp_path / f"{arm_name}.resume.pt")
        part1 = m.stream_neural_ppm_milestones(
            model,
            slices[:1],
            kv_cfg=kv_cfg,
            kv_bank=bank,
            nppm_cfg=nppm_cfg,
            bos_token_id=1,
            prefill_chunk=32,
            lm_head_slice=16,
            is_hybrid_qwen35=False,
            corpus_sha256=corpus_sha,
            resume_state_path=None,  # Save manually below to simulate mid-run crash after MB_1
            verbose=False,
        )
        # Run 2-slice stream that aborts right after MB_1 callback to test real sidecar creation!
        interrupted_ms: dict[str, Any] = {}

        class _SimulatedCrash(RuntimeError):
            pass

        def _crash_after_mb1(mkey: str, _entry: dict[str, Any], all_ms: dict[str, Any]) -> None:
            interrupted_ms.update(all_ms)
            if mkey == "MB_1":
                raise _SimulatedCrash("simulated power loss after MB_1")

        try:
            m.stream_neural_ppm_milestones(
                model,
                slices,
                kv_cfg=kv_cfg,
                kv_bank=bank,
                nppm_cfg=nppm_cfg,
                bos_token_id=1,
                prefill_chunk=32,
                lm_head_slice=16,
                is_hybrid_qwen35=False,
                corpus_sha256=corpus_sha,
                resume_state_path=sidecar_p,
                on_milestone_done=_crash_after_mb1,
                verbose=False,
            )
        except _SimulatedCrash:
            pass

        assert set(interrupted_ms.keys()) == {"MB_1"}
        assert os.path.exists(sidecar_p)
        assert abs(interrupted_ms["MB_1"]["shannon_bits_cumulative"] - part1["final"]["shannon_bits_cumulative"]) < 1e-3

        resumed_cb_keys: list[str] = []
        resumed_res = m.stream_neural_ppm_milestones(
            model,
            slices,
            kv_cfg=kv_cfg,
            kv_bank=bank,
            nppm_cfg=nppm_cfg,
            bos_token_id=1,
            prefill_chunk=32,
            lm_head_slice=16,
            is_hybrid_qwen35=False,
            corpus_sha256=corpus_sha,
            existing_milestones=interrupted_ms,
            resume_state_path=sidecar_p,
            on_milestone_done=lambda mk, _e, _all: resumed_cb_keys.append(mk),
            verbose=False,
        )

        # Must skip MB_1, process ONLY MB_2, match uninterrupted run bit-for-bit, and delete sidecar!
        assert resumed_cb_keys == ["MB_2"]
        assert resumed_res["resumed_from_mb"] == 1
        assert resumed_res["resumed_with_exact_state"] is True
        assert not os.path.exists(sidecar_p)
        assert abs(resumed_res["final"]["shannon_bits_cumulative"] - full_res["final"]["shannon_bits_cumulative"]) < 1e-2
        assert resumed_res["final"]["est_compressed_bytes_cumulative"] == full_res["final"]["est_compressed_bytes_cumulative"]
        assert resumed_res["final"]["folds_total"] == full_res["final"]["folds_total"]

        # 5. Cold-fallback --resume (sidecar missing) still skips MB_1 cleanly and completes MB_2!
        cold_cb_keys: list[str] = []
        cold_res = m.stream_neural_ppm_milestones(
            model,
            slices,
            kv_cfg=kv_cfg,
            kv_bank=bank,
            nppm_cfg=nppm_cfg,
            bos_token_id=1,
            prefill_chunk=32,
            lm_head_slice=16,
            is_hybrid_qwen35=False,
            corpus_sha256=corpus_sha,
            existing_milestones=interrupted_ms,
            resume_state_path=str(tmp_path / "nonexistent_sidecar.pt"),
            on_milestone_done=lambda mk, _e, _all: cold_cb_keys.append(mk),
            verbose=False,
        )
        assert cold_cb_keys == ["MB_2"]
        assert cold_res["resumed_from_mb"] == 1
        assert cold_res["resumed_with_exact_state"] is False
        assert cold_res["status"] == "complete"
        assert cold_res["final"]["n_tokens_cumulative"] == 320

        # 6. Already-complete --resume skips all milestones cleanly!
        noop_cb_keys: list[str] = []
        noop_res = m.stream_neural_ppm_milestones(
            model,
            slices,
            kv_cfg=kv_cfg,
            kv_bank=bank,
            nppm_cfg=nppm_cfg,
            bos_token_id=1,
            prefill_chunk=32,
            lm_head_slice=16,
            is_hybrid_qwen35=False,
            corpus_sha256=corpus_sha,
            existing_milestones=resumed_res["milestones"],
            on_milestone_done=lambda mk, _e, _all: noop_cb_keys.append(mk),
            verbose=False,
        )
        assert noop_cb_keys == []
        assert noop_res["resumed_from_mb"] == 2
        assert noop_res["status"] == "complete"


# ---------------------------------------------------------------------------
# 4. `py_compile`, `--help`, and CPU CLI Smoke Test
# ---------------------------------------------------------------------------


def test_py_compile_and_cli_help_and_classical_smoke(tmp_path):
    script = os.path.join(ROOT, "eval_track_c2o_10mb_scaling_drift.py")
    py_compile.compile(script, doraise=True)
    py_compile.compile(__file__, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    p_help = subprocess.run(
        [sys.executable, script, "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert p_help.returncode == 0, p_help.stderr
    assert "--target-mb" in p_help.stdout
    assert "--resume" in p_help.stdout
    assert "--lm-head-slice" in p_help.stdout

    # End-to-end CPU CLI smoke with --classical-only + --resume
    out_json = str(tmp_path / "c2o_smoke.json")
    p_run1 = subprocess.run(
        [
            sys.executable,
            script,
            "--classical-only",
            "--target-mb",
            "2",
            "--bytes-per-mb",
            "25000",
            "--out",
            out_json,
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert p_run1.returncode == 0, p_run1.stderr
    doc1 = json.loads(open(out_json, "r", encoding="utf-8").read())
    assert doc1["corpus_meta"]["target_bytes"] == 50_000
    assert doc1["classical_baselines"]["lzma_9"]["sha256_exact"] is True

    # Re-run with --resume -> reuses cached classical baselines cleanly
    p_run2 = subprocess.run(
        [
            sys.executable,
            script,
            "--classical-only",
            "--target-mb",
            "2",
            "--bytes-per-mb",
            "25000",
            "--resume",
            "--out",
            out_json,
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert p_run2.returncode == 0, p_run2.stderr
    assert "Reusing cached classical baselines" in p_run2.stdout
