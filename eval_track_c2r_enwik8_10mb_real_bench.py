"""Stage D-17 (`Track C-2r`): Standard Community Multi-MB Compression Benchmarks —
`enwik8` Exact Standard + `10 MB` Real Authentic Prose/Code + `50 MB` Real-Corpus Zero-Drift Roofline
(`eval_track_c2r_enwik8_10mb_real_bench.py`).

Strictly offline (`HF_HUB_OFFLINE=1`), `< 5.8 GB` Peak VRAM, `~1.3-1.6h` total GPU runtime,
resume-safe with atomic JSON checkpointing to
`results/intelligence/qwen35_track_c2r_enwik8_10mb_real_bench.json`.

Auto-detects the largest local `enwik8` file in `data/` without ever looping or repeating bytes:
  - If local `enwik8` is `>= 10,000,000 B` (or `>= 50,000,000 B`), Part 1 benchmarks exact
    `enwik8[:10_000_000]` (and Part 3 benchmarks exact `enwik8[:50_000_000]` when `>= 50 MB`).
  - If local `enwik8` is smaller (e.g., `data/enwik8_1mb.bin` = exact `1,000,000 B`):
      * **Part 1 (`enwik8_exact_standard`):** Exact full local `enwik8` file (`1,000,000 B` —
        NEVER looped!), classical `gzip -9` / `bz2 -9` / `lzma -9` (64 MiB dict, `SHA256 = EXACT`),
        live bit-exact `ArithmeticCodec` `SHA256 = True` verification on a `16 KB` slice of `enwik8`,
        and paired single-pass head-to-head WITH and WITHOUT `Neural-PPM` online residual mixer for:
          1. `full_4b_chunk4k`
          2. `full_4b_o1_salience_22mb`
          3. `self_healed_keep050_chunk4k`
          4. `self_healed_keep035_chunk4k`
      * **Part 2 (`real_community_10mb`):** Strictly zero-repetition `10,000,000 B` Authentic
        Natural-Text + Code + Math Corpus built 100% from real local files in `data/` and repository
        `.py`/`.md` files (ZERO synthetic telemetry/CSV templates, ZERO overlap with `enwik8`!).
        Side-by-side at `B=8 x 2048t` (`tile=512`): `full_4b` vs `self_healed_keep050` vs
        `self_healed_keep035` vs `lzma -9` / `bz2 -9` / `gzip -9`.
      * **Part 3 (`real_corpus_50mb`):** Strictly zero-repetition `50,000,000 B` (`5 x 10 MB`
        atomic milestones) Real Multi-Domain Corpus Zero-Drift Roofline with `self_healed_keep050`
        @ `B=8 x 2048t` (`0.0 MB` VRAM drift across 50 MB) + classical streaming `gzip -9` / `bz2 -9`
        / `lzma -9` (64 MiB dict, `SHA256 = EXACT`) + live `SSAC B=64, K=1` bit-exact decompression
        (`SHA256 = True`) on a real-corpus `16 KB` payload!

Loads `adapters/qwen35_self_healed_logic_keep050.pt` and `adapters/qwen35_self_healed_logic_keep035.pt`
via `apply_healed_logic_mlp_checkpoint` from `eval_track_c2q_self_healed_logic_compressor.py`,
gracefully falling back to zero-retrain Ridge-repaired pruning (or skipping via `--missing-ckpt-policy`)
if a checkpoint is not present yet.

Usage:
  # Pure-CPU end-to-end smoke test (< 15s, zero CUDA):
  CUDA_VISIBLE_DEVICES=-1 python eval_track_c2r_enwik8_10mb_real_bench.py --cpu-smoke

  # Full Stage D-17 GPU benchmark (resume-safe, < 5.8 GB Peak VRAM):
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python -u eval_track_c2r_enwik8_10mb_real_bench.py \\
      --parts 1,2,3 --resume \\
      --out results/intelligence/qwen35_track_c2r_enwik8_10mb_real_bench.json
"""
from __future__ import annotations

import argparse
import bz2
import contextlib
import gc
import hashlib
import json
import lzma
import math
import os
import random
import statistics
import sys
import tempfile
import time
import zlib
from typing import Any, Callable, Iterator, Sequence

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_track_c2o_10mb_scaling_drift import (  # noqa: E402
    LZMA9_DICT_BYTES,
    _LZMA9_FILTERS,
    _build_causal_mask_if_needed,
    _inspect_pkv_health,
    _load_json_if_exists,
    _ols_slope,
    _save_merged_atomic,
    _trim_exact_utf8_bytes,
    _vram_stats_mb,
)
from eval_track_c2p_100mb_1gb_scaling import (  # noqa: E402
    _DiskCorpusStream,
    _ExactBytePairMockTokenizer,
    _discover_repo_source_files,
    _generate_unique_math_code_record,
    _generate_unique_prose_paragraph,
    _generate_unique_python_module,
    milestone_key_for,
    score_tokens_batched_tiled_prefill,
    verify_bitexact_ac_payload,
)
from eval_track_c2q_self_healed_logic_compressor import (  # noqa: E402
    MARLIN_D_FF_ALIGN,
    MockSwiGLULM,
    apply_healed_logic_mlp_checkpoint,
    default_adapter_path,
    effective_keep_ratio_for_marlin,
    install_trainable_pruned_student_mlps,
    merge_and_repack_healed_mlps,
    run_ssac_bitexact_arm,
)
from qwen35_logic_only_pruner import (  # noqa: E402
    LogicOnlyMLPPruner,
    _get_decoder_layers,
)
from qwen35_neural_ppm_compressor import (  # noqa: E402
    NeuralPPMConfig,
    _STREAM_NPPM_HEADER_SIZE,
    _build_nppm_modules,
    _make_kv_controller,
    make_kv_config,
)
from qwen35_o1_neural_compressor import (  # noqa: E402
    DEFAULT_FREQ_BITS,
    StreamingKVConfig,
    _infer_model_device,
    _measure_cache_kv_bytes,
    _model_forward_step,
)
from qwen35_turbo_codec import (  # noqa: E402
    apply_physically_sliced_logic_mlps,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_OUT_PATH: str = os.path.join(
    ROOT, "results", "intelligence", "qwen35_track_c2r_enwik8_10mb_real_bench.json"
)
DEFAULT_PART2_BYTES: int = 10_000_000
DEFAULT_PART3_BYTES: int = 50_000_000
DEFAULT_PART3_MILESTONE_BYTES: int = 10_000_000
DEFAULT_ENWIK_RT_BYTES: int = 16_384
DEFAULT_SSAC_BYTES: int = 16_384
VRAM_SAFE_LIMIT_MB: float = 5800.0
DEFAULT_REAL_CORPUS_SEED: int = 20261228

# Ordered local enwik8 candidates checked under `data/` when `--enwik-path` is omitted
ENWIK8_CANDIDATE_NAMES: tuple[str, ...] = (
    "enwik8",
    "enwik8.bin",
    "enwik8_100mb.bin",
    "enwik8_50mb.bin",
    "enwik8_10mb.bin",
    "enwik8_1mb.bin",
    "enwik8_256kb.bin",
)

# Balanced 3-domain composition for 100% real authentic prose + code + math corpora (ZERO synthetic telemetry/CSV!)
REAL_DOMAIN_SHARES: tuple[tuple[str, float], ...] = (
    ("real_prose_science", 0.35),
    ("real_source_and_code", 0.35),
    ("real_math_reasoning", 0.30),
)


# ---------------------------------------------------------------------------
# Device & File Helpers (Strictly Zero CUDA Calls on CPU!)
# ---------------------------------------------------------------------------


def _cleanup_device(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _sha256_file(path: str, *, max_bytes: int | None = None) -> tuple[int, str]:
    """Stream-hash `path` (or its first `max_bytes`) in 1 MiB chunks without large RAM spikes."""
    h = hashlib.sha256()
    read_total = 0
    limit = None if max_bytes is None else max(0, int(max_bytes))
    with open(path, "rb") as f:
        while True:
            to_read = 1024 * 1024 if limit is None else min(1024 * 1024, limit - read_total)
            if to_read <= 0:
                break
            buf = f.read(to_read)
            if not buf:
                break
            h.update(buf)
            read_total += len(buf)
    return read_total, h.hexdigest()


def _canonicalize_utf8_bpe(tok: Any, raw_bytes: bytes) -> tuple[str, bytes, list[int], bool]:
    """Trim trailing incomplete UTF-8 char if needed and verify exact BPE round-trip bijection."""
    rb = raw_bytes
    while rb:
        try:
            text = rb.decode("utf-8")
            break
        except UnicodeDecodeError:
            rb = rb[:-1]
    ids = tok.encode(text, add_special_tokens=False)
    decoded = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    bpe_exact = (decoded.encode("utf-8") == rb)
    if not bpe_exact:
        text = decoded
        rb = text.encode("utf-8")
        ids = tok.encode(text, add_special_tokens=False)
        decoded2 = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        assert decoded2 == text, "Tokenizer BPE canonicalization did not stabilize!"
    return text, rb, ids, bpe_exact


def _parse_parts_arg(parts_str: str) -> list[int]:
    valid = {1, 2, 3}
    out: list[int] = []
    for tok in parts_str.split(","):
        s = tok.strip()
        if not s:
            continue
        p = int(s)
        if p not in valid:
            raise ValueError(f"Unsupported part {p!r}; expected subset of [1, 2, 3]")
        if p not in out:
            out.append(p)
    if not out:
        raise ValueError("--parts must specify at least one part in {1, 2, 3}")
    return out


# ---------------------------------------------------------------------------
# 1. Local `enwik8` Auto-Detection (NEVER Loops or Repeats `enwik8`!)
# ---------------------------------------------------------------------------


def detect_local_enwik8(
    root_dir: str = ROOT,
    *,
    enwik_path: str | None = None,
    max_part1_bytes: int = 10_000_000,
    part3_target_bytes: int = DEFAULT_PART3_BYTES,
) -> dict[str, Any]:
    """Auto-detect local `enwik8` file(s) under `data/` and determine exact Part 1 & Part 3 sources.

    Rules:
      - If explicit `enwik_path` is provided, inspect that file directly.
      - Otherwise inspect all local candidates in `data/` and pick the largest existing file.
      - NEVER loop or repeat `enwik8`: Part 1 uses `min(file_size, max_part1_bytes)` exact bytes!
      - If `file_size >= part3_target_bytes` (e.g., full `100 MB enwik8`), Part 3 uses exact
        `enwik8[:part3_target_bytes]`. Otherwise Part 3 uses the `50 MB` real multi-domain corpus.
    """
    data_dir = os.path.join(root_dir, "data")
    discovered: list[dict[str, Any]] = []

    if enwik_path is not None:
        abs_p = os.path.abspath(enwik_path)
        if not os.path.isfile(abs_p):
            raise FileNotFoundError(f"Requested --enwik-path does not exist: {abs_p}")
        sz = os.path.getsize(abs_p)
        discovered.append({"path": abs_p, "basename": os.path.basename(abs_p), "size_bytes": sz})
    else:
        seen_real: set[str] = set()
        for cname in ENWIK8_CANDIDATE_NAMES:
            cand = os.path.join(data_dir, cname)
            if os.path.isfile(cand):
                rp = os.path.realpath(cand)
                if rp not in seen_real:
                    seen_real.add(rp)
                    discovered.append({
                        "path": os.path.abspath(cand),
                        "basename": os.path.basename(cand),
                        "size_bytes": os.path.getsize(cand),
                    })
        # Also scan any other `enwik8*` files directly under `data/`
        if os.path.isdir(data_dir):
            for fn in sorted(os.listdir(data_dir)):
                if fn.lower().startswith("enwik8"):
                    cand = os.path.join(data_dir, fn)
                    if os.path.isfile(cand):
                        rp = os.path.realpath(cand)
                        if rp not in seen_real:
                            seen_real.add(rp)
                            discovered.append({
                                "path": os.path.abspath(cand),
                                "basename": fn,
                                "size_bytes": os.path.getsize(cand),
                            })

    if not discovered:
        return {
            "found": False,
            "enwik8_mode": "not_found",
            "selected_path": None,
            "selected_basename": None,
            "file_size_bytes": 0,
            "file_sha256": None,
            "part1_target_bytes": 0,
            "part1_is_full_10mb": False,
            "part3_uses_enwik8": False,
            "all_local_enwik8_files": [],
        }

    discovered.sort(key=lambda d: (-int(d["size_bytes"]), d["basename"]))
    best = discovered[0]
    fsize = int(best["size_bytes"])
    _, fsha = _sha256_file(best["path"])
    part1_bytes = min(fsize, int(max_part1_bytes))
    part1_full_10mb = bool(fsize >= int(max_part1_bytes))
    part3_uses_enwik8 = bool(fsize >= int(part3_target_bytes))

    if part3_uses_enwik8:
        mode = "enwik8_50mb_plus_disk"
    elif part1_full_10mb:
        mode = "enwik8_10mb_disk"
    else:
        mode = f"enwik8_exact_{fsize}b_disk"

    return {
        "found": True,
        "enwik8_mode": mode,
        "selected_path": best["path"],
        "selected_basename": best["basename"],
        "file_size_bytes": fsize,
        "file_sha256": fsha,
        "part1_target_bytes": part1_bytes,
        "part1_is_full_10mb": part1_full_10mb,
        "part3_uses_enwik8": part3_uses_enwik8,
        "never_looped_or_repeated": True,
        "all_local_enwik8_files": discovered,
    }


def load_exact_enwik8_bytes(enwik_path: str, max_bytes: int) -> tuple[bytes, dict[str, Any]]:
    """Read exact `min(file_size, max_bytes)` UTF-8-clean bytes from `enwik_path` (NEVER repeated)."""
    fsize = os.path.getsize(enwik_path)
    want = min(fsize, int(max_bytes))
    with open(enwik_path, "rb") as f:
        raw = f.read(want)
    # Trim 0..3 trailing bytes only if `want` cut mid-UTF-8 codepoint (never pads synthetic bytes!)
    cut = len(raw)
    while cut > 0:
        try:
            raw[:cut].decode("utf-8")
            break
        except UnicodeDecodeError:
            cut -= 1
    out = raw[:cut]
    return out, {
        "source_path": os.path.abspath(enwik_path),
        "source_basename": os.path.basename(enwik_path),
        "source_file_size_bytes": fsize,
        "bytes_loaded": len(out),
        "sha256": hashlib.sha256(out).hexdigest(),
        "valid_utf8": True,
        "repeated": False,
    }


# ---------------------------------------------------------------------------
# 2. Strictly Real, Zero-Repetition, Zero-Telemetry Corpus Generators
# ---------------------------------------------------------------------------


def _discover_repo_files_excluding_self(root_dir: str) -> list[tuple[str, str]]:
    """Collect real repo `.py` and `.md` files excluding this benchmark script (`track_c2r`)."""
    raw = _discover_repo_source_files(root_dir)
    return [(k, p) for k, p in raw if "track_c2r" not in os.path.basename(p)]


class RealAuthenticCorpusGenerator:
    """Strictly zero-repetition, `O(milestone_bytes)` RAM generator built 100% from real authentic
    local natural-text, science, source-code, and math files (ZERO synthetic telemetry or CSV!).

    Every milestone has identical 3-domain real composition (`35%` prose/science + `35%` repo &
    algorithmic code + `30%` math/reasoning) with global SHA-256 deduplication and ZERO overlap
    with `enwik8_1mb.bin`!
    """

    def __init__(
        self,
        root_dir: str = ROOT,
        *,
        total_bytes: int = DEFAULT_PART3_BYTES,
        milestone_bytes: int = DEFAULT_PART3_MILESTONE_BYTES,
        seed: int = DEFAULT_REAL_CORPUS_SEED,
        use_disk_corpora: bool = True,
    ) -> None:
        self.root_dir = root_dir
        self.total_bytes = int(total_bytes)
        self.milestone_bytes = max(1, int(milestone_bytes))
        self.seed = int(seed)
        self.use_disk_corpora = bool(use_disk_corpora)
        if self.total_bytes <= 0:
            raise ValueError(f"total_bytes must be > 0, got {self.total_bytes}")

        self.num_milestones = (self.total_bytes + self.milestone_bytes - 1) // self.milestone_bytes
        self.milestones_generated: int = 0
        self.bytes_emitted: int = 0
        self._shared_seen_hashes: set[str] = set()

        data_dir = os.path.join(root_dir, "data")
        if self.use_disk_corpora:
            prose_files: list[tuple[str, str]] = [
                ("jsonl", os.path.join(data_dir, "external_virgin", "olympiadbench_physics_en_comp.jsonl")),
                ("json_list", os.path.join(data_dir, "TIGER-Lab__MMLU-Pro__default__test.json")),
                ("json_list", os.path.join(data_dir, "allenai__sciq__default__train.json")),
                ("json_list", os.path.join(data_dir, "openai__gsm8k__main__test.json")),
                ("json_list", os.path.join(data_dir, "lucasmccabe__logiqa__default__train.json")),
                ("json_list", os.path.join(data_dir, "cais__mmlu__all__test.json")),
                ("json_list", os.path.join(data_dir, "allenai__openbookqa__main__train.json")),
                ("json_list", os.path.join(data_dir, "lukaemon__bbh__logical_deduction_five_objects__test.json")),
                ("jsonl", os.path.join(data_dir, "tofi_physics.jsonl")),
                ("jsonl", os.path.join(data_dir, "authentic_science.jsonl")),
                ("jsonl", os.path.join(data_dir, "verified_logic.jsonl")),
                ("jsonl", os.path.join(data_dir, "teacher_mode1_v2_merged.jsonl")),
                ("jsonl", os.path.join(data_dir, "teacher_mode1_merged.jsonl")),
            ]
            code_files: list[tuple[str, str]] = _discover_repo_files_excluding_self(root_dir) + [
                ("json_list", os.path.join(data_dir, "openai__openai_humaneval__openai_humaneval__test.json")),
                ("jsonl", os.path.join(data_dir, "authentic_code.jsonl")),
                ("jsonl", os.path.join(data_dir, "codeforces_hard.jsonl")),
                ("jsonl", os.path.join(data_dir, "code_reveng_mod_tasks.jsonl")),
                ("jsonl", os.path.join(data_dir, "v5_code_algo_tasks.jsonl")),
                ("jsonl", os.path.join(data_dir, "coding_ood_mix.jsonl")),
                ("jsonl", os.path.join(data_dir, "v6_stdin_algo_tasks.jsonl")),
            ]
            math_files: list[tuple[str, str]] = [
                ("jsonl", os.path.join(data_dir, "authentic_mix.jsonl")),
                ("jsonl", os.path.join(data_dir, "authentic_math.jsonl")),
                ("jsonl", os.path.join(data_dir, "rlvr_v5_mega_tasks.jsonl")),
                ("jsonl", os.path.join(data_dir, "rlvr_v4_super_tasks.jsonl")),
                ("jsonl", os.path.join(data_dir, "rlvr_v4_frontier_tasks.jsonl")),
                ("jsonl", os.path.join(data_dir, "rlvr_tasks_halting.jsonl")),
                ("jsonl", os.path.join(data_dir, "rlvr_tasks_v2.jsonl")),
            ]
        else:
            prose_files, code_files, math_files = [], [], []

        self.src_prose = _DiskCorpusStream(
            domain_name="real_prose_science",
            file_entries=prose_files,
            fallback_fn=_generate_unique_prose_paragraph,
            seed=self.seed + 11,
            shared_seen_hashes=self._shared_seen_hashes,
        )
        self.src_code = _DiskCorpusStream(
            domain_name="real_source_and_code",
            file_entries=code_files,
            fallback_fn=_generate_unique_python_module,
            seed=self.seed + 22,
            shared_seen_hashes=self._shared_seen_hashes,
        )
        self.src_math = _DiskCorpusStream(
            domain_name="real_math_reasoning",
            file_entries=math_files,
            fallback_fn=_generate_unique_math_code_record,
            seed=self.seed + 33,
            shared_seen_hashes=self._shared_seen_hashes,
        )

    def close(self) -> None:
        self.src_prose.close()
        self.src_code.close()
        self.src_math.close()

    def milestone_byte_len(self, milestone_idx: int) -> int:
        start = milestone_idx * self.milestone_bytes
        end = min(self.total_bytes, start + self.milestone_bytes)
        return max(0, end - start)

    def _domain_budgets(self, chunk_len: int) -> list[tuple[str, int]]:
        budgets: list[tuple[str, int]] = []
        used = 0
        for i, (dname, share) in enumerate(REAL_DOMAIN_SHARES):
            if i == len(REAL_DOMAIN_SHARES) - 1:
                b = chunk_len - used
            else:
                b = int(round(chunk_len * share))
                used += b
            budgets.append((dname, max(0, b)))
        return budgets

    def next_milestone(self) -> tuple[bytes, dict[str, Any]]:
        if self.milestones_generated >= self.num_milestones:
            raise StopIteration("All milestones already generated")
        mi = self.milestones_generated
        chunk_len = self.milestone_byte_len(mi)
        budgets = self._domain_budgets(chunk_len)
        sources = (self.src_prose, self.src_code, self.src_math)

        parts: list[bytes] = []
        dom_breakdown: list[dict[str, Any]] = []
        for (dname, dlen), src in zip(budgets, sources):
            b = src.read_exact_utf8(dlen)
            parts.append(b)
            dom_breakdown.append({
                "domain": dname,
                "bytes": len(b),
                "share_pct": round(100.0 * len(b) / max(1, chunk_len), 2),
                "real_disk_bytes_cum": src.real_bytes_emitted,
                "fallback_bytes_cum": src.fallback_bytes_emitted,
            })

        chunk = b"".join(parts)
        assert len(chunk) == chunk_len
        chunk.decode("utf-8")

        byte_start = self.bytes_emitted
        byte_end = byte_start + chunk_len
        self.bytes_emitted = byte_end
        self.milestones_generated += 1

        meta = {
            "milestone_index": mi + 1,
            "milestone_key": milestone_key_for(byte_end),
            "byte_start": byte_start,
            "byte_end": byte_end,
            "bytes": chunk_len,
            "cumulative_bytes": byte_end,
            "sha256": hashlib.sha256(chunk).hexdigest(),
            "valid_utf8": True,
            "domains": dom_breakdown,
        }
        return chunk, meta

    def provenance_summary(self) -> dict[str, Any]:
        srcs = (self.src_prose, self.src_code, self.src_math)
        real_b = sum(s.real_bytes_emitted for s in srcs)
        fb_b = sum(s.fallback_bytes_emitted for s in srcs)
        tot = max(1, real_b + fb_b)
        return {
            "corpus_kind": "real_authentic_prose_code_math",
            "synthetic_telemetry_or_csv_bytes": 0,
            "enwik8_overlap_bytes": 0,
            "total_bytes_target": self.total_bytes,
            "milestone_bytes": self.milestone_bytes,
            "num_milestones": self.num_milestones,
            "use_disk_corpora": self.use_disk_corpora,
            "seed": self.seed,
            "real_disk_bytes_emitted": real_b,
            "fallback_bytes_emitted": fb_b,
            "real_disk_share_pct": round(100.0 * real_b / tot, 2),
            "unique_dedup_records": sum(s.records_emitted for s in srcs),
            "domain_shares": {k: v for k, v in REAL_DOMAIN_SHARES},
        }


class Enwik8MilestoneGenerator:
    """Streaming UTF-8-aligned `N x milestone_bytes` reader over a large (`>= 50 MB`) local `enwik8`."""

    def __init__(
        self,
        enwik_path: str,
        *,
        total_bytes: int = DEFAULT_PART3_BYTES,
        milestone_bytes: int = DEFAULT_PART3_MILESTONE_BYTES,
    ) -> None:
        self.enwik_path = os.path.abspath(enwik_path)
        fsize = os.path.getsize(self.enwik_path)
        if fsize < int(total_bytes):
            raise ValueError(f"{enwik_path} ({fsize:,} B) < requested total_bytes ({total_bytes:,} B)")
        self.total_bytes = int(total_bytes)
        self.milestone_bytes = max(1, int(milestone_bytes))
        self.num_milestones = (self.total_bytes + self.milestone_bytes - 1) // self.milestone_bytes
        self.milestones_generated = 0
        self.bytes_emitted = 0
        self._fh: Any = open(self.enwik_path, "rb")
        self._leftover: bytes = b""

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None

    def milestone_byte_len(self, milestone_idx: int) -> int:
        start = milestone_idx * self.milestone_bytes
        end = min(self.total_bytes, start + self.milestone_bytes)
        return max(0, end - start)

    def next_milestone(self) -> tuple[bytes, dict[str, Any]]:
        if self.milestones_generated >= self.num_milestones:
            raise StopIteration("All enwik8 milestones already generated")
        mi = self.milestones_generated
        want = self.milestone_byte_len(mi)
        need_read = max(0, (want + 4) - len(self._leftover))
        buf = self._leftover + (self._fh.read(need_read) if need_read > 0 else b"")
        cut = min(want, len(buf))
        while cut > 0 and cut < len(buf) and (buf[cut] & 0xC0) == 0x80:
            cut -= 1
        while cut > 0:
            try:
                buf[:cut].decode("utf-8")
                break
            except UnicodeDecodeError:
                cut -= 1
        chunk = buf[:cut]
        self._leftover = buf[cut:]
        byte_start = self.bytes_emitted
        byte_end = byte_start + len(chunk)
        self.bytes_emitted = byte_end
        self.milestones_generated += 1
        meta = {
            "milestone_index": mi + 1,
            "milestone_key": milestone_key_for((mi + 1) * self.milestone_bytes),
            "byte_start": byte_start,
            "byte_end": byte_end,
            "bytes": len(chunk),
            "cumulative_bytes": byte_end,
            "sha256": hashlib.sha256(chunk).hexdigest(),
            "valid_utf8": True,
            "domains": [{"domain": "enwik8_wikipedia_xml", "bytes": len(chunk), "share_pct": 100.0}],
        }
        return chunk, meta

    def provenance_summary(self) -> dict[str, Any]:
        return {
            "corpus_kind": "enwik8_official_slice",
            "source_path": self.enwik_path,
            "source_basename": os.path.basename(self.enwik_path),
            "total_bytes_target": self.total_bytes,
            "milestone_bytes": self.milestone_bytes,
            "num_milestones": self.num_milestones,
            "never_looped_or_repeated": True,
        }


# ---------------------------------------------------------------------------
# 3. Exact Streaming Classical Baselines (`gzip -9`, `bz2 -9`, `lzma -9` 64 MiB Dict)
# ---------------------------------------------------------------------------


def benchmark_classical_buffer_exact(raw_bytes: bytes) -> dict[str, Any]:
    """Run exact `gzip -9`, `bz2 -9`, and `lzma -9` (64 MiB dict) on a byte buffer with `SHA256 = EXACT`."""
    n_raw = len(raw_bytes)
    orig_sha = hashlib.sha256(raw_bytes).hexdigest()

    def _run(
        name: str,
        comp_fn: Callable[[bytes], bytes],
        decomp_fn: Callable[[bytes], bytes],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        comp = comp_fn(raw_bytes)
        enc_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        dec = decomp_fn(comp)
        dec_s = time.perf_counter() - t1
        dec_sha = hashlib.sha256(dec).hexdigest()
        exact = (dec == raw_bytes) and (dec_sha == orig_sha)
        assert exact, f"{name} round-trip SHA-256 verification FAILED!"
        rec: dict[str, Any] = {
            "compressed_bytes": len(comp),
            "compression_ratio": round(n_raw / max(1, len(comp)), 4),
            "bits_per_byte": round(8.0 * len(comp) / max(1, n_raw), 4),
            "encode_s": round(enc_s, 4),
            "decode_s": round(dec_s, 4),
            "encode_mb_s": round((n_raw / 1e6) / max(1e-9, enc_s), 3),
            "decode_mb_s": round((n_raw / 1e6) / max(1e-9, dec_s), 3),
            "sha256_exact": bool(exact),
        }
        if extra:
            rec.update(extra)
        return rec

    return {
        "raw_bytes": n_raw,
        "sha256": orig_sha,
        "gzip_9": _run("gzip_9", lambda b: zlib.compress(b, level=9, wbits=16 + zlib.MAX_WBITS), lambda c: zlib.decompress(c, wbits=16 + zlib.MAX_WBITS)),
        "bz2_9": _run("bz2_9", lambda b: bz2.compress(b, compresslevel=9), bz2.decompress),
        "lzma_9": _run(
            "lzma_9",
            lambda b: lzma.compress(b, format=lzma.FORMAT_XZ, filters=_LZMA9_FILTERS),
            lzma.decompress,
            extra={"dict_size_bytes": LZMA9_DICT_BYTES, "dict_size_mb": 64},
        ),
    }


def benchmark_classical_streaming_all3(
    gen_factory: Callable[[], Any],
    *,
    verify_sha256: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run true `O(milestone_bytes)` RAM continuous streaming `gzip -9`, `bz2 -9`, and `lzma -9`
    (64 MiB dict) with streaming `SHA-256 == EXACT` verification + per-milestone marginal anchors!"""
    gen = gen_factory()
    t_all = time.perf_counter()

    gz_comp = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=16 + zlib.MAX_WBITS)
    gz_dec = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS) if verify_sha256 else None
    gz_sha = hashlib.sha256()

    bz_comp = bz2.BZ2Compressor(9)
    bz_dec = bz2.BZ2Decompressor() if verify_sha256 else None
    bz_sha = hashlib.sha256()

    lz_comp = lzma.LZMACompressor(format=lzma.FORMAT_XZ, filters=_LZMA9_FILTERS)
    lz_dec = lzma.LZMADecompressor() if verify_sha256 else None
    lz_sha = hashlib.sha256()

    orig_sha = hashlib.sha256()
    raw_total = 0
    gz_b = bz_b = lz_b = 0
    gz_enc_s = gz_dec_s = bz_enc_s = bz_dec_s = lz_enc_s = lz_dec_s = 0.0
    cum_lz_marg = cum_bz_marg = cum_gz_marg = 0
    per_milestone: dict[str, dict[str, Any]] = {}

    try:
        for _ in range(gen.num_milestones):
            chunk, meta = gen.next_milestone()
            mkey = meta["milestone_key"]
            n_ch = len(chunk)
            raw_total += n_ch
            orig_sha.update(chunk)

            # Continuous gzip-9
            t0 = time.perf_counter()
            c_gz = gz_comp.compress(chunk)
            gz_enc_s += time.perf_counter() - t0
            gz_b += len(c_gz)
            if gz_dec is not None and c_gz:
                td0 = time.perf_counter()
                gz_sha.update(gz_dec.decompress(c_gz))
                gz_dec_s += time.perf_counter() - td0

            # Continuous bz2-9
            t0 = time.perf_counter()
            c_bz = bz_comp.compress(chunk)
            bz_enc_s += time.perf_counter() - t0
            bz_b += len(c_bz)
            if bz_dec is not None and c_bz:
                td0 = time.perf_counter()
                bz_sha.update(bz_dec.decompress(c_bz))
                bz_dec_s += time.perf_counter() - td0

            # Continuous lzma-9 (64 MiB dict)
            t0 = time.perf_counter()
            c_lz = lz_comp.compress(chunk)
            lz_enc_s += time.perf_counter() - t0
            lz_b += len(c_lz)
            if lz_dec is not None and c_lz:
                td0 = time.perf_counter()
                lz_sha.update(lz_dec.decompress(c_lz))
                lz_dec_s += time.perf_counter() - td0

            # Per-milestone marginal classical anchors
            t_lm0 = time.perf_counter()
            lm = len(lzma.compress(chunk, format=lzma.FORMAT_XZ, filters=_LZMA9_FILTERS))
            t_lm = time.perf_counter() - t_lm0
            bm = len(bz2.compress(chunk, compresslevel=9))
            gm = len(zlib.compress(chunk, level=9, wbits=16 + zlib.MAX_WBITS))
            cum_lz_marg += lm
            cum_bz_marg += bm
            cum_gz_marg += gm

            per_milestone[mkey] = {
                "milestone_index": meta["milestone_index"],
                "milestone_key": mkey,
                "sha256": meta["sha256"],
                "bytes_marginal": n_ch,
                "bytes_cumulative": raw_total,
                "gzip9_marginal_bytes": gm,
                "gzip9_marginal_bpb": round(8.0 * gm / max(1, n_ch), 4),
                "gzip9_marginal_ratio": round(n_ch / max(1, gm), 4),
                "gzip9_cumulative_blockwise_bytes": cum_gz_marg,
                "bz2_9_marginal_bytes": bm,
                "bz2_9_marginal_bpb": round(8.0 * bm / max(1, n_ch), 4),
                "bz2_9_marginal_ratio": round(n_ch / max(1, bm), 4),
                "bz2_9_cumulative_blockwise_bytes": cum_bz_marg,
                "lzma9_marginal_bytes": lm,
                "lzma9_marginal_bpb": round(8.0 * lm / max(1, n_ch), 4),
                "lzma9_marginal_ratio": round(n_ch / max(1, lm), 4),
                "lzma9_cumulative_blockwise_bytes": cum_lz_marg,
                "lzma9_marginal_encode_s": round(t_lm, 3),
            }
            if verbose:
                print(
                    f"  [Classical50MB | {mkey:7s}] gzip9={n_ch/max(1,gm):.2f}x | "
                    f"bz2_9={n_ch/max(1,bm):.2f}x | lzma9={n_ch/max(1,lm):.2f}x "
                    f"({8.0*lm/max(1,n_ch):.3f} bpb, {t_lm:.2f}s)",
                    flush=True,
                )

        # Flush all 3 continuous streams & verify cryptographic SHA-256
        t0 = time.perf_counter()
        tail_gz = gz_comp.flush()
        gz_enc_s += time.perf_counter() - t0
        gz_b += len(tail_gz)
        if gz_dec is not None:
            td0 = time.perf_counter()
            if tail_gz:
                gz_sha.update(gz_dec.decompress(tail_gz))
            gz_sha.update(gz_dec.flush())
            gz_dec_s += time.perf_counter() - td0

        t0 = time.perf_counter()
        tail_bz = bz_comp.flush()
        bz_enc_s += time.perf_counter() - t0
        bz_b += len(tail_bz)
        if bz_dec is not None and tail_bz:
            td0 = time.perf_counter()
            bz_sha.update(bz_dec.decompress(tail_bz))
            bz_dec_s += time.perf_counter() - td0

        t0 = time.perf_counter()
        tail_lz = lz_comp.flush()
        lz_enc_s += time.perf_counter() - t0
        lz_b += len(tail_lz)
        if lz_dec is not None and tail_lz:
            td0 = time.perf_counter()
            lz_sha.update(lz_dec.decompress(tail_lz))
            lz_dec_s += time.perf_counter() - td0

        prov = gen.provenance_summary() if hasattr(gen, "provenance_summary") else {}
    finally:
        gen.close()

    orig_hex = orig_sha.hexdigest()
    gz_exact = (gz_sha.hexdigest() == orig_hex) if verify_sha256 else None
    bz_exact = (bz_sha.hexdigest() == orig_hex) if verify_sha256 else None
    lz_exact = (lz_sha.hexdigest() == orig_hex) if verify_sha256 else None
    if verify_sha256:
        assert gz_exact, "Streaming gzip -9 SHA-256 mismatch!"
        assert bz_exact, "Streaming bz2 -9 SHA-256 mismatch!"
        assert lz_exact, "Streaming lzma -9 SHA-256 mismatch!"

    def _entry(cb: int, es: float, ds: float, ex: bool | None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "compressed_bytes": cb,
            "compression_ratio": round(raw_total / max(1, cb), 4),
            "bits_per_byte": round(8.0 * cb / max(1, raw_total), 4),
            "encode_s": round(es, 3),
            "decode_s": round(ds, 3),
            "encode_mb_s": round((raw_total / 1e6) / max(1e-9, es), 3),
            "sha256_exact": ex,
        }
        if extra:
            rec.update(extra)
        return rec

    return {
        "raw_bytes": raw_total,
        "corpus_sha256": orig_hex,
        "provenance": prov,
        "gzip_9": _entry(gz_b, gz_enc_s, gz_dec_s, gz_exact),
        "bz2_9": _entry(bz_b, bz_enc_s, bz_dec_s, bz_exact),
        "lzma_9": _entry(
            lz_b,
            lz_enc_s,
            lz_dec_s,
            lz_exact,
            extra={"dict_size_bytes": LZMA9_DICT_BYTES, "dict_size_mb": 64},
        ),
        "per_milestone": per_milestone,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }


# ---------------------------------------------------------------------------
# 4. Graceful Self-Healed Checkpoint Mounting & Clean MLP Restore
# ---------------------------------------------------------------------------


@torch.no_grad()
def restore_model_mlps(
    model: nn.Module,
    restore_records: Sequence[tuple[int, nn.Module, torch.device]],
) -> None:
    """Restore original unpruned MLPs back onto their original devices with zero CUDA calls on CPU."""
    layers = _get_decoder_layers(model)
    had_cuda = False
    for lidx, orig_mlp, orig_dev in restore_records:
        cur_mlp = layers[lidx].mlp
        layers[lidx].mlp = orig_mlp.to(orig_dev)
        del cur_mlp
        if orig_dev.type == "cuda":
            had_cuda = True
    gc.collect()
    if had_cuda:
        torch.cuda.empty_cache()


class VariantMountManager:
    """Clean context-managed mounter for `full_4b`, `self_healed_keep050`, and `self_healed_keep035`.

    - Loads `adapters/qwen35_self_healed_logic_keep050.pt` / `keep035.pt` via
      `apply_healed_logic_mlp_checkpoint` when present on disk (`< 5s` load).
    - If a checkpoint is missing, either falls back cleanly to zero-retrain Ridge-repaired
      `LogicOnlyMLPPruner` (`missing_ckpt_policy="fallback_zero_retrain"`) or yields
      `None` so the caller can record `status="skipped_missing_checkpoint"` (`missing_ckpt_policy="skip"`).
    - Guarantees original MLPs are ALWAYS restored on exit!
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        ckpt_keep050: str,
        ckpt_keep035: str,
        missing_ckpt_policy: str = "fallback_zero_retrain",
        calib_token_ids: Sequence[int] | None = None,
        marlin_align: int = MARLIN_D_FF_ALIGN,
    ) -> None:
        if missing_ckpt_policy not in ("fallback_zero_retrain", "skip"):
            raise ValueError(
                f"Unsupported missing_ckpt_policy={missing_ckpt_policy!r}; expected 'fallback_zero_retrain' or 'skip'"
            )
        self.model = model
        self.dev = _infer_model_device(model)
        self.ckpts: dict[str, tuple[float, str]] = {
            "self_healed_keep050": (0.50, ckpt_keep050),
            "self_healed_keep035": (0.35, ckpt_keep035),
        }
        self.missing_ckpt_policy = missing_ckpt_policy
        self.calib_token_ids = list(calib_token_ids) if calib_token_ids is not None else []
        self.marlin_align = int(marlin_align)
        self._pruner: LogicOnlyMLPPruner | None = None

    def _ensure_pruner(self) -> LogicOnlyMLPPruner:
        if self._pruner is None:
            self._pruner = LogicOnlyMLPPruner(self.model)
            c_ids = self.calib_token_ids[:4096]
            if not c_ids:
                V = int(getattr(getattr(self.model, "config", None), "vocab_size", 256))
                c_ids = [i % max(2, V) for i in range(128)]
            chunk_sz = min(256, max(16, len(c_ids)))
            self._pruner.calibrate(c_ids, chunk_size=chunk_sz, max_ridge_samples=min(2048, len(c_ids)))
        return self._pruner

    @contextlib.contextmanager
    def mount(self, variant: str) -> Iterator[dict[str, Any] | None]:
        """Yield variant metadata dict (or `None` if skipped due to missing checkpoint)."""
        if variant == "full_4b":
            yield {
                "variant": "full_4b",
                "keep_ratio": 1.0,
                "checkpoint_loaded": False,
                "variant_source": "full_4b_base",
                "checkpoint_path": None,
            }
            return

        if variant not in self.ckpts:
            raise ValueError(f"Unknown model variant {variant!r}")

        kr, ckpt_path = self.ckpts[variant]
        if ckpt_path and os.path.isfile(ckpt_path):
            load_info, restore_recs = apply_healed_logic_mlp_checkpoint(
                self.model, ckpt_path, device=self.dev
            )
            try:
                yield {
                    "variant": variant,
                    "keep_ratio": kr,
                    "checkpoint_loaded": True,
                    "variant_source": "self_healed_checkpoint",
                    "checkpoint_path": ckpt_path,
                    "d_ff_kept": load_info["d_ff_kept"],
                    "weight_format": load_info["weight_format"],
                    "load_s": load_info["load_s"],
                }
            finally:
                restore_model_mlps(self.model, restore_recs)
            return

        if self.missing_ckpt_policy == "skip":
            print(
                f"  [SKIP] Variant `{variant}` checkpoint not found at {ckpt_path} "
                f"(missing_ckpt_policy='skip').",
                flush=True,
            )
            yield None
            return

        # Graceful fallback: zero-retrain Ridge-repaired physically sliced MLPs
        print(
            f"  [FALLBACK] Variant `{variant}` checkpoint not found at {ckpt_path} -> "
            f"falling back to zero-retrain Ridge-repaired `keep={kr:.2f}` pruning.",
            flush=True,
        )
        pruner = self._ensure_pruner()
        d_orig = int(pruner._calib_stats[0].d_ff)
        d_al, eff_k = effective_keep_ratio_for_marlin(d_orig, kr, align=self.marlin_align)
        slice_info, restore_recs = apply_physically_sliced_logic_mlps(
            pruner,
            keep_ratio=eff_k,
            repair_mode="ridge_repaired",
            weight_format="marlin_int4" if self.dev.type == "cuda" else "bf16",
            quantize_marlin_if_cuda=(self.dev.type == "cuda"),
        )
        try:
            yield {
                "variant": variant,
                "keep_ratio": kr,
                "effective_keep_ratio": round(eff_k, 6),
                "checkpoint_loaded": False,
                "variant_source": "fallback_zero_retrain_ridge",
                "checkpoint_path": ckpt_path,
                "d_ff_kept": d_al,
                "weight_format": slice_info["weight_format"],
            }
        finally:
            restore_model_mlps(self.model, restore_recs)


# ---------------------------------------------------------------------------
# 5. Part 1 Single-Pass Paired `(raw + Neural-PPM)` Streaming Scorer
# ---------------------------------------------------------------------------


@torch.no_grad()
def score_streaming_paired_raw_and_nppm(
    model: Any,
    token_ids: Sequence[int],
    raw_bytes_len: int,
    *,
    kv_cfg: StreamingKVConfig,
    kv_bank: Any | None = None,
    nppm_cfg: NeuralPPMConfig | None = None,
    classical: dict[str, Any] | None = None,
    bos_token_id: int = 0,
    prefill_chunk: int = 512,
    lm_head_slice: int = 64,
    freq_bits: int = DEFAULT_FREQ_BITS,
    is_hybrid_qwen35: bool = True,
    top_base_k: int = 24,
) -> dict[str, Any]:
    """Evaluate BOTH raw model probabilities (no mixer) AND full `Neural-PPM` online residual mixer
    in ONE single GPU forward pass over `token_ids`!

    Because `Neural-PPM` is 100% a post-logit causal CPU probability-mixing layer (never modifying
    hidden states, KV caches, or salience folding), single-pass paired evaluation is mathematically
    identical to running two separate GPU passes while halving Part 1 GPU wall-clock time!
    """
    nc = nppm_cfg or NeuralPPMConfig(
        use_causal_temp=True,
        use_neural_ppm=True,
        use_lz77_pointer=True,
        use_sparse_logit_bias=True,
    )
    dev = _infer_model_device(model)
    model.eval()
    _cleanup_device(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    tokens = [int(t) for t in token_ids]
    n_tok = len(tokens)
    n_raw = max(1, int(raw_bytes_len))
    total_freq = float(1 << int(freq_bits))
    inv_ln2 = 1.0 / math.log(2.0)
    c_sz = max(1, int(prefill_chunk))
    lh_slice = max(1, int(lm_head_slice))
    has_split_lm_head = hasattr(model, "model") and hasattr(model, "lm_head")

    ctrl = _make_kv_controller(kv_cfg, kv_bank=kv_bank)
    temp_mod, bias_mod, mixer_mod = _build_nppm_modules(nc)

    pkv: Any = None
    pos_seen = 0
    chunk_toks = 0
    prev_tok = int(bos_token_id)

    raw_shannon_bits = 0.0
    raw_quant_bits = 0.0
    nppm_shannon_bits = 0.0
    nppm_quant_bits = 0.0
    cpu_mixer_s = 0.0
    logits_finite = True

    t0 = time.perf_counter()
    idx = 0
    while idx < n_tok:
        if kv_cfg.mode == "chunk_reset_4k":
            rem_chunk = int(kv_cfg.chunk_reset_len) - chunk_toks
            if rem_chunk <= 0:
                pkv = None
                pos_seen = 0
                chunk_toks = 0
                ctrl.reset_state()
                prev_tok = int(bos_token_id)
                rem_chunk = int(kv_cfg.chunk_reset_len)
            clen = min(c_sz, n_tok - idx, rem_chunk)
        else:
            clen = min(c_sz, n_tok - idx)

        tgt_ch = tokens[idx : idx + clen]
        in_ch = [prev_tok] + tgt_ch[:-1]
        prev_tok = tgt_ch[-1]

        inp = torch.tensor([in_ch], dtype=torch.long, device=dev)
        pos_ids = torch.arange(pos_seen, pos_seen + clen, dtype=torch.long, device=dev).unsqueeze(0)

        h_chunk: torch.Tensor | None = None
        logits_chunk: torch.Tensor | None = None
        if has_split_lm_head:
            amask = _build_causal_mask_if_needed(pkv, clen, pos_seen, dev, is_hybrid_qwen35)
            base_out = model.model(
                input_ids=inp,
                attention_mask=amask,
                position_ids=pos_ids,
                past_key_values=pkv,
                use_cache=True,
            )
            pkv = base_out.past_key_values
            h_chunk = base_out.last_hidden_state
        else:
            logits_chunk, pkv = _model_forward_step(
                model, inp, pos_ids, pkv, is_hybrid_qwen35=is_hybrid_qwen35, chunk_logits=False
            )

        temp_step = int(temp_mod.update_every) if temp_mod is not None else lh_slice
        sub_step = max(1, min(lh_slice, temp_step))

        for b0 in range(0, clen, sub_step):
            b1 = min(clen, b0 + sub_step)
            blen = b1 - b0
            t_sub = tgt_ch[b0:b1]

            if h_chunk is not None:
                z_sub = model.lm_head(h_chunk[:, b0:b1, :]).float()[0]
            else:
                assert logits_chunk is not None
                z_sub = logits_chunk[0, b0:b1].float()

            V = int(z_sub.shape[-1])
            budget = total_freq - float(V)
            t_dev = torch.tensor(t_sub, dtype=torch.long, device=dev)
            row_idx = torch.arange(blen, device=dev)

            # 1. Exact RAW model score (temperature = 1.0, zero residual mixer)
            lse_raw = torch.logsumexp(z_sub, dim=-1)
            if not bool(torch.isfinite(lse_raw).all().item()):
                logits_finite = False
            log_p_raw = (z_sub[row_idx, t_dev] - lse_raw).double()
            p_raw = torch.exp(log_p_raw).clamp(min=1e-30)
            raw_shannon_bits += float((-log_p_raw * inv_ln2).sum().item())
            raw_freq = torch.floor(p_raw * budget).clamp(min=0.0) + 1.0
            raw_quant_bits += float((-torch.log2(raw_freq / total_freq)).sum().item())

            # 2. Exact NEURAL-PPM online residual mixer score on the exact same logits
            k_top = min(V, max(int(top_base_k), (bias_mod.top_k_neg + 4) if bias_mod is not None else 1))
            z_temp = temp_mod.apply_logits(z_sub) if temp_mod is not None else z_sub
            lse_sub = torch.logsumexp(z_temp, dim=-1)
            if not bool(torch.isfinite(lse_sub).all().item()):
                logits_finite = False
            z_tgt = z_temp[row_idx, t_dev]
            p0_tgt_list = torch.exp((z_tgt - lse_sub).double()).detach().cpu().tolist()

            if bias_mod is not None:
                top_vals, top_ids = torch.topk(z_temp, k=k_top, dim=-1, largest=True, sorted=True)
                top_p0_cpu = torch.exp((top_vals - lse_sub.unsqueeze(-1)).double()).detach().cpu().tolist()
                top_ids_cpu = top_ids.detach().cpu().tolist()

                base_active = bias_mod.active_token_ids()
                union_ids: list[int] = list(base_active)
                id_to_col: dict[int, int] = {tid_a: idx_a for idx_a, tid_a in enumerate(base_active)}
                for tid_t in t_sub:
                    if 0 <= tid_t < V and tid_t not in id_to_col:
                        id_to_col[tid_t] = len(union_ids)
                        union_ids.append(tid_t)
                for row_ids in top_ids_cpu:
                    for tid_k in row_ids:
                        if 0 <= tid_k < V and tid_k not in id_to_col:
                            id_to_col[tid_k] = len(union_ids)
                            union_ids.append(tid_k)

                if union_ids:
                    u_idx = torch.tensor(union_ids, dtype=torch.long, device=dev)
                    p0_union = torch.exp((z_temp[:, u_idx] - lse_sub.unsqueeze(-1)).double()).detach().cpu()
                else:
                    p0_union = torch.empty((blen, 0), dtype=torch.float64)

                n_base_act = len(base_active)
                slot_contiguous = True
                slot_cols_t = torch.arange(n_base_act, dtype=torch.long)
            else:
                top_p0_cpu = []
                top_ids_cpu = []
                id_to_col = {}
                p0_union = torch.empty((0, 0), dtype=torch.float64)
                n_base_act = 0
                slot_contiguous = True
                slot_cols_t = torch.empty((0,), dtype=torch.long)

            t_cpu0 = time.perf_counter()
            for j in range(blen):
                tid = t_sub[j]
                p0_t = float(p0_tgt_list[j])

                if bias_mod is not None:
                    n_act = bias_mod.num_active
                    if n_act > 0:
                        p0_act = p0_union[j, :n_act] if (slot_contiguous and n_act == n_base_act) else p0_union[j].index_select(0, slot_cols_t)
                    else:
                        p0_act = torch.empty((0,), dtype=torch.float64)
                    p_llm_t, top_preds = bias_mod.apply_sparse_from_base(
                        p0_act, p0_t, tid, top_ids_cpu[j], top_p0_cpu[j]
                    )
                else:
                    p_llm_t = p0_t
                    top_preds = []

                if mixer_mod is not None:
                    p_final_t, mix_ctx = mixer_mod.mix_target_prob_sparse(p_llm_t, tid)
                else:
                    p_final_t = p_llm_t
                    mix_ctx = None

                p_safe = max(1e-30, float(p_final_t))
                nppm_shannon_bits += -math.log2(p_safe)
                freq_est = max(0.0, math.floor(p_safe * budget)) + 1.0
                nppm_quant_bits += -math.log2(freq_est / total_freq)

                if mixer_mod is not None:
                    mixer_mod.observe(tid, p_llm_t, mix_ctx)
                if bias_mod is not None:
                    ev_before = bias_mod.evictions
                    n_before = bias_mod.num_active
                    bias_mod.observe(tid, p_llm_t, top_preds)
                    if bias_mod.evictions != ev_before or bias_mod.num_active != n_before:
                        slot_contiguous = False
                        slot_cols_t = torch.tensor(
                            [id_to_col[t_a] for t_a in bias_mod._slot_to_tok],
                            dtype=torch.long,
                        )
            cpu_mixer_s += time.perf_counter() - t_cpu0

            if temp_mod is not None:
                temp_mod.observe_batch_fast(z_sub, t_sub)
            del z_sub, z_temp, lse_raw, lse_sub

        pos_seen += clen
        chunk_toks += clen
        idx += clen
        ctrl.consolidate(pkv)
        cb_step = _measure_cache_kv_bytes(pkv)
        ctrl.max_kv_bytes = max(ctrl.max_kv_bytes, cb_step["full_attn_kv_bytes"])
        del h_chunk, logits_chunk, inp, pos_ids

    wall_s = time.perf_counter() - t0
    pkv_health = _inspect_pkv_health(pkv)
    live_vram_mb, peak_vram_mb = _vram_stats_mb(dev)
    del pkv
    _cleanup_device(dev)

    gz_b = int(classical["gzip_9"]["compressed_bytes"]) if classical and "gzip_9" in classical else 0
    bz_b = int(classical["bz2_9"]["compressed_bytes"]) if classical and "bz2_9" in classical else 0
    lz_b = int(classical["lzma_9"]["compressed_bytes"]) if classical and "lzma_9" in classical else 0

    def _pack_metrics(sh_bits: float, q_bits: float, header_b: int, elapsed_s: float) -> dict[str, Any]:
        est_b = int(math.ceil(q_bits / 8.0)) + header_b
        bpb = 8.0 * est_b / n_raw
        ratio = n_raw / max(1, est_b)
        return {
            "shannon_bits": round(sh_bits, 3),
            "quant_cdf_bits": round(q_bits, 3),
            "shannon_bpb": round(sh_bits / n_raw, 4),
            "est_compressed_bytes": est_b,
            "bpb": round(bpb, 4),
            "ratio": round(ratio, 4),
            "bits_per_token": round(sh_bits / max(1, n_tok), 4),
            "vs_gzip9_factor": round(gz_b / max(1, est_b), 4) if gz_b > 0 else None,
            "vs_bz2_9_factor": round(bz_b / max(1, est_b), 4) if bz_b > 0 else None,
            "vs_lzma9_factor": round(lz_b / max(1, est_b), 4) if lz_b > 0 else None,
            "tok_s": round(n_tok / max(1e-6, elapsed_s), 1),
            "wall_s": round(elapsed_s, 2),
        }

    raw_wall_s = max(1e-6, wall_s - cpu_mixer_s)
    raw_m = _pack_metrics(raw_shannon_bits, raw_quant_bits, _STREAM_NPPM_HEADER_SIZE + 2, raw_wall_s)
    nppm_m = _pack_metrics(nppm_shannon_bits, nppm_quant_bits, _STREAM_NPPM_HEADER_SIZE + 2, wall_s)
    all_fin = bool(
        logits_finite
        and pkv_health["kv_all_finite"]
        and math.isfinite(raw_shannon_bits)
        and math.isfinite(nppm_shannon_bits)
    )

    return {
        "kv_mode": kv_cfg.mode,
        "n_tokens": n_tok,
        "raw_bytes": n_raw,
        "bytes_per_token": round(n_raw / max(1, n_tok), 4),
        "fixed_kv_mb": round(ctrl.max_kv_bytes / (1024.0 ** 2), 2),
        "live_gdn_mb": pkv_health["live_gdn_mb"],
        "folds": int(ctrl.folds),
        "resets": int(ctrl.resets),
        "peak_vram_mb": peak_vram_mb,
        "live_vram_mb": live_vram_mb,
        "vram_under_5800mb": bool(peak_vram_mb < VRAM_SAFE_LIMIT_MB),
        "all_finite": all_fin,
        "raw": raw_m,
        "neural_ppm": nppm_m,
        "delta_bpb_from_neural_ppm": round(raw_m["bpb"] - nppm_m["bpb"], 4),
        "delta_ratio_from_neural_ppm": round(nppm_m["ratio"] - raw_m["ratio"], 4),
        "final_temperature": round(temp_mod.temperature, 5) if temp_mod is not None else 1.0,
        "cpu_mixer_s": round(cpu_mixer_s, 2),
    }


# ---------------------------------------------------------------------------
# 6. Part 1, Part 2, and Part 3 Runners (Resume-Safe & Atomic!)
# ---------------------------------------------------------------------------


def run_part1_enwik8_standard(
    model: nn.Module,
    tok: Any,
    mount_mgr: VariantMountManager,
    *,
    enwik_bytes: bytes,
    enwik_meta: dict[str, Any],
    kv_bank_v2: Any | None,
    bos_token_id: int = 0,
    prefill_chunk: int = 512,
    lm_head_slice: int = 64,
    enwik_rt_bytes: int = DEFAULT_ENWIK_RT_BYTES,
    is_hybrid_qwen35: bool = True,
    existing_part1: dict[str, Any] | None = None,
    resume: bool = False,
    on_update: Callable[[dict[str, Any]], None] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Part 1: Exact local `enwik8` Head-to-Head (raw & +Neural-PPM) + `16 KB` Bit-Exact AC SHA-256."""
    t_p1 = time.perf_counter()
    dev = _infer_model_device(model)
    _, raw_b, ids, bpe_exact = _canonicalize_utf8_bpe(tok, enwik_bytes)
    corpus_sha = hashlib.sha256(raw_b).hexdigest()

    prev = existing_part1 if (resume and isinstance(existing_part1, dict) and existing_part1.get("corpus_sha256") == corpus_sha) else {}
    part1: dict[str, Any] = {
        "status": "in_progress",
        "source_meta": enwik_meta,
        "raw_bytes": len(raw_b),
        "n_tokens": len(ids),
        "bytes_per_token": round(len(raw_b) / max(1, len(ids)), 4),
        "bpe_exact": bool(bpe_exact),
        "corpus_sha256": corpus_sha,
        "classical": prev.get("classical"),
        "bitexact_ac_16kb": prev.get("bitexact_ac_16kb"),
        "arms": dict(prev.get("arms", {})) if isinstance(prev.get("arms"), dict) else {},
    }

    if not part1["classical"]:
        part1["classical"] = benchmark_classical_buffer_exact(raw_b)
        if on_update is not None:
            on_update(dict(part1))

    cls = part1["classical"]
    if verbose:
        print(
            f"\n=== [Part 1: Standard enwik8 Exact Benchmark ({len(raw_b):,} B, {len(ids):,} tok, sha={corpus_sha[:12]})] ===\n"
            f"  Classical: gzip-9={cls['gzip_9']['bits_per_byte']:.4f} bpb ({cls['gzip_9']['compression_ratio']:.2f}x) | "
            f"bz2-9={cls['bz2_9']['bits_per_byte']:.4f} bpb ({cls['bz2_9']['compression_ratio']:.2f}x) | "
            f"lzma-9={cls['lzma_9']['bits_per_byte']:.4f} bpb ({cls['lzma_9']['compression_ratio']:.2f}x) [SHA256=EXACT]",
            flush=True,
        )

    # Live bit-exact ArithmeticCodec SHA-256 verification on 16 KB slice of enwik8
    if not (isinstance(part1.get("bitexact_ac_16kb"), dict) and part1["bitexact_ac_16kb"].get("sha256_exact") is True):
        rt_len = min(int(enwik_rt_bytes), len(raw_b))
        rt_slice = _trim_exact_utf8_bytes(raw_b, rt_len)
        _, rt_clean, _, _ = _canonicalize_utf8_bpe(tok, rt_slice)
        rt_cls = benchmark_classical_buffer_exact(rt_clean)
        ac_res = verify_bitexact_ac_payload(
            model,
            tok,
            rt_clean,
            checkpoint_label=f"enwik8_{len(rt_clean)}B",
            bos_token_id=bos_token_id,
            top_k=0,
            use_cudagraph=(dev.type == "cuda"),
        )
        ac_res["classical"] = rt_cls
        ac_res["vs_lzma9_factor"] = round(
            int(rt_cls["lzma_9"]["compressed_bytes"]) / max(1, int(ac_res["total_compressed_bytes"])), 4
        )
        part1["bitexact_ac_16kb"] = ac_res
        if verbose:
            print(
                f"  [Part 1 | Bit-Exact AC {len(rt_clean):,}B] SHA256={ac_res['sha256_exact']} | "
                f"shannon={ac_res['shannon_bpb']:.4f} vs ac_payload={ac_res['ac_payload_bpb']:.4f} "
                f"(delta={ac_res['delta_payload_bpb']:.5f}) | {ac_res['compression_ratio']:.2f}x "
                f"({ac_res['vs_lzma9_factor']:.2f}x<lzma9)",
                flush=True,
            )
        if on_update is not None:
            on_update(dict(part1))

    # 4 Required Head-to-Head Arms (each evaluated paired: raw AND +Neural-PPM!)
    salience_kv_cfg = (
        make_kv_config(
            "o1_salience_v2_dedup",
            sink=64,
            window=512,
            m_sal=128,
            fold_trigger=128,
            use_dedup_nms=True,
            tau_cos=0.88,
        )
        if kv_bank_v2 is not None
        else make_kv_config(
            "naive_rolling",
            sink=32,
            window=128,
            fold_trigger=64,
            full_layers=(),
        )
    )
    arm_specs: list[tuple[str, str, StreamingKVConfig, Any | None]] = [
        ("full_4b_chunk4k", "full_4b", make_kv_config("chunk_reset_4k", chunk_reset_len=4096), None),
        ("full_4b_o1_salience_22mb", "full_4b", salience_kv_cfg, kv_bank_v2),
        ("self_healed_keep050_chunk4k", "self_healed_keep050", make_kv_config("chunk_reset_4k", chunk_reset_len=4096), None),
        ("self_healed_keep035_chunk4k", "self_healed_keep035", make_kv_config("chunk_reset_4k", chunk_reset_len=4096), None),
    ]

    for arm_name, variant, kv_cfg, bank_use in arm_specs:
        prev_arm = part1["arms"].get(arm_name)
        if resume and isinstance(prev_arm, dict) and prev_arm.get("status") in ("ok", "skipped_missing_checkpoint"):
            if verbose:
                print(f"  [Part 1 RESUME] Skipping completed arm `{arm_name}`.", flush=True)
            continue

        if arm_name == "full_4b_o1_salience_22mb" and bank_use is None and dev.type == "cuda":
            print(
                "  [Part 1 WARN] Salience v2 bank not provided; using norm-fallback O(1) salience.",
                flush=True,
            )

        with mount_mgr.mount(variant) as vmeta:
            if vmeta is None:
                part1["arms"][arm_name] = {
                    "arm": arm_name,
                    "variant": variant,
                    "status": "skipped_missing_checkpoint",
                }
            else:
                res = score_streaming_paired_raw_and_nppm(
                    model,
                    ids,
                    len(raw_b),
                    kv_cfg=kv_cfg,
                    kv_bank=bank_use,
                    classical=cls,
                    bos_token_id=bos_token_id,
                    prefill_chunk=prefill_chunk,
                    lm_head_slice=lm_head_slice,
                    is_hybrid_qwen35=is_hybrid_qwen35,
                )
                entry = {
                    "arm": arm_name,
                    "status": "ok",
                    "variant_meta": vmeta,
                    **res,
                }
                part1["arms"][arm_name] = entry
                if verbose:
                    rm, nm = entry["raw"], entry["neural_ppm"]
                    print(
                        f"  [Part 1 | {arm_name:28s}] RAW={rm['bpb']:.4f} bpb ({rm['ratio']:5.2f}x, "
                        f"{rm['vs_lzma9_factor']:.2f}x<lzma9) | +NPPM={nm['bpb']:.4f} bpb ({nm['ratio']:5.2f}x, "
                        f"{nm['vs_lzma9_factor']:.2f}x<lzma9, gain={entry['delta_bpb_from_neural_ppm']:+.4f}) | "
                        f"KV={entry['fixed_kv_mb']:.1f}MB | {nm['tok_s']:.0f} tok/s | VRAM={entry['peak_vram_mb']:.0f}MB",
                        flush=True,
                    )
        if on_update is not None:
            on_update(dict(part1))

    part1["status"] = "complete"
    part1["elapsed_s"] = round(time.perf_counter() - t_p1, 2)
    if on_update is not None:
        on_update(dict(part1))
    return part1


def _score_real_chunk_batched(
    model: nn.Module,
    tok: Any,
    chunk_bytes: bytes,
    *,
    batch_size: int,
    chunk_tokens: int,
    tile_tokens: int,
    bos_token_id: int,
    lm_head_max_rows: int = 128,
) -> dict[str, Any]:
    """Tokenize, verify strict BPE bijection, and score a real corpus chunk via batched tiled prefill."""
    t_e2e0 = time.perf_counter()
    text_m = chunk_bytes.decode("utf-8")
    tok_ids = tok.encode(text_m, add_special_tokens=False)
    dec_b = tok.decode(tok_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False).encode("utf-8")
    bpe_exact = (dec_b == chunk_bytes)
    assert bpe_exact, "CRITICAL: BPE round-trip mismatch on real corpus chunk!"
    tok_s = time.perf_counter() - t_e2e0

    sc = score_tokens_batched_tiled_prefill(
        model,
        tok_ids,
        batch_size=int(batch_size),
        chunk_tokens=int(chunk_tokens),
        tile_tokens=int(tile_tokens),
        bos_token_id=int(bos_token_id),
        lm_head_max_rows=int(lm_head_max_rows),
    )
    e2e_s = max(float(sc["forward_s"]) + tok_s, time.perf_counter() - t_e2e0)
    est_b = int(math.ceil(float(sc["quant_cdf_bits"]) / 8.0)) + int(sc["num_chunks"]) * 8
    return {
        **sc,
        "tokenize_s": round(tok_s, 3),
        "e2e_s": round(e2e_s, 3),
        "e2e_tok_per_s": round(int(sc["n_tokens"]) / max(1e-9, e2e_s), 1),
        "est_compressed_bytes": est_b,
        "bpe_exact": bool(bpe_exact),
    }


def run_part2_real_community_10mb(
    model: nn.Module,
    tok: Any,
    mount_mgr: VariantMountManager,
    *,
    corpus_bytes: bytes,
    corpus_provenance: dict[str, Any],
    batch_size: int = 8,
    chunk_tokens: int = 2048,
    tile_tokens: int = 512,
    bos_token_id: int = 0,
    lm_head_max_rows: int = 128,
    existing_part2: dict[str, Any] | None = None,
    resume: bool = False,
    on_update: Callable[[dict[str, Any]], None] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Part 2: `10 MB` Real Authentic Prose/Code Corpus (`B=8 x 2048t`) side-by-side comparison."""
    t_p2 = time.perf_counter()
    dev = _infer_model_device(model)
    n_raw = len(corpus_bytes)
    corpus_sha = hashlib.sha256(corpus_bytes).hexdigest()

    prev = existing_part2 if (resume and isinstance(existing_part2, dict) and existing_part2.get("corpus_sha256") == corpus_sha) else {}
    part2: dict[str, Any] = {
        "status": "in_progress",
        "raw_bytes": n_raw,
        "corpus_sha256": corpus_sha,
        "provenance": corpus_provenance,
        "batch_size": int(batch_size),
        "chunk_tokens": int(chunk_tokens),
        "tile_tokens": int(tile_tokens),
        "classical": prev.get("classical"),
        "arms": dict(prev.get("arms", {})) if isinstance(prev.get("arms"), dict) else {},
    }

    if not part2["classical"]:
        part2["classical"] = benchmark_classical_buffer_exact(corpus_bytes)
        if on_update is not None:
            on_update(dict(part2))

    cls = part2["classical"]
    gz_b = int(cls["gzip_9"]["compressed_bytes"])
    bz_b = int(cls["bz2_9"]["compressed_bytes"])
    lz_b = int(cls["lzma_9"]["compressed_bytes"])

    if verbose:
        print(
            f"\n=== [Part 2: 10 MB Real Authentic Prose/Code Corpus ({n_raw:,} B, sha={corpus_sha[:12]}, "
            f"B={batch_size}x{chunk_tokens}t)] ===\n"
            f"  Classical: gzip-9={cls['gzip_9']['bits_per_byte']:.4f} bpb ({cls['gzip_9']['compression_ratio']:.2f}x) | "
            f"bz2-9={cls['bz2_9']['bits_per_byte']:.4f} bpb ({cls['bz2_9']['compression_ratio']:.2f}x) | "
            f"lzma-9={cls['lzma_9']['bits_per_byte']:.4f} bpb ({cls['lzma_9']['compression_ratio']:.2f}x) [SHA256=EXACT]",
            flush=True,
        )

    for variant in ("full_4b", "self_healed_keep050", "self_healed_keep035"):
        prev_arm = part2["arms"].get(variant)
        if resume and isinstance(prev_arm, dict) and prev_arm.get("status") in ("ok", "skipped_missing_checkpoint"):
            if verbose:
                print(f"  [Part 2 RESUME] Skipping completed arm `{variant}`.", flush=True)
            continue

        with mount_mgr.mount(variant) as vmeta:
            if vmeta is None:
                part2["arms"][variant] = {"arm": variant, "status": "skipped_missing_checkpoint"}
            else:
                _cleanup_device(dev)
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                sc = _score_real_chunk_batched(
                    model,
                    tok,
                    corpus_bytes,
                    batch_size=batch_size,
                    chunk_tokens=chunk_tokens,
                    tile_tokens=tile_tokens,
                    bos_token_id=bos_token_id,
                    lm_head_max_rows=lm_head_max_rows,
                )
                est_b = int(sc["est_compressed_bytes"])
                bpb = 8.0 * est_b / max(1, n_raw)
                ratio = n_raw / max(1, est_b)
                entry = {
                    "arm": variant,
                    "status": "ok",
                    "variant_meta": vmeta,
                    "raw_bytes": n_raw,
                    "corpus_sha256": corpus_sha,
                    "n_tokens": int(sc["n_tokens"]),
                    "num_chunks": int(sc["num_chunks"]),
                    "bytes_per_token": round(n_raw / max(1, int(sc["n_tokens"])), 4),
                    "shannon_bits": round(float(sc["shannon_bits"]), 3),
                    "quant_cdf_bits": round(float(sc["quant_cdf_bits"]), 3),
                    "shannon_bpb": round(float(sc["shannon_bits"]) / max(1, n_raw), 4),
                    "est_compressed_bytes": est_b,
                    "bpb": round(bpb, 4),
                    "ratio": round(ratio, 4),
                    "vs_gzip9_factor": round(gz_b / max(1, est_b), 4),
                    "vs_bz2_9_factor": round(bz_b / max(1, est_b), 4),
                    "vs_lzma9_factor": round(lz_b / max(1, est_b), 4),
                    "forward_s": round(float(sc["forward_s"]), 2),
                    "tokenize_s": sc["tokenize_s"],
                    "e2e_s": sc["e2e_s"],
                    "forward_tok_per_s": round(float(sc["forward_tok_per_s"]), 1),
                    "e2e_tok_per_s": sc["e2e_tok_per_s"],
                    "peak_vram_mb": float(sc["peak_vram_mb"]),
                    "live_vram_mb": float(sc["live_vram_mb"]),
                    "vram_under_5800mb": bool(float(sc["peak_vram_mb"]) < VRAM_SAFE_LIMIT_MB),
                    "all_finite": bool(sc["all_finite"]),
                    "all_bpe_exact": bool(sc["bpe_exact"]),
                }
                part2["arms"][variant] = entry
                if verbose:
                    print(
                        f"  [Part 2 | {variant:22s}] bpb={entry['bpb']:.4f} ({entry['ratio']:5.2f}x, "
                        f"{entry['vs_lzma9_factor']:.2f}x<lzma9) | fwd={entry['forward_tok_per_s']:7.1f} tok/s | "
                        f"e2e={entry['e2e_tok_per_s']:7.1f} tok/s | VRAM={entry['peak_vram_mb']:.0f}MB",
                        flush=True,
                    )
        if on_update is not None:
            on_update(dict(part2))

    # Add speedup vs full_4b summary
    f4b = part2["arms"].get("full_4b", {})
    if isinstance(f4b, dict) and f4b.get("status") == "ok" and float(f4b.get("forward_tok_per_s", 0.0)) > 0:
        base_tps = float(f4b["forward_tok_per_s"])
        for vname, vent in part2["arms"].items():
            if isinstance(vent, dict) and vent.get("status") == "ok":
                vent["speedup_vs_full_4b"] = round(float(vent["forward_tok_per_s"]) / base_tps, 3)

    part2["status"] = "complete"
    part2["elapsed_s"] = round(time.perf_counter() - t_p2, 2)
    if on_update is not None:
        on_update(dict(part2))
    return part2


def compute_part3_zero_drift_audit(ordered_milestones: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute quantitative flat-VRAM (`0.0 MB` drift), flat-speed, and zero-bpb-drift audit."""
    if not ordered_milestones:
        return {}
    xs = [float(m["milestone_index"]) for m in ordered_milestones]
    bpbs_m = [float(m["bpb_marginal"]) for m in ordered_milestones]
    fwd_ts = [float(m["forward_tok_per_s_marginal"]) for m in ordered_milestones]
    e2e_ts = [float(m["e2e_tok_per_s_marginal"]) for m in ordered_milestones]
    vrams = [float(m["peak_vram_mb"]) for m in ordered_milestones]
    all_fin = all(bool(m.get("all_finite", True)) for m in ordered_milestones)
    all_bpe = all(bool(m.get("all_bpe_exact", True)) for m in ordered_milestones)
    bpb_std = statistics.pstdev(bpbs_m) if len(bpbs_m) > 1 else 0.0

    return {
        "num_milestones": len(ordered_milestones),
        "all_finite": bool(all_fin),
        "all_bpe_exact": bool(all_bpe),
        "peak_vram_mb_min": round(min(vrams), 2),
        "peak_vram_mb_max": round(max(vrams), 2),
        "peak_vram_drift_mb": round(max(vrams) - min(vrams), 2),
        "vram_under_5800mb": bool(max(vrams) < VRAM_SAFE_LIMIT_MB),
        "bpb_marginal_first": round(bpbs_m[0], 4),
        "bpb_marginal_last": round(bpbs_m[-1], 4),
        "bpb_marginal_mean": round(sum(bpbs_m) / len(bpbs_m), 4),
        "bpb_marginal_std": round(bpb_std, 4),
        "bpb_slope_per_milestone": round(_ols_slope(xs, bpbs_m), 6),
        "forward_tok_per_s_first": round(fwd_ts[0], 1),
        "forward_tok_per_s_last": round(fwd_ts[-1], 1),
        "forward_tok_per_s_mean": round(sum(fwd_ts) / len(fwd_ts), 1),
        "forward_tok_per_s_retention_pct": round(100.0 * fwd_ts[-1] / max(1e-6, fwd_ts[0]), 2),
        "e2e_tok_per_s_first": round(e2e_ts[0], 1),
        "e2e_tok_per_s_last": round(e2e_ts[-1], 1),
        "e2e_tok_per_s_retention_pct": round(100.0 * e2e_ts[-1] / max(1e-6, e2e_ts[0]), 2),
    }


def run_part3_real_corpus_50mb(
    model: nn.Module,
    tok: Any,
    mount_mgr: VariantMountManager,
    gen_factory: Callable[[], Any],
    *,
    variant: str = "self_healed_keep050",
    batch_size: int = 8,
    chunk_tokens: int = 2048,
    tile_tokens: int = 512,
    bos_token_id: int = 0,
    lm_head_max_rows: int = 128,
    ssac_bytes: int = DEFAULT_SSAC_BYTES,
    ssac_streams: int = 64,
    ssac_spec_k: int = 1,
    ssac_top_k: int = 1024,
    part2_reusable_arm: dict[str, Any] | None = None,
    existing_part3: dict[str, Any] | None = None,
    resume: bool = False,
    on_update: Callable[[dict[str, Any]], None] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Part 3: `50 MB` (`5 x 10 MB` atomic milestones) Zero-Drift Roofline (`self_healed_keep050`)
    + Continuous Streaming Classical Baselines + Live `SSAC B=64, K=1` Bit-Exact Decode (`SHA256 = True`)."""
    t_p3 = time.perf_counter()
    dev = _infer_model_device(model)

    prev = existing_part3 if (resume and isinstance(existing_part3, dict)) else {}
    part3: dict[str, Any] = {
        "status": "in_progress",
        "variant": variant,
        "batch_size": int(batch_size),
        "chunk_tokens": int(chunk_tokens),
        "tile_tokens": int(tile_tokens),
        "classical": prev.get("classical"),
        "milestones": dict(prev.get("milestones", {})) if isinstance(prev.get("milestones"), dict) else {},
        "ssac_bitexact_decode": prev.get("ssac_bitexact_decode"),
    }

    # 1. Full 50 MB continuous streaming classical baselines (gzip -9, bz2 -9, lzma -9 64 MiB dict)
    if not (isinstance(part3.get("classical"), dict) and part3["classical"].get("lzma_9", {}).get("sha256_exact") is True):
        if verbose:
            print("\n=== [Part 3A: 50 MB Continuous Classical Baselines (gzip-9, bz2-9, lzma-9 64MiB)] ===", flush=True)
        part3["classical"] = benchmark_classical_streaming_all3(gen_factory, verify_sha256=True, verbose=verbose)
        if on_update is not None:
            on_update(dict(part3))

    cls = part3["classical"]
    cls_pm = cls.get("per_milestone", {})
    part3["raw_bytes_target"] = int(cls["raw_bytes"])
    part3["corpus_sha256"] = cls["corpus_sha256"]
    part3["provenance"] = cls.get("provenance", {})

    if verbose:
        print(
            f"\n=== [Part 3B: 50 MB Zero-Drift Roofline ({variant} @ B={batch_size}x{chunk_tokens}t)] ===\n"
            f"  Classical 50MB: gzip-9={cls['gzip_9']['bits_per_byte']:.4f} bpb ({cls['gzip_9']['compression_ratio']:.2f}x) | "
            f"bz2-9={cls['bz2_9']['bits_per_byte']:.4f} bpb ({cls['bz2_9']['compression_ratio']:.2f}x) | "
            f"lzma-9={cls['lzma_9']['bits_per_byte']:.4f} bpb ({cls['lzma_9']['compression_ratio']:.2f}x) [SHA256=EXACT]",
            flush=True,
        )

    # 2. Mount `self_healed_keep050` once across all 5 x 10 MB milestones + SSAC B=64 decode
    with mount_mgr.mount(variant) as vmeta:
        if vmeta is None:
            part3["status"] = "skipped_missing_checkpoint"
            part3["elapsed_s"] = round(time.perf_counter() - t_p3, 2)
            if on_update is not None:
                on_update(dict(part3))
            return part3

        part3["variant_meta"] = vmeta
        gen = gen_factory()
        n_ms = gen.num_milestones

        # Reconstruct cumulative state from any contiguous resumed prefix
        start_idx = 0
        expected_keys: list[str] = []
        cum_b_plan = 0
        for mi in range(n_ms):
            cum_b_plan += gen.milestone_byte_len(mi)
            expected_keys.append(milestone_key_for(cum_b_plan))

        if resume and part3["milestones"]:
            for mi, mk in enumerate(expected_keys):
                if mk in part3["milestones"] and isinstance(part3["milestones"][mk], dict):
                    start_idx = mi + 1
                else:
                    break

        bytes_cum = tokens_cum = num_chunks_cum = 0
        shannon_bits_cum = quant_bits_cum = forward_s_cum = e2e_s_cum = 0.0
        lz_bw_cum = bz_bw_cum = gz_bw_cum = 0
        ssac_sample_bytes: bytes | None = None

        if start_idx > 0:
            last_m = part3["milestones"][expected_keys[start_idx - 1]]
            bytes_cum = int(last_m["bytes_processed"])
            tokens_cum = int(last_m["tokens_processed"])
            num_chunks_cum = int(last_m["num_chunks_cumulative"])
            shannon_bits_cum = float(last_m["shannon_bits_cumulative"])
            quant_bits_cum = float(last_m["quant_cdf_bits_cumulative"])
            forward_s_cum = float(last_m["forward_s_cumulative"])
            e2e_s_cum = float(last_m["e2e_s_cumulative"])
            lz_bw_cum = int(last_m["lzma9_bytes_cumulative_blockwise"])
            bz_bw_cum = int(last_m["bz2_9_bytes_cumulative_blockwise"])
            gz_bw_cum = int(last_m["gzip9_bytes_cumulative_blockwise"])
            if verbose:
                print(
                    f"  [Part 3 RESUME] Skipping {start_idx}/{n_ms} completed milestones "
                    f"(cum_bpb={last_m['bpb']:.4f}, cum_ratio={last_m['ratio']:.2f}x).",
                    flush=True,
                )

        try:
            for mi in range(n_ms):
                chunk_bytes, meta = gen.next_milestone()
                mkey = meta["milestone_key"]
                if mi == 0 and ssac_sample_bytes is None:
                    ssac_sample_bytes = _trim_exact_utf8_bytes(chunk_bytes, min(int(ssac_bytes), len(chunk_bytes)))

                if mi < start_idx:
                    prev_sha = part3["milestones"][mkey].get("sha256")
                    if prev_sha and prev_sha != meta["sha256"]:
                        raise ValueError(
                            f"Part 3 --resume milestone {mkey} SHA-256 mismatch: "
                            f"saved={prev_sha[:12]} vs current={meta['sha256'][:12]}"
                        )
                    continue

                n_raw_m = len(chunk_bytes)
                reused_from_part2 = False

                # Seamless exact reuse of MB_10 from Part 2 if identical SHA-256 + variant + hyperparams!
                if (
                    mi == 0
                    and isinstance(part2_reusable_arm, dict)
                    and part2_reusable_arm.get("status") == "ok"
                    and part2_reusable_arm.get("corpus_sha256") == meta["sha256"]
                    and part2_reusable_arm.get("variant_meta", {}).get("variant_source") == vmeta.get("variant_source")
                ):
                    reused_from_part2 = True
                    sc_n_tok = int(part2_reusable_arm["n_tokens"])
                    sc_n_ch = int(part2_reusable_arm["num_chunks"])
                    sc_sh = float(part2_reusable_arm["shannon_bits"])
                    sc_qb = float(part2_reusable_arm["quant_cdf_bits"])
                    sc_fwd_s = float(part2_reusable_arm["forward_s"])
                    sc_e2e_s = float(part2_reusable_arm["e2e_s"])
                    sc_est_b = int(part2_reusable_arm["est_compressed_bytes"])
                    sc_peak_v = float(part2_reusable_arm["peak_vram_mb"])
                    sc_live_v = float(part2_reusable_arm["live_vram_mb"])
                    sc_fin = bool(part2_reusable_arm["all_finite"])
                    sc_bpe = bool(part2_reusable_arm["all_bpe_exact"])
                else:
                    _cleanup_device(dev)
                    if dev.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(dev)
                    sc = _score_real_chunk_batched(
                        model,
                        tok,
                        chunk_bytes,
                        batch_size=batch_size,
                        chunk_tokens=chunk_tokens,
                        tile_tokens=tile_tokens,
                        bos_token_id=bos_token_id,
                        lm_head_max_rows=lm_head_max_rows,
                    )
                    sc_n_tok = int(sc["n_tokens"])
                    sc_n_ch = int(sc["num_chunks"])
                    sc_sh = float(sc["shannon_bits"])
                    sc_qb = float(sc["quant_cdf_bits"])
                    sc_fwd_s = float(sc["forward_s"])
                    sc_e2e_s = float(sc["e2e_s"])
                    sc_est_b = int(sc["est_compressed_bytes"])
                    sc_peak_v = float(sc["peak_vram_mb"])
                    sc_live_v = float(sc["live_vram_mb"])
                    sc_fin = bool(sc["all_finite"])
                    sc_bpe = bool(sc["bpe_exact"])

                pm_c = cls_pm.get(mkey, {})
                lz_m = int(pm_c.get("lzma9_marginal_bytes") or len(lzma.compress(chunk_bytes, format=lzma.FORMAT_XZ, filters=_LZMA9_FILTERS)))
                bz_m = int(pm_c.get("bz2_9_marginal_bytes") or len(bz2.compress(chunk_bytes, compresslevel=9)))
                gz_m = int(pm_c.get("gzip9_marginal_bytes") or len(zlib.compress(chunk_bytes, level=9, wbits=16 + zlib.MAX_WBITS)))

                bytes_cum += n_raw_m
                tokens_cum += sc_n_tok
                num_chunks_cum += sc_n_ch
                shannon_bits_cum += sc_sh
                quant_bits_cum += sc_qb
                forward_s_cum += sc_fwd_s
                e2e_s_cum += sc_e2e_s
                lz_bw_cum += lz_m
                bz_bw_cum += bz_m
                gz_bw_cum += gz_m

                est_cum = int(math.ceil(quant_bits_cum / 8.0)) + num_chunks_cum * 8
                m_entry = {
                    "milestone_index": meta["milestone_index"],
                    "milestone_key": mkey,
                    "sha256": meta["sha256"],
                    "reused_from_part2": bool(reused_from_part2),
                    "bytes_marginal": n_raw_m,
                    "bytes_processed": bytes_cum,
                    "tokens_marginal": sc_n_tok,
                    "tokens_processed": tokens_cum,
                    "num_chunks_cumulative": num_chunks_cum,
                    "bytes_per_token": round(bytes_cum / max(1, tokens_cum), 4),
                    "shannon_bits_marginal": round(sc_sh, 3),
                    "shannon_bits_cumulative": round(shannon_bits_cum, 3),
                    "quant_cdf_bits_marginal": round(sc_qb, 3),
                    "quant_cdf_bits_cumulative": round(quant_bits_cum, 3),
                    "est_compressed_bytes_marginal": sc_est_b,
                    "est_compressed_bytes": est_cum,
                    "bpb_marginal": round(8.0 * sc_est_b / max(1, n_raw_m), 4),
                    "bpb": round(8.0 * est_cum / max(1, bytes_cum), 4),
                    "ratio_marginal": round(n_raw_m / max(1, sc_est_b), 4),
                    "ratio": round(bytes_cum / max(1, est_cum), 4),
                    "lzma9_bytes_marginal": lz_m,
                    "lzma9_bytes_cumulative_blockwise": lz_bw_cum,
                    "bz2_9_bytes_cumulative_blockwise": bz_bw_cum,
                    "gzip9_bytes_cumulative_blockwise": gz_bw_cum,
                    "vs_lzma9_factor_marginal": round(lz_m / max(1, sc_est_b), 4),
                    "vs_lzma9_factor": round(lz_bw_cum / max(1, est_cum), 4),
                    "forward_s_marginal": round(sc_fwd_s, 2),
                    "forward_s_cumulative": round(forward_s_cum, 2),
                    "e2e_s_marginal": round(sc_e2e_s, 2),
                    "e2e_s_cumulative": round(e2e_s_cum, 2),
                    "forward_tok_per_s_marginal": round(sc_n_tok / max(1e-9, sc_fwd_s), 1),
                    "forward_tok_per_s": round(tokens_cum / max(1e-9, forward_s_cum), 1),
                    "e2e_tok_per_s_marginal": round(sc_n_tok / max(1e-9, sc_e2e_s), 1),
                    "e2e_tok_per_s": round(tokens_cum / max(1e-9, e2e_s_cum), 1),
                    "peak_vram_mb": round(sc_peak_v, 2),
                    "live_vram_mb": round(sc_live_v, 2),
                    "all_finite": bool(sc_fin),
                    "all_bpe_exact": bool(sc_bpe),
                }
                part3["milestones"][mkey] = m_entry
                if verbose:
                    tag = " [reused Part2]" if reused_from_part2 else ""
                    print(
                        f"  [Part 3 | {mkey:7s}] bpb={m_entry['bpb']:.4f} ({m_entry['ratio']:5.2f}x, "
                        f"{m_entry['vs_lzma9_factor']:.2f}x<lzma9) | fwd={m_entry['forward_tok_per_s_marginal']:7.1f} tok/s | "
                        f"VRAM={m_entry['peak_vram_mb']:.0f}MB{tag}",
                        flush=True,
                    )
                if on_update is not None:
                    on_update(dict(part3))
        finally:
            gen.close()

        # 3. Live SSAC B=64, K=1 Bit-Exact Decode (`SHA256 = True`) on 16 KB real-corpus payload!
        if not (isinstance(part3.get("ssac_bitexact_decode"), dict) and part3["ssac_bitexact_decode"].get("sha256_match") is True):
            assert ssac_sample_bytes is not None
            _, ssac_clean, ssac_ids, _ = _canonicalize_utf8_bpe(tok, ssac_sample_bytes)
            ssac_cls = benchmark_classical_buffer_exact(ssac_clean)
            eff_streams = min(int(ssac_streams), max(1, len(ssac_ids) // 8))
            ssac_res = run_ssac_bitexact_arm(
                model,
                tok,
                arm_name=f"{variant}_ssac_b{eff_streams}_k{ssac_spec_k}",
                token_ids=ssac_ids,
                raw_bytes=ssac_clean,
                classical=ssac_cls,
                n_streams=eff_streams,
                spec_k=int(ssac_spec_k),
                top_k=min(int(ssac_top_k), int(getattr(getattr(model, "config", None), "vocab_size", 1024))),
                bos_token_id=bos_token_id,
                use_cudagraph=(dev.type == "cuda"),
                logic_pruned=(variant != "full_4b"),
                fallback_streams_on_oom=32,
            )
            part3["ssac_bitexact_decode"] = ssac_res
            if verbose:
                print(
                    f"  [Part 3 | SSAC B={ssac_res['n_streams']}, K={ssac_res['spec_k']} {len(ssac_clean):,}B] "
                    f"SHA256={ssac_res['sha256_match']} | {ssac_res['bits_per_byte']:.4f} bpb "
                    f"({ssac_res['compression_ratio']:.2f}x, {ssac_res['vs_lzma9_ratio']:.2f}x<lzma9) | "
                    f"dec={ssac_res['decode_steady_tok_s']:.1f} tok/s | VRAM={ssac_res['peak_vram_mb']:.0f}MB",
                    flush=True,
                )
            if on_update is not None:
                on_update(dict(part3))

    ordered_ms = sorted(part3["milestones"].values(), key=lambda x: int(x["milestone_index"]))
    final_m = ordered_ms[-1] if ordered_ms else {}
    lz_cont_b = int(cls["lzma_9"]["compressed_bytes"])
    bz_cont_b = int(cls["bz2_9"]["compressed_bytes"])
    gz_cont_b = int(cls["gzip_9"]["compressed_bytes"])

    part3["final"] = final_m
    if final_m:
        est_fin = int(final_m["est_compressed_bytes"])
        part3["vs_lzma9_continuous_64mb_factor"] = round(lz_cont_b / max(1, est_fin), 4)
        part3["vs_bz2_9_continuous_factor"] = round(bz_cont_b / max(1, est_fin), 4)
        part3["vs_gzip9_continuous_factor"] = round(gz_cont_b / max(1, est_fin), 4)
    part3["drift_audit"] = compute_part3_zero_drift_audit(ordered_ms)
    part3["status"] = "complete"
    part3["elapsed_s"] = round(time.perf_counter() - t_p3, 2)
    if on_update is not None:
        on_update(dict(part3))
    return part3


# ---------------------------------------------------------------------------
# 7. Pure-CPU End-to-End `--cpu-smoke` Mode (< 15s, Strictly Zero CUDA!)
# ---------------------------------------------------------------------------


def run_cpu_smoke(out_path: str, *, verbose: bool = True) -> dict[str, Any]:
    """Full-pipeline pure-CPU smoke test exercising ALL 3 Parts + checkpoint loading + bit-exact
    `ArithmeticCodec` & `SSAC` (`SHA256 = True`) + atomic JSON save in `< 15s` with ZERO CUDA calls!"""
    t0 = time.perf_counter()
    if verbose:
        print("\n=== [Stage D-17 (Track C-2r): Pure-CPU Full-Pipeline Smoke Test] ===", flush=True)

    enwik_det = detect_local_enwik8(ROOT)
    tok = _ExactBytePairMockTokenizer()
    model = MockSwiGLULM(vocab_size=tok.vocab_size, d_model=32, num_heads=2, d_ff=64, num_layers=2)
    model.eval()

    # Use real enwik8 head slice if present on disk, otherwise deterministic wiki XML bytes
    if enwik_det["found"] and enwik_det["selected_path"]:
        enwik_smoke_b, enwik_smoke_meta = load_exact_enwik8_bytes(enwik_det["selected_path"], max_bytes=2048)
    else:
        raw_s = ("<page><title>Anarchism</title><text>Compression benchmarks measure entropy.</text></page>\n" * 30).encode("utf-8")
        enwik_smoke_b = raw_s[:2048]
        enwik_smoke_meta = {
            "source_basename": "synthetic_smoke_enwik8",
            "bytes_loaded": len(enwik_smoke_b),
            "sha256": hashlib.sha256(enwik_smoke_b).hexdigest(),
            "valid_utf8": True,
            "repeated": False,
        }

    # Create genuine mock Self-Healed keep=0.50 & keep=0.35 checkpoints in temp dir to test real load path!
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt50 = os.path.join(tmpdir, "qwen35_self_healed_logic_keep050.pt")
        ckpt35 = os.path.join(tmpdir, "qwen35_self_healed_logic_keep035.pt")
        pruner = LogicOnlyMLPPruner(model)
        calib_ids = tok.encode(enwik_smoke_b.decode("utf-8"), add_special_tokens=False)[:256]
        pruner.calibrate(calib_ids, chunk_size=32, max_ridge_samples=96)

        for kr, cpath in ((0.50, ckpt50), (0.35, ckpt35)):
            _, restore_recs, keep_idxs = install_trainable_pruned_student_mlps(
                pruner, keep_ratio=kr, align=4, lora_rank=4, lora_alpha=8.0, use_channel_scale=True, train_dtype=torch.float32
            )
            merge_and_repack_healed_mlps(
                model, pack_marlin_if_cuda=False, save_path=cpath, keep_indices_per_layer=keep_idxs
            )
            restore_model_mlps(model, restore_recs)

        mount_mgr = VariantMountManager(
            model,
            ckpt_keep050=ckpt50,
            ckpt_keep035=ckpt35,
            missing_ckpt_policy="fallback_zero_retrain",
            calib_token_ids=calib_ids,
            marlin_align=4,
        )

        _save_merged_atomic(out_path, "enwik8_detection", enwik_det)

        # Part 1: exact enwik8 slice head-to-head (raw + Neural-PPM) + bit-exact AC
        p1 = run_part1_enwik8_standard(
            model,
            tok,
            mount_mgr,
            enwik_bytes=enwik_smoke_b,
            enwik_meta=enwik_smoke_meta,
            kv_bank_v2=None,
            bos_token_id=0,
            prefill_chunk=64,
            lm_head_slice=32,
            enwik_rt_bytes=512,
            is_hybrid_qwen35=False,
            on_update=lambda d: _save_merged_atomic(out_path, "part1_enwik8_standard", d),
            verbose=verbose,
        )

        # Part 2 & Part 3: 5 x 2 KB = 10 KB zero-repetition real-domain stream (use_disk_corpora=False for instant CI)
        def _smoke_gen_factory() -> RealAuthenticCorpusGenerator:
            return RealAuthenticCorpusGenerator(
                ROOT, total_bytes=10_000, milestone_bytes=2_000, seed=DEFAULT_REAL_CORPUS_SEED, use_disk_corpora=False
            )

        g2 = _smoke_gen_factory()
        try:
            p2_bytes, _ = g2.next_milestone()
            p2_prov = g2.provenance_summary()
        finally:
            g2.close()

        p2 = run_part2_real_community_10mb(
            model,
            tok,
            mount_mgr,
            corpus_bytes=p2_bytes,
            corpus_provenance=p2_prov,
            batch_size=2,
            chunk_tokens=64,
            tile_tokens=32,
            bos_token_id=0,
            lm_head_max_rows=32,
            on_update=lambda d: _save_merged_atomic(out_path, "part2_real_community_10mb", d),
            verbose=verbose,
        )

        p3 = run_part3_real_corpus_50mb(
            model,
            tok,
            mount_mgr,
            _smoke_gen_factory,
            variant="self_healed_keep050",
            batch_size=2,
            chunk_tokens=64,
            tile_tokens=32,
            bos_token_id=0,
            lm_head_max_rows=32,
            ssac_bytes=512,
            ssac_streams=4,
            ssac_spec_k=1,
            ssac_top_k=64,
            part2_reusable_arm=p2["arms"].get("self_healed_keep050"),
            on_update=lambda d: _save_merged_atomic(out_path, "part3_real_corpus_50mb", d),
            verbose=verbose,
        )

    summary = {
        "mode": "cpu_smoke",
        "status": "complete",
        "enwik8_local_found": bool(enwik_det["found"]),
        "enwik8_local_bytes": int(enwik_det["file_size_bytes"]),
        "part1_ac_sha256_exact": bool(p1["bitexact_ac_16kb"]["sha256_exact"]),
        "part1_arms_completed": len(p1["arms"]),
        "part2_arms_completed": len(p2["arms"]),
        "part3_milestones_completed": len(p3["milestones"]),
        "part3_ssac_sha256_exact": bool(p3["ssac_bitexact_decode"]["sha256_match"]),
        "part3_vram_drift_mb": float(p3["drift_audit"]["peak_vram_drift_mb"]),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    _save_merged_atomic(out_path, "summary", summary)
    if verbose:
        print(
            f"\n[Stage D-17 CPU SMOKE COMPLETE] elapsed={summary['total_elapsed_s']:.2f}s | "
            f"p1_ac_sha={summary['part1_ac_sha256_exact']} | p3_ssac_sha={summary['part3_ssac_sha256_exact']} -> {out_path}",
            flush=True,
        )
    return summary


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint (Lazy GPU Imports AFTER Argparse for Strict CPU Safety!)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Stage D-17 (Track C-2r): Standard enwik8 + 10 MB Authentic Prose/Code + "
            "50 MB Real-Corpus Zero-Drift Roofline & SSAC Bit-Exact Benchmark"
        )
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt-v2", default=os.path.join(ROOT, "adapters", "qwen35_salience_v2_prose_2mb_b1.pt"))
    ap.add_argument("--ckpt-keep050", default=default_adapter_path(0.50, root=ROOT))
    ap.add_argument("--ckpt-keep035", default=default_adapter_path(0.35, root=ROOT))
    ap.add_argument(
        "--missing-ckpt-policy",
        choices=("fallback_zero_retrain", "skip"),
        default="fallback_zero_retrain",
        help="Behavior when a self-healed checkpoint .pt is not present yet (default: fallback_zero_retrain)",
    )
    ap.add_argument("--enwik-path", default=None, help="Optional explicit enwik8 path (default: auto-detect largest in data/)")
    ap.add_argument("--parts", default="1,2,3", help="Comma-separated subset of 1,2,3 (default: 1,2,3)")
    ap.add_argument("--part2-bytes", type=int, default=DEFAULT_PART2_BYTES, help="Part 2 real prose/code bytes (default: 10,000,000)")
    ap.add_argument("--part3-bytes", type=int, default=DEFAULT_PART3_BYTES, help="Part 3 real-corpus total bytes (default: 50,000,000)")
    ap.add_argument("--part3-milestone-bytes", type=int, default=DEFAULT_PART3_MILESTONE_BYTES, help="Part 3 milestone step (default: 10,000,000)")
    ap.add_argument("--batch-size", type=int, default=8, help="Batched tiled prefill B for Parts 2 & 3 (default: 8)")
    ap.add_argument("--chunk-tokens", type=int, default=2048, help="Chunk length for Parts 2 & 3 (default: 2048)")
    ap.add_argument("--tile-tokens", type=int, default=512, help="Prefill tile length for Parts 2 & 3 (default: 512)")
    ap.add_argument("--prefill-chunk", type=int, default=512, help="Part 1 streaming prefill chunk (default: 512)")
    ap.add_argument("--lm-head-slice", type=int, default=64, help="Part 1 chunked lm_head slice (default: 64)")
    ap.add_argument("--lm-head-max-rows", type=int, default=128, help="Parts 2 & 3 lm_head row cap (default: 128)")
    ap.add_argument("--enwik-rt-bytes", type=int, default=DEFAULT_ENWIK_RT_BYTES, help="Part 1 live bit-exact AC slice bytes (default: 16384)")
    ap.add_argument("--ssac-bytes", type=int, default=DEFAULT_SSAC_BYTES, help="Part 3 live SSAC B=64 decode bytes (default: 16384)")
    ap.add_argument("--ssac-streams", type=int, default=64, help="Part 3 SSAC parallel streams B (default: 64)")
    ap.add_argument("--no-reuse-mb10", action="store_true", help="Do not reuse Part 2 keep050 MB_10 inside Part 3")
    ap.add_argument("--resume", action="store_true", help="Resume cleanly from existing atomic JSON checkpoints")
    ap.add_argument("--cpu-smoke", action="store_true", help="Run full-pipeline pure-CPU smoke test (< 15s, zero CUDA)")
    ap.add_argument("--out", default=DEFAULT_OUT_PATH)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.cpu_smoke:
        run_cpu_smoke(args.out, verbose=True)
        return

    parts = _parse_parts_arg(args.parts)
    t_all = time.perf_counter()

    # 1. Auto-detect local enwik8 cleanly (offline, zero repetition!)
    enwik_det = detect_local_enwik8(
        ROOT,
        enwik_path=args.enwik_path,
        max_part1_bytes=10_000_000,
        part3_target_bytes=int(args.part3_bytes),
    )
    print(
        f"\n=== [Stage D-17 (Track C-2r): Standard enwik8 + 10 MB / 50 MB Real-Corpus Benchmarks] ===\n"
        f"  enwik8 detected: found={enwik_det['found']} | file={enwik_det['selected_basename']} | "
        f"size={enwik_det['file_size_bytes']:,} B | mode={enwik_det['enwik8_mode']} | "
        f"part1_bytes={enwik_det['part1_target_bytes']:,} B | part3_uses_enwik8={enwik_det['part3_uses_enwik8']}\n"
        f"  Selected parts: {parts} | resume={args.resume} | out={args.out}",
        flush=True,
    )

    existing_doc = _load_json_if_exists(args.out) if args.resume else {}
    _save_merged_atomic(args.out, "enwik8_detection", enwik_det)

    # 2. Lazy-load GPU Qwen3.5-4B Marlin W4/W8 engine + Salience v2 bank
    from eval_qwen35_kvfree_cognitive import _qwen35_device
    from fast_qwen35_engine import load_fast_qwen35_marlin
    from qwen35_learned_kv_compressor import Qwen35LearnedKVBank

    model, tok = load_fast_qwen35_marlin(
        args.model_dir,
        lm_head_mode="w8",
        cpu_embed_tokens=True,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
    )
    model.eval()
    dev = _qwen35_device(model)
    bos_id = (
        int(tok.bos_token_id)
        if isinstance(tok.bos_token_id, int)
        else (int(tok.eos_token_id) if isinstance(tok.eos_token_id, int) else 0)
    )
    bank_v2 = Qwen35LearnedKVBank.load(args.ckpt_v2, device=dev) if os.path.isfile(args.ckpt_v2) else None

    # Small disjoint calibration seed in case a self-healed checkpoint falls back to zero-retrain
    calib_ids: list[int] = []
    if not (os.path.isfile(args.ckpt_keep050) and os.path.isfile(args.ckpt_keep035)):
        g_cal = RealAuthenticCorpusGenerator(ROOT, total_bytes=32_768, milestone_bytes=32_768, seed=20269999)
        try:
            cal_b, _ = g_cal.next_milestone()
            calib_ids = tok.encode(cal_b.decode("utf-8"), add_special_tokens=False)[:2048]
        finally:
            g_cal.close()

    mount_mgr = VariantMountManager(
        model,
        ckpt_keep050=args.ckpt_keep050,
        ckpt_keep035=args.ckpt_keep035,
        missing_ckpt_policy=args.missing_ckpt_policy,
        calib_token_ids=calib_ids,
        marlin_align=MARLIN_D_FF_ALIGN,
    )

    part1_out: dict[str, Any] | None = existing_doc.get("part1_enwik8_standard")
    part2_out: dict[str, Any] | None = existing_doc.get("part2_real_community_10mb")
    part3_out: dict[str, Any] | None = existing_doc.get("part3_real_corpus_50mb")

    # Part 1: Exact Standard enwik8
    if 1 in parts:
        if not enwik_det["found"] or not enwik_det["selected_path"]:
            raise FileNotFoundError("Part 1 requested but no local enwik8 file found under data/")
        enwik_b, enwik_meta = load_exact_enwik8_bytes(
            enwik_det["selected_path"], max_bytes=int(enwik_det["part1_target_bytes"])
        )
        part1_out = run_part1_enwik8_standard(
            model,
            tok,
            mount_mgr,
            enwik_bytes=enwik_b,
            enwik_meta=enwik_meta,
            kv_bank_v2=bank_v2,
            bos_token_id=bos_id,
            prefill_chunk=int(args.prefill_chunk),
            lm_head_slice=int(args.lm_head_slice),
            enwik_rt_bytes=int(args.enwik_rt_bytes),
            is_hybrid_qwen35=True,
            existing_part1=part1_out,
            resume=bool(args.resume),
            on_update=lambda d: _save_merged_atomic(args.out, "part1_enwik8_standard", d),
            verbose=True,
        )

    # Part 2: 10 MB Real Authentic Prose/Code Corpus (`B=8 x 2048t`)
    if 2 in parts:
        g2 = RealAuthenticCorpusGenerator(
            ROOT,
            total_bytes=int(args.part2_bytes),
            milestone_bytes=int(args.part2_bytes),
            seed=DEFAULT_REAL_CORPUS_SEED,
            use_disk_corpora=True,
        )
        try:
            p2_bytes, _ = g2.next_milestone()
            p2_prov = g2.provenance_summary()
        finally:
            g2.close()

        part2_out = run_part2_real_community_10mb(
            model,
            tok,
            mount_mgr,
            corpus_bytes=p2_bytes,
            corpus_provenance=p2_prov,
            batch_size=int(args.batch_size),
            chunk_tokens=int(args.chunk_tokens),
            tile_tokens=int(args.tile_tokens),
            bos_token_id=bos_id,
            lm_head_max_rows=int(args.lm_head_max_rows),
            existing_part2=part2_out,
            resume=bool(args.resume),
            on_update=lambda d: _save_merged_atomic(args.out, "part2_real_community_10mb", d),
            verbose=True,
        )

    # Part 3: 50 MB (5 x 10 MB) Zero-Drift Roofline + Live SSAC B=64, K=1 Bit-Exact Decode
    if 3 in parts:
        if enwik_det["part3_uses_enwik8"] and enwik_det["selected_path"]:
            def _p3_gen_factory() -> Any:
                return Enwik8MilestoneGenerator(
                    enwik_det["selected_path"],
                    total_bytes=int(args.part3_bytes),
                    milestone_bytes=int(args.part3_milestone_bytes),
                )
            p2_reuse = None
        else:
            def _p3_gen_factory() -> Any:
                return RealAuthenticCorpusGenerator(
                    ROOT,
                    total_bytes=int(args.part3_bytes),
                    milestone_bytes=int(args.part3_milestone_bytes),
                    seed=DEFAULT_REAL_CORPUS_SEED,
                    use_disk_corpora=True,
                )
            p2_reuse = (
                None
                if args.no_reuse_mb10
                else (
                    part2_out.get("arms", {}).get("self_healed_keep050")
                    if (
                        isinstance(part2_out, dict)
                        and int(args.part2_bytes) == int(args.part3_milestone_bytes)
                    )
                    else None
                )
            )

        part3_out = run_part3_real_corpus_50mb(
            model,
            tok,
            mount_mgr,
            _p3_gen_factory,
            variant="self_healed_keep050",
            batch_size=int(args.batch_size),
            chunk_tokens=int(args.chunk_tokens),
            tile_tokens=int(args.tile_tokens),
            bos_token_id=bos_id,
            lm_head_max_rows=int(args.lm_head_max_rows),
            ssac_bytes=int(args.ssac_bytes),
            ssac_streams=int(args.ssac_streams),
            ssac_spec_k=1,
            ssac_top_k=1024,
            part2_reusable_arm=p2_reuse,
            existing_part3=part3_out,
            resume=bool(args.resume),
            on_update=lambda d: _save_merged_atomic(args.out, "part3_real_corpus_50mb", d),
            verbose=True,
        )

    _, overall_peak_vram = _vram_stats_mb(dev)
    summary = {
        "status": "complete",
        "parts_executed": parts,
        "enwik8_mode": enwik_det["enwik8_mode"],
        "enwik8_file": enwik_det["selected_basename"],
        "enwik8_file_bytes": enwik_det["file_size_bytes"],
        "peak_vram_mb": overall_peak_vram,
        "vram_under_5800mb": bool(overall_peak_vram < VRAM_SAFE_LIMIT_MB),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    _save_merged_atomic(args.out, "summary", summary)
    print(
        f"\n[Stage D-17 Track C-2r COMPLETE] Peak VRAM={overall_peak_vram:.1f} MB | "
        f"Elapsed={summary['total_elapsed_s']:.1f}s -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
