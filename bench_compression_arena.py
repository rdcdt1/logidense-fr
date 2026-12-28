"""Immutable Gatekeeper Benchmark (`bench_compression_arena.py`) for the Autonomous
Karpathy `autoresearch`-style **Compression Optimization Arena**.

IMMUTABLE GATEKEEPER — DEEPSEEK NEVER EDITS THIS FILE!

Evaluates `compression_lab/candidate_codec.py` against a locked, deterministic, zero-gaming
`1.00 MiB` (`4 x 262,144 B`) 4-domain real corpus + `3 x 16,384 B` live cryptographic bit-exact
`SHA-256` gate (~60-90s per GPU iteration; `< 10s` under `--cpu-smoke`):

  - **Locked 4-Domain Real Corpus (`1,048,576 B` = `1.00 MiB`, cached by SHA-256):**
      1. `enwik8_256kb`      : `data/enwik8_256kb.bin` (exact `262,144 B`)
      2. `real_python_256kb` : deterministic slice of real repo `.py` files (exact `262,144 B`)
      3. `real_json_256kb`   : deterministic slice of real structured JSON/JSONL (exact `262,144 B`)
      4. `real_prose_256kb`  : deterministic slice of authentic prose from `data/authentic_mix.jsonl`
                               (exact `262,144 B`)
      Classical `lzma -9` (64 MiB dict) and `gzip -9` ratios are computed once and cached.

  - **Hard Gate 1 — Cryptographic Bit-Exactness (`3/3 SHA256 = True` MUST PASS!):**
      Calls `candidate_codec.encode_and_decode_bitexact` on `enwik8_16kb`, `real_python_16kb`,
      and `real_json_16kb` (`16,384 B` each), verifying:
        * `recovered_bytes == payload_bytes` AND `sha256(recovered) == sha256(payload)`
        * Real `compressed_bytes = len(bitstream)` measured directly by the gatekeeper
        * Independent `decode_bitexact(bitstream) == payload_bytes` check when exposed
        * Anti-gaming AC/Shannon parity (`|ac_bpb - shannon_bpb| <= 0.01`, or for verified
          multi-stream `.q35s` containers, `|ac_payload_bpb - shannon_bpb| <= 0.01 + 10*B/N_raw`)

  - **Hard Gate 2 — Peak VRAM Guard (`< 6,200 MB` MUST PASS!):**
      Tracks `max(torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())` across the
      entire run and FAILS the candidate if `peak_vram_mb >= 6200.0` (prevents WDDM `6.7 GB` cliff).

  - **Metric Suite & Automatic Pareto Archiving:**
      Logs `enwik8_bpb`, `python_bpb`, `json_bpb`, `prose_bpb`, `overall_bpb`, `overall_ratio`,
      `vs_lzma9_x`, `enc_tok_s`, `dec_tok_s`, and
      `composite_score = (10.0 / overall_bpb) * (dec_tok_s / 1000.0)**0.35 * (enc_tok_s / 3000.0)**0.20`
      to `results/compression_arena/leaderboard.tsv` & `history.jsonl`, automatically snapshotting
      `compression_lab/candidate_codec.py` whenever a `PASS`ing `mode=full` run sets a new record
      on `best_composite`, `best_bpb`, `best_dec_tok_s`, or `best_enc_tok_s`!

Usage:
  # Full GPU gatekeeper iteration (~60-90s):
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \\
      python -u bench_compression_arena.py --tag iter0_baseline

  # Ultra-fast ~30s inner-loop prototype (marked mode=quick, never pollutes mode=full records):
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \\
      python -u bench_compression_arena.py --tag exp_proto --quick

  # Pure-CPU mock end-to-end smoke test (< 10s, strictly zero CUDA calls):
  CUDA_VISIBLE_DEVICES=-1 python -u bench_compression_arena.py --cpu-smoke --tag cpu_smoke
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import importlib
import json
import lzma
import math
import os
import py_compile
import re
import shutil
import sys
import time
import zlib
from typing import Any, Callable, Sequence

import torch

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
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from eval_track_c2o_10mb_scaling_drift import (  # noqa: E402
    LZMA9_DICT_BYTES,
    _LZMA9_FILTERS,
    _trim_exact_utf8_bytes,
)
from qwen35_o1_neural_compressor import _infer_model_device  # noqa: E402
from qwen35_ssac_codec import unpack_q35s_container  # noqa: E402


# ---------------------------------------------------------------------------
# Locked Arena Constants
# ---------------------------------------------------------------------------

CORPUS_SCHEMA_VERSION: str = "arena_corpus_v1"
DOMAIN_TARGET_BYTES: int = 262_144          # 256 KiB per domain (4 x 256 KiB = 1.00 MiB)
BITEXACT_TARGET_BYTES: int = 16_384         # 16 KiB per bit-exact payload (3 x 16 KiB)
QUICK_DOMAIN_BYTES: int = 65_536            # 64 KiB per domain in --quick mode
QUICK_BITEXACT_BYTES: int = 8_192           # 8 KiB per bit-exact payload in --quick mode
CPU_SMOKE_DOMAIN_BYTES: int = 4_096         # 4 KiB per domain in --cpu-smoke mode
CPU_SMOKE_BITEXACT_BYTES: int = 1_024       # 1 KiB per bit-exact payload in --cpu-smoke mode

PEAK_VRAM_LIMIT_MB: float = 6200.0
AC_SHANNON_TOL_BPB: float = 0.01

DOMAIN_ORDER: tuple[str, ...] = (
    "enwik8_256kb",
    "real_python_256kb",
    "real_json_256kb",
    "real_prose_256kb",
)

BITEXACT_DOMAINS: tuple[tuple[str, str], ...] = (
    ("enwik8_16kb", "enwik8_256kb"),
    ("real_python_16kb", "real_python_256kb"),
    ("real_json_16kb", "real_json_256kb"),
)

DEFAULT_ARENA_DIR: str = os.path.join(ROOT, "results", "compression_arena")
DEFAULT_CANDIDATE_PATH: str = os.path.join(ROOT, "compression_lab", "candidate_codec.py")
DEFAULT_MODEL_DIR: str = "/home/rdcdt/models/Qwen3.5-4B"

LEADERBOARD_COLUMNS: tuple[str, ...] = (
    "iter",
    "timestamp_utc",
    "mode",
    "tag",
    "status",
    "variant",
    "composite_score",
    "overall_bpb",
    "overall_ratio",
    "vs_lzma9_x",
    "enwik8_bpb",
    "python_bpb",
    "json_bpb",
    "prose_bpb",
    "enc_tok_s",
    "dec_tok_s",
    "enc_ac_tok_s",
    "bitexact_pass",
    "peak_vram_mb",
    "peak_vram_alloc_mb",
    "peak_vram_res_mb",
    "wall_s",
    "records_set",
    "snapshot_file",
    "fail_reason",
)


# ---------------------------------------------------------------------------
# Pure-CPU Utility & Atomic Persistence Helpers
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _gzip9_compress(data: bytes) -> bytes:
    co = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=16 + zlib.MAX_WBITS)
    return co.compress(data) + co.flush()


def _lzma9_compress(data: bytes) -> bytes:
    return lzma.compress(data, format=lzma.FORMAT_XZ, filters=_LZMA9_FILTERS)


def _classical_stats(data: bytes) -> dict[str, Any]:
    n = max(1, len(data))
    lz_b = len(_lzma9_compress(data))
    gz_b = len(_gzip9_compress(data))
    return {
        "raw_bytes": len(data),
        "lzma9_bytes": lz_b,
        "lzma9_bpb": round(8.0 * lz_b / n, 5),
        "lzma9_ratio": round(n / max(1, lz_b), 4),
        "gzip9_bytes": gz_b,
        "gzip9_bpb": round(8.0 * gz_b / n, 5),
        "gzip9_ratio": round(n / max(1, gz_b), 4),
    }


def _write_json_atomic(path: str, payload: Any) -> None:
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_p, abs_p)


def _write_bytes_atomic(path: str, data: bytes) -> None:
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    with open(tmp_p, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_p, abs_p)


def _safe_tag(tag: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(tag).strip())
    cleaned = cleaned.strip("_.")
    return (cleaned or "unnamed")[:48]


def _sync_device(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _cleanup_device(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def compute_composite_score(
    *,
    overall_bpb: float,
    dec_tok_s: float,
    enc_tok_s: float,
) -> float:
    """Transparent Pareto score rewarding lower `bpb`, faster decode, and faster encode."""
    if not (math.isfinite(overall_bpb) and overall_bpb > 0.0):
        return 0.0
    if not (math.isfinite(dec_tok_s) and dec_tok_s > 0.0):
        return 0.0
    if not (math.isfinite(enc_tok_s) and enc_tok_s > 0.0):
        return 0.0
    return (
        (10.0 / float(overall_bpb))
        * ((float(dec_tok_s) / 1000.0) ** 0.35)
        * ((float(enc_tok_s) / 3000.0) ** 0.20)
    )


# ---------------------------------------------------------------------------
# 1. Locked Deterministic 1.00 MiB (4 x 256 KB) Real Corpus Builder & Cache
# ---------------------------------------------------------------------------


def _build_enwik8_slice(root_dir: str, target_bytes: int) -> tuple[bytes, dict[str, Any]]:
    candidates = (
        os.path.join(root_dir, "data", "enwik8_256kb.bin"),
        os.path.join(root_dir, "data", "enwik8_1mb.bin"),
        os.path.join(root_dir, "data", "enwik8"),
    )
    for cand in candidates:
        if os.path.isfile(cand) and os.path.getsize(cand) >= target_bytes:
            with open(cand, "rb") as f:
                raw = f.read(target_bytes)
            trimmed = _trim_exact_utf8_bytes(raw, target_bytes)
            return trimmed, {
                "source": os.path.relpath(cand, root_dir).replace("\\", "/"),
                "exact_bytes": len(trimmed),
            }
    raise FileNotFoundError(
        f"No local enwik8 file with >= {target_bytes:,} B found under {os.path.join(root_dir, 'data')}"
    )


def _build_real_python_slice(root_dir: str, target_bytes: int) -> tuple[bytes, dict[str, Any]]:
    """Deterministically concatenate real repo `.py` files (excluding arena/lab files)."""
    excluded_dirs = {
        ".git",
        "__pycache__",
        ".pytest_cache",
        "compression_lab",
        "results",
        "adapters",
        "data",
        "venv",
        ".venv",
    }
    excluded_files = {
        "bench_compression_arena.py",
        "test_compression_arena.py",
    }
    py_files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in excluded_dirs and not d.startswith("."))
        for fn in sorted(filenames):
            if fn.endswith(".py") and fn not in excluded_files:
                py_files.append(os.path.join(dirpath, fn))
    py_files.sort(key=lambda p: os.path.relpath(p, root_dir).replace("\\", "/"))

    parts: list[bytes] = []
    total = 0
    used_files: list[str] = []
    for fp in py_files:
        rel = os.path.relpath(fp, root_dir).replace("\\", "/")
        try:
            with open(fp, "rb") as f:
                body = f.read()
            body.decode("utf-8")
        except Exception:
            continue
        if not body.strip():
            continue
        block = f"# === FILE: {rel} ===\n".encode("utf-8") + body.replace(b"\r\n", b"\n") + b"\n"
        parts.append(block)
        total += len(block)
        used_files.append(rel)
        if total >= target_bytes + 4096:
            break

    blob = b"".join(parts)
    if len(blob) < target_bytes:
        raise RuntimeError(
            f"Insufficient real Python source files in {root_dir}: {len(blob):,} B < {target_bytes:,} B"
        )
    trimmed = _trim_exact_utf8_bytes(blob, target_bytes)
    return trimmed, {
        "num_files_used": len(used_files),
        "first_files": used_files[:5],
        "exact_bytes": len(trimmed),
    }


def _build_real_json_slice(root_dir: str, target_bytes: int) -> tuple[bytes, dict[str, Any]]:
    """Deterministically gather real structured JSON/JSONL records from `results/intelligence/` & `data/`."""
    parts: list[bytes] = []
    total = 0
    sources_used: list[str] = []

    # 1. Structured JSON artifacts under `results/intelligence/*.json`
    intel_dir = os.path.join(root_dir, "results", "intelligence")
    if os.path.isdir(intel_dir):
        json_files = sorted(
            fn for fn in os.listdir(intel_dir)
            if fn.endswith(".json") and "compression_arena" not in fn
        )
        for fn in json_files:
            fp = os.path.join(intel_dir, fn)
            if not os.path.isfile(fp):
                continue
            sz = os.path.getsize(fp)
            if sz < 256 or sz > 96_000:
                continue
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                # Serialize compactly as deterministic JSONL records
                line = (json.dumps({"file": fn, "data": obj}, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
            except Exception:
                continue
            parts.append(line)
            total += len(line)
            sources_used.append(f"results/intelligence/{fn}")
            if total >= target_bytes + 4096:
                break

    # 2. Fallback / supplement with real JSONL files under `data/` (disjoint from authentic_mix.jsonl!)
    if total < target_bytes + 4096:
        data_json_candidates = (
            os.path.join(root_dir, "data", "verified_logic.jsonl"),
            os.path.join(root_dir, "data", "rlvr_tasks.jsonl"),
            os.path.join(root_dir, "data", "allenai__sciq__default__train.json"),
            os.path.join(root_dir, "data", "cais__mmlu__all__test.json"),
        )
        for fp in data_json_candidates:
            if not os.path.isfile(fp):
                continue
            rel = os.path.relpath(fp, root_dir).replace("\\", "/")
            sources_used.append(rel)
            with open(fp, "rb") as f:
                for raw_line in f:
                    line = raw_line.replace(b"\r\n", b"\n")
                    try:
                        line.decode("utf-8")
                    except UnicodeDecodeError:
                        continue
                    parts.append(line)
                    total += len(line)
                    if total >= target_bytes + 4096:
                        break
            if total >= target_bytes + 4096:
                break

    blob = b"".join(parts)
    if len(blob) < target_bytes:
        raise RuntimeError(
            f"Insufficient real JSON/JSONL records in {root_dir}: {len(blob):,} B < {target_bytes:,} B"
        )
    trimmed = _trim_exact_utf8_bytes(blob, target_bytes)
    return trimmed, {
        "num_sources_used": len(sources_used),
        "first_sources": sources_used[:5],
        "exact_bytes": len(trimmed),
    }


def _extract_prose_from_record(obj: dict[str, Any]) -> str:
    """Extract clean natural prose from an `authentic_mix.jsonl` record (skipping synthetic Z3 logic)."""
    cat = str(obj.get("category", "")).lower()
    meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
    origin = str(meta.get("origin", "")).lower()
    if cat == "verified_logic" or "synthetic-z3" in origin:
        return ""
    msgs = obj.get("messages")
    if isinstance(msgs, list):
        chunks: list[str] = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).lower()
            content = str(m.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                chunks.append(content)
        if chunks:
            return "\n\n".join(chunks)
    for k in ("text", "content", "problem", "question", "solution", "support", "answer"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _build_real_prose_slice(root_dir: str, target_bytes: int) -> tuple[bytes, dict[str, Any]]:
    """Deterministically extract `target_bytes` of authentic natural prose from `data/authentic_mix.jsonl`."""
    parts: list[bytes] = []
    total = 0
    records_used = 0
    sources_used: list[str] = []

    auth_path = os.path.join(root_dir, "data", "authentic_mix.jsonl")
    if os.path.isfile(auth_path):
        sources_used.append("data/authentic_mix.jsonl")
        with open(auth_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line_s = line.strip()
                if not line_s:
                    continue
                try:
                    obj = json.loads(line_s)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                txt = _extract_prose_from_record(obj)
                if len(txt) < 120:
                    continue
                rec_b = (txt.replace("\r\n", "\n") + "\n\n---\n\n").encode("utf-8")
                parts.append(rec_b)
                total += len(rec_b)
                records_used += 1
                if total >= target_bytes + 4096:
                    break

    # Fallback if authentic_mix.jsonl was not sufficient
    if total < target_bytes + 4096:
        sciq_path = os.path.join(root_dir, "data", "allenai__sciq__default__train.json")
        if os.path.isfile(sciq_path):
            sources_used.append("data/allenai__sciq__default__train.json")
            with open(sciq_path, "r", encoding="utf-8", errors="ignore") as f:
                rows = json.load(f)
            if isinstance(rows, list):
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    txt = "\n".join(
                        str(row.get(k, "")).strip()
                        for k in ("question", "support", "correct_answer")
                        if row.get(k)
                    ).strip()
                    if not txt:
                        continue
                    rec_b = (txt + "\n\n").encode("utf-8")
                    parts.append(rec_b)
                    total += len(rec_b)
                    records_used += 1
                    if total >= target_bytes + 4096:
                        break

    blob = b"".join(parts)
    if len(blob) < target_bytes:
        raise RuntimeError(
            f"Insufficient real prose in {root_dir}: {len(blob):,} B < {target_bytes:,} B"
        )
    trimmed = _trim_exact_utf8_bytes(blob, target_bytes)
    return trimmed, {
        "sources": sources_used,
        "records_used": records_used,
        "exact_bytes": len(trimmed),
    }


def build_or_load_arena_corpus(
    *,
    root_dir: str = ROOT,
    cache_dir: str = DEFAULT_ARENA_DIR,
    domain_bytes: int = DOMAIN_TARGET_BYTES,
    bitexact_bytes: int = BITEXACT_TARGET_BYTES,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Deterministically build (once) or load (SHA-256 verified) the locked 4-domain arena corpus."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_json_path = os.path.join(cache_dir, "arena_corpus_cache.json")

    def _bin_path(dom: str) -> str:
        return os.path.join(cache_dir, f"arena_{dom}.bin")

    # 1. Attempt verified reload from disk cache
    if (not force_rebuild) and os.path.isfile(cache_json_path):
        try:
            with open(cache_json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if (
                meta.get("schema") == CORPUS_SCHEMA_VERSION
                and int(meta.get("domain_target_bytes", -1)) == int(domain_bytes)
                and int(meta.get("bitexact_target_bytes", -1)) == int(bitexact_bytes)
            ):
                loaded_domains: dict[str, bytes] = {}
                all_ok = True
                for dom in DOMAIN_ORDER:
                    bp = _bin_path(dom)
                    expected_sha = meta.get("domains", {}).get(dom, {}).get("sha256")
                    if not os.path.isfile(bp) or not expected_sha:
                        all_ok = False
                        break
                    with open(bp, "rb") as bf:
                        raw = bf.read()
                    if len(raw) != int(domain_bytes) or _sha256_bytes(raw) != expected_sha:
                        all_ok = False
                        break
                    loaded_domains[dom] = raw
                if all_ok:
                    bitexact_payloads: dict[str, bytes] = {}
                    for be_name, parent_dom in BITEXACT_DOMAINS:
                        be_bytes = _trim_exact_utf8_bytes(loaded_domains[parent_dom], int(bitexact_bytes))
                        if _sha256_bytes(be_bytes) != meta["bitexact_payloads"][be_name]["sha256"]:
                            all_ok = False
                            break
                        bitexact_payloads[be_name] = be_bytes
                if all_ok:
                    return {
                        "domains": loaded_domains,
                        "bitexact_payloads": bitexact_payloads,
                        "cache_meta": meta,
                        "cache_path": cache_json_path,
                        "rebuilt": False,
                    }
        except Exception:
            pass

    # 2. Deterministically build from real local corpora & persist atomically
    builders: dict[str, Callable[[str, int], tuple[bytes, dict[str, Any]]]] = {
        "enwik8_256kb": _build_enwik8_slice,
        "real_python_256kb": _build_real_python_slice,
        "real_json_256kb": _build_real_json_slice,
        "real_prose_256kb": _build_real_prose_slice,
    }

    domains_data: dict[str, bytes] = {}
    domains_meta: dict[str, Any] = {}
    concat_parts: list[bytes] = []

    for dom in DOMAIN_ORDER:
        raw, prov = builders[dom](root_dir, int(domain_bytes))
        assert len(raw) == int(domain_bytes), f"{dom}: expected {domain_bytes} B, got {len(raw)} B"
        raw.decode("utf-8")  # Strict UTF-8 invariant
        _write_bytes_atomic(_bin_path(dom), raw)
        cstats = _classical_stats(raw)
        domains_data[dom] = raw
        concat_parts.append(raw)
        domains_meta[dom] = {
            "bin_file": os.path.basename(_bin_path(dom)),
            "bytes": len(raw),
            "sha256": _sha256_bytes(raw),
            "provenance": prov,
            "classical": cstats,
        }

    overall_raw = b"".join(concat_parts)
    overall_classical = _classical_stats(overall_raw)
    # Also compute per-domain summed classical totals (apples-to-apples with independent 4-domain scoring)
    sum_lzma_b = sum(int(domains_meta[d]["classical"]["lzma9_bytes"]) for d in DOMAIN_ORDER)
    sum_gzip_b = sum(int(domains_meta[d]["classical"]["gzip9_bytes"]) for d in DOMAIN_ORDER)
    total_b = len(overall_raw)
    overall_classical["sum_per_domain_lzma9_bytes"] = sum_lzma_b
    overall_classical["sum_per_domain_lzma9_bpb"] = round(8.0 * sum_lzma_b / max(1, total_b), 5)
    overall_classical["sum_per_domain_lzma9_ratio"] = round(total_b / max(1, sum_lzma_b), 4)
    overall_classical["sum_per_domain_gzip9_bytes"] = sum_gzip_b
    overall_classical["sum_per_domain_gzip9_bpb"] = round(8.0 * sum_gzip_b / max(1, total_b), 5)
    overall_classical["sum_per_domain_gzip9_ratio"] = round(total_b / max(1, sum_gzip_b), 4)

    bitexact_payloads: dict[str, bytes] = {}
    bitexact_meta: dict[str, Any] = {}
    for be_name, parent_dom in BITEXACT_DOMAINS:
        be_raw = _trim_exact_utf8_bytes(domains_data[parent_dom], int(bitexact_bytes))
        assert len(be_raw) == int(bitexact_bytes)
        be_raw.decode("utf-8")
        bitexact_payloads[be_name] = be_raw
        bitexact_meta[be_name] = {
            "parent_domain": parent_dom,
            "bytes": len(be_raw),
            "sha256": _sha256_bytes(be_raw),
            "classical": _classical_stats(be_raw),
        }

    cache_meta: dict[str, Any] = {
        "schema": CORPUS_SCHEMA_VERSION,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lzma9_dict_bytes": LZMA9_DICT_BYTES,
        "domain_target_bytes": int(domain_bytes),
        "total_bytes": total_b,
        "total_sha256": _sha256_bytes(overall_raw),
        "bitexact_target_bytes": int(bitexact_bytes),
        "domains": domains_meta,
        "overall_classical": overall_classical,
        "bitexact_payloads": bitexact_meta,
    }
    _write_json_atomic(cache_json_path, cache_meta)

    return {
        "domains": domains_data,
        "bitexact_payloads": bitexact_payloads,
        "cache_meta": cache_meta,
        "cache_path": cache_json_path,
        "rebuilt": True,
    }


def slice_corpus_for_mode(
    full_corpus: dict[str, Any],
    *,
    domain_bytes: int,
    bitexact_bytes: int,
) -> dict[str, Any]:
    """Create a deterministic prefix view of the locked corpus for `--quick` or `--cpu-smoke`."""
    if (
        int(domain_bytes) == int(full_corpus["cache_meta"]["domain_target_bytes"])
        and int(bitexact_bytes) == int(full_corpus["cache_meta"]["bitexact_target_bytes"])
    ):
        return full_corpus

    sliced_domains: dict[str, bytes] = {}
    domains_meta: dict[str, Any] = {}
    concat_parts: list[bytes] = []
    for dom in DOMAIN_ORDER:
        raw = _trim_exact_utf8_bytes(full_corpus["domains"][dom], int(domain_bytes))
        sliced_domains[dom] = raw
        concat_parts.append(raw)
        domains_meta[dom] = {
            "bytes": len(raw),
            "sha256": _sha256_bytes(raw),
            "classical": _classical_stats(raw),
        }

    overall_raw = b"".join(concat_parts)
    overall_classical = _classical_stats(overall_raw)
    sum_lzma_b = sum(int(domains_meta[d]["classical"]["lzma9_bytes"]) for d in DOMAIN_ORDER)
    overall_classical["sum_per_domain_lzma9_bytes"] = sum_lzma_b
    overall_classical["sum_per_domain_lzma9_bpb"] = round(8.0 * sum_lzma_b / max(1, len(overall_raw)), 5)

    bitexact_payloads: dict[str, bytes] = {}
    bitexact_meta: dict[str, Any] = {}
    for be_name, parent_dom in BITEXACT_DOMAINS:
        be_raw = _trim_exact_utf8_bytes(sliced_domains[parent_dom], int(bitexact_bytes))
        bitexact_payloads[be_name] = be_raw
        bitexact_meta[be_name] = {
            "parent_domain": parent_dom,
            "bytes": len(be_raw),
            "sha256": _sha256_bytes(be_raw),
            "classical": _classical_stats(be_raw),
        }

    return {
        "domains": sliced_domains,
        "bitexact_payloads": bitexact_payloads,
        "cache_meta": {
            "schema": f"{CORPUS_SCHEMA_VERSION}_sliced",
            "domain_target_bytes": int(domain_bytes),
            "bitexact_target_bytes": int(bitexact_bytes),
            "total_bytes": len(overall_raw),
            "total_sha256": _sha256_bytes(overall_raw),
            "domains": domains_meta,
            "overall_classical": overall_classical,
            "bitexact_payloads": bitexact_meta,
        },
        "cache_path": full_corpus.get("cache_path"),
        "rebuilt": False,
    }


# ---------------------------------------------------------------------------
# 2. Anti-Gaming Validators (AC/Shannon Parity, Bit-Exactness, Causal Parity)
# ---------------------------------------------------------------------------


def validate_ac_shannon_parity(
    *,
    bitstream: bytes,
    raw_bytes_len: int,
    shannon_bpb: float | None,
    base_tol_bpb: float = AC_SHANNON_TOL_BPB,
) -> tuple[bool, dict[str, Any], str | None]:
    """Verify real `len(bitstream)` matches reported `shannon_bpb` (prevents fake bitstreams!).

    - For non-Q35S bitstreams: strictly enforces `|ac_bpb - shannon_bpb| <= 0.01`.
    - For verified `.q35s` multi-stream containers: unpacks the real bitstream header via
      `unpack_q35s_container(bitstream)`, verifies `total_bytes == len(bitstream)`, and enforces:
        * `ac_payload_bpb >= shannon_bpb - 0.01` (Shannon source-coding lower bound)
        * `|ac_payload_bpb - shannon_bpb| <= 0.01 + (10 * n_streams / raw_bytes_len if n_streams > 1 else 0)`
          (allows ONLY the irreducible `<= 10 bits/stream` byte-alignment flush of independent streams).
    """
    n_raw = max(1, int(raw_bytes_len))
    real_ac_bpb = 8.0 * float(len(bitstream)) / float(n_raw)
    info: dict[str, Any] = {
        "real_ac_bpb": round(real_ac_bpb, 5),
        "ac_payload_bpb": round(real_ac_bpb, 5),
        "is_q35s_container": False,
        "n_streams": 1,
        "header_bytes": 0,
        "tolerance_bpb": float(base_tol_bpb),
        "delta_bpb": None,
    }

    if len(bitstream) >= 4 and bitstream[:4] == b"Q35S":
        try:
            c = unpack_q35s_container(bitstream)
        except Exception as exc:
            return False, info, f"invalid_q35s_container:{exc}"
        if c.total_bytes != len(bitstream):
            return (
                False,
                info,
                f"q35s_trailing_bytes:header_plus_payload={c.total_bytes}!=len={len(bitstream)}",
            )
        ac_payload_bpb = 8.0 * float(c.payload_bytes) / float(n_raw)
        flush_margin = (10.0 * float(c.n_streams) / float(n_raw)) if c.n_streams > 1 else 0.0
        tol = float(base_tol_bpb) + flush_margin
        info.update({
            "is_q35s_container": True,
            "n_streams": int(c.n_streams),
            "header_bytes": int(c.header_bytes),
            "ac_payload_bpb": round(ac_payload_bpb, 5),
            "tolerance_bpb": round(tol, 5),
        })
        if shannon_bpb is not None:
            sb = float(shannon_bpb)
            if not (math.isfinite(sb) and sb > 0.0):
                return False, info, f"invalid_shannon_bpb:{shannon_bpb}"
            delta = abs(ac_payload_bpb - sb)
            info["delta_bpb"] = round(delta, 5)
            if ac_payload_bpb < sb - float(base_tol_bpb):
                return (
                    False,
                    info,
                    f"shannon_lower_bound_violation:ac_payload_bpb={ac_payload_bpb:.4f}<shannon_bpb={sb:.4f}-0.01",
                )
            if delta > tol:
                return (
                    False,
                    info,
                    f"ac_shannon_mismatch:delta={delta:.4f}>tol={tol:.4f}(ac_payload={ac_payload_bpb:.4f},shannon={sb:.4f})",
                )
        return True, info, None

    if shannon_bpb is not None:
        sb = float(shannon_bpb)
        if not (math.isfinite(sb) and sb > 0.0):
            return False, info, f"invalid_shannon_bpb:{shannon_bpb}"
        delta = abs(real_ac_bpb - sb)
        info["delta_bpb"] = round(delta, 5)
        if delta > float(base_tol_bpb):
            return (
                False,
                info,
                f"ac_shannon_mismatch:|ac_bpb({real_ac_bpb:.4f})-shannon_bpb({sb:.4f})|={delta:.4f}>{base_tol_bpb:.4f}",
            )
    return True, info, None


def validate_prefix_causal_parity(
    *,
    domain_label: str,
    scored_bpb: float,
    real_ac_payload_bpb: float,
    real_ac_total_bpb: float,
    n_streams: int,
) -> tuple[bool, str | None]:
    """Verify `score_domain_tokens` on the `16 KB` prefix cannot lie or peek relative to real bitstream."""
    if not (math.isfinite(scored_bpb) and 0.05 <= scored_bpb <= 16.0):
        return False, f"causal_prefix_out_of_range({domain_label}):scored_bpb={scored_bpb}"
    # Context-fragmentation allowance scales logarithmically with parallel stream count B:
    # B=1 -> <= 0.15 bpb; B=64 -> <= 1.47 bpb (structured JSON 78-token cold-start vs 2048-token context gap).
    max_context_gap = 0.15 + 0.22 * math.log2(max(1, int(n_streams)))
    min_ratio_floor = 0.25 * float(real_ac_payload_bpb)
    if scored_bpb < min_ratio_floor:
        return (
            False,
            f"causal_prefix_implausibly_low({domain_label}):scored={scored_bpb:.4f}<0.25*ac_payload({real_ac_payload_bpb:.4f})",
        )
    if (float(real_ac_payload_bpb) - float(scored_bpb)) > max_context_gap:
        return (
            False,
            f"causal_prefix_gap_exceeded({domain_label}):ac_payload({real_ac_payload_bpb:.4f})-scored({scored_bpb:.4f})>{max_context_gap:.4f}",
        )
    if float(scored_bpb) > float(real_ac_total_bpb) + 0.50:
        return (
            False,
            f"causal_prefix_above_real_ac({domain_label}):scored={scored_bpb:.4f}>ac_total({real_ac_total_bpb:.4f})+0.50",
        )
    return True, None


# ---------------------------------------------------------------------------
# 3. Leaderboard, History JSONL, and Automatic Pareto Snapshot Archiving
# ---------------------------------------------------------------------------


def _load_history_records(history_path: str) -> list[dict[str, Any]]:
    if not os.path.isfile(history_path):
        return []
    out: list[dict[str, Any]] = []
    with open(history_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                if isinstance(rec, dict):
                    out.append(rec)
            except Exception:
                continue
    return out


def compute_pareto_frontiers(history: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any] | None]:
    """Compute the 4 Pareto best records strictly from `mode == 'full'` and `status == 'PASS'` runs."""
    eligible = [
        r for r in history
        if r.get("mode") == "full" and r.get("status") == "PASS"
    ]
    if not eligible:
        return {
            "best_composite": None,
            "best_bpb": None,
            "best_dec_tok_s": None,
            "best_enc_tok_s": None,
        }
    return {
        "best_composite": max(eligible, key=lambda r: float(r.get("composite_score", -1.0))),
        "best_bpb": min(eligible, key=lambda r: float(r.get("overall_bpb", float("inf")))),
        "best_dec_tok_s": max(eligible, key=lambda r: float(r.get("dec_tok_s", -1.0))),
        "best_enc_tok_s": max(eligible, key=lambda r: float(r.get("enc_tok_s", -1.0))),
    }


def record_arena_result(
    result: dict[str, Any],
    *,
    out_dir: str = DEFAULT_ARENA_DIR,
    candidate_path: str | None = DEFAULT_CANDIDATE_PATH,
) -> dict[str, Any]:
    """Append result to `history.jsonl` + `leaderboard.tsv` and snapshot new `mode=full` Pareto records."""
    os.makedirs(out_dir, exist_ok=True)
    history_path = os.path.join(out_dir, "history.jsonl")
    leaderboard_path = os.path.join(out_dir, "leaderboard.tsv")
    pareto_path = os.path.join(out_dir, "pareto_best.json")
    snapshots_dir = os.path.join(out_dir, "snapshots")

    prior_history = _load_history_records(history_path)
    iter_num = len(prior_history)
    prior_best = compute_pareto_frontiers(prior_history)

    records_set: list[str] = []
    if result.get("mode") == "full" and result.get("status") == "PASS":
        comp = float(result["composite_score"])
        bpb = float(result["overall_bpb"])
        dec_s = float(result["dec_tok_s"])
        enc_s = float(result["enc_tok_s"])

        if prior_best["best_composite"] is None or comp > float(prior_best["best_composite"]["composite_score"]):
            records_set.append("best_composite")
        if prior_best["best_bpb"] is None or bpb < float(prior_best["best_bpb"]["overall_bpb"]):
            records_set.append("best_bpb")
        if prior_best["best_dec_tok_s"] is None or dec_s > float(prior_best["best_dec_tok_s"]["dec_tok_s"]):
            records_set.append("best_dec_tok_s")
        if prior_best["best_enc_tok_s"] is None or enc_s > float(prior_best["best_enc_tok_s"]["enc_tok_s"]):
            records_set.append("best_enc_tok_s")

    snapshot_rel = ""
    if records_set and candidate_path and os.path.isfile(candidate_path):
        os.makedirs(snapshots_dir, exist_ok=True)
        snap_name = f"iter_{iter_num:03d}_{_safe_tag(str(result.get('tag', 'run')))}_candidate_codec.py"
        snap_abs = os.path.join(snapshots_dir, snap_name)
        shutil.copy2(candidate_path, snap_abs)
        snapshot_rel = f"snapshots/{snap_name}"

    entry = dict(result)
    entry["iter"] = iter_num
    entry["records_set"] = records_set
    entry["snapshot_file"] = snapshot_rel

    # Append to history.jsonl
    with open(history_path, "a", encoding="utf-8") as hf:
        hf.write(json.dumps(entry) + "\n")
        hf.flush()
        os.fsync(hf.fileno())

    # Append to leaderboard.tsv
    write_header = (not os.path.isfile(leaderboard_path)) or (os.path.getsize(leaderboard_path) == 0)
    row_map = {
        "iter": str(iter_num),
        "timestamp_utc": str(entry.get("timestamp_utc", "")),
        "mode": str(entry.get("mode", "")),
        "tag": str(entry.get("tag", "")),
        "status": str(entry.get("status", "")),
        "variant": str(entry.get("variant", "")),
        "composite_score": f"{float(entry.get('composite_score', 0.0)):.4f}",
        "overall_bpb": f"{float(entry.get('overall_bpb', 0.0)):.5f}",
        "overall_ratio": f"{float(entry.get('overall_ratio', 0.0)):.4f}",
        "vs_lzma9_x": f"{float(entry.get('vs_lzma9_x', 0.0)):.4f}",
        "enwik8_bpb": f"{float(entry.get('enwik8_bpb', 0.0)):.5f}",
        "python_bpb": f"{float(entry.get('python_bpb', 0.0)):.5f}",
        "json_bpb": f"{float(entry.get('json_bpb', 0.0)):.5f}",
        "prose_bpb": f"{float(entry.get('prose_bpb', 0.0)):.5f}",
        "enc_tok_s": f"{float(entry.get('enc_tok_s', 0.0)):.2f}",
        "dec_tok_s": f"{float(entry.get('dec_tok_s', 0.0)):.2f}",
        "enc_ac_tok_s": f"{float(entry.get('enc_ac_tok_s', 0.0)):.2f}",
        "bitexact_pass": str(entry.get("bitexact_pass", "0/3")),
        "peak_vram_mb": f"{float(entry.get('peak_vram_mb', 0.0)):.1f}",
        "peak_vram_alloc_mb": f"{float(entry.get('peak_vram_alloc_mb', 0.0)):.1f}",
        "peak_vram_res_mb": f"{float(entry.get('peak_vram_res_mb', 0.0)):.1f}",
        "wall_s": f"{float(entry.get('wall_s', 0.0)):.2f}",
        "records_set": ",".join(records_set) if records_set else "-",
        "snapshot_file": snapshot_rel or "-",
        "fail_reason": str(entry.get("fail_reason", "") or "-").replace("\t", " ").replace("\n", " "),
    }
    with open(leaderboard_path, "a", encoding="utf-8") as lf:
        if write_header:
            lf.write("\t".join(LEADERBOARD_COLUMNS) + "\n")
        lf.write("\t".join(row_map[c] for c in LEADERBOARD_COLUMNS) + "\n")
        lf.flush()
        os.fsync(lf.fileno())

    # Update pareto_best.json strictly from mode=full PASS runs
    updated_frontiers = compute_pareto_frontiers(prior_history + [entry])
    compact_frontiers: dict[str, Any] = {}
    for k, rec in updated_frontiers.items():
        if rec is None:
            compact_frontiers[k] = None
        else:
            compact_frontiers[k] = {
                "iter": rec.get("iter"),
                "tag": rec.get("tag"),
                "variant": rec.get("variant"),
                "composite_score": rec.get("composite_score"),
                "overall_bpb": rec.get("overall_bpb"),
                "overall_ratio": rec.get("overall_ratio"),
                "dec_tok_s": rec.get("dec_tok_s"),
                "enc_tok_s": rec.get("enc_tok_s"),
                "peak_vram_mb": rec.get("peak_vram_mb"),
                "snapshot_file": rec.get("snapshot_file"),
            }
    _write_json_atomic(pareto_path, compact_frontiers)
    return entry


# ---------------------------------------------------------------------------
# 4. Core Gatekeeper Evaluation Engine
# ---------------------------------------------------------------------------


def preflight_compile_candidate(candidate_path: str = DEFAULT_CANDIDATE_PATH) -> tuple[bool, str | None]:
    """Verify candidate Python file compiles cleanly before importing."""
    try:
        py_compile.compile(candidate_path, doraise=True)
        return True, None
    except Exception as exc:
        return False, f"py_compile_error:{exc}"


@torch.no_grad()
def evaluate_candidate(
    model: Any,
    tok: Any,
    candidate_module: Any,
    corpus: dict[str, Any],
    *,
    mode: str = "full",
    tag: str = "manual",
    out_dir: str = DEFAULT_ARENA_DIR,
    candidate_path: str | None = DEFAULT_CANDIDATE_PATH,
    vram_limit_mb: float = PEAK_VRAM_LIMIT_MB,
    peak_vram_probe: Callable[[], tuple[float, float]] | None = None,
    record_results: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the full immutable gatekeeper suite against `candidate_module`."""
    t_start = time.perf_counter()
    timestamp_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dev = _infer_model_device(model)

    peak_alloc_mb = 0.0
    peak_res_mb = 0.0

    def _sample_vram() -> tuple[float, float]:
        nonlocal peak_alloc_mb, peak_res_mb
        if peak_vram_probe is not None:
            a, r = peak_vram_probe()
        elif dev.type == "cuda":
            a = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)
            r = torch.cuda.max_memory_reserved(dev) / (1024.0 ** 2)
        else:
            a, r = 0.0, 0.0
        peak_alloc_mb = max(peak_alloc_mb, float(a))
        peak_res_mb = max(peak_res_mb, float(r))
        return peak_alloc_mb, peak_res_mb

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    fail_reasons: list[str] = []
    bitexact_results: dict[str, Any] = {}
    domain_results: dict[str, Any] = {}
    prefix_parity_results: dict[str, Any] = {}
    variant_name = "unknown"
    state: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Step 1: Candidate State Preparation
    # ------------------------------------------------------------------
    try:
        state = candidate_module.prepare_codec_state(model, tok)
        if not isinstance(state, dict):
            state = {}
        variant_name = str(state.get("active_variant", state.get("requested_variant", "unknown")))
    except Exception as exc:
        fail_reasons.append(f"prepare_codec_state_error:{type(exc).__name__}:{exc}")
    _sample_vram()

    # ------------------------------------------------------------------
    # Step 2: Hard Gate 1 — Cryptographic Bit-Exactness (3/3 SHA256 = True)
    # ------------------------------------------------------------------
    bitexact_ok_count = 0
    dec_tok_s_list: list[float] = []
    enc_ac_tok_s_list: list[float] = []

    if not fail_reasons:
        for idx_be, (be_name, parent_dom) in enumerate(BITEXACT_DOMAINS):
            payload = corpus["bitexact_payloads"][be_name]
            orig_sha = _sha256_bytes(payload)
            n_raw = len(payload)

            _cleanup_device(dev)
            _sync_device(dev)
            t_be0 = time.perf_counter()
            try:
                res = candidate_module.encode_and_decode_bitexact(
                    model, tok, payload, be_name, state
                )
            except Exception as exc:
                fail_reasons.append(f"bitexact_exception({be_name}):{type(exc).__name__}:{exc}")
                bitexact_results[be_name] = {"status": "exception", "error": str(exc)}
                _sample_vram()
                continue
            _sync_device(dev)
            be_wall_s = time.perf_counter() - t_be0
            _sample_vram()

            if not isinstance(res, dict):
                fail_reasons.append(f"bitexact_invalid_return({be_name})")
                continue

            bitstream = res.get("bitstream")
            recovered = res.get("recovered_bytes")
            if not isinstance(bitstream, (bytes, bytearray)) or len(bitstream) == 0:
                fail_reasons.append(f"bitexact_missing_bitstream({be_name})")
                continue
            if not isinstance(recovered, (bytes, bytearray)):
                fail_reasons.append(f"bitexact_missing_recovered_bytes({be_name})")
                continue

            bs_bytes = bytes(bitstream)
            rec_bytes = bytes(recovered)
            rec_sha = _sha256_bytes(rec_bytes)
            bytes_exact = (rec_bytes == payload)
            sha_exact = bytes_exact and (rec_sha == orig_sha)

            # Independent zero-leakage decode(bitstream) verification on first payload when exposed
            standalone_dec_ok = True
            if idx_be == 0 and hasattr(candidate_module, "decode_bitexact"):
                try:
                    _sync_device(dev)
                    sdec = candidate_module.decode_bitexact(model, tok, bs_bytes, be_name, state)
                    _sync_device(dev)
                    srec = bytes(sdec["recovered_bytes"]) if isinstance(sdec, dict) else bytes(sdec)
                    standalone_dec_ok = (srec == payload) and (_sha256_bytes(srec) == orig_sha)
                    if not standalone_dec_ok:
                        fail_reasons.append(f"standalone_decode_mismatch({be_name})")
                except Exception as exc:
                    standalone_dec_ok = False
                    fail_reasons.append(f"standalone_decode_error({be_name}):{type(exc).__name__}:{exc}")
                _sample_vram()

            # Real compressed length measured strictly by gatekeeper!
            compressed_bytes = len(bs_bytes)
            real_ac_bpb = 8.0 * float(compressed_bytes) / float(max(1, n_raw))

            shannon_bpb_rep = res.get("shannon_bpb")
            parity_ok, parity_info, parity_err = validate_ac_shannon_parity(
                bitstream=bs_bytes,
                raw_bytes_len=n_raw,
                shannon_bpb=shannon_bpb_rep,
                base_tol_bpb=AC_SHANNON_TOL_BPB,
            )

            if not sha_exact:
                fail_reasons.append(
                    f"sha256_mismatch({be_name}):orig={orig_sha[:12]}!=dec={rec_sha[:12]}"
                )
            if not parity_ok and parity_err:
                fail_reasons.append(f"parity_fail({be_name}):{parity_err}")

            n_tok_be = int(res.get("n_tokens") or len(tok.encode(payload.decode("utf-8"), add_special_tokens=False)))
            dec_ts = float(res.get("dec_tok_s", 0.0) or 0.0)
            enc_ts = float(res.get("enc_tok_s", 0.0) or 0.0)

            # Anti-gaming throughput ceiling: combined encode+decode cannot claim <1% of gatekeeper wall time
            max_plausible_tok_s = float(n_tok_be) / max(1e-5, be_wall_s * 0.02)
            if dec_ts <= 0.0 or not math.isfinite(dec_ts):
                dec_ts = float(n_tok_be) / max(1e-5, be_wall_s)
            elif dec_ts > max_plausible_tok_s:
                fail_reasons.append(
                    f"implausible_dec_tok_s({be_name}):{dec_ts:.1f}>{max_plausible_tok_s:.1f}"
                )
            if enc_ts <= 0.0 or not math.isfinite(enc_ts):
                enc_ts = float(n_tok_be) / max(1e-5, be_wall_s)
            elif enc_ts > max_plausible_tok_s:
                fail_reasons.append(
                    f"implausible_enc_tok_s({be_name}):{enc_ts:.1f}>{max_plausible_tok_s:.1f}"
                )

            if sha_exact and standalone_dec_ok and parity_ok:
                bitexact_ok_count += 1
            dec_tok_s_list.append(dec_ts)
            enc_ac_tok_s_list.append(enc_ts)

            bitexact_results[be_name] = {
                "parent_domain": parent_dom,
                "raw_bytes": n_raw,
                "compressed_bytes": compressed_bytes,
                "n_tokens": n_tok_be,
                "sha256_orig": orig_sha,
                "sha256_dec": rec_sha,
                "sha256_exact": bool(sha_exact),
                "standalone_decode_exact": bool(standalone_dec_ok),
                "real_ac_bpb": round(real_ac_bpb, 5),
                "ac_payload_bpb": parity_info["ac_payload_bpb"],
                "shannon_bpb": round(float(shannon_bpb_rep), 5) if shannon_bpb_rep is not None else None,
                "parity_ok": bool(parity_ok),
                "parity_info": parity_info,
                "enc_ac_tok_s": round(enc_ts, 2),
                "dec_tok_s": round(dec_ts, 2),
                "wall_s": round(be_wall_s, 3),
            }

            if verbose:
                print(
                    f"  [Gate1 {be_name}] sha256={sha_exact} len={compressed_bytes:,}B "
                    f"ac_bpb={real_ac_bpb:.4f} dec={dec_ts:.1f} tok/s enc={enc_ts:.1f} tok/s",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # Step 3: Causal 16 KB Prefix Parity Spot-Check & 4-Domain Streaming Suite
    # ------------------------------------------------------------------
    if not fail_reasons:
        # 3a. Spot-check causal scoring parity on the exact locked 16 KB payloads
        for be_name, parent_dom in BITEXACT_DOMAINS:
            payload = corpus["bitexact_payloads"][be_name]
            be_ids = [int(x) for x in tok.encode(payload.decode("utf-8"), add_special_tokens=False)]
            try:
                _sync_device(dev)
                sc_pre = candidate_module.score_domain_tokens(
                    model, tok, be_ids, payload, f"{parent_dom}_prefix_check", state
                )
                _sync_device(dev)
            except Exception as exc:
                fail_reasons.append(f"prefix_score_error({be_name}):{type(exc).__name__}:{exc}")
                _sample_vram()
                continue
            _sample_vram()

            scored_pre_bpb = float(sc_pre.get("effective_bpb", sc_pre.get("shannon_bpb", float("nan"))))
            be_info = bitexact_results[be_name]
            n_streams_be = int(be_info["parity_info"].get("n_streams", 1))
            ok_pre, err_pre = validate_prefix_causal_parity(
                domain_label=be_name,
                scored_bpb=scored_pre_bpb,
                real_ac_payload_bpb=float(be_info["ac_payload_bpb"]),
                real_ac_total_bpb=float(be_info["real_ac_bpb"]),
                n_streams=n_streams_be,
            )
            prefix_parity_results[be_name] = {
                "scored_bpb": round(scored_pre_bpb, 5) if math.isfinite(scored_pre_bpb) else None,
                "real_ac_payload_bpb": be_info["ac_payload_bpb"],
                "real_ac_total_bpb": be_info["real_ac_bpb"],
                "n_streams": n_streams_be,
                "parity_ok": bool(ok_pre),
                "error": err_pre,
            }
            if not ok_pre and err_pre:
                fail_reasons.append(err_pre)

        # 3b. Score all 4 locked 256 KB domains
        total_raw_bytes = 0
        total_effective_bits = 0.0
        total_scored_tokens = 0
        total_score_s = 0.0

        for dom in DOMAIN_ORDER:
            raw = corpus["domains"][dom]
            dom_ids = [int(x) for x in tok.encode(raw.decode("utf-8"), add_special_tokens=False)]
            _cleanup_device(dev)
            _sync_device(dev)
            t_d0 = time.perf_counter()
            try:
                sc = candidate_module.score_domain_tokens(model, tok, dom_ids, raw, dom, state)
            except Exception as exc:
                fail_reasons.append(f"score_domain_error({dom}):{type(exc).__name__}:{exc}")
                _sample_vram()
                continue
            _sync_device(dev)
            dom_wall_s = time.perf_counter() - t_d0
            _sample_vram()

            eff_bpb = float(sc.get("effective_bpb", float("nan")))
            sh_bpb = float(sc.get("shannon_bpb", eff_bpb))
            n_tok_d = int(sc.get("n_tokens", len(dom_ids)))
            all_finite = bool(sc.get("all_finite", True))
            if not (all_finite and math.isfinite(eff_bpb) and eff_bpb > 0.05):
                fail_reasons.append(f"invalid_domain_bpb({dom}):eff_bpb={eff_bpb},finite={all_finite}")
                continue
            if n_tok_d != len(dom_ids):
                fail_reasons.append(f"token_count_mismatch({dom}):reported={n_tok_d}!=actual={len(dom_ids)}")
                continue

            # Use gatekeeper wall-clock or reported forward_s (clamped so reported cannot undercut wall time!)
            rep_enc_tok_s = float(sc.get("enc_tok_s", 0.0) or 0.0)
            gate_enc_tok_s = float(n_tok_d) / max(1e-6, dom_wall_s)
            if rep_enc_tok_s <= 0.0 or not math.isfinite(rep_enc_tok_s):
                used_enc_tok_s = gate_enc_tok_s
                used_s = dom_wall_s
            else:
                # Cap reported throughput at 1.15x gatekeeper wall-clock throughput to prevent fake timing
                used_enc_tok_s = min(rep_enc_tok_s, gate_enc_tok_s * 1.15)
                used_s = float(n_tok_d) / max(1e-6, used_enc_tok_s)

            total_raw_bytes += len(raw)
            total_effective_bits += eff_bpb * float(len(raw))
            total_scored_tokens += n_tok_d
            total_score_s += used_s

            dom_lz_bpb = float(corpus["cache_meta"]["domains"][dom]["classical"]["lzma9_bpb"])
            domain_results[dom] = {
                "raw_bytes": len(raw),
                "n_tokens": n_tok_d,
                "shannon_bpb": round(sh_bpb, 5),
                "effective_bpb": round(eff_bpb, 5),
                "ratio": round(8.0 / eff_bpb, 4),
                "lzma9_bpb": dom_lz_bpb,
                "vs_lzma9_x": round(dom_lz_bpb / eff_bpb, 4),
                "enc_tok_s": round(used_enc_tok_s, 2),
                "wall_s": round(dom_wall_s, 3),
            }
            if verbose:
                print(
                    f"  [Domain {dom}] bpb={eff_bpb:.4f} ({8.0/eff_bpb:.2f}x, "
                    f"{dom_lz_bpb/eff_bpb:.2f}x lzma-9) enc={used_enc_tok_s:.1f} tok/s",
                    flush=True,
                )
    else:
        total_raw_bytes = 0
        total_effective_bits = 0.0
        total_scored_tokens = 0
        total_score_s = 0.0

    # ------------------------------------------------------------------
    # Step 4: Hard Gate 2 — Peak VRAM Guard (< 6,200 MB)
    # ------------------------------------------------------------------
    _sample_vram()
    peak_vram_mb = max(peak_alloc_mb, peak_res_mb)
    if peak_vram_mb >= float(vram_limit_mb):
        fail_reasons.append(
            f"peak_vram_exceeded:{peak_vram_mb:.1f}MB>={float(vram_limit_mb):.1f}MB"
        )

    if bitexact_ok_count != len(BITEXACT_DOMAINS) and not any(
        r.startswith(("prepare_codec_state_error", "sha256_mismatch", "bitexact_", "parity_fail", "standalone_decode_"))
        for r in fail_reasons
    ):
        fail_reasons.append(f"bitexact_incomplete:{bitexact_ok_count}/{len(BITEXACT_DOMAINS)}")

    # ------------------------------------------------------------------
    # Step 5: Aggregate Pareto Metrics & Persist
    # ------------------------------------------------------------------
    overall_bpb = (total_effective_bits / float(total_raw_bytes)) if total_raw_bytes > 0 else 0.0
    overall_ratio = (8.0 / overall_bpb) if overall_bpb > 0.0 else 0.0
    lzma9_overall_bpb = float(
        corpus["cache_meta"]["overall_classical"].get(
            "sum_per_domain_lzma9_bpb",
            corpus["cache_meta"]["overall_classical"]["lzma9_bpb"],
        )
    )
    vs_lzma9_x = (lzma9_overall_bpb / overall_bpb) if overall_bpb > 0.0 else 0.0
    enc_tok_s = (float(total_scored_tokens) / max(1e-6, total_score_s)) if total_scored_tokens > 0 else 0.0
    dec_tok_s = (sum(dec_tok_s_list) / len(dec_tok_s_list)) if dec_tok_s_list else 0.0
    enc_ac_tok_s = (sum(enc_ac_tok_s_list) / len(enc_ac_tok_s_list)) if enc_ac_tok_s_list else 0.0

    passed = (len(fail_reasons) == 0)
    composite = compute_composite_score(
        overall_bpb=overall_bpb,
        dec_tok_s=dec_tok_s,
        enc_tok_s=enc_tok_s,
    ) if passed else 0.0

    wall_s = time.perf_counter() - t_start
    result: dict[str, Any] = {
        "timestamp_utc": timestamp_utc,
        "mode": str(mode),
        "tag": str(tag),
        "status": "PASS" if passed else "FAIL",
        "variant": variant_name,
        "codec_name": str(state.get("codec_name", "unknown")),
        "codec_version": str(state.get("codec_version", "unknown")),
        "composite_score": round(composite, 5),
        "overall_bpb": round(overall_bpb, 5),
        "overall_ratio": round(overall_ratio, 4),
        "vs_lzma9_x": round(vs_lzma9_x, 4),
        "enwik8_bpb": round(float(domain_results.get("enwik8_256kb", {}).get("effective_bpb", 0.0)), 5),
        "python_bpb": round(float(domain_results.get("real_python_256kb", {}).get("effective_bpb", 0.0)), 5),
        "json_bpb": round(float(domain_results.get("real_json_256kb", {}).get("effective_bpb", 0.0)), 5),
        "prose_bpb": round(float(domain_results.get("real_prose_256kb", {}).get("effective_bpb", 0.0)), 5),
        "enc_tok_s": round(enc_tok_s, 2),
        "dec_tok_s": round(dec_tok_s, 2),
        "enc_ac_tok_s": round(enc_ac_tok_s, 2),
        "bitexact_pass": f"{bitexact_ok_count}/{len(BITEXACT_DOMAINS)}",
        "peak_vram_mb": round(peak_vram_mb, 1),
        "peak_vram_alloc_mb": round(peak_alloc_mb, 1),
        "peak_vram_res_mb": round(peak_res_mb, 1),
        "vram_limit_mb": float(vram_limit_mb),
        "wall_s": round(wall_s, 2),
        "fail_reason": "; ".join(fail_reasons),
        "bitexact_details": bitexact_results,
        "prefix_parity_details": prefix_parity_results,
        "domain_details": domain_results,
    }

    if record_results:
        result = record_arena_result(result, out_dir=out_dir, candidate_path=candidate_path)

    if verbose:
        print(
            f"\n=== [ARENA {result['status']}] iter={result.get('iter', '-')} mode={mode} tag={tag} "
            f"variant={variant_name} ===",
            flush=True,
        )
        print(
            f"  composite={result['composite_score']:.4f} | overall_bpb={result['overall_bpb']:.4f} "
            f"({result['overall_ratio']:.2f}x, {result['vs_lzma9_x']:.2f}x lzma-9) | "
            f"enc={result['enc_tok_s']:.1f} tok/s | dec={result['dec_tok_s']:.1f} tok/s",
            flush=True,
        )
        print(
            f"  bitexact={result['bitexact_pass']} | peak_vram={result['peak_vram_mb']:.1f} MB "
            f"(alloc={result['peak_vram_alloc_mb']:.1f}, res={result['peak_vram_res_mb']:.1f}) | "
            f"records={result.get('records_set', [])} | wall={result['wall_s']:.2f}s",
            flush=True,
        )
        if result["fail_reason"]:
            print(f"  FAIL_REASON: {result['fail_reason']}", flush=True)

    return result


# ---------------------------------------------------------------------------
# 5. CLI Entry Point (Lazy GPU Imports Strictly Inside `main()`)
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Immutable Gatekeeper Benchmark for the Autonomous Compression Optimization Arena "
            "(1.00 MiB 4-domain real corpus + 3x16 KB SHA-256 bit-exact gate + <6.2 GB VRAM guard)"
        )
    )
    ap.add_argument("--tag", default="manual", help="Short label for this experiment iteration")
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Run fast 64 KB x 4 prototype mode (marked mode=quick; never pollutes mode=full Pareto records)",
    )
    ap.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="Run full mock end-to-end test on pure CPU (< 10s, zero CUDA calls)",
    )
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--lm-head-mode", default="w8", choices=("w8", "bf16"))
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for leaderboard/history/snapshots (defaults to results/compression_arena, "
             "or results/compression_arena/cpu_smoke under --cpu-smoke)",
    )
    ap.add_argument(
        "--cache-dir",
        default=DEFAULT_ARENA_DIR,
        help="Directory for locked 1.00 MiB arena_corpus_cache.json/.bin",
    )
    ap.add_argument(
        "--candidate-path",
        default=DEFAULT_CANDIDATE_PATH,
        help="Path to candidate_codec.py for py_compile preflight and Pareto snapshotting",
    )
    ap.add_argument("--vram-limit-mb", type=float, default=PEAK_VRAM_LIMIT_MB)
    ap.add_argument("--force-rebuild-corpus", action="store_true")
    args = ap.parse_args(argv)

    mode = "cpu_smoke" if args.cpu_smoke else ("quick" if args.quick else "full")
    out_dir = args.out_dir or (
        os.path.join(DEFAULT_ARENA_DIR, "cpu_smoke") if args.cpu_smoke else DEFAULT_ARENA_DIR
    )

    # 1. Preflight `py_compile` on candidate_codec.py BEFORE importing it!
    ok_compile, compile_err = preflight_compile_candidate(args.candidate_path)
    if not ok_compile:
        fail_entry = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mode": mode,
            "tag": args.tag,
            "status": "FAIL",
            "variant": "compile_error",
            "composite_score": 0.0,
            "overall_bpb": 0.0,
            "overall_ratio": 0.0,
            "vs_lzma9_x": 0.0,
            "enwik8_bpb": 0.0,
            "python_bpb": 0.0,
            "json_bpb": 0.0,
            "prose_bpb": 0.0,
            "enc_tok_s": 0.0,
            "dec_tok_s": 0.0,
            "enc_ac_tok_s": 0.0,
            "bitexact_pass": "0/3",
            "peak_vram_mb": 0.0,
            "peak_vram_alloc_mb": 0.0,
            "peak_vram_res_mb": 0.0,
            "wall_s": 0.0,
            "fail_reason": str(compile_err),
        }
        record_arena_result(fail_entry, out_dir=out_dir, candidate_path=args.candidate_path)
        print(f"[ARENA FAIL] {compile_err}", file=sys.stderr, flush=True)
        return 1

    # 2. Import candidate codec cleanly
    candidate_module = importlib.import_module("compression_lab.candidate_codec")
    importlib.reload(candidate_module)

    # 3. Build or load locked 1.00 MiB real corpus (cached by SHA-256)
    full_corpus = build_or_load_arena_corpus(
        root_dir=ROOT,
        cache_dir=args.cache_dir,
        domain_bytes=DOMAIN_TARGET_BYTES,
        bitexact_bytes=BITEXACT_TARGET_BYTES,
        force_rebuild=bool(args.force_rebuild_corpus),
    )

    if args.cpu_smoke:
        corpus = slice_corpus_for_mode(
            full_corpus,
            domain_bytes=CPU_SMOKE_DOMAIN_BYTES,
            bitexact_bytes=CPU_SMOKE_BITEXACT_BYTES,
        )
        from eval_track_c2p_100mb_1gb_scaling import _ExactBytePairMockTokenizer
        from eval_track_c2q_self_healed_logic_compressor import MockSwiGLULM

        tok = _ExactBytePairMockTokenizer()
        model = MockSwiGLULM(vocab_size=tok.vocab_size, d_model=32, num_heads=2, d_ff=64, num_layers=2)
        model.eval()
    else:
        corpus = (
            slice_corpus_for_mode(
                full_corpus,
                domain_bytes=QUICK_DOMAIN_BYTES,
                bitexact_bytes=QUICK_BITEXACT_BYTES,
            )
            if args.quick
            else full_corpus
        )
        # Lazy-import GPU/Marlin engine ONLY in real GPU mode!
        from fast_qwen35_engine import load_fast_qwen35_marlin

        torch.cuda.reset_peak_memory_stats()
        model, tok = load_fast_qwen35_marlin(
            args.model_dir,
            lm_head_mode=args.lm_head_mode,
            cpu_embed_tokens=True,
            group_size=64,
            dtype=torch.bfloat16,
            device="cuda",
        )
        model.eval()

    res = evaluate_candidate(
        model,
        tok,
        candidate_module,
        corpus,
        mode=mode,
        tag=args.tag,
        out_dir=out_dir,
        candidate_path=args.candidate_path,
        vram_limit_mb=float(args.vram_limit_mb),
        record_results=True,
        verbose=True,
    )
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
