"""Stage D-14 (`Track C-2o`): Multi-Megabyte (`10 MB`, `~2.7M`-Token) Scaling, Flat `O(1)` VRAM
Drift Audit & Throughput Extrapolation (`eval_track_c2o_10mb_scaling_drift.py`).

Constructs a real, deterministic, non-repeating `10,000,000 B` (`10 MB`, `~2.5–2.7M` tokens)
Multi-Domain Mega-Stream (zero synthetic repeating junk!) from five distinct domains:
  1. Official `data/enwik8_1mb.bin` (Matt Mahoney Hutter Prize Wikipedia XML) — `1,000,000 B` (10%)
  2. Unique non-overlapping real math/code/science records from `data/authentic_mix.jsonl` — `5,000,000 B` (50%)
  3. Unique repository Python & Markdown source files — `1,500,000 B` (15%)
  4. Fresh deterministic multi-service JSONL telemetry logs — `1,500,000 B` (15%)
  5. Fresh deterministic time-series observability CSV metrics — `1,000,000 B` (10%)

Benchmarks:
  - **Classical Baselines on full `10,000,000 B`:** `gzip -9`, `bz2 -9`, and `lzma -9` (explicit
    64 MiB dictionary!) with exact compressed bytes, ratio, bpb, encode/decode timing, and
    `SHA-256 == EXACT` verification, plus per-MB cumulative & marginal `lzma -9` anchors.
  - **Continuous Multi-MB Streaming Neural Scaling & Drift Audit (`MB_1 .. MB_10`):**
      1. `chunk_reset_4k_neural_ppm`: `chunk_reset_4k` (`4096t` resets) + full `Neural-PPM` stack
      2. `o1_salience_v2_dedup_neural_ppm`: `o1_salience_v2_dedup` (`sink=64, window=512, m_sal=128,
         fold_trigger=128`, `22.7 MB` fixed `O(1)` KV) + full `Neural-PPM` stack
    Uses `prefill_chunk=512` backbone throughput with `lm_head_slice=64` chunked projection so
    peak VRAM stays strictly `< 4.5 GB`, saving an atomic JSON checkpoint after EVERY single 1 MB
    milestone (`MB_1 .. MB_10`) with `--resume` support and full flat-VRAM / zero-drift / throughput
    extrapolation audit!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u \\
      eval_track_c2o_10mb_scaling_drift.py --target-mb 10 --resume \\
      --out results/intelligence/qwen35_track_c2o_10mb_scaling_drift.json
"""
from __future__ import annotations

import argparse
import array
import bz2
import gc
import gzip
import hashlib
import json
import lzma
import math
import os
import random
import sys
import time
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

# Explicit 64 MiB LZMA2 preset-9 dictionary filter (official maximum XZ preset-9 dict)
LZMA9_DICT_BYTES: int = 64 * 1024 * 1024
_LZMA9_FILTERS: list[dict[str, Any]] = [
    {"id": lzma.FILTER_LZMA2, "preset": 9, "dict_size": LZMA9_DICT_BYTES},
]

DEFAULT_ARM_NAMES: tuple[str, ...] = (
    "chunk_reset_4k_neural_ppm",
    "o1_salience_v2_dedup_neural_ppm",
)

# Exact 5-domain composition shares (10% + 50% + 15% + 15% + 10% = 100%)
DOMAIN_SHARES: tuple[tuple[str, float], ...] = (
    ("enwik8_wikipedia_xml", 0.10),
    ("authentic_mix_math_code_science", 0.50),
    ("repo_python_markdown_source", 0.15),
    ("multi_service_json_telemetry", 0.15),
    ("observability_csv_metrics", 0.10),
)


# ---------------------------------------------------------------------------
# Atomic JSON Persistence & Device Helpers (Strictly Zero CUDA Calls on CPU!)
# ---------------------------------------------------------------------------


def _load_json_if_exists(path: str) -> dict[str, Any]:
    abs_p = os.path.abspath(path)
    if not os.path.exists(abs_p):
        return {}
    try:
        with open(abs_p, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _save_merged_atomic(path: str, key: str, payload: Any) -> None:
    """Atomic read-merge-write JSON checkpoint (`tmp` + `fsync` + `os.replace`)."""
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    obj = _load_json_if_exists(abs_p)
    obj[key] = payload
    obj["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_p, abs_p)


def _vram_stats_mb(dev: torch.device) -> tuple[float, float]:
    """Return `(live_vram_mb, peak_vram_mb)`. Strictly zero CUDA calls when `dev.type != 'cuda'`."""
    if dev.type != "cuda":
        return 0.0, 0.0
    live = torch.cuda.memory_allocated(dev) / (1024.0 ** 2)
    peak = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)
    return round(live, 2), round(peak, 2)


def _cleanup_device(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _inspect_pkv_health(pkv: Any) -> dict[str, Any]:
    """Measure live KV/GDN bytes and numerical finiteness/max-abs without allocating copies."""
    cb = _measure_cache_kv_bytes(pkv)
    all_finite = True
    kv_max_abs = 0.0
    layers = getattr(pkv, "layers", None)
    if layers is not None:
        for lyr in layers:
            for attr in ("keys", "values"):
                t = getattr(lyr, attr, None)
                if isinstance(t, torch.Tensor) and t.numel() > 0:
                    if not bool(torch.isfinite(t).all().item()):
                        all_finite = False
                    mx = float(t.detach().abs().max().item())
                    if mx > kv_max_abs:
                        kv_max_abs = mx
    elif isinstance(pkv, torch.Tensor) and pkv.numel() > 0:
        if not bool(torch.isfinite(pkv).all().item()):
            all_finite = False
        kv_max_abs = float(pkv.detach().abs().max().item())
    return {
        "live_kv_mb": round(cb["full_attn_kv_bytes"] / (1024.0 ** 2), 3),
        "live_gdn_mb": round(cb["gdn_ssm_bytes"] / (1024.0 ** 2), 3),
        "live_total_cache_mb": round(cb["total_bytes"] / (1024.0 ** 2), 3),
        "kv_all_finite": bool(all_finite),
        "kv_max_abs": round(kv_max_abs, 4),
    }


# ---------------------------------------------------------------------------
# 1. Exact UTF-8 Byte-Budget Trimming & Multi-Domain 10 MB Mega-Stream Builder
# ---------------------------------------------------------------------------


def _trim_exact_utf8_bytes(data: bytes, target_len: int, pad_byte: bytes = b"\n") -> bytes:
    """Trim `data` to exact `target_len` valid UTF-8 bytes without splitting multi-byte chars.

    If backing off an incomplete trailing UTF-8 sequence leaves 1..3 bytes short, fills the
    exact 1..3-byte remainder with ASCII `pad_byte` so `len(out) == target_len` and
    `out.decode('utf-8')` ALWAYS succeeds.
    """
    if target_len <= 0:
        return b""
    if len(data) < target_len:
        raise ValueError(f"Source data ({len(data):,} B) shorter than target_len ({target_len:,} B)")
    chunk = data[:target_len]
    cut = target_len
    while cut > 0:
        try:
            chunk[:cut].decode("utf-8")
            break
        except UnicodeDecodeError:
            cut -= 1
    out = chunk[:cut]
    if len(out) < target_len:
        out = out + (pad_byte * (target_len - len(out)))
    assert len(out) == target_len
    out.decode("utf-8")
    return out


def _align_utf8_boundaries(raw_bytes: bytes, boundary_step: int) -> bytes:
    """Guarantee that EVERY `boundary_step` offset inside `raw_bytes` is a clean UTF-8 boundary.

    Only touches 0..3 bytes right before a boundary if a multi-byte UTF-8 character straddles it
    (replacing the straddling sequence with exact-width ASCII spaces so total length and every
    slice `raw_bytes[k*step : (k+1)*step]` are strictly valid UTF-8!).
    """
    n = len(raw_bytes)
    if boundary_step <= 0 or n <= boundary_step:
        raw_bytes.decode("utf-8")
        return raw_bytes
    buf = bytearray(raw_bytes)
    for bpos in range(boundary_step, n, boundary_step):
        # UTF-8 continuation bytes satisfy (byte & 0xC0) == 0x80
        if (buf[bpos] & 0xC0) != 0x80:
            continue
        start = bpos - 1
        while start > 0 and (buf[start] & 0xC0) == 0x80:
            start -= 1
        end = bpos + 1
        while end < n and (buf[end] & 0xC0) == 0x80:
            end += 1
        for i in range(start, end):
            buf[i] = 0x20  # ASCII space preserves exact byte length and UTF-8 validity!
    out = bytes(buf)
    out.decode("utf-8")
    return out


def _build_section_enwik8(enwik_path: str, target_bytes: int) -> tuple[bytes, dict[str, Any]]:
    if target_bytes <= 0:
        return b"", {"source": enwik_path, "bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}
    with open(enwik_path, "rb") as f:
        raw = f.read(target_bytes)
    sec = _trim_exact_utf8_bytes(raw, target_bytes)
    return sec, {
        "source": os.path.basename(enwik_path),
        "bytes": len(sec),
        "sha256": hashlib.sha256(sec).hexdigest(),
    }


def _build_section_authentic_mix(authentic_mix_path: str, target_bytes: int) -> tuple[bytes, dict[str, Any]]:
    """Extract unique non-overlapping real math/code/science prose from `data/authentic_mix.jsonl`."""
    if target_bytes <= 0:
        return b"", {"source": authentic_mix_path, "bytes": 0, "records": 0, "categories": {}}
    preferred_cats = {"authentic_math", "codeforces", "authentic_science"}
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    parts: list[bytes] = []
    acc = 0
    cat_counts: dict[str, int] = {}
    cat_bytes: dict[str, int] = {}

    def _pass(allow_all_cats: bool) -> None:
        nonlocal acc
        with open(authentic_mix_path, "r", encoding="utf-8") as f:
            for line in f:
                if acc >= target_bytes + 4096:
                    break
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                cat = str(obj.get("category", "unknown"))
                if not allow_all_cats and cat not in preferred_cats:
                    continue
                rec_id = str(obj.get("id", ""))
                if rec_id and rec_id in seen_ids:
                    continue
                msgs = obj.get("messages", [])
                body_chunks = [
                    str(m.get("content", "")).strip()
                    for m in msgs
                    if m.get("role") != "system" and str(m.get("content", "")).strip()
                ]
                if not body_chunks:
                    continue
                text_rec = f"### [{cat}:{rec_id}]\n" + "\n\n".join(body_chunks) + "\n\n"
                text_rec = text_rec.replace("\r\n", "\n")
                h = hashlib.sha256(text_rec.encode("utf-8")).hexdigest()[:16]
                if h in seen_hashes:
                    continue
                if rec_id:
                    seen_ids.add(rec_id)
                seen_hashes.add(h)
                b = text_rec.encode("utf-8")
                parts.append(b)
                acc += len(b)
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
                cat_bytes[cat] = cat_bytes.get(cat, 0) + len(b)

    _pass(allow_all_cats=False)
    if acc < target_bytes:
        _pass(allow_all_cats=True)

    sec = _trim_exact_utf8_bytes(b"".join(parts), target_bytes)
    return sec, {
        "source": os.path.basename(authentic_mix_path),
        "bytes": len(sec),
        "records": sum(cat_counts.values()),
        "categories": cat_counts,
        "category_raw_bytes": cat_bytes,
        "sha256": hashlib.sha256(sec).hexdigest(),
    }


def _build_section_repo_source(root_dir: str, target_bytes: int) -> tuple[bytes, dict[str, Any]]:
    """Collect unique repository `.py` and `.md` source files in deterministic sorted order."""
    if target_bytes <= 0:
        return b"", {"bytes": 0, "files_included": 0, "py_files": 0, "md_files": 0}

    candidates: list[tuple[str, str]] = []
    # Deterministic directory priority: root *.py/*.md, docs/, paper*/, scripts/, tests/
    scan_dirs: list[tuple[str, bool]] = [
        (root_dir, False),
        (os.path.join(root_dir, "docs"), True),
        (os.path.join(root_dir, "paper"), True),
        (os.path.join(root_dir, "paper_a"), True),
        (os.path.join(root_dir, "paper_b"), True),
        (os.path.join(root_dir, "paper_c"), True),
        (os.path.join(root_dir, "paper_d"), True),
        (os.path.join(root_dir, "scripts"), True),
        (os.path.join(root_dir, "tests"), False),
        (os.path.join(root_dir, "research_archive", "scripts"), True),
    ]
    seen_rel: set[str] = set()
    for base_d, recurse in scan_dirs:
        if not os.path.isdir(base_d):
            continue
        if not recurse:
            entries = sorted(os.listdir(base_d))
            for fn in entries:
                fp = os.path.join(base_d, fn)
                if not os.path.isfile(fp):
                    continue
                if not (fn.endswith(".py") or fn.endswith(".md")):
                    continue
                if "track_c2o" in fn:
                    continue  # Exclude self so benchmark corpus is invariant to edits of this file
                rel = os.path.relpath(fp, root_dir).replace("\\", "/")
                if rel not in seen_rel:
                    seen_rel.add(rel)
                    candidates.append((rel, fp))
        else:
            for cur_root, dirnames, filenames in os.walk(base_d):
                dirnames[:] = sorted(d for d in dirnames if d not in (".git", "__pycache__", ".pytest_cache"))
                for fn in sorted(filenames):
                    if not (fn.endswith(".py") or fn.endswith(".md")):
                        continue
                    if "track_c2o" in fn:
                        continue
                    fp = os.path.join(cur_root, fn)
                    rel = os.path.relpath(fp, root_dir).replace("\\", "/")
                    if rel not in seen_rel:
                        seen_rel.add(rel)
                        candidates.append((rel, fp))

    seen_content_sha: set[str] = set()
    parts: list[bytes] = []
    acc = 0
    py_cnt = 0
    md_cnt = 0
    included_files: list[str] = []

    for rel, fp in candidates:
        if acc >= target_bytes + 4096:
            break
        try:
            with open(fp, "r", encoding="utf-8") as f:
                txt = f.read()
        except Exception:
            continue
        txt = txt.replace("\r\n", "\n").strip()
        if len(txt) < 128:
            continue
        chash = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
        if chash in seen_content_sha:
            continue
        seen_content_sha.add(chash)
        block = f"# === FILE: {rel} ===\n{txt}\n\n".encode("utf-8")
        parts.append(block)
        acc += len(block)
        included_files.append(rel)
        if rel.endswith(".py"):
            py_cnt += 1
        else:
            md_cnt += 1

    sec = _trim_exact_utf8_bytes(b"".join(parts), target_bytes)
    return sec, {
        "bytes": len(sec),
        "files_included": len(included_files),
        "py_files": py_cnt,
        "md_files": md_cnt,
        "sample_files": included_files[:10],
        "sha256": hashlib.sha256(sec).hexdigest(),
    }


def _build_section_json_telemetry(target_bytes: int, *, seed: int = 2026122601) -> tuple[bytes, dict[str, Any]]:
    """Generate fresh deterministic multi-service JSONL distributed telemetry logs (pure ASCII UTF-8)."""
    if target_bytes <= 0:
        return b"", {"bytes": 0, "events": 0, "seed": seed}

    rng = random.Random(int(seed))
    services = (
        "api-gateway",
        "auth-verifier",
        "kv-router",
        "deltanet-worker",
        "cache-compactor",
        "vector-index",
        "billing-ledger",
        "job-scheduler",
        "blob-store",
        "quota-enforcer",
        "alert-dispatcher",
        "telemetry-ingestor",
    )
    endpoints_by_svc = {
        "api-gateway": ("POST /v2/compress", "POST /v2/decompress", "GET /v2/archives/{id}", "POST /v2/query"),
        "auth-verifier": ("gRPC Auth.VerifyJWT", "gRPC Auth.CheckScope", "gRPC Auth.RefreshSession"),
        "kv-router": ("gRPC Router.AssignShard", "gRPC Router.PinSlot", "gRPC Router.RoutePrefill"),
        "deltanet-worker": ("RPC Worker.PrefillChunk", "RPC Worker.FoldSalience", "RPC Worker.DecodeStep"),
        "cache-compactor": ("RPC Compactor.DedupNMS", "RPC Compactor.QuantizeINT8", "RPC Compactor.Serialize"),
        "vector-index": ("gRPC Index.SearchTopK", "gRPC Index.UpsertChunk", "gRPC Index.CompactHNSW"),
        "billing-ledger": ("POST /ledger/debit", "POST /ledger/meter", "GET /ledger/balance"),
        "job-scheduler": ("RPC Sched.Enqueue", "RPC Sched.Heartbeat", "RPC Sched.Rebalance"),
        "blob-store": ("PUT /blobs/chunk", "GET /blobs/chunk", "HEAD /blobs/manifest"),
        "quota-enforcer": ("gRPC Quota.CheckBudget", "gRPC Quota.ConsumeTokens"),
        "alert-dispatcher": ("POST /alerts/evaluate", "POST /alerts/notify"),
        "telemetry-ingestor": ("POST /otel/spans", "POST /otel/metrics"),
    }
    regions = ("us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1")
    zones = ("a", "b", "c")
    status_pool = (200, 200, 200, 200, 200, 200, 200, 201, 204, 304, 400, 401, 404, 429, 500, 502, 503)
    error_msgs = {
        400: "invalid_chunk_alignment",
        401: "expired_bearer_token",
        404: "archive_slot_not_found",
        429: "tenant_token_bucket_exhausted",
        500: "internal_crc_check_retry",
        502: "upstream_worker_reset",
        503: "compaction_backpressure_active",
    }

    parts: list[bytes] = []
    acc = 0
    n_events = 0
    # Start 2026-12-26T00:00:00.000000Z in microseconds
    ts_us = 1798243200_000_000
    trace_counter = 0x1A4F0000

    while acc < target_bytes + 1024:
        ts_us += rng.randint(850, 24500)
        sec_whole = ts_us // 1_000_000
        usec = ts_us % 1_000_000
        # Deterministic ISO-8601 UTC timestamp
        day_sec = sec_whole % 86400
        hh = day_sec // 3600
        mm = (day_sec % 3600) // 60
        ss = day_sec % 60
        day_off = (sec_whole - 1798243200) // 86400
        ts_str = f"2026-12-{26 + (day_off % 5):02d}T{hh:02d}:{mm:02d}:{ss:02d}.{usec:06d}Z"

        svc = services[rng.randrange(len(services))]
        ep = endpoints_by_svc[svc][rng.randrange(len(endpoints_by_svc[svc]))]
        reg = regions[rng.randrange(len(regions))]
        az = f"{reg}{zones[rng.randrange(len(zones))]}"
        pod = f"{svc}-{rng.randint(1, 24):02d}-{rng.randrange(0x1000, 0xFFFF):04x}"
        status = status_pool[rng.randrange(len(status_pool))]
        level = "ERROR" if status >= 500 else ("WARN" if status >= 400 else "INFO")

        trace_counter += rng.randint(1, 7)
        trace_id = f"{trace_counter:012x}{rng.randrange(0x1000, 0xFFFF):04x}"
        span_id = f"{rng.randrange(0x10000000, 0xFFFFFFFF):08x}"
        tenant_id = f"ten_{rng.randint(100, 999)}"
        lat_ms = round(math.exp(rng.gauss(2.1, 0.72)) + (180.0 if status >= 500 else 0.0), 2)
        in_bytes = rng.randint(128, 65536)
        out_bytes = rng.randint(64, 16384)
        kv_mb = round(21.4 + rng.uniform(-0.8, 1.5), 2)
        hit_ratio = round(min(0.999, max(0.05, rng.gauss(0.84, 0.09))), 4)

        rec: dict[str, Any] = {
            "ts": ts_str,
            "seq": n_events,
            "lvl": level,
            "svc": svc,
            "ep": ep,
            "az": az,
            "pod": pod,
            "trace": trace_id,
            "span": span_id,
            "tenant": tenant_id,
            "status": status,
            "lat_ms": lat_ms,
            "rx_b": in_bytes,
            "tx_b": out_bytes,
            "kv_mb": kv_mb,
            "cache_hit": hit_ratio,
        }
        if status in error_msgs:
            rec["err"] = error_msgs[status]
            rec["retry"] = rng.randint(0, 3)

        line_b = (json.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8")
        parts.append(line_b)
        acc += len(line_b)
        n_events += 1

    sec = _trim_exact_utf8_bytes(b"".join(parts), target_bytes)
    return sec, {
        "bytes": len(sec),
        "events": n_events,
        "seed": int(seed),
        "sha256": hashlib.sha256(sec).hexdigest(),
    }


def _build_section_csv_metrics(target_bytes: int, *, seed: int = 2026122602) -> tuple[bytes, dict[str, Any]]:
    """Generate fresh deterministic AR(1)-drifting time-series observability CSV metrics (pure ASCII)."""
    if target_bytes <= 0:
        return b"", {"bytes": 0, "rows": 0, "seed": seed}

    rng = random.Random(int(seed))
    header = (
        "ts_iso,cluster,region,service,node_id,cpu_pct,mem_mb,vram_mb,qps,"
        "p50_ms,p95_ms,p99_ms,err_pct,kv_hit,net_rx_mbps,net_tx_mbps,q_depth\n"
    )
    clusters = (
        ("prod-a", "us-east-1"),
        ("prod-b", "us-west-2"),
        ("prod-c", "eu-central-1"),
        ("edge-d", "ap-northeast-1"),
    )
    services = ("deltanet-worker", "kv-router", "cache-compactor", "api-gateway", "vector-index", "blob-store")
    nodes = [(clusters[i % len(clusters)], services[i % len(services)], f"gpu-n{i:03d}") for i in range(24)]

    # Smooth per-node AR(1) state so time series exhibits realistic temporal autocorrelation + spikes
    state = [
        {
            "cpu": rng.uniform(22.0, 58.0),
            "mem": rng.uniform(14000.0, 28000.0),
            "vram": rng.uniform(3100.0, 3950.0),
            "qps": rng.uniform(45.0, 320.0),
            "p50": rng.uniform(4.0, 18.0),
            "hit": rng.uniform(0.76, 0.94),
        }
        for _ in nodes
    ]

    parts: list[bytes] = [header.encode("utf-8")]
    acc = len(parts[0])
    n_rows = 0
    tick = 0
    base_epoch = 1798243200  # 2026-12-26T00:00:00Z

    while acc < target_bytes + 1024:
        t_sec = base_epoch + tick * 5
        day_sec = t_sec % 86400
        hh = day_sec // 3600
        mm = (day_sec % 3600) // 60
        ss = day_sec % 60
        day_off = (t_sec - base_epoch) // 86400
        ts_iso = f"2026-12-{26 + (day_off % 5):02d}T{hh:02d}:{mm:02d}:{ss:02d}Z"
        diurnal = 1.0 + 0.28 * math.sin(2.0 * math.pi * (day_sec / 86400.0))

        for ni, ((cl, reg), svc, nid) in enumerate(nodes):
            st = state[ni]
            spike = 1.65 if rng.random() < 0.018 else 1.0
            st["cpu"] = min(99.5, max(4.0, 0.88 * st["cpu"] + 0.12 * (38.0 * diurnal * spike) + rng.gauss(0.0, 2.4)))
            st["mem"] = min(61440.0, max(4096.0, 0.95 * st["mem"] + 0.05 * 22000.0 + rng.gauss(0.0, 110.0)))
            st["vram"] = min(4380.0, max(2800.0, 0.94 * st["vram"] + 0.06 * 3480.0 + rng.gauss(0.0, 18.0)))
            st["qps"] = max(1.0, 0.85 * st["qps"] + 0.15 * (185.0 * diurnal * spike) + rng.gauss(0.0, 12.0))
            st["p50"] = max(0.8, 0.86 * st["p50"] + 0.14 * (9.5 * spike) + rng.gauss(0.0, 0.9))
            st["hit"] = min(0.998, max(0.30, 0.92 * st["hit"] + 0.08 * 0.86 + rng.gauss(0.0, 0.012)))

            p95 = st["p50"] * rng.uniform(1.8, 2.7)
            p99 = p95 * rng.uniform(1.3, 2.1)
            err_pct = max(0.0, (0.04 if spike == 1.0 else 1.85) + rng.gauss(0.0, 0.03))
            rx_mbps = max(0.2, st["qps"] * rng.uniform(0.35, 0.95))
            tx_mbps = max(0.1, rx_mbps * rng.uniform(0.18, 0.55))
            q_depth = max(0, int(round((st["qps"] / 45.0) * spike + rng.gauss(0.0, 1.5))))

            row = (
                f"{ts_iso},{cl},{reg},{svc},{nid},"
                f"{st['cpu']:.2f},{st['mem']:.1f},{st['vram']:.1f},{st['qps']:.1f},"
                f"{st['p50']:.2f},{p95:.2f},{p99:.2f},{err_pct:.3f},{st['hit']:.4f},"
                f"{rx_mbps:.2f},{tx_mbps:.2f},{q_depth}\n"
            ).encode("utf-8")
            parts.append(row)
            acc += len(row)
            n_rows += 1
            if acc >= target_bytes + 1024:
                break
        tick += 1

    sec = _trim_exact_utf8_bytes(b"".join(parts), target_bytes)
    return sec, {
        "bytes": len(sec),
        "rows": n_rows,
        "seed": int(seed),
        "sha256": hashlib.sha256(sec).hexdigest(),
    }


def build_multi_domain_megastream(
    root_dir: str = ROOT,
    *,
    target_bytes: int = 10_000_000,
    bytes_per_mb: int = 1_000_000,
    enwik_path: str | None = None,
    authentic_mix_path: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Build the exact deterministic, non-repeating Multi-Domain Mega-Stream (`10,000,000 B` default).

    Guarantees:
      - Exact length `len(raw_bytes) == target_bytes`
      - Valid UTF-8 globally AND on EVERY `bytes_per_mb` milestone boundary!
      - Logged SHA-256, 5-section provenance manifest, and per-MB domain coverage manifest.
    """
    target_bytes = int(target_bytes)
    bytes_per_mb = max(1, int(bytes_per_mb))
    if target_bytes <= 0:
        raise ValueError(f"target_bytes must be > 0, got {target_bytes}")

    enwik_p = enwik_path or os.path.join(root_dir, "data", "enwik8_1mb.bin")
    auth_p = authentic_mix_path or os.path.join(root_dir, "data", "authentic_mix.jsonl")

    # Compute exact byte budgets across the 5 domains summing strictly to target_bytes
    budgets: list[tuple[str, int]] = []
    used = 0
    for idx, (dname, share) in enumerate(DOMAIN_SHARES):
        if idx == len(DOMAIN_SHARES) - 1:
            b_len = target_bytes - used
        else:
            b_len = int(round(target_bytes * share))
            used += b_len
        budgets.append((dname, b_len))

    b_enwik, m_enwik = _build_section_enwik8(enwik_p, budgets[0][1])
    b_auth, m_auth = _build_section_authentic_mix(auth_p, budgets[1][1])
    b_repo, m_repo = _build_section_repo_source(root_dir, budgets[2][1])
    b_json, m_json = _build_section_json_telemetry(budgets[3][1])
    b_csv, m_csv = _build_section_csv_metrics(budgets[4][1])

    raw_sections = [
        ("enwik8_wikipedia_xml", b_enwik, m_enwik),
        ("authentic_mix_math_code_science", b_auth, m_auth),
        ("repo_python_markdown_source", b_repo, m_repo),
        ("multi_service_json_telemetry", b_json, m_json),
        ("observability_csv_metrics", b_csv, m_csv),
    ]

    # Concatenate and align every bytes_per_mb boundary to clean UTF-8 without changing byte length
    concat_bytes = b"".join(sec_b for _, sec_b, _ in raw_sections)
    assert len(concat_bytes) == target_bytes
    raw_bytes = _align_utf8_boundaries(concat_bytes, bytes_per_mb)
    assert len(raw_bytes) == target_bytes
    raw_bytes.decode("utf-8")

    # Build section span manifest
    section_manifest: list[dict[str, Any]] = []
    cursor = 0
    for sec_name, sec_b, sec_meta in raw_sections:
        slen = len(sec_b)
        start_b = cursor
        end_b = cursor + slen
        cursor = end_b
        section_manifest.append({
            "domain": sec_name,
            "byte_start": start_b,
            "byte_end": end_b,
            "bytes": slen,
            "share_pct": round(100.0 * slen / target_bytes, 2),
            "sha256": hashlib.sha256(raw_bytes[start_b:end_b]).hexdigest(),
            "details": sec_meta,
        })

    # Build per-MB milestone manifest
    per_mb_manifest: list[dict[str, Any]] = []
    n_milestones = (target_bytes + bytes_per_mb - 1) // bytes_per_mb
    for mi in range(n_milestones):
        mb_start = mi * bytes_per_mb
        mb_end = min(target_bytes, (mi + 1) * bytes_per_mb)
        mb_slice = raw_bytes[mb_start:mb_end]
        mb_slice.decode("utf-8")  # Hard guarantee: every milestone slice is valid UTF-8!
        overlapping_domains: list[dict[str, Any]] = []
        for sm in section_manifest:
            ov_s = max(mb_start, sm["byte_start"])
            ov_e = min(mb_end, sm["byte_end"])
            if ov_e > ov_s:
                overlapping_domains.append({
                    "domain": sm["domain"],
                    "bytes": ov_e - ov_s,
                    "share_pct": round(100.0 * (ov_e - ov_s) / max(1, mb_end - mb_start), 2),
                })
        per_mb_manifest.append({
            "mb_index": mi + 1,
            "milestone_key": f"MB_{mi + 1}",
            "byte_start": mb_start,
            "byte_end": mb_end,
            "bytes": mb_end - mb_start,
            "cumulative_bytes": mb_end,
            "sha256": hashlib.sha256(mb_slice).hexdigest(),
            "domains": overlapping_domains,
        })

    manifest: dict[str, Any] = {
        "name": "Track C-2o Multi-Domain Mega-Stream",
        "target_bytes": target_bytes,
        "bytes_per_mb": bytes_per_mb,
        "num_milestones": n_milestones,
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "valid_utf8": True,
        "sections": section_manifest,
        "per_mb_manifest": per_mb_manifest,
    }
    return raw_bytes, manifest


# ---------------------------------------------------------------------------
# 2. Classical Baselines (`gzip -9`, `bz2 -9`, `lzma -9` [64 MiB Dict])
# ---------------------------------------------------------------------------


def benchmark_classical_10mb(
    raw_bytes: bytes,
    *,
    per_mb_manifest: Sequence[dict[str, Any]] | None = None,
    compute_per_mb_lzma: bool = True,
) -> dict[str, Any]:
    """Run exact lossless `gzip -9`, `bz2 -9`, and `lzma -9` (64 MiB dict) with SHA-256 verification."""
    n_raw = len(raw_bytes)
    orig_sha = hashlib.sha256(raw_bytes).hexdigest()

    def _run_codec(name: str, comp_fn: Callable[[bytes], bytes], decomp_fn: Callable[[bytes], bytes], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        comp = comp_fn(raw_bytes)
        enc_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        dec = decomp_fn(comp)
        dec_s = time.perf_counter() - t1
        dec_sha = hashlib.sha256(dec).hexdigest()
        exact = (dec == raw_bytes) and (dec_sha == orig_sha)
        assert exact, f"{name} round-trip SHA-256 mismatch!"
        entry: dict[str, Any] = {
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
            entry.update(extra)
        return entry

    res: dict[str, Any] = {
        "raw_bytes": n_raw,
        "sha256": orig_sha,
        "gzip_9": _run_codec(
            "gzip_9",
            lambda b: gzip.compress(b, compresslevel=9),
            gzip.decompress,
        ),
        "bz2_9": _run_codec(
            "bz2_9",
            lambda b: bz2.compress(b, compresslevel=9),
            bz2.decompress,
        ),
        "lzma_9": _run_codec(
            "lzma_9",
            lambda b: lzma.compress(b, format=lzma.FORMAT_XZ, filters=_LZMA9_FILTERS),
            lzma.decompress,
            extra={"dict_size_bytes": LZMA9_DICT_BYTES, "dict_size_mb": 64},
        ),
    }

    if compute_per_mb_lzma and per_mb_manifest:
        per_mb_lz: dict[str, dict[str, Any]] = {}
        n_ms = len(per_mb_manifest)
        for idx, mbm in enumerate(per_mb_manifest):
            mkey = mbm["milestone_key"]
            ms = int(mbm["byte_start"])
            me = int(mbm["byte_end"])
            marg_b = raw_bytes[ms:me]
            t_m0 = time.perf_counter()
            c_marg = lzma.compress(marg_b, format=lzma.FORMAT_XZ, filters=_LZMA9_FILTERS)
            t_marg = time.perf_counter() - t_m0

            if idx == 0:
                c_cum_len = len(c_marg)
            elif idx == n_ms - 1 and me == n_raw:
                c_cum_len = int(res["lzma_9"]["compressed_bytes"])
            else:
                c_cum = lzma.compress(raw_bytes[:me], format=lzma.FORMAT_XZ, filters=_LZMA9_FILTERS)
                c_cum_len = len(c_cum)

            per_mb_lz[mkey] = {
                "marginal_bytes": len(marg_b),
                "cumulative_bytes": me,
                "lzma9_marginal_bytes": len(c_marg),
                "lzma9_marginal_bpb": round(8.0 * len(c_marg) / max(1, len(marg_b)), 4),
                "lzma9_marginal_ratio": round(len(marg_b) / max(1, len(c_marg)), 4),
                "lzma9_cumulative_bytes": c_cum_len,
                "lzma9_cumulative_bpb": round(8.0 * c_cum_len / max(1, me), 4),
                "lzma9_cumulative_ratio": round(me / max(1, c_cum_len), 4),
                "marginal_encode_s": round(t_marg, 4),
            }
        res["per_mb_lzma9"] = per_mb_lz

    return res


# ---------------------------------------------------------------------------
# 3. Clean Resume State Serialization for Continuous Streaming Neural Arms
# ---------------------------------------------------------------------------


def _move_obj_to_device(obj: Any, device: torch.device) -> Any:
    """Recursively move tensors inside caches/dicts/lists to `device`."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device=device)
    if isinstance(obj, list):
        return [_move_obj_to_device(x, device) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_move_obj_to_device(x, device) for x in obj)
    if isinstance(obj, dict):
        return {k: _move_obj_to_device(v, device) for k, v in obj.items()}
    return obj


def _snapshot_pkv_cpu(pkv: Any) -> Any:
    """Create a CPU-safe snapshot of `pkv` without mutating the live cache."""
    if pkv is None:
        return None
    if isinstance(pkv, torch.Tensor):
        return {"__kind__": "tensor", "t": pkv.detach().cpu().clone()}
    layers = getattr(pkv, "layers", None)
    if layers is not None:
        snap_layers = []
        layer_attrs = (
            "keys",
            "values",
            "recurrent_states",
            "conv_states",
            "is_initialized",
            "is_recurrent_states_initialized",
            "is_conv_states_initialized",
        )
        for lyr in layers:
            ld: dict[str, Any] = {}
            for attr in layer_attrs:
                if hasattr(lyr, attr):
                    val = getattr(lyr, attr)
                    ld[attr] = _move_obj_to_device(val, torch.device("cpu"))
            snap_layers.append(ld)
        top_attrs: dict[str, Any] = {}
        for tattr in ("recurrent_states", "conv_states", "has_previous_state"):
            if hasattr(pkv, tattr):
                top_attrs[tattr] = _move_obj_to_device(getattr(pkv, tattr), torch.device("cpu"))
        return {"__kind__": "layers_cache", "layers": snap_layers, "top_attrs": top_attrs}
    return None


def _restore_pkv_onto(pkv_template: Any, snap: Any, dev: torch.device) -> Any:
    """Restore a CPU snapshot onto `pkv_template` (or return restored tensor)."""
    if snap is None:
        return None
    kind = snap.get("__kind__")
    if kind == "tensor":
        return snap["t"].to(device=dev)
    if kind == "layers_cache" and pkv_template is not None and hasattr(pkv_template, "layers"):
        for lyr, ld in zip(pkv_template.layers, snap["layers"]):
            for attr, val in ld.items():
                setattr(lyr, attr, _move_obj_to_device(val, dev))
        for tattr, val in snap.get("top_attrs", {}).items():
            if hasattr(pkv_template, tattr):
                setattr(pkv_template, tattr, _move_obj_to_device(val, dev))
        return pkv_template
    return None


def _export_nppm_state(
    temp_mod: Any | None,
    bias_mod: Any | None,
    mixer_mod: Any | None,
    ctrl: Any,
    pkv: Any,
) -> dict[str, Any]:
    """Serialize all causal compression states cleanly (avoiding `torch.frombuffer` pickle traps)."""
    state: dict[str, Any] = {
        "ctrl": {
            "folds": int(ctrl.folds),
            "resets": int(ctrl.resets),
            "max_kv_bytes": int(ctrl.max_kv_bytes),
            "mem_state": {
                int(k): tuple(t.detach().cpu().clone() for t in v)
                for k, v in ctrl.mem_state.items()
            },
        },
        "pkv": _snapshot_pkv_cpu(pkv),
    }
    if temp_mod is not None:
        state["temp_mod"] = {
            "temperature": float(temp_mod.temperature),
            "updates": int(temp_mod.updates),
            "history": list(temp_mod.history[-128:]),
            "buf_exact": [(t.detach().cpu().clone(), int(y)) for t, y in temp_mod._buf_exact],
            "buf_compact": [(t.detach().cpu().clone(), float(tv), float(ct), int(tn)) for t, tv, ct, tn in temp_mod._buf_compact],
        }
    if bias_mod is not None:
        n_act = int(bias_mod._n_active)
        state["bias_mod"] = {
            "slot_to_tok": list(bias_mod._slot_to_tok),
            "bias_vals": list(bias_mod._bias_arr[:n_act]),
            "total_tokens": int(bias_mod.total_tokens),
            "evictions": int(bias_mod.evictions),
        }
    if mixer_mod is not None:
        m_st: dict[str, Any] = {
            "tables": mixer_mod._tables,
            "theta_ppm": dict(mixer_mod._theta_ppm),
            "exp_theta_ppm": dict(mixer_mod._exp_theta_ppm),
            "ring": list(mixer_mod._ring),
            "ppm_matches_by_order": dict(mixer_mod.ppm_matches_by_order),
            "ppm_hits_by_order": dict(mixer_mod.ppm_hits_by_order),
            "total_tokens": int(mixer_mod.total_tokens),
        }
        if mixer_mod.lz77 is not None:
            lz = mixer_mod.lz77
            m_st["lz77"] = {
                "hist": list(lz.hist),
                "table4_bytes": lz._table4.tobytes(),
                "table3_bytes": lz._table3.tobytes(),
                "match_pos": int(lz.match_pos),
                "run_len": int(lz.run_len),
                "u_bucket": list(lz.u_bucket),
                "exp_u_bucket": list(lz.exp_u_bucket),
                "preds_by_bucket": list(lz.preds_by_bucket),
                "hits_by_bucket": list(lz.hits_by_bucket),
                "max_run_len_seen": int(lz.max_run_len_seen),
                "total_tokens": int(lz.total_tokens),
            }
        state["mixer_mod"] = m_st
    return state


def _import_nppm_state(
    state: dict[str, Any],
    temp_mod: Any | None,
    bias_mod: Any | None,
    mixer_mod: Any | None,
    ctrl: Any,
    dev: torch.device,
) -> Any:
    """Restore serialized causal compression state in-place; returns raw `pkv` snapshot."""
    c_st = state.get("ctrl", {})
    ctrl.folds = int(c_st.get("folds", 0))
    ctrl.resets = int(c_st.get("resets", 0))
    ctrl.max_kv_bytes = int(c_st.get("max_kv_bytes", 0))
    ctrl.mem_state = {
        int(k): tuple(t.to(device=dev) for t in v)
        for k, v in c_st.get("mem_state", {}).items()
    }
    if temp_mod is not None and "temp_mod" in state:
        ts = state["temp_mod"]
        temp_mod.temperature = float(ts["temperature"])
        temp_mod.updates = int(ts["updates"])
        temp_mod.history = list(ts["history"])
        temp_mod._buf_exact = [(t.to(dtype=torch.float64), int(y)) for t, y in ts["buf_exact"]]
        temp_mod._buf_compact = [(t.to(dtype=torch.float64), float(tv), float(ct), int(tn)) for t, tv, ct, tn in ts["buf_compact"]]
    if bias_mod is not None and "bias_mod" in state:
        bs = state["bias_mod"]
        bias_mod.reset()
        toks = bs["slot_to_tok"]
        vals = bs["bias_vals"]
        for tid, val in zip(toks, vals):
            bias_mod._set_effective_bias(int(tid), float(val))
        bias_mod.total_tokens = int(bs["total_tokens"])
        bias_mod.evictions = int(bs["evictions"])
    if mixer_mod is not None and "mixer_mod" in state:
        ms = state["mixer_mod"]
        mixer_mod._tables = ms["tables"]
        mixer_mod._theta_ppm = dict(ms["theta_ppm"])
        mixer_mod._exp_theta_ppm = dict(ms["exp_theta_ppm"])
        mixer_mod._ring = list(ms["ring"])
        mixer_mod.ppm_matches_by_order = dict(ms["ppm_matches_by_order"])
        mixer_mod.ppm_hits_by_order = dict(ms["ppm_hits_by_order"])
        mixer_mod.total_tokens = int(ms["total_tokens"])
        if mixer_mod.lz77 is not None and "lz77" in ms:
            ls = ms["lz77"]
            lz = mixer_mod.lz77
            lz.hist = list(ls["hist"])
            t4 = array.array("i")
            t4.frombytes(ls["table4_bytes"])
            t3 = array.array("i")
            t3.frombytes(ls["table3_bytes"])
            lz._table4 = t4
            lz._table3 = t3
            lz.match_pos = int(ls["match_pos"])
            lz.run_len = int(ls["run_len"])
            lz.u_bucket = list(ls["u_bucket"])
            lz.exp_u_bucket = list(ls["exp_u_bucket"])
            lz.preds_by_bucket = list(ls["preds_by_bucket"])
            lz.hits_by_bucket = list(ls["hits_by_bucket"])
            lz.max_run_len_seen = int(ls["max_run_len_seen"])
            lz.total_tokens = int(ls["total_tokens"])
    return state.get("pkv")


def _save_resume_sidecar(path: str, payload: dict[str, Any]) -> None:
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    torch.save(payload, tmp_p)
    os.replace(tmp_p, abs_p)


# ---------------------------------------------------------------------------
# 4. Low-VRAM (`lm_head_slice=64`) Continuous Multi-MB Streaming Evaluator
# ---------------------------------------------------------------------------


def _build_causal_mask_if_needed(
    pkv: Any,
    clen: int,
    pos_start: int,
    dev: torch.device,
    is_hybrid_qwen35: bool,
) -> Any:
    cache_len_now = 0
    if pkv is not None:
        if hasattr(pkv, "get_seq_length"):
            cache_len_now = int(pkv.get_seq_length())
        elif hasattr(pkv, "layers") and pkv.layers:
            for lyr in pkv.layers:
                ks = getattr(lyr, "keys", None)
                if isinstance(ks, torch.Tensor) and ks.ndim == 4:
                    cache_len_now = int(ks.shape[-2])
                    break

    if clen > 1 and pos_start > cache_len_now and pkv is not None:
        kv_len = cache_len_now + clen
        q_idx = torch.arange(clen, device=dev).view(clen, 1)
        k_idx = torch.arange(kv_len, device=dev).view(1, kv_len)
        m4d = (k_idx <= (cache_len_now + q_idx)).view(1, 1, clen, kv_len)
        return {"full_attention": m4d, "linear_attention": None} if is_hybrid_qwen35 else m4d
    if clen == 1 and is_hybrid_qwen35 and pkv is not None:
        return {"full_attention": None, "linear_attention": None}
    return None


@torch.no_grad()
def stream_neural_ppm_milestones(
    model: Any,
    mb_slices: Sequence[dict[str, Any]],
    *,
    kv_cfg: StreamingKVConfig,
    kv_bank: Any | None = None,
    nppm_cfg: NeuralPPMConfig | None = None,
    bos_token_id: int = 0,
    prefill_chunk: int = 512,
    lm_head_slice: int = 64,
    freq_bits: int = DEFAULT_FREQ_BITS,
    is_hybrid_qwen35: bool = True,
    top_base_k: int = 24,
    corpus_sha256: str = "",
    existing_milestones: dict[str, Any] | None = None,
    resume_state_path: str | None = None,
    on_milestone_done: Callable[[str, dict[str, Any], dict[str, Any]], None] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stream arbitrary multi-MB token slices in ONE continuous stream with chunked `lm_head`
    projection (`lm_head_slice=64`, keeping peak VRAM `< 4.5 GB`), O(1) scalar bit accumulators,
    per-MB atomic checkpoint callbacks, and clean `--resume` continuity!"""
    nc = nppm_cfg or NeuralPPMConfig()
    dev = _infer_model_device(model)
    total_freq = float(1 << int(freq_bits))
    c_sz = max(1, int(prefill_chunk))
    lh_slice = max(1, int(lm_head_slice))
    has_split_lm_head = hasattr(model, "model") and hasattr(model, "lm_head")

    ctrl = _make_kv_controller(kv_cfg, kv_bank=kv_bank)
    temp_mod, bias_mod, mixer_mod = _build_nppm_modules(nc)

    milestones_out: dict[str, Any] = {}
    start_idx = 0
    resumed_from_mb = 0
    resumed_with_exact_state = False

    # Running stream state
    pkv: Any = None
    pos_seen: int = 0
    chunk_toks: int = 0
    prev_tok: int = int(bos_token_id)

    # Running cumulative metrics
    shannon_bits_cum: float = 0.0
    q_bits_cum: float = 0.0
    n_tokens_cum: int = 0
    raw_bytes_cum: int = 0
    wall_s_cum: float = 0.0
    cpu_overhead_s_cum: float = 0.0
    all_finite_ever: bool = True

    # Handle --resume cleanly: detect longest contiguous completed prefix MB_1..MB_k
    if existing_milestones:
        for idx, sl in enumerate(mb_slices):
            mkey = sl["milestone_key"]
            if mkey in existing_milestones and isinstance(existing_milestones[mkey], dict):
                milestones_out[mkey] = existing_milestones[mkey]
                start_idx = idx + 1
            else:
                break

        if start_idx > 0:
            resumed_from_mb = start_idx
            last_m = milestones_out[mb_slices[start_idx - 1]["milestone_key"]]
            shannon_bits_cum = float(last_m["shannon_bits_cumulative"])
            q_bits_cum = float(last_m["quant_cdf_bits_cumulative"])
            n_tokens_cum = int(last_m["n_tokens_cumulative"])
            raw_bytes_cum = int(last_m["raw_bytes_cumulative"])
            wall_s_cum = float(last_m["wall_s_cumulative"])
            cpu_overhead_s_cum = float(last_m.get("cpu_mixer_bias_s_cumulative", 0.0))
            ctrl.folds = int(last_m.get("folds_total", 0))
            ctrl.resets = int(last_m.get("resets_total", 0))
            ctrl.max_kv_bytes = int(round(float(last_m.get("max_kv_mb", 0.0)) * (1024.0 ** 2)))
            all_finite_ever = bool(last_m.get("numerical_health", {}).get("all_finite", True))

            # If exact sidecar state exists and matches milestone + corpus, restore full live state!
            if start_idx < len(mb_slices) and resume_state_path and os.path.exists(resume_state_path):
                try:
                    sidecar = torch.load(resume_state_path, map_location="cpu", weights_only=False)
                    if (
                        isinstance(sidecar, dict)
                        and int(sidecar.get("completed_mb", -1)) == start_idx
                        and str(sidecar.get("corpus_sha256", "")) == str(corpus_sha256)
                    ):
                        pkv_snap = _import_nppm_state(sidecar["nppm_state"], temp_mod, bias_mod, mixer_mod, ctrl, dev)
                        pos_seen = int(sidecar["pos_seen"])
                        chunk_toks = int(sidecar["chunk_toks"])
                        prev_tok = int(sidecar["prev_tok"])
                        if pkv_snap is not None:
                            if pkv_snap.get("__kind__") == "tensor":
                                pkv = _restore_pkv_onto(None, pkv_snap, dev)
                            elif pkv_snap.get("__kind__") == "layers_cache":
                                # Prime a template cache with a 1-token dummy step, then overwrite with exact snapshot
                                dummy_in = torch.tensor([[int(bos_token_id)]], dtype=torch.long, device=dev)
                                dummy_pos = torch.tensor([[0]], dtype=torch.long, device=dev)
                                _, pkv_tmpl = _model_forward_step(
                                    model, dummy_in, dummy_pos, None, is_hybrid_qwen35=is_hybrid_qwen35
                                )
                                pkv = _restore_pkv_onto(pkv_tmpl, pkv_snap, dev)
                        resumed_with_exact_state = True
                except Exception as exc:
                    if verbose:
                        print(f"  [RESUME WARN] Could not load sidecar {resume_state_path}: {exc}", flush=True)

            if not resumed_with_exact_state and start_idx < len(mb_slices):
                # Clean fallback if sidecar unavailable: keep previous last token for continuity
                prev_toks = mb_slices[start_idx - 1]["token_ids"]
                prev_tok = int(prev_toks[-1]) if prev_toks else int(bos_token_id)

            if verbose:
                print(
                    f"  [RESUME] Skipping {start_idx}/{len(mb_slices)} already-completed milestones "
                    f"(exact_state={resumed_with_exact_state}, cum_bpb={last_m['cumulative_bpb']:.4f})",
                    flush=True,
                )

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    for sl_idx in range(start_idx, len(mb_slices)):
        sl = mb_slices[sl_idx]
        mkey: str = sl["milestone_key"]
        mb_index: int = int(sl["mb_index"])
        tokens: list[int] = [int(t) for t in sl["token_ids"]]
        n_tok_mb = len(tokens)
        raw_bytes_mb = int(sl["raw_bytes_len"])
        lz_marg_b = int(sl.get("lzma9_marginal_bytes", 0))
        lz_cum_b = int(sl.get("lzma9_cumulative_bytes", 0))

        t_mb0 = time.perf_counter()
        folds_before = ctrl.folds
        shannon_bits_mb = 0.0
        q_bits_mb = 0.0
        cpu_overhead_mb = 0.0
        mb_logits_finite = True

        idx = 0
        while idx < n_tok_mb:
            if kv_cfg.mode == "chunk_reset_4k":
                rem_chunk = int(kv_cfg.chunk_reset_len) - chunk_toks
                if rem_chunk <= 0:
                    pkv = None
                    pos_seen = 0
                    chunk_toks = 0
                    ctrl.reset_state()
                    prev_tok = int(bos_token_id)
                    rem_chunk = int(kv_cfg.chunk_reset_len)
                clen = min(c_sz, n_tok_mb - idx, rem_chunk)
            else:
                clen = min(c_sz, n_tok_mb - idx)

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
                h_chunk = base_out.last_hidden_state  # [1, clen, D]
            else:
                logits_chunk, pkv = _model_forward_step(
                    model,
                    inp,
                    pos_ids,
                    pkv,
                    is_hybrid_qwen35=is_hybrid_qwen35,
                    chunk_logits=False,
                )

            temp_step = int(temp_mod.update_every) if temp_mod is not None else lh_slice
            sub_step = max(1, min(lh_slice, temp_step))

            for b0 in range(0, clen, sub_step):
                b1 = min(clen, b0 + sub_step)
                blen = b1 - b0
                t_sub = tgt_ch[b0:b1]

                if h_chunk is not None:
                    z_sub = model.lm_head(h_chunk[:, b0:b1, :]).float()[0]  # [blen, V] FP32 (ONLY ~60 MB!)
                else:
                    assert logits_chunk is not None
                    z_sub = logits_chunk[0, b0:b1]

                V = int(z_sub.shape[-1])
                budget = total_freq - V
                k_top = min(V, max(int(top_base_k), (bias_mod.top_k_neg + 4) if bias_mod is not None else 1))

                z_temp = temp_mod.apply_logits(z_sub) if temp_mod is not None else z_sub
                lse_sub = torch.logsumexp(z_temp, dim=-1)  # [blen]
                if not bool(torch.isfinite(lse_sub).all().item()):
                    mb_logits_finite = False
                t_dev = torch.tensor(t_sub, dtype=torch.long, device=dev)
                z_tgt = z_temp[torch.arange(blen, device=dev), t_dev]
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
                            if slot_contiguous and n_act == n_base_act:
                                p0_act = p0_union[j, :n_act]
                            else:
                                p0_act = p0_union[j].index_select(0, slot_cols_t)
                        else:
                            p0_act = torch.empty((0,), dtype=torch.float64)

                        p_llm_t, top_preds = bias_mod.apply_sparse_from_base(
                            p0_act,
                            p0_t,
                            tid,
                            top_ids_cpu[j],
                            top_p0_cpu[j],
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
                    shannon_bits_mb += -math.log2(p_safe)
                    freq_est = max(0.0, math.floor(p_safe * budget)) + 1.0
                    q_bits_mb += -math.log2(freq_est / total_freq)

                    # Strictly CAUSAL updates AFTER scoring token j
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

                cpu_overhead_mb += time.perf_counter() - t_cpu0

                if temp_mod is not None:
                    temp_mod.observe_batch_fast(z_sub, t_sub)

                del z_sub, z_temp, lse_sub

            pos_seen += clen
            chunk_toks += clen
            idx += clen
            ctrl.consolidate(pkv)
            cb_step = _measure_cache_kv_bytes(pkv)
            ctrl.max_kv_bytes = max(ctrl.max_kv_bytes, cb_step["full_attn_kv_bytes"])
            del h_chunk, logits_chunk, inp, pos_ids

        # End of MB milestone: inspect live KV/VRAM health & log exact marginal + cumulative metrics
        wall_s_mb = time.perf_counter() - t_mb0
        shannon_bits_cum += shannon_bits_mb
        q_bits_cum += q_bits_mb
        n_tokens_cum += n_tok_mb
        raw_bytes_cum += raw_bytes_mb
        wall_s_cum += wall_s_mb
        cpu_overhead_s_cum += cpu_overhead_mb

        pkv_health = _inspect_pkv_health(pkv)
        live_vram_mb, peak_vram_mb = _vram_stats_mb(dev)
        bits_finite = math.isfinite(shannon_bits_mb) and math.isfinite(q_bits_mb)
        mb_all_finite = bool(mb_logits_finite and bits_finite and pkv_health["kv_all_finite"])
        all_finite_ever = all_finite_ever and mb_all_finite

        est_bytes_marg = int(math.ceil(q_bits_mb / 8.0))
        est_bytes_cum = int(math.ceil(q_bits_cum / 8.0)) + _STREAM_NPPM_HEADER_SIZE + 2

        marg_bpb = 8.0 * est_bytes_marg / max(1, raw_bytes_mb)
        cum_bpb = 8.0 * est_bytes_cum / max(1, raw_bytes_cum)
        marg_ratio = raw_bytes_mb / max(1, est_bytes_marg)
        cum_ratio = raw_bytes_cum / max(1, est_bytes_cum)
        marg_bpt = shannon_bits_mb / max(1, n_tok_mb)
        cum_bpt = shannon_bits_cum / max(1, n_tokens_cum)
        tok_s_marg = n_tok_mb / max(1e-6, wall_s_mb)
        tok_s_cum = n_tokens_cum / max(1e-6, wall_s_cum)

        ratio_vs_lzma9_cum = round(lz_cum_b / max(1, est_bytes_cum), 4) if lz_cum_b > 0 else None
        ratio_vs_lzma9_marg = round(lz_marg_b / max(1, est_bytes_marg), 4) if lz_marg_b > 0 else None

        milestone_entry: dict[str, Any] = {
            "mb_index": mb_index,
            "milestone_key": mkey,
            "mode": kv_cfg.mode,
            "raw_bytes_marginal": raw_bytes_mb,
            "raw_bytes_cumulative": raw_bytes_cum,
            "n_tokens_marginal": n_tok_mb,
            "n_tokens_cumulative": n_tokens_cum,
            "bytes_per_token_marginal": round(raw_bytes_mb / max(1, n_tok_mb), 4),
            "shannon_bits_marginal": round(shannon_bits_mb, 3),
            "shannon_bits_cumulative": round(shannon_bits_cum, 3),
            "quant_cdf_bits_marginal": round(q_bits_mb, 3),
            "quant_cdf_bits_cumulative": round(q_bits_cum, 3),
            "est_compressed_bytes_marginal": est_bytes_marg,
            "est_compressed_bytes_cumulative": est_bytes_cum,
            "marginal_bpb": round(marg_bpb, 4),
            "cumulative_bpb": round(cum_bpb, 4),
            "shannon_marginal_bpb": round(shannon_bits_mb / max(1, raw_bytes_mb), 4),
            "shannon_cumulative_bpb": round(shannon_bits_cum / max(1, raw_bytes_cum), 4),
            "marginal_ratio": round(marg_ratio, 4),
            "cumulative_ratio": round(cum_ratio, 4),
            "marginal_bpt": round(marg_bpt, 4),
            "cumulative_bpt": round(cum_bpt, 4),
            "marginal_ppl": round(math.exp(min(20.0, marg_bpt * math.log(2.0))), 4),
            "cumulative_ppl": round(math.exp(min(20.0, cum_bpt * math.log(2.0))), 4),
            "peak_vram_mb": peak_vram_mb,
            "live_vram_mb": live_vram_mb,
            "live_kv_mb": pkv_health["live_kv_mb"],
            "max_kv_mb": round(ctrl.max_kv_bytes / (1024.0 ** 2), 3),
            "live_gdn_mb": pkv_health["live_gdn_mb"],
            "tok_s": round(tok_s_cum, 1),
            "tok_s_marginal": round(tok_s_marg, 1),
            "tok_s_cumulative": round(tok_s_cum, 1),
            "wall_s_marginal": round(wall_s_mb, 3),
            "wall_s_cumulative": round(wall_s_cum, 3),
            "cpu_mixer_bias_s_marginal": round(cpu_overhead_mb, 3),
            "cpu_mixer_bias_s_cumulative": round(cpu_overhead_s_cum, 3),
            "folds_marginal": int(ctrl.folds - folds_before),
            "folds_total": int(ctrl.folds),
            "resets_total": int(ctrl.resets),
            "final_temperature": round(temp_mod.temperature, 5) if temp_mod is not None else 1.0,
            "lzma9_marginal_bytes": lz_marg_b,
            "lzma9_cumulative_bytes": lz_cum_b,
            "ratio_vs_lzma9": ratio_vs_lzma9_cum,
            "marginal_ratio_vs_lzma9": ratio_vs_lzma9_marg,
            "domains": sl.get("domains", []),
            "numerical_health": {
                "all_finite": mb_all_finite,
                "logits_finite": bool(mb_logits_finite),
                "bits_finite": bool(bits_finite),
                "kv_all_finite": bool(pkv_health["kv_all_finite"]),
                "kv_max_abs": pkv_health["kv_max_abs"],
            },
        }
        milestones_out[mkey] = milestone_entry

        if verbose:
            vs_str = f"{ratio_vs_lzma9_cum:.2f}x<lzma9" if ratio_vs_lzma9_cum is not None else "n/a"
            print(
                f"  [{kv_cfg.mode:20s} | {mkey:5s}] cum={cum_bpb:.4f} bpb ({cum_ratio:5.2f}x, {vs_str}) | "
                f"marg={marg_bpb:.4f} bpb | KV={pkv_health['live_kv_mb']:.2f}MB | "
                f"VRAM={peak_vram_mb:.0f}MB | {tok_s_marg:.0f} tok/s | folds={ctrl.folds} | "
                f"finite={mb_all_finite}",
                flush=True,
            )

        # Save resume sidecar BEFORE firing external checkpoint callback so crash recovery is atomic
        if resume_state_path:
            if sl_idx < len(mb_slices) - 1:
                try:
                    _save_resume_sidecar(
                        resume_state_path,
                        {
                            "completed_mb": sl_idx + 1,
                            "corpus_sha256": corpus_sha256,
                            "pos_seen": pos_seen,
                            "chunk_toks": chunk_toks,
                            "prev_tok": prev_tok,
                            "nppm_state": _export_nppm_state(temp_mod, bias_mod, mixer_mod, ctrl, pkv),
                        },
                    )
                except Exception as exc:
                    if verbose:
                        print(f"  [RESUME SIDECAR WARN] {exc}", flush=True)
            elif os.path.exists(resume_state_path):
                try:
                    os.remove(resume_state_path)
                except OSError:
                    pass

        if on_milestone_done is not None:
            on_milestone_done(mkey, milestone_entry, dict(milestones_out))

    # Build arm-level scaling, drift audit & throughput extrapolation summary
    ordered_ms = [milestones_out[sl["milestone_key"]] for sl in mb_slices if sl["milestone_key"] in milestones_out]
    final_m = ordered_ms[-1] if ordered_ms else {}
    drift_audit = compute_drift_audit(ordered_ms)
    extrapolation = compute_throughput_extrapolation(ordered_ms, kv_mode=kv_cfg.mode)

    arm_summary: dict[str, Any] = {
        "mode": kv_cfg.mode,
        "kv_config": {
            "mode": kv_cfg.mode,
            "sink": int(kv_cfg.sink),
            "window": int(kv_cfg.window),
            "m_sal": int(kv_cfg.m_sal),
            "fold_trigger": int(kv_cfg.fold_trigger),
            "chunk_reset_len": int(kv_cfg.chunk_reset_len),
            "use_dedup_nms": bool(kv_cfg.use_dedup_nms),
            "tau_cos": float(kv_cfg.tau_cos),
        },
        "nppm_flags": nc.to_flags(),
        "prefill_chunk": c_sz,
        "lm_head_slice": lh_slice,
        "resumed_from_mb": resumed_from_mb,
        "resumed_with_exact_state": bool(resumed_with_exact_state),
        "completed_milestones": len(ordered_ms),
        "total_milestones": len(mb_slices),
        "status": "complete" if len(ordered_ms) == len(mb_slices) else "partial",
        "final": final_m,
        "drift_audit": drift_audit,
        "throughput_extrapolation": extrapolation,
        "milestones": milestones_out,
        "final_sparse_bias_stats": bias_mod.stats() if bias_mod is not None else None,
        "final_neural_ppm_stats": mixer_mod.stats() if mixer_mod is not None else None,
    }
    return arm_summary


# ---------------------------------------------------------------------------
# 5. Flat O(1) Drift Audit & Multi-Scale Throughput Extrapolation Math
# ---------------------------------------------------------------------------


def _ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 1e-12:
        return 0.0
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return num / denom


def compute_drift_audit(ordered_milestones: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute quantitative flat-memory, zero-numerical-drift, and flat-speed audit metrics."""
    if not ordered_milestones:
        return {}
    xs = [float(m["mb_index"]) for m in ordered_milestones]
    live_kvs = [float(m["live_kv_mb"]) for m in ordered_milestones]
    peak_vrams = [float(m["peak_vram_mb"]) for m in ordered_milestones]
    live_vrams = [float(m["live_vram_mb"]) for m in ordered_milestones]
    tok_s_m = [float(m["tok_s_marginal"]) for m in ordered_milestones]
    kv_max_abs_list = [float(m.get("numerical_health", {}).get("kv_max_abs", 0.0)) for m in ordered_milestones]
    all_finite = all(bool(m.get("numerical_health", {}).get("all_finite", True)) for m in ordered_milestones)

    tok_s_first = tok_s_m[0]
    tok_s_last = tok_s_m[-1]
    retention_pct = 100.0 * tok_s_last / max(1e-6, tok_s_first)

    return {
        "num_milestones": len(ordered_milestones),
        "all_milestones_finite": bool(all_finite),
        "peak_vram_mb_min": round(min(peak_vrams), 2),
        "peak_vram_mb_max": round(max(peak_vrams), 2),
        "peak_vram_drift_mb": round(max(peak_vrams) - min(peak_vrams), 2),
        "live_vram_mb_first": round(live_vrams[0], 2),
        "live_vram_mb_last": round(live_vrams[-1], 2),
        "vram_under_4500mb": bool(max(peak_vrams) < 4500.0),
        "live_kv_mb_first": round(live_kvs[0], 3),
        "live_kv_mb_last": round(live_kvs[-1], 3),
        "live_kv_mb_max": round(max(live_kvs), 3),
        "live_kv_drift_mb": round(abs(live_kvs[-1] - live_kvs[0]), 3),
        "live_kv_slope_mb_per_mb": round(_ols_slope(xs, live_kvs), 5),
        "kv_max_abs_min": round(min(kv_max_abs_list), 4),
        "kv_max_abs_max": round(max(kv_max_abs_list), 4),
        "tok_s_marginal_first": round(tok_s_first, 1),
        "tok_s_marginal_last": round(tok_s_last, 1),
        "tok_s_marginal_mean": round(sum(tok_s_m) / len(tok_s_m), 1),
        "tok_s_retention_pct": round(retention_pct, 2),
        "tok_s_slope_per_mb": round(_ols_slope(xs, tok_s_m), 3),
    }


def compute_throughput_extrapolation(
    ordered_milestones: Sequence[dict[str, Any]],
    *,
    kv_mode: str,
    kv_bytes_per_token_full_qwen35: int = 32768,  # 8 full-attn layers * 4 KV heads * 256 dim * 2 (K+V) * 2B (bf16) = 32 KB/tok
) -> dict[str, Any]:
    """Extrapolate linear O(L) time and O(1) vs O(L) KV memory to 10 MB / 100 MB / 1 GB / 10 GB."""
    if not ordered_milestones:
        return {}
    last = ordered_milestones[-1]
    raw_b = max(1, int(last["raw_bytes_cumulative"]))
    n_tok = max(1, int(last["n_tokens_cumulative"]))
    wall_s = max(1e-6, float(last["wall_s_cumulative"]))
    bpt_bytes = raw_b / n_tok
    tok_s = n_tok / wall_s
    mb_per_s = (raw_b / 1e6) / wall_s
    fixed_kv_mb = float(last["max_kv_mb"])

    targets_mb = (10, 100, 1000, 10000)
    table: dict[str, dict[str, Any]] = {}
    for t_mb in targets_mb:
        t_bytes = t_mb * 1_000_000
        est_tokens = int(round(t_bytes / max(1e-6, bpt_bytes)))
        est_wall_s = est_tokens / max(1e-6, tok_s)
        full_kv_gb = (est_tokens * kv_bytes_per_token_full_qwen35) / (1024.0 ** 3)
        kv_savings_x = (full_kv_gb * 1024.0) / max(1e-3, fixed_kv_mb) if fixed_kv_mb > 0 else None
        table[f"{t_mb}MB"] = {
            "target_bytes": t_bytes,
            "est_tokens": est_tokens,
            "est_wall_s_b1": round(est_wall_s, 1),
            "est_wall_min_b1": round(est_wall_s / 60.0, 2),
            "est_wall_hr_b1": round(est_wall_s / 3600.0, 3),
            "live_kv_mb": round(fixed_kv_mb, 2),
            "hypothetical_full_kv_gb": round(full_kv_gb, 2),
            "kv_reduction_vs_full_x": round(kv_savings_x, 1) if kv_savings_x is not None else None,
        }

    return {
        "kv_mode": kv_mode,
        "measured_bytes_per_token": round(bpt_bytes, 4),
        "measured_tok_s_b1": round(tok_s, 1),
        "measured_kb_s_b1": round(mb_per_s * 1000.0, 2),
        "measured_mb_per_min_b1": round(mb_per_s * 60.0, 3),
        "scale_projections": table,
    }


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint (Lazy-Loads GPU Engine AFTER Argparse for CPU Safety)
# ---------------------------------------------------------------------------


def _tokenize_mb_slices(
    tok: Any,
    raw_bytes: bytes,
    per_mb_manifest: Sequence[dict[str, Any]],
    per_mb_lzma9: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Tokenize each UTF-8-aligned MB slice cleanly and verify BPE bijection."""
    slices: list[dict[str, Any]] = []
    total_tokens = 0
    all_bpe_exact = True
    per_mb_lz = per_mb_lzma9 or {}

    for mbm in per_mb_manifest:
        mkey = mbm["milestone_key"]
        ms = int(mbm["byte_start"])
        me = int(mbm["byte_end"])
        mb_raw = raw_bytes[ms:me]
        text = mb_raw.decode("utf-8")
        ids = tok.encode(text, add_special_tokens=False)
        decoded = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        bpe_exact = decoded.encode("utf-8") == mb_raw
        if not bpe_exact:
            all_bpe_exact = False
        lz_info = per_mb_lz.get(mkey, {})
        slices.append({
            "mb_index": int(mbm["mb_index"]),
            "milestone_key": mkey,
            "byte_start": ms,
            "byte_end": me,
            "raw_bytes_len": len(mb_raw),
            "token_ids": ids,
            "bpe_bit_exact": bool(bpe_exact),
            "domains": mbm["domains"],
            "lzma9_marginal_bytes": int(lz_info.get("lzma9_marginal_bytes", 0)),
            "lzma9_cumulative_bytes": int(lz_info.get("lzma9_cumulative_bytes", 0)),
        })
        total_tokens += len(ids)

    return slices, total_tokens, all_bpe_exact


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage D-14 (Track C-2o): 10 MB (~2.7M-Token) Multi-Domain Scaling, Flat O(1) VRAM Drift Audit & Throughput Extrapolation"
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt-v2", default=os.path.join(ROOT, "adapters", "qwen35_salience_v2_prose_2mb_b1.pt"))
    ap.add_argument("--enwik-path", default=os.path.join(ROOT, "data", "enwik8_1mb.bin"))
    ap.add_argument("--authentic-mix-path", default=os.path.join(ROOT, "data", "authentic_mix.jsonl"))
    ap.add_argument("--target-mb", type=int, default=10, help="Target stream size in MB (default: 10 = 10,000,000 B)")
    ap.add_argument("--bytes-per-mb", type=int, default=1_000_000, help="Bytes per milestone slice (default: 1,000,000)")
    ap.add_argument("--prefill-chunk", type=int, default=512, help="Backbone prefill chunk length (default: 512)")
    ap.add_argument("--lm-head-slice", type=int, default=64, help="Chunked lm_head projection slice (default: 64, VRAM < 4.5 GB)")
    ap.add_argument(
        "--arms",
        default=",".join(DEFAULT_ARM_NAMES),
        help=f"Comma-separated neural arms to run (subset of {list(DEFAULT_ARM_NAMES)})",
    )
    ap.add_argument("--resume", action="store_true", help="Resume cleanly, skipping already-completed MB milestones")
    ap.add_argument("--classical-only", action="store_true", help="Build mega-stream and run classical baselines only (CPU)")
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "results", "intelligence", "qwen35_track_c2o_10mb_scaling_drift.json"),
    )
    args = ap.parse_args()

    selected_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = set(selected_arms) - set(DEFAULT_ARM_NAMES)
    if unknown:
        raise ValueError(f"Unknown --arms {sorted(unknown)}; expected subset of {list(DEFAULT_ARM_NAMES)}")

    t_all = time.perf_counter()
    target_bytes = int(args.target_mb) * int(args.bytes_per_mb)

    print(
        f"\n=== [Stage D-14 (Track C-2o): {args.target_mb} MB ({target_bytes:,} B) Multi-Domain Scaling & Drift Audit] ===",
        flush=True,
    )
    raw_bytes, manifest = build_multi_domain_megastream(
        ROOT,
        target_bytes=target_bytes,
        bytes_per_mb=int(args.bytes_per_mb),
        enwik_path=args.enwik_path,
        authentic_mix_path=args.authentic_mix_path,
    )
    corpus_sha = manifest["sha256"]
    print(
        f"  Mega-Stream built: {len(raw_bytes):,} B ({manifest['num_milestones']} milestones) | "
        f"valid_utf8=True | sha256={corpus_sha[:16]}",
        flush=True,
    )
    for sm in manifest["sections"]:
        print(f"    - {sm['domain']:34s}: {sm['bytes']:9,d} B ({sm['share_pct']:5.1f}%) | sha={sm['sha256'][:12]}", flush=True)

    existing_doc = _load_json_if_exists(args.out) if args.resume else {}
    if args.resume and existing_doc:
        prev_sha = existing_doc.get("corpus_meta", {}).get("sha256")
        if prev_sha and prev_sha != corpus_sha:
            raise ValueError(
                f"--resume corpus SHA-256 mismatch: existing={prev_sha[:16]} vs current={corpus_sha[:16]}. "
                f"Use matching --target-mb/--bytes-per-mb or remove {args.out}."
            )

    _save_merged_atomic(args.out, "corpus_meta", manifest)

    # 1. Classical Baselines (`gzip -9`, `bz2 -9`, `lzma -9` 64 MiB dict + per-MB lzma9)
    if (
        args.resume
        and isinstance(existing_doc.get("classical_baselines"), dict)
        and existing_doc["classical_baselines"].get("sha256") == corpus_sha
        and "per_mb_lzma9" in existing_doc["classical_baselines"]
    ):
        classical = existing_doc["classical_baselines"]
        print("  [RESUME] Reusing cached classical baselines (gzip-9 / bz2-9 / lzma-9 64MB dict).", flush=True)
    else:
        print("\n=== [Part 1: Classical Baselines on Full Mega-Stream (gzip-9, bz2-9, lzma-9 64MB dict)] ===", flush=True)
        classical = benchmark_classical_10mb(
            raw_bytes,
            per_mb_manifest=manifest["per_mb_manifest"],
            compute_per_mb_lzma=True,
        )
        _save_merged_atomic(args.out, "classical_baselines", classical)

    for cname in ("gzip_9", "bz2_9", "lzma_9"):
        c = classical[cname]
        print(
            f"  [{cname:8s}] {c['compressed_bytes']:9,d} B ({c['compression_ratio']:6.2f}x, "
            f"{c['bits_per_byte']:.4f} bpb) | enc={c['encode_s']:.2f}s dec={c['decode_s']:.2f}s | "
            f"SHA256_EXACT={c['sha256_exact']}",
            flush=True,
        )

    if args.classical_only:
        _save_merged_atomic(args.out, "summary", {
            "status": "classical_only_complete",
            "target_bytes": target_bytes,
            "corpus_sha256": corpus_sha,
            "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        })
        print(f"\n[Stage D-14 classical-only COMPLETE] -> {args.out}", flush=True)
        return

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
    bank_v2 = Qwen35LearnedKVBank.load(args.ckpt_v2, device=dev)
    bos_id = (
        int(tok.bos_token_id)
        if isinstance(tok.bos_token_id, int)
        else (int(tok.eos_token_id) if isinstance(tok.eos_token_id, int) else 0)
    )

    mb_slices, total_tokens, all_bpe_exact = _tokenize_mb_slices(
        tok,
        raw_bytes,
        manifest["per_mb_manifest"],
        per_mb_lzma9=classical.get("per_mb_lzma9"),
    )
    print(
        f"\n  Tokenized {len(raw_bytes):,} B -> {total_tokens:,} tokens "
        f"({len(raw_bytes) / max(1, total_tokens):.3f} B/tok) | all_bpe_exact={all_bpe_exact}",
        flush=True,
    )
    manifest_tok = dict(manifest)
    manifest_tok["total_tokens"] = total_tokens
    manifest_tok["bytes_per_token"] = round(len(raw_bytes) / max(1, total_tokens), 4)
    manifest_tok["all_bpe_bit_exact"] = bool(all_bpe_exact)
    _save_merged_atomic(args.out, "corpus_meta", manifest_tok)

    full_nppm_cfg = NeuralPPMConfig(
        use_causal_temp=True,
        use_neural_ppm=True,
        use_lz77_pointer=True,
        use_sparse_logit_bias=True,
    )

    arm_specs: dict[str, tuple[StreamingKVConfig, Any | None]] = {
        "chunk_reset_4k_neural_ppm": (
            make_kv_config("chunk_reset_4k", chunk_reset_len=4096),
            None,
        ),
        "o1_salience_v2_dedup_neural_ppm": (
            make_kv_config(
                "o1_salience_v2_dedup",
                sink=64,
                window=512,
                m_sal=128,
                fold_trigger=128,
                use_dedup_nms=True,
                tau_cos=0.88,
            ),
            bank_v2,
        ),
    }

    arms_results: dict[str, Any] = dict(existing_doc.get("neural_streaming_arms", {})) if args.resume else {}

    for arm_name in selected_arms:
        kv_cfg, kv_bank = arm_specs[arm_name]
        print(
            f"\n=== [Part 2: Neural Streaming Arm `{arm_name}` (mode={kv_cfg.mode}, "
            f"prefill_chunk={args.prefill_chunk}, lm_head_slice={args.lm_head_slice})] ===",
            flush=True,
        )
        prev_arm = arms_results.get(arm_name, {}) if args.resume else {}
        prev_ms = prev_arm.get("milestones", {}) if isinstance(prev_arm, dict) else {}
        sidecar_p = f"{os.path.abspath(args.out)}.resume.{arm_name}.pt"

        def _on_mb_done(_mkey: str, _entry: dict[str, Any], all_ms: dict[str, Any], _arm: str = arm_name) -> None:
            arms_results[_arm] = {
                **(arms_results.get(_arm, {}) if isinstance(arms_results.get(_arm), dict) else {}),
                "mode": kv_cfg.mode,
                "status": "in_progress",
                "completed_milestones": len(all_ms),
                "total_milestones": len(mb_slices),
                "milestones": all_ms,
            }
            _save_merged_atomic(args.out, "neural_streaming_arms", arms_results)

        arm_res = stream_neural_ppm_milestones(
            model,
            mb_slices,
            kv_cfg=kv_cfg,
            kv_bank=kv_bank,
            nppm_cfg=full_nppm_cfg,
            bos_token_id=bos_id,
            prefill_chunk=int(args.prefill_chunk),
            lm_head_slice=int(args.lm_head_slice),
            is_hybrid_qwen35=True,
            corpus_sha256=corpus_sha,
            existing_milestones=prev_ms if args.resume else None,
            resume_state_path=sidecar_p,
            on_milestone_done=_on_mb_done,
            verbose=True,
        )
        arms_results[arm_name] = arm_res
        _save_merged_atomic(args.out, "neural_streaming_arms", arms_results)
        _cleanup_device(dev)

    # Final comparative summary
    lz_b = int(classical["lzma_9"]["compressed_bytes"])
    gz_b = int(classical["gzip_9"]["compressed_bytes"])
    bz_b = int(classical["bz2_9"]["compressed_bytes"])
    arm_compare: dict[str, Any] = {}
    for arm_name, ares in arms_results.items():
        fin = ares.get("final", {})
        if not fin:
            continue
        est_b = int(fin["est_compressed_bytes_cumulative"])
        arm_compare[arm_name] = {
            "est_compressed_bytes": est_b,
            "cumulative_bpb": fin["cumulative_bpb"],
            "cumulative_ratio": fin["cumulative_ratio"],
            "vs_gzip9_ratio": round(gz_b / max(1, est_b), 4),
            "vs_bz2_9_ratio": round(bz_b / max(1, est_b), 4),
            "vs_lzma9_ratio": round(lz_b / max(1, est_b), 4),
            "max_kv_mb": fin["max_kv_mb"],
            "peak_vram_mb": ares.get("drift_audit", {}).get("peak_vram_mb_max", fin["peak_vram_mb"]),
            "tok_s": fin["tok_s_cumulative"],
            "folds_total": fin["folds_total"],
            "all_milestones_finite": ares.get("drift_audit", {}).get("all_milestones_finite", True),
            "vram_under_4500mb": ares.get("drift_audit", {}).get("vram_under_4500mb", True),
        }

    _, overall_peak_vram = _vram_stats_mb(dev)
    _save_merged_atomic(args.out, "summary", {
        "status": "complete",
        "target_bytes": target_bytes,
        "total_tokens": total_tokens,
        "corpus_sha256": corpus_sha,
        "classical_best_bytes": min(gz_b, bz_b, lz_b),
        "lzma9_bytes": lz_b,
        "arm_comparison": arm_compare,
        "peak_vram_mb": overall_peak_vram,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    })
    print(
        f"\n[Stage D-14 Track C-2o COMPLETE] Peak VRAM={overall_peak_vram:.1f} MB | "
        f"Elapsed={time.perf_counter() - t_all:.1f}s -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
