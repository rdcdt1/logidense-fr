"""Stage D-10 (`Track C-2k`): Zero-Decompression Compressed-Domain Semantic Search &
Split-Stream `.q35x` v2 (`eval_track_c2k_semantic_search_compressed.py`).

Three integrated components targeting `Qwen3.5-4B` (`< 4.5 GB` VRAM, atomic incremental JSON
output to `results/intelligence/qwen35_track_c2k_semantic_search_compressed.json`):

  - **Part A — Split-Stream `.q35x` v2 Container (`pack_split_stream_q35x_v2` / `unpack_split_stream_q35x_v2`):**
      Separates every tensor in an `ExtremeNeuralArchive` into two homogeneous entropy streams:
        * `float_stream`: all `FP16`/`BF16` (`byte_shuffle(width=2)`) + `FP32` (`byte_shuffle(width=4)`)
          tensors (KV per-group scales/zeros, GDN singular values `S`, etc.) -> `lzma -9`.
        * `int_stream`: all packed `uint8`/`int8` (and integer) quantized KV & SVD factor bytes -> raw `lzma -9`.
      Verifies **bit-exact tensor restoration** (`torch.equal` on every single tensor) and logs exact
      MB saved vs Stage D-3 `.q35x` v1 `lzma-3` and raw `lzma-9`.

  - **Part B — Zero-Decompression Compressed-Domain Semantic Search (NoPE-Key MaxSim + `~2.5 KB` `.q35t` Header):**
      Builds a 24-document realistic heterogeneous library (`~4,096` tokens/doc = `~98k` total tokens,
      disjoint background slices from `data/authentic_mix.jsonl` + 24 distinct domain technical specs
      across 8 domains x 3 docs/domain). Compresses every doc ONCE into a Split-Stream `.q35x` v2
      archive (`PROFILE_SUB1P5MB`, `160t`, `sink=64, m_sal=96`) AND extracts a standalone `~2.5 KB`
      `int8` NoPE Semantic Header (mean-pooled + top-8 spherical k-means NoPE keys `dims [64:256]` at
      retrieval-hub layers `(11, 15, 19, 23)`). Evaluates 48 queries (24 Lexical/Direct + 24 strictly
      Zero-Keyword-Overlap Paraphrase queries) across 4 retrieval methods:
        1. `bm25_raw_text` (requires full raw text / decompression)
        2. `tfidf_char_word_raw_text` (requires full raw text / decompression)
        3. `nope_maxsim_q35x_zero_decomp` (ONE short query forward pass -> `q_nope` MaxSim vs archived `k_sal_nope`)
        4. `q35t_header_2p5kb_zero_decomp` (`q_nope` vs standalone `~2.5 KB` `.q35t` NoPE header)

  - **Part C — End-to-End Compressed RAG (`Zero-Decomp Retrieve Top-4 .q35x -> Hot-Merge -> Zero-Prefill QA`):**
      Evaluates 8 multi-fact / cross-doc questions (4 single-doc + 4 two-doc cross-reference):
      retrieves Top-4 `.q35x` archives via `nope_maxsim_q35x_zero_decomp`, hot-merges them via
      `merge_neural_archives(..., gdn_blend="normalized_sum")`, and answers via `query_from_archive`
      with ZERO document re-prefill!
"""
from __future__ import annotations

import argparse
import json
import lzma
import math
import os
import re
import struct
import sys
import tempfile
import time
from collections import Counter
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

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

from eval_track_c2j_hybrid_classical_neural import (  # noqa: E402
    byte_shuffle_decode,
    byte_shuffle_encode,
)
from qwen35_extreme_neural_archives import (  # noqa: E402
    PROFILE_SUB1MB,
    PROFILE_SUB1P5MB,
    ExtremeNeuralArchive,
    MixedPrecisionKVQuantizer,
    _DTYPE_TO_STR,
    _STR_TO_DTYPE,
    _tensor_to_raw_bytes,
    merge_neural_archives,
)
from qwen35_o1_neural_compressor import (  # noqa: E402
    FULL_LAYERS,
    StreamingKVConfig,
    ingest_document_to_o1_cache,
    query_from_archive,
)

# ---------------------------------------------------------------------------
# Constants & Atomic JSON Checkpointing
# ---------------------------------------------------------------------------

HUB_LAYERS: tuple[int, ...] = (11, 15, 19, 23)
NOPE_ROT_DIM: int = 64

Q35X_V2_MAGIC: bytes = b"Q352"
Q35X_V2_VERSION: int = 2
# magic(4), ver(1), flags(1), preset(1), reserved(1), meta_raw(4), meta_comp(4),
# f16_raw(8), f32_raw(8), float_comp(8), int_raw(8), int_comp(8) = 56 bytes
_Q35X_V2_HDR_FMT = "<4sBBBBIIQQQQQ"
_Q35X_V2_HDR_SIZE = struct.calcsize(_Q35X_V2_HDR_FMT)

Q35T_HDR_MAGIC: bytes = b"Q35H"
Q35T_HDR_VERSION: int = 1
# magic(4), ver(1), n_layers(1), n_heads(1), n_vecs(1), d_sub(2), d_nope(2) = 12 bytes
_Q35T_HDR_FMT = "<4sBBBBHH"
_Q35T_HDR_SIZE = struct.calcsize(_Q35T_HDR_FMT)

_FLOAT2_DTYPES = {torch.float16, torch.bfloat16}
_FLOAT4_DTYPES = {torch.float32}


def _save_merged_atomic(path: str, key: str, payload: Any) -> None:
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    obj: dict[str, Any] = {}
    if os.path.exists(abs_p):
        try:
            with open(abs_p, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except Exception:
            obj = {}
    obj[key] = payload
    obj["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp_p, abs_p)


# ---------------------------------------------------------------------------
# Part A: Split-Stream `.q35x` v2 Container
# ---------------------------------------------------------------------------


def _extract_split_tensors(
    obj: Any,
    f16_chunks: list[bytes],
    f16_off: list[int],
    f32_chunks: list[bytes],
    f32_off: list[int],
    int_chunks: list[bytes],
    int_off: list[int],
) -> Any:
    """Recursively separate tensors into f16/bf16, f32, and int/uint8 byte streams."""
    if isinstance(obj, torch.Tensor):
        dt = obj.dtype
        if dt not in _DTYPE_TO_STR:
            raise TypeError(f"Unsupported tensor dtype in Split-Stream .q35x v2: {dt}")
        raw = _tensor_to_raw_bytes(obj)
        nbytes = len(raw)
        if dt in _FLOAT2_DTYPES:
            stream_id = 0  # float16/bfloat16 (2-byte aligned by construction)
            off = f16_off[0]
            f16_chunks.append(raw)
            f16_off[0] += nbytes
        elif dt in _FLOAT4_DTYPES:
            stream_id = 1  # float32 (4-byte aligned by construction)
            off = f32_off[0]
            f32_chunks.append(raw)
            f32_off[0] += nbytes
        else:
            stream_id = 2  # uint8/int8/int16/int32
            align = max(1, int(obj.element_size()))
            if align > 1:
                pad = (-int_off[0]) % align
                if pad:
                    int_chunks.append(b"\x00" * pad)
                    int_off[0] += pad
            off = int_off[0]
            int_chunks.append(raw)
            int_off[0] += nbytes
        return {
            "__st__": [stream_id, off, nbytes, _DTYPE_TO_STR[dt], [int(s) for s in obj.shape]]
        }
    if isinstance(obj, dict):
        if obj and all(isinstance(k, int) for k in obj.keys()):
            return {
                "__intdict__": [
                    [
                        int(k),
                        _extract_split_tensors(v, f16_chunks, f16_off, f32_chunks, f32_off, int_chunks, int_off),
                    ]
                    for k, v in obj.items()
                ]
            }
        return {
            str(k): _extract_split_tensors(v, f16_chunks, f16_off, f32_chunks, f32_off, int_chunks, int_off)
            for k, v in obj.items()
        }
    if isinstance(obj, tuple):
        return {
            "__tuple__": [
                _extract_split_tensors(v, f16_chunks, f16_off, f32_chunks, f32_off, int_chunks, int_off)
                for v in obj
            ]
        }
    if isinstance(obj, list):
        return [
            _extract_split_tensors(v, f16_chunks, f16_off, f32_chunks, f32_off, int_chunks, int_off)
            for v in obj
        ]
    return obj


def _restore_split_tensors(
    obj: Any,
    streams_u8: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> Any:
    """Inverse of `_extract_split_tensors`, restoring exact dtype, shape, and bytes."""
    if isinstance(obj, dict):
        if "__st__" in obj and len(obj) == 1:
            stream_id, off, nbytes, dt_str, shape = obj["__st__"]
            dt = _STR_TO_DTYPE[str(dt_str)]
            off_i, nb_i = int(off), int(nbytes)
            if nb_i == 0:
                return torch.empty(tuple(int(s) for s in shape), dtype=dt)
            buf = streams_u8[int(stream_id)]
            # Clone slice so each restored tensor owns clean aligned storage
            return buf[off_i : off_i + nb_i].clone().view(dt).reshape(tuple(int(s) for s in shape))
        if "__intdict__" in obj and len(obj) == 1:
            return {int(k): _restore_split_tensors(v, streams_u8) for k, v in obj["__intdict__"]}
        if "__tuple__" in obj and len(obj) == 1:
            return tuple(_restore_split_tensors(v, streams_u8) for v in obj["__tuple__"])
        return {k: _restore_split_tensors(v, streams_u8) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_restore_split_tensors(v, streams_u8) for v in obj]
    return obj


def _archive_to_body_dict(arch: ExtremeNeuralArchive) -> dict[str, Any]:
    return {
        "__q35x_kind__": "ExtremeNeuralArchive",
        "archive_id": arch.archive_id,
        "profile_name": arch.profile_name,
        "doc_tokens": arch.doc_tokens,
        "raw_text_bytes": arch.raw_text_bytes,
        "sink_tokens": arch.sink_tokens,
        "keep_sal": arch.keep_sal,
        "kv_quantized": arch.kv_quantized,
        "gdn_states": arch.gdn_states,
        "conv_states": arch.conv_states,
        "metrics": arch.metrics,
    }


def _body_dict_to_archive(body: dict[str, Any]) -> ExtremeNeuralArchive:
    return ExtremeNeuralArchive(
        archive_id=str(body["archive_id"]),
        profile_name=str(body["profile_name"]),
        doc_tokens=int(body["doc_tokens"]),
        raw_text_bytes=int(body["raw_text_bytes"]),
        sink_tokens=int(body["sink_tokens"]),
        keep_sal=int(body["keep_sal"]),
        kv_quantized=body["kv_quantized"],
        gdn_states=body["gdn_states"],
        conv_states=body["conv_states"],
        metrics=dict(body.get("metrics", {})),
    )


def pack_split_stream_q35x_v2(
    obj_or_archive: ExtremeNeuralArchive | dict[str, Any],
    path: str | None = None,
    *,
    lzma_preset: int = 9,
) -> tuple[bytes, dict[str, Any]]:
    """Pack an `ExtremeNeuralArchive` (or arbitrary mixed-dtype tensor dict) into Split-Stream `.q35x` v2.

    Stream layout:
      - `float_stream`: FP16/BF16 bytes -> `byte_shuffle(width=2)`, FP32 bytes -> `byte_shuffle(width=4)`,
        concatenated and compressed with `lzma -9`.
      - `int_stream`: packed uint8/int8 (and int16/int32) bytes -> raw `lzma -9`.
      - `meta_stream`: compact JSON manifest -> `lzma -9`.
    """
    t0 = time.perf_counter()
    if isinstance(obj_or_archive, ExtremeNeuralArchive):
        body: Any = _archive_to_body_dict(obj_or_archive)
    else:
        body = {"__q35x_kind__": "generic", "payload": obj_or_archive}

    f16_chunks: list[bytes] = []
    f32_chunks: list[bytes] = []
    int_chunks: list[bytes] = []
    f16_off, f32_off, int_off = [0], [0], [0]

    manifest = _extract_split_tensors(body, f16_chunks, f16_off, f32_chunks, f32_off, int_chunks, int_off)
    meta_raw = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    f16_raw = b"".join(f16_chunks)
    f32_raw = b"".join(f32_chunks)
    int_raw = b"".join(int_chunks)

    # Byte-shuffle float streams by element width to align exponent/mantissa bytes!
    f16_shuf = byte_shuffle_encode(f16_raw, 2) if f16_raw else b""
    f32_shuf = byte_shuffle_encode(f32_raw, 4) if f32_raw else b""
    float_joined = f16_shuf + f32_shuf

    preset = int(lzma_preset)
    meta_comp = lzma.compress(meta_raw, preset=preset)
    float_comp = lzma.compress(float_joined, preset=preset) if float_joined else b""
    int_comp = lzma.compress(int_raw, preset=preset) if int_raw else b""

    header = struct.pack(
        _Q35X_V2_HDR_FMT,
        Q35X_V2_MAGIC,
        Q35X_V2_VERSION,
        0,
        preset & 0xFF,
        0,
        len(meta_raw),
        len(meta_comp),
        len(f16_raw),
        len(f32_raw),
        len(float_comp),
        len(int_raw),
        len(int_comp),
    )
    container = header + meta_comp + float_comp + int_comp

    if path is not None:
        abs_p = os.path.abspath(path)
        os.makedirs(os.path.dirname(abs_p), exist_ok=True)
        tmp_p = f"{abs_p}.tmp.{os.getpid()}"
        with open(tmp_p, "wb") as f:
            f.write(container)
        os.replace(tmp_p, abs_p)

    encode_ms = (time.perf_counter() - t0) * 1000.0
    raw_tensor_bytes = len(f16_raw) + len(f32_raw) + len(int_raw)
    total_raw_bytes = len(meta_raw) + raw_tensor_bytes
    meta = {
        "format": "q35x_v2_split_stream",
        "lzma_preset": preset,
        "path": path,
        "meta_raw_bytes": len(meta_raw),
        "meta_comp_bytes": len(meta_comp),
        "float16_raw_bytes": len(f16_raw),
        "float32_raw_bytes": len(f32_raw),
        "float_raw_bytes": len(f16_raw) + len(f32_raw),
        "float_comp_bytes": len(float_comp),
        "float_ratio": round((len(f16_raw) + len(f32_raw)) / max(1, len(float_comp)), 4) if float_joined else 1.0,
        "int_raw_bytes": len(int_raw),
        "int_comp_bytes": len(int_comp),
        "int_ratio": round(len(int_raw) / max(1, len(int_comp)), 4) if int_raw else 1.0,
        "raw_payload_bytes": raw_tensor_bytes,
        "raw_payload_mb": round(raw_tensor_bytes / (1024 ** 2), 4),
        "total_raw_bytes": total_raw_bytes,
        "disk_bytes": len(container),
        "disk_mb": round(len(container) / (1024 ** 2), 4),
        "overall_ratio": round(total_raw_bytes / max(1, len(container)), 4),
        "encode_ms": round(encode_ms, 2),
    }
    return container, meta


def unpack_split_stream_q35x_v2(
    data_or_path: bytes | bytearray | memoryview | str | os.PathLike[str],
) -> tuple[Any, dict[str, Any]]:
    """Exact bit-faithful inverse of `pack_split_stream_q35x_v2`."""
    t0 = time.perf_counter()
    if isinstance(data_or_path, (str, os.PathLike)):
        with open(os.fspath(data_or_path), "rb") as f:
            raw_file = f.read()
        src_path: str | None = os.fspath(data_or_path)
    else:
        raw_file = bytes(data_or_path)
        src_path = None

    if len(raw_file) < _Q35X_V2_HDR_SIZE:
        raise ValueError("Corrupt .q35x v2 stream: shorter than header")

    (
        magic,
        ver,
        _flags,
        preset,
        _res,
        meta_raw_len,
        meta_comp_len,
        f16_raw_len,
        f32_raw_len,
        float_comp_len,
        int_raw_len,
        int_comp_len,
    ) = struct.unpack(_Q35X_V2_HDR_FMT, raw_file[:_Q35X_V2_HDR_SIZE])

    if magic != Q35X_V2_MAGIC or ver != Q35X_V2_VERSION:
        raise ValueError(f"Invalid .q35x v2 header: magic={magic!r}, ver={ver}")

    pos = _Q35X_V2_HDR_SIZE
    meta_comp = raw_file[pos : pos + meta_comp_len]
    pos += meta_comp_len
    float_comp = raw_file[pos : pos + float_comp_len]
    pos += float_comp_len
    int_comp = raw_file[pos : pos + int_comp_len]

    meta_raw = lzma.decompress(meta_comp)
    if len(meta_raw) != meta_raw_len:
        raise ValueError(f"Manifest length mismatch: {len(meta_raw)} != {meta_raw_len}")

    float_joined = lzma.decompress(float_comp) if float_comp_len > 0 else b""
    if len(float_joined) != f16_raw_len + f32_raw_len:
        raise ValueError("Float stream length mismatch")

    f16_raw = byte_shuffle_decode(float_joined[:f16_raw_len], 2) if f16_raw_len > 0 else b""
    f32_raw = byte_shuffle_decode(float_joined[f16_raw_len:], 4) if f32_raw_len > 0 else b""
    int_raw = lzma.decompress(int_comp) if int_comp_len > 0 else b""
    if len(int_raw) != int_raw_len:
        raise ValueError("Int stream length mismatch")

    u8_f16 = torch.frombuffer(bytearray(f16_raw), dtype=torch.uint8) if f16_raw else torch.empty((0,), dtype=torch.uint8)
    u8_f32 = torch.frombuffer(bytearray(f32_raw), dtype=torch.uint8) if f32_raw else torch.empty((0,), dtype=torch.uint8)
    u8_int = torch.frombuffer(bytearray(int_raw), dtype=torch.uint8) if int_raw else torch.empty((0,), dtype=torch.uint8)

    manifest = json.loads(meta_raw.decode("utf-8"))
    body = _restore_split_tensors(manifest, (u8_f16, u8_f32, u8_int))

    if isinstance(body, dict) and body.get("__q35x_kind__") == "ExtremeNeuralArchive":
        restored: Any = _body_dict_to_archive(body)
    elif isinstance(body, dict) and body.get("__q35x_kind__") == "generic":
        restored = body["payload"]
    else:
        restored = body

    decode_ms = (time.perf_counter() - t0) * 1000.0
    return restored, {
        "format": "q35x_v2_split_stream",
        "lzma_preset": int(preset),
        "path": src_path,
        "disk_bytes": len(raw_file),
        "disk_mb": round(len(raw_file) / (1024 ** 2), 4),
        "raw_payload_bytes": int(f16_raw_len + f32_raw_len + int_raw_len),
        "raw_payload_mb": round((f16_raw_len + f32_raw_len + int_raw_len) / (1024 ** 2), 4),
        "decode_ms": round(decode_ms, 2),
    }


def verify_tensors_bit_exact(orig: Any, restored: Any) -> tuple[bool, int]:
    """Recursively verify every `torch.Tensor` matches in dtype, shape, and `torch.equal` + raw bytes."""
    if isinstance(orig, ExtremeNeuralArchive) and isinstance(restored, ExtremeNeuralArchive):
        return verify_tensors_bit_exact(
            (orig.kv_quantized, orig.gdn_states, orig.conv_states),
            (restored.kv_quantized, restored.gdn_states, restored.conv_states),
        )
    if isinstance(orig, torch.Tensor):
        if not isinstance(restored, torch.Tensor):
            return False, 0
        if orig.dtype != restored.dtype or orig.shape != restored.shape:
            return False, 0
        a = orig.detach().cpu().contiguous()
        b = restored.detach().cpu().contiguous()
        if not torch.equal(a, b):
            return False, 0
        if _tensor_to_raw_bytes(a) != _tensor_to_raw_bytes(b):
            return False, 0
        return True, 1
    if isinstance(orig, dict):
        if not isinstance(restored, dict) or set(orig.keys()) != set(restored.keys()):
            return False, 0
        total = 0
        for k in orig.keys():
            ok, n = verify_tensors_bit_exact(orig[k], restored[k])
            if not ok:
                return False, total
            total += n
        return True, total
    if isinstance(orig, (list, tuple)):
        if type(orig) is not type(restored) or len(orig) != len(restored):
            return False, 0
        total = 0
        for a, b in zip(orig, restored):
            ok, n = verify_tensors_bit_exact(a, b)
            if not ok:
                return False, total
            total += n
        return True, total
    return (orig == restored), 0


def benchmark_split_stream_vs_v1(
    archive: ExtremeNeuralArchive,
    *,
    lzma_preset_v2: int = 9,
) -> dict[str, Any]:
    """Compare `.q35x` v1 (`none`, `lzma-3`, `lzma-9`) vs Split-Stream `.q35x` v2 (`lzma-9`) with bit-exact check."""
    v1_results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as td:
        for label, comp, preset in (
            ("raw_none", "none", 0),
            ("v1_lzma3_stage_d3", "lzma", 3),
            ("v1_lzma9_raw", "lzma", 9),
        ):
            p = os.path.join(td, f"{label}.q35x")
            sm = archive.save_q35x(p, compression=comp, lzma_preset=preset)
            reloaded, lm = ExtremeNeuralArchive.load_q35x(p)
            ok, n_tensors = verify_tensors_bit_exact(archive, reloaded)
            assert ok, f"Bit-exact check failed for {label}!"
            v1_results[label] = {
                "disk_bytes": int(sm["disk_bytes"]),
                "disk_mb": float(sm["disk_mb"]),
                "encode_ms": float(sm["save_ms"]),
                "decode_ms": float(lm["load_ms"]),
                "bit_exact": ok,
                "n_tensors_verified": n_tensors,
            }

        p_v2 = os.path.join(td, "split_v2.q35x2")
        _, v2_enc = pack_split_stream_q35x_v2(archive, path=p_v2, lzma_preset=lzma_preset_v2)
        v2_restored, v2_dec = unpack_split_stream_q35x_v2(p_v2)
        v2_ok, v2_n_tensors = verify_tensors_bit_exact(archive, v2_restored)
        assert v2_ok, "Bit-exact check failed for Split-Stream .q35x v2!"

    raw_b = v1_results["raw_none"]["disk_bytes"]
    lz3_b = v1_results["v1_lzma3_stage_d3"]["disk_bytes"]
    lz9_b = v1_results["v1_lzma9_raw"]["disk_bytes"]
    v2_b = v2_enc["disk_bytes"]

    return {
        "archive_id": archive.archive_id,
        "profile_name": archive.profile_name,
        "raw_payload_mb": v2_enc["raw_payload_mb"],
        "v1_raw_none": v1_results["raw_none"],
        "v1_lzma3_stage_d3": v1_results["v1_lzma3_stage_d3"],
        "v1_lzma9_raw": v1_results["v1_lzma9_raw"],
        "v2_split_stream_lzma9": {
            "disk_bytes": v2_b,
            "disk_mb": v2_enc["disk_mb"],
            "encode_ms": v2_enc["encode_ms"],
            "decode_ms": v2_dec["decode_ms"],
            "float_raw_bytes": v2_enc["float_raw_bytes"],
            "float_comp_bytes": v2_enc["float_comp_bytes"],
            "float_ratio": v2_enc["float_ratio"],
            "int_raw_bytes": v2_enc["int_raw_bytes"],
            "int_comp_bytes": v2_enc["int_comp_bytes"],
            "int_ratio": v2_enc["int_ratio"],
            "meta_comp_bytes": v2_enc["meta_comp_bytes"],
            "bit_exact": v2_ok,
            "n_tensors_verified": v2_n_tensors,
        },
        "saved_mb_vs_raw": round((raw_b - v2_b) / (1024 ** 2), 4),
        "saved_pct_vs_raw": round(100.0 * (raw_b - v2_b) / max(1, raw_b), 2),
        "saved_mb_vs_v1_lzma3": round((lz3_b - v2_b) / (1024 ** 2), 4),
        "saved_pct_vs_v1_lzma3": round(100.0 * (lz3_b - v2_b) / max(1, lz3_b), 2),
        "saved_mb_vs_v1_lzma9": round((lz9_b - v2_b) / (1024 ** 2), 4),
        "saved_pct_vs_v1_lzma9": round(100.0 * (lz9_b - v2_b) / max(1, lz9_b), 2),
    }


# ---------------------------------------------------------------------------
# Part B1: 24-Document Realistic Heterogeneous Library (8 Domains x 3 Docs)
#          + 48 Queries (24 Lexical/Direct + 24 Zero-Keyword-Overlap Paraphrases)
# ---------------------------------------------------------------------------

DOC_SYSTEM_PROMPT: str = (
    "You are an expert technical analyst with access to archived engineering specifications, "
    "clinical assay protocols, aerospace telemetry briefs, and laboratory incident dossiers. "
    "Answer questions accurately and concisely using exact figures from the relevant dossier(s). "
    "For numerical questions, place your final integer in \\boxed{...}."
)

STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "where", "while",
    "what", "which", "who", "whom", "whose", "why", "how", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "shall", "should", "can", "could", "may", "might", "must", "to", "of", "in", "on",
    "at", "by", "for", "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "from", "up", "down", "out", "off", "over",
    "under", "again", "further", "once", "here", "there", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own",
    "same", "so", "than", "too", "very", "just", "that", "this", "these", "those", "its",
    "their", "they", "them", "we", "our", "you", "your", "it", "as", "per", "via", "also",
    "used", "using", "uses", "use", "make", "made", "does", "need", "needs", "keep", "kept",
    "much", "many", "well", "within", "without", "across", "among", "upon", "onto", "until",
})


def extract_content_words(text: str) -> set[str]:
    """Extract lowercase alphanumeric content tokens (`len >= 4`, excluding standard stopwords)."""
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in toks if len(t) >= 4 and t not in STOPWORDS}


def verify_zero_keyword_overlap(query: str, spec_block: str) -> tuple[bool, set[str]]:
    """Verify strict zero overlap of content words (`len >= 4`) between paraphrase query & spec block."""
    q_words = extract_content_words(query)
    s_words = extract_content_words(spec_block)
    overlap = q_words & s_words
    return (len(overlap) == 0), overlap


LIBRARY_DOC_SPECS: list[dict[str, Any]] = [
    # ---- Domain 1: Physics / Optics (3 docs) ----
    {
        "doc_id": "phys_01",
        "domain": "physics_optics",
        "title": "Fabry-Perot Optical Cavity Finesse & Thermal Drift Stabilization",
        "spec_block": (
            "\n[TECHNICAL SPECIFICATION PHYS-01: ULTRA-STABLE FABRY-PEROT OPTICAL CAVITY]\n"
            "An ultra-low-expansion Zerodur spacer separates two high-reflectivity dielectric mirrors in vacuum "
            "to lock a 1542.14 nm telecom diode laser via Pound-Drever-Hall phase modulation. "
            "Measured optical cavity finesse is 48200 with free spectral range 1.50 GHz and mirror loss 18 ppm. "
            "A dual-stage Peltier servo holds the vacuum housing at the 21.35 C zero-crossing setpoint, "
            "suppressing residual linewidth to 1.8 Hz and long-term frequency drift below 0.04 Hz/s.\n"
        ),
        "lexical_query": (
            "What are the Fabry-Perot cavity finesse, Zerodur Peltier setpoint, and residual linewidth "
            "for the 1542.14 nm Pound-Drever-Hall locked laser?"
        ),
        "paraphrase_query": (
            "How tightly do opposing reflective glass plates confine an infrared beam when thermoelectric "
            "cooling cancels ambient temperature wander?"
        ),
    },
    {
        "doc_id": "phys_02",
        "domain": "physics_optics",
        "title": "Ti:Sapphire Chirped-Pulse Femtosecond Amplifier Dispersion Compensation",
        "spec_block": (
            "\n[TECHNICAL SPECIFICATION PHYS-02: CHIRPED-PULSE FEMTOSECOND LASER AMPLIFIER]\n"
            "The regenerative Ti:Sapphire chirped-pulse amplification chain stretches seed pulses through "
            "a 1480 lines/mm gold diffraction grating before multi-pass pumping at 532 nm. "
            "An acousto-optic programmable dispersive filter cancels third-order and fourth-order spectral phase, "
            "recompressing output bursts to 28.4 fs FWHM with 14.6 TW peak irradiance at 10 Hz repetition rate "
            "while maintaining the nonlinear B-integral strictly below 0.72 rad.\n"
        ),
        "lexical_query": (
            "In the Ti:Sapphire chirped-pulse amplifier, what are the diffraction grating groove density, "
            "recompressed pulse duration, peak power, and B-integral cap?"
        ),
        "paraphrase_query": (
            "How are ultrashort flashes of coherent light temporally broadened, boosted to terawatt intensity, "
            "and squeezed back together without self-focusing distortion?"
        ),
    },
    {
        "doc_id": "phys_03",
        "domain": "physics_optics",
        "title": "Superconducting Nanowire Single-Photon Detector Cryostat Calibration",
        "spec_block": (
            "\n[TECHNICAL SPECIFICATION PHYS-03: NbTiN SNSPD CRYOSTAT CALIBRATION]\n"
            "A 90 nm wide NbTiN superconducting meander integrated inside a quarter-wave optical stack operates "
            "at 0.82 K inside a closed-cycle helium-4 sorption cryostat. "
            "At 1310 nm fiber coupling, system detection efficiency reaches 93.4 percent with a dark count rate "
            "of 11.5 Hz at 88 percent of switching bias current, reset recovery time 22 ns, "
            "and instrument timing jitter 14.2 ps FWHM.\n"
        ),
        "lexical_query": (
            "What operating temperature, system detection efficiency at 1310 nm, dark count rate, "
            "and timing jitter were measured for the NbTiN superconducting nanowire detector?"
        ),
        "paraphrase_query": (
            "How accurately can a frigid sub-kelvin metallic wire register individual light quanta "
            "while minimizing false clicks and arrival uncertainty?"
        ),
    },
    # ---- Domain 2: Distributed Systems (3 docs) ----
    {
        "doc_id": "dist_01",
        "domain": "distributed_systems",
        "title": "Raft Consensus Split-Brain Recovery & PreVote Election Timeout Tuning",
        "spec_block": (
            "\n[TECHNICAL SPECIFICATION DIST-01: RAFT CONSENSUS PREVOTE & WAL TUNING]\n"
            "The metadata cluster runs a 5-node Raft quorum across three availability zones with PreVote "
            "enabled so partitioned followers cannot increment term numbers prematurely. "
            "Randomized election timeouts span 320 ms to 640 ms with 60 ms leader heartbeats; "
            "write-ahead log fsync batching commits every 4 ms and snapshot compaction triggers at 65536 entries "
            "to bound post-failover replay below 1.9 seconds.\n"
        ),
        "lexical_query": (
            "In the Raft consensus specification, what are the quorum size, PreVote election timeout bounds, "
            "WAL fsync batch interval, and snapshot compaction threshold?"
        ),
        "paraphrase_query": (
            "How does a five-server replicated state machine stop isolated replicas from disrupting leadership "
            "and keep crash recovery swift via periodic checkpoints?"
        ),
    },
    {
        "doc_id": "dist_02",
        "domain": "distributed_systems",
        "title": "LSM-Tree Leveled Compaction Write-Amplification & Bloom Filter Tuning",
        "spec_block": (
            "\n[TECHNICAL SPECIFICATION DIST-02: LSM-TREE COMPACTION & BLOOM FILTER AUDIT]\n"
            "Following a write-amplification spike in the key-value storage engine, leveled compaction was "
            "reconfigured with an L0 trigger of 8 SSTables and a 10x level size fanout ratio. "
            "Allocating 10 bits per key to partitioned ribbon Bloom filters slashed unnecessary disk probes "
            "to 0.8 percent false-positive rate, cutting p99 point-lookup latency from 47.2 ms down to 6.8 ms "
            "at 145000 random updates per second.\n"
        ),
        "lexical_query": (
            "What L0 SSTable compaction trigger, level fanout ratio, Bloom filter bits per key, "
            "and resulting p99 read latency were recorded for the LSM-tree storage engine?"
        ),
        "paraphrase_query": (
            "How did adjusting background file merging and compact probabilistic membership indices reduce "
            "tail retrieval delays on a high-throughput persistent dictionary?"
        ),
    },
    {
        "doc_id": "dist_03",
        "domain": "distributed_systems",
        "title": "Consistent-Hashing Ring Rebalancing with Bounded-Load Virtual Shards",
        "spec_block": (
            "\n[TECHNICAL SPECIFICATION DIST-03: BOUNDED-LOAD CONSISTENT HASH RING]\n"
            "The stateless routing mesh maps each physical host to 256 virtual shards along a 64-bit hash ring "
            "with a bounded-load ceiling factor of 1.25 to prevent hot-key cascades. "
            "Anti-entropy synchronization exchanges depth-14 Merkle tree digests via gossip fanout of 3 peers "
            "every 750 ms, converging topology updates across 96 servers within 2.4 seconds "
            "while keeping key migration under 1.8 percent on single-node churn.\n"
        ),
        "lexical_query": (
            "How many virtual shards per host, what bounded-load ceiling factor, Merkle tree depth, "
            "and gossip interval are configured in the consistent-hashing ring?"
        ),
        "paraphrase_query": (
            "How does a distributed request balancer cap overload on busy machines and reconcile membership "
            "tables quickly when one server joins or leaves?"
        ),
    },
    # ---- Domain 3: Clinical Biochemistry (3 docs) ----
    {
        "doc_id": "biochem_01",
        "domain": "clinical_biochemistry",
        "title": "High-Sensitivity Cardiac Troponin-I Immunoassay Calibration & Hemolysis Cutoff",
        "spec_block": (
            "\n[CLINICAL PROTOCOL BIOCHEM-01: HIGH-SENSITIVITY CARDIAC TROPONIN-I ASSAY]\n"
            "The chemiluminescent microparticle immunoassay quantifies cardiac troponin-I in lithium-heparin "
            "plasma with a 99th-percentile upper reference limit of 19.8 ng/L and limit of quantitation 2.1 ng/L. "
            "Inter-assay imprecision remains 4.1 percent CV at 12 ng/L. "
            "Spectrophotometric serum indices automatically reject specimens exceeding 150 mg/dL free hemoglobin "
            "because red-cell lysis causes negative epitope interference exceeding 10 percent bias.\n"
        ),
        "lexical_query": (
            "What are the 99th-percentile upper reference limit, CV imprecision, and free hemoglobin "
            "hemolysis rejection cutoff for the cardiac troponin-I immunoassay?"
        ),
        "paraphrase_query": (
            "When measuring trace heart-muscle injury proteins in blood fluid, what threshold of ruptured "
            "erythrocytes invalidates the optical luminescence reading?"
        ),
    },
    {
        "doc_id": "biochem_02",
        "domain": "clinical_biochemistry",
        "title": "LC-MS/MS Therapeutic Drug Monitoring for Tacrolimus in Whole Blood",
        "spec_block": (
            "\n[CLINICAL PROTOCOL BIOCHEM-02: TACROLIMUS WHOLE-BLOOD LC-MS/MS TDM]\n"
            "Following zinc-sulfate protein precipitation of EDTA whole blood, immunosuppressant tacrolimus "
            "elutes from a heated 55 C C18 analytical column into positive electrospray tandem mass spectrometry. "
            "Quantitation monitors the ammonium-adduct MRM transition m/z 821.5 to 768.4 using a deuterated "
            "internal standard with 96.3 percent extraction recovery. "
            "Renal transplant maintenance targets a trough concentration window of 5.0 to 10.0 ng/mL.\n"
        ),
        "lexical_query": (
            "In the tacrolimus LC-MS/MS protocol, what are the C18 column temperature, MRM mass transition, "
            "internal standard recovery, and therapeutic trough window?"
        ),
        "paraphrase_query": (
            "How do laboratory chemists separate and weigh an anti-rejection medication after kidney grafting "
            "so patient dosing stays inside safe lower and upper limits?"
        ),
    },
    {
        "doc_id": "biochem_03",
        "domain": "clinical_biochemistry",
        "title": "Capillary Zone Electrophoresis Serum Paraproteinemia Screening Protocol",
        "spec_block": (
            "\n[CLINICAL PROTOCOL BIOCHEM-03: CAPILLARY ZONE ELECTROPHORESIS M-SPIKE SCREEN]\n"
            "Fused-silica capillaries filled with pH 10.0 borate buffer resolve six serum protein fractions "
            "under 9.5 kV electro-osmotic flow with direct peptide-bond UV absorbance at 214 nm. "
            "Any restricted gamma-region monoclonal M-spike measuring at least 0.35 g/dL triggers automatic "
            "reflex immunofixation typing and nephelometric kappa/lambda free light-chain ratio analysis "
            "to distinguish benign MGUS from active plasma-cell myeloma.\n"
        ),
        "lexical_query": (
            "What buffer pH, UV detection wavelength, and monoclonal M-spike quantification threshold "
            "trigger reflex immunofixation in the capillary zone electrophoresis protocol?"
        ),
        "paraphrase_query": (
            "How does high-voltage separation inside narrow glass tubes flag abnormal clonal antibodies "
            "that warrant follow-up hematologic classification?"
        ),
    },
    # ---- Domain 4: Aerospace Telemetry (3 docs) ----
    {
        "doc_id": "aero_01",
        "domain": "aerospace_telemetry",
        "title": "CCSDS Ka-Band Deep-Space Downlink LDPC Frame Synchronization",
        "spec_block": (
            "\n[AEROSPACE TELEMETRY AERO-01: KA-BAND DEEP-SPACE LDPC DOWNLINK]\n"
            "The heliocentric probe transmits science telemetry on a 32.1 GHz Ka-band carrier encoded with "
            "CCSDS rate-1/2 AR4JA LDPC blocks of 8192 information bits preceded by a 64-bit attached sync marker. "
            "Iterative belief-propagation decoding on the 34-meter ground dish achieves 1e-6 frame error rate "
            "at Eb/N0 = 1.45 dB while a second-order Costas loop tracks orbital Doppler drift up to 42.6 Hz/s.\n"
        ),
        "lexical_query": (
            "What carrier frequency, LDPC frame length, Eb/N0 threshold, and Doppler drift rate are "
            "specified for the CCSDS Ka-band deep-space downlink?"
        ),
        "paraphrase_query": (
            "How does an interplanetary spacecraft reliably send fault-tolerant radio packets back to Earth "
            "antennas despite weak signals and frequency shift from motion?"
        ),
    },
    {
        "doc_id": "aero_02",
        "domain": "aerospace_telemetry",
        "title": "Reaction Wheel Desaturation & Star-Tracker Quaternion Attitude Filter",
        "spec_block": (
            "\n[AEROSPACE TELEMETRY AERO-02: REACTION WHEEL DESATURATION & EKF ATTITUDE]\n"
            "An extended Kalman filter fuses 10 Hz dual-head star-tracker quaternions (3.6 arcsec 1-sigma "
            "boresight noise) with MEMS gyroscope rates to maintain nadir pointing within 0.02 degrees. "
            "Whenever accumulated 3-axis reaction-wheel angular momentum exceeds 18.4 N-m-s from solar "
            "radiation torque, 45 A-m^2 magnetorquer rods fire against Earth's geomagnetic field to dump "
            "excess spin safely below 4.0 N-m-s.\n"
        ),
        "lexical_query": (
            "What star-tracker noise, EKF update rate, reaction-wheel momentum dump threshold, "
            "and magnetorquer dipole moment govern satellite attitude control?"
        ),
        "paraphrase_query": (
            "How does an orbiting craft steer accurately using celestial cameras and bleed off built-up "
            "flywheel rotation by pushing against planetary magnetism?"
        ),
    },
    {
        "doc_id": "aero_03",
        "domain": "aerospace_telemetry",
        "title": "Liquid Methane/LOX Turbopump Cavitation Margin & Acoustic Telemetry",
        "spec_block": (
            "\n[AEROSPACE TELEMETRY AERO-03: METHALOX TURBOPUMP CAVITATION MONITOR]\n"
            "During full-duration static fire of the staged-combustion methalox booster, liquid oxygen inlet "
            "subcooling must remain at least 8.7 K to preserve a 24.5 kPa net positive suction head margin "
            "ahead of the inducer blades. "
            "High-frequency piezoelectric accelerometers sample casing vibration at 50 kHz; if the 2.84 kHz "
            "impeller blade-pass harmonic exceeds 4.2 g RMS for 30 ms, flight software commands automatic abort.\n"
        ),
        "lexical_query": (
            "In the methalox turbopump specification, what are the inlet subcooling minimum, NPSH cavitation "
            "margin, blade-pass harmonic frequency, and vibration abort threshold?"
        ),
        "paraphrase_query": (
            "How do rocket engine sensors detect vapor bubble collapse inside cryogenic propellant machinery "
            "early enough to shut down before rotor damage?"
        ),
    },
    # ---- Domain 5: Cryptography (3 docs) ----
    {
        "doc_id": "crypto_01",
        "domain": "cryptography",
        "title": "ML-KEM-768 Post-Quantum Key Encapsulation NTT & Constant-Time FO Rejection",
        "spec_block": (
            "\n[CRYPTOGRAPHY SPEC CRYPTO-01: ML-KEM-768 CONSTANT-TIME IMPLEMENTATION]\n"
            "The FIPS-203 ML-KEM-768 key encapsulation module executes number-theoretic transforms over "
            "ring degree n = 256 with prime modulus q = 3329 using Montgomery reduction free of secret-dependent "
            "branches. Encapsulated ciphertext occupies 1088 bytes and decapsulation executes in 41.3 microseconds "
            "on AVX2 hardware; malformed ciphertexts trigger implicit Fujisaki-Okamoto pseudorandom rejection "
            "to defeat chosen-ciphertext timing oracles.\n"
        ),
        "lexical_query": (
            "For the ML-KEM-768 post-quantum KEM implementation, what are the prime modulus q, ring degree n, "
            "ciphertext byte length, and AVX2 decapsulation latency?"
        ),
        "paraphrase_query": (
            "How does a quantum-resistant shared-key exchange perform fast polynomial math safely "
            "and handle tampered inputs without leaking private bits through execution speed?"
        ),
    },
    {
        "doc_id": "crypto_02",
        "domain": "cryptography",
        "title": "Threshold Ed25519 (FROST 3-of-5) Distributed Signing Ceremony & Binding",
        "spec_block": (
            "\n[CRYPTOGRAPHY SPEC CRYPTO-02: FROST 3-OF-5 THRESHOLD ED25519 SIGNING]\n"
            "Five custody nodes run a Pedersen distributed key generation ceremony with degree-2 Shamir "
            "polynomials so any 3 signers cooperatively produce a standard 64-byte Ed25519 signature "
            "without ever reconstructing the master private scalar. "
            "The 2-round FROST protocol binds each participant's nonce commitment to the message and signer set, "
            "immediately aborting and blaming any party whose partial share fails Feldman verification.\n"
        ),
        "lexical_query": (
            "In the FROST 3-of-5 threshold Ed25519 specification, what are the Shamir polynomial degree, "
            "protocol round count, aggregate signature size, and rogue-share detection mechanism?"
        ),
        "paraphrase_query": (
            "How can a quorum of independent vaults jointly authorize a cryptographic endorsement "
            "without assembling the secret key on a single machine or falling for malicious peers?"
        ),
    },
    {
        "doc_id": "crypto_03",
        "domain": "cryptography",
        "title": "HSM AES-GCM-SIV Nonce-Misuse-Resistant Key Wrapping & Side-Channel Masking",
        "spec_block": (
            "\n[CRYPTOGRAPHY SPEC CRYPTO-03: HSM AES-GCM-SIV WRAPPING & MASKING]\n"
            "The FIPS-140-3 hardware security module wraps tenant root keys using AES-256-GCM-SIV with "
            "POLYVAL universal hashing and per-nonce subkeys derived via HKDF-SHA384 so accidental nonce "
            "reuse leaks only plaintext equality rather than authentication keys. "
            "First-order Boolean masking across S-box lookup gates prevents differential power analysis "
            "at 1.85x throughput overhead, enforcing mandatory key rotation before 4294967296 wrapped blobs.\n"
        ),
        "lexical_query": (
            "What universal hash, key derivation function, Boolean masking overhead, and rotation limit "
            "are defined in the HSM AES-GCM-SIV key wrapping specification?"
        ),
        "paraphrase_query": (
            "How does a tamper-resistant enclave chip protect stored encryption secrets against repeated "
            "initialization vectors and electrical consumption eavesdropping?"
        ),
    },
    # ---- Domain 6: Power Grid Engineering (3 docs) ----
    {
        "doc_id": "grid_01",
        "domain": "power_grid_engineering",
        "title": "Grid-Forming Inverter Virtual Synchronous Machine Inertia Emulation",
        "spec_block": (
            "\n[POWER GRID SPEC GRID-01: GRID-FORMING VSM INVERTER INERTIA CONTROL]\n"
            "A 250 MW battery storage plant runs grid-forming virtual synchronous machine control with "
            "emulated inertia constant H = 4.5 s and 4 percent active-power frequency droop slope. "
            "During a sudden 900 MW generator outage, synthetic inertial injection arrested the regional "
            "frequency nadir at 59.62 Hz within 1.1 seconds, keeping feeders well above the 59.30 Hz "
            "stage-1 under-frequency load-shedding relay trip floor.\n"
        ),
        "lexical_query": (
            "What virtual inertia constant H, droop slope percentage, arrested frequency nadir, "
            "and load-shedding trip floor are documented for the grid-forming VSM inverter?"
        ),
        "paraphrase_query": (
            "How do solid-state electrical converters tied to utility batteries mimic spinning turbines "
            "to stop blackout relays from disconnecting customers after an abrupt supply loss?"
        ),
    },
    {
        "doc_id": "grid_02",
        "domain": "power_grid_engineering",
        "title": "345 kV SF6 Circuit Breaker Transient Recovery Voltage & DGA Fault Protocol",
        "spec_block": (
            "\n[POWER GRID SPEC GRID-02: 345 KV SF6 BREAKER TRV & DGA INTERLOCK]\n"
            "Transmission substation line breakers rated at 345 kV clear 63 kA symmetrical short-circuit faults "
            "within 38 ms while withstanding a 548 kV peak transient recovery voltage envelope. "
            "Online dissolved gas analysis on adjacent autotransformers enforces a 35 ppm acetylene C2H2 "
            "arcing alarm limit, and SF6 puffer chambers require gas moisture dew point colder than -42 C "
            "to prevent dielectric flashover.\n"
        ),
        "lexical_query": (
            "In the 345 kV SF6 circuit breaker fault protocol, what are the fault clearing time, "
            "peak TRV rating, acetylene C2H2 alarm limit, and SF6 dew point threshold?"
        ),
        "paraphrase_query": (
            "How fast must high-tension switches interrupt massive electrical surges, and what chemical "
            "vapor warnings signal internal sparking or insulation humidity?"
        ),
    },
    {
        "doc_id": "grid_03",
        "domain": "power_grid_engineering",
        "title": "Synchrophasor PMU Wide-Area Inter-Area Oscillation Damping Controller",
        "spec_block": (
            "\n[POWER GRID SPEC GRID-03: SYNCHROPHASOR PMU OSCILLATION DAMPING]\n"
            "Thirty-two phasor measurement units stream IEEE C37.118 voltage angles at 60 frames/s "
            "disciplined by GPS 1-PPS timing to 0.08 degree phase accuracy. "
            "A wide-area supplementary damping controller modulates HVDC tie-line power against the "
            "dominant 0.34 Hz north-south electromechanical inter-area mode, lifting modal damping ratio "
            "from a marginally stable 3.1 percent to a robust 11.4 percent.\n"
        ),
        "lexical_query": (
            "What IEEE C37.118 frame rate, GPS phase accuracy, inter-area oscillation frequency, "
            "and improved damping ratio are reported for the synchrophasor PMU controller?"
        ),
        "paraphrase_query": (
            "How do satellite-synchronized utility monitors calm slow continental load swings between "
            "distant regional transmission corridors?"
        ),
    },
    # ---- Domain 7: Marine Robotics (3 docs) ----
    {
        "doc_id": "marine_01",
        "domain": "marine_robotics",
        "title": "AUV Doppler Velocity Log & Fiber-Optic Gyro Dead-Reckoning Calibration",
        "spec_block": (
            "\n[MARINE ROBOTICS SPEC MARINE-01: AUV DVL & FOG NAVIGATION CALIBRATION]\n"
            "The survey autonomous underwater vehicle fuses a 600 kHz four-beam Janus Doppler velocity log "
            "with a tactical fiber-optic gyroscope for seabed-referenced inertial dead reckoning. "
            "Bottom-lock acoustic tracking holds up to 110 meters altitude ceiling, maintaining horizontal "
            "position drift at 0.14 percent of distance traveled between surface-ship USBL acoustic fixes "
            "scheduled every 12 minutes.\n"
        ),
        "lexical_query": (
            "What DVL acoustic frequency, bottom-lock altitude ceiling, dead-reckoning drift percentage, "
            "and USBL fix interval are specified for the AUV navigation system?"
        ),
        "paraphrase_query": (
            "How does an unmanned submarine track its location above the ocean floor using sound echoes "
            "and optical rotation sensors between periodic boat updates?"
        ),
    },
    {
        "doc_id": "marine_02",
        "domain": "marine_robotics",
        "title": "Deep-Sea Titanium Pressure Hull Syntactic Foam Buoyancy & Drop-Weight Ballast",
        "spec_block": (
            "\n[MARINE ROBOTICS SPEC MARINE-02: HADAL TITANIUM HULL & EMERGENCY BALLAST]\n"
            "Electronics reside inside a forged Ti-6Al-4V titanium sphere with 42.5 mm wall thickness "
            "certified to 6000 meters ocean depth (61.2 MPa external hydrostatic pressure). "
            "Hollow glass-microsphere syntactic foam trims wet mass to 18.6 kg positive buoyancy reserve; "
            "if watchdog telemetry expires, an electrolytic burn-wire jettisons twin steel drop weights "
            "within 9.4 seconds for fail-safe passive ascent.\n"
        ),
        "lexical_query": (
            "What are the Ti-6Al-4V sphere thickness, depth rating, positive buoyancy reserve, "
            "and burn-wire drop-weight release latency for the deep-sea pressure hull?"
        ),
        "paraphrase_query": (
            "How does an abyssal submersible protect onboard computers from crushing water weight "
            "and guarantee automatic surfacing if communications cease?"
        ),
    },
    {
        "doc_id": "marine_03",
        "domain": "marine_robotics",
        "title": "Hydrothermal Vent Plume Chemosensing & Multibeam Sonar Bathymetry Mission",
        "spec_block": (
            "\n[MARINE ROBOTICS SPEC MARINE-03: HYDROTHERMAL VENT CHEMOSENSING MISSION]\n"
            "During autonomous mid-ocean ridge mapping, a 200 kHz multibeam echosounder sweeps a 130-degree "
            "bathymetric swath while the vehicle maintains 12.0 meters altitude above basaltic chimney fields. "
            "An inline oxidation-reduction potential probe triggers adaptive spiral plume sampling whenever "
            "redox Eh drops below -145 mV, aborting cleanly to rendezvous at 18 percent battery state of charge.\n"
        ),
        "lexical_query": (
            "What multibeam sonar swath width, chimney altitude hold, redox Eh plume trigger, "
            "and battery cutoff state of charge govern the hydrothermal vent mission?"
        ),
        "paraphrase_query": (
            "How does a robotic seafloor explorer chart volcanic underwater terrain and automatically "
            "circle chemical emissions before running low on stored electrical energy?"
        ),
    },
    # ---- Domain 8: Materials Science (3 docs) ----
    {
        "doc_id": "mat_01",
        "domain": "materials_science",
        "title": "Single-Crystal Nickel Superalloy Turbine Blade Gamma-Prime Creep Resistance",
        "spec_block": (
            "\n[MATERIALS SCIENCE SPEC MAT-01: CMSX-4 SINGLE-CRYSTAL SUPERALLOY CREEP]\n"
            "Directionally solidified single-crystal CMSX-4 nickel-base turbine airfoils undergo multi-step "
            "solution heat treatment peaking at 1315 C followed by dual aging to precipitate a coherent "
            "68.5 percent volume fraction of cuboidal L12 gamma-prime Ni3Al phase. "
            "Uniaxial creep testing at 980 C demonstrates 1000-hour rupture stress of 215 MPa "
            "with controlled negative lattice misfit slowing directional rafting kinetics.\n"
        ),
        "lexical_query": (
            "For the CMSX-4 single-crystal nickel superalloy turbine blade, what are the solution "
            "heat-treatment temperature, gamma-prime volume fraction, and 1000-hour rupture stress at 980 C?"
        ),
        "paraphrase_query": (
            "How does thermal processing grow interlocking microscopic cubes inside jet-engine metal "
            "so glowing rotor parts resist stretching and snapping under prolonged load?"
        ),
    },
    {
        "doc_id": "mat_02",
        "domain": "materials_science",
        "title": "Solid-State Garnet LLZO Lithium Electrolyte Dendrite Suppression Engineering",
        "spec_block": (
            "\n[MATERIALS SCIENCE SPEC MAT-02: TA-DOPED GARNET LLZO SOLID ELECTROLYTE]\n"
            "Sintered cubic garnet Li7La3Zr2O12 stabilized with 0.25 molar tantalum doping achieves "
            "bulk lithium-ion conductivity of 0.84 mS/cm at 25 C and 98.6 percent theoretical density. "
            "Sputtering a 40 nm lithiophilic Au/Sn alloy interlayer lowers lithium-metal interfacial area-specific "
            "resistance from 410 down to 14.2 ohm-cm^2, raising the dendrite-free critical current density "
            "to 1.9 mA/cm^2 across 500 symmetric cycles.\n"
        ),
        "lexical_query": (
            "What tantalum doping level, room-temperature ionic conductivity, reduced interfacial ASR, "
            "and critical current density were achieved for the garnet LLZO solid electrolyte?"
        ),
        "paraphrase_query": (
            "How does a thin metallic wetting coating on a dense ceramic separator speed up charge flow "
            "and block needle-like short circuits during rapid battery cycling?"
        ),
    },
    {
        "doc_id": "mat_03",
        "domain": "materials_science",
        "title": "Perovskite-Silicon Tandem Photovoltaic Passivation & Damp-Heat Aging Test",
        "spec_block": (
            "\n[MATERIALS SCIENCE SPEC MAT-03: PEROVSKITE-SILICON TANDEM PHOTOVOLTAIC]\n"
            "A monolithic 2-terminal tandem solar cell pairs a 1.68 eV mixed-halide perovskite absorber "
            "over a textured silicon heterojunction bottom subcell using a self-assembled 2-PACz carbazole "
            "hole-transport monolayer to suppress light-induced iodide/bromide phase segregation. "
            "Encapsulated devices deliver 31.4 percent initial power conversion efficiency and retain "
            "94.2 percent of starting output after 1000 hours of IEC damp-heat aging at 85 C and 85 percent RH.\n"
        ),
        "lexical_query": (
            "What top-cell bandgap, hole-transport layer, initial power conversion efficiency, "
            "and 1000-hour damp-heat retention are reported for the perovskite-silicon tandem cell?"
        ),
        "paraphrase_query": (
            "How does a molecular interface film keep stacked dual-junction sunlight harvesters "
            "performing reliably through hot humid durability chambers?"
        ),
    },
]


RAG_QA_SPECS: list[dict[str, Any]] = [
    # ---- 4 Single-Document Multi-Fact / Direct Questions ----
    {
        "qa_id": "rag_single_phys_01",
        "query_type": "single_doc",
        "target_doc_ids": ["phys_01"],
        "question": (
            "According to the Fabry-Perot optical cavity stabilization specification (PHYS-01), "
            "what is the exact measured optical cavity finesse? Put your final integer in \\boxed{...}."
        ),
        "gold": "48200",
    },
    {
        "qa_id": "rag_single_dist_02",
        "query_type": "single_doc",
        "target_doc_ids": ["dist_02"],
        "question": (
            "According to the LSM-tree leveled compaction audit (DIST-02), multiply the Bloom filter "
            "bits per key by the L0 compaction trigger SSTable count. Put your final integer in \\boxed{...}."
        ),
        "gold": "80",  # 10 * 8
    },
    {
        "qa_id": "rag_single_crypto_01",
        "query_type": "single_doc",
        "target_doc_ids": ["crypto_01"],
        "question": (
            "According to the ML-KEM-768 post-quantum key encapsulation specification (CRYPTO-01), "
            "what is the sum of the prime modulus q and the encapsulated ciphertext size in bytes? "
            "Put your final integer in \\boxed{...}."
        ),
        "gold": "4417",  # 3329 + 1088
    },
    {
        "qa_id": "rag_single_mat_01",
        "query_type": "single_doc",
        "target_doc_ids": ["mat_01"],
        "question": (
            "According to the CMSX-4 single-crystal nickel superalloy specification (MAT-01), "
            "what is the sum of the solution heat-treatment peak temperature in Celsius and the "
            "1000-hour rupture stress in MPa? Put your final integer in \\boxed{...}."
        ),
        "gold": "1530",  # 1315 + 215
    },
    # ---- 4 Two-Document Cross-Reference Synthesis Questions ----
    {
        "qa_id": "rag_cross_dist_01_02",
        "query_type": "cross_doc_2hop",
        "target_doc_ids": ["dist_01", "dist_02"],
        "question": (
            "Combining the Raft consensus PreVote specification (DIST-01) and the LSM-tree compaction "
            "and Bloom filter audit (DIST-02), what is the sum of the Raft minimum election timeout "
            "in milliseconds and the Bloom filter bits per key? Put your final integer in \\boxed{...}."
        ),
        "gold": "330",  # 320 + 10
    },
    {
        "qa_id": "rag_cross_grid_01_02",
        "query_type": "cross_doc_2hop",
        "target_doc_ids": ["grid_01", "grid_02"],
        "question": (
            "Combining the grid-forming VSM inverter inertia specification (GRID-01) and the 345 kV "
            "SF6 circuit breaker fault protocol (GRID-02), multiply the VSM active-power droop slope "
            "percentage by the SF6 circuit breaker fault clearing time in milliseconds. "
            "Put your final integer in \\boxed{...}."
        ),
        "gold": "152",  # 4 * 38
    },
    {
        "qa_id": "rag_cross_biochem_01_02",
        "query_type": "cross_doc_2hop",
        "target_doc_ids": ["biochem_01", "biochem_02"],
        "question": (
            "Combining the high-sensitivity cardiac troponin-I assay protocol (BIOCHEM-01) and the "
            "tacrolimus LC-MS/MS therapeutic drug monitoring protocol (BIOCHEM-02), what is the sum "
            "of the free hemoglobin hemolysis rejection cutoff in mg/dL and the heated C18 analytical "
            "column temperature in degrees Celsius? Put your final integer in \\boxed{...}."
        ),
        "gold": "205",  # 150 + 55
    },
    {
        "qa_id": "rag_cross_marine_01_02",
        "query_type": "cross_doc_2hop",
        "target_doc_ids": ["marine_01", "marine_02"],
        "question": (
            "Combining the AUV DVL dead-reckoning calibration specification (MARINE-01) and the "
            "deep-sea titanium pressure hull specification (MARINE-02), what is the sum of the DVL "
            "bottom-lock altitude ceiling in meters and the certified titanium sphere ocean depth "
            "rating in meters? Put your final integer in \\boxed{...}."
        ),
        "gold": "6110",  # 110 + 6000
    },
]


_FALLBACK_BG_SENTENCES: tuple[str, ...] = (
    "Computational fluid dynamics simulations discretize conservation laws over adaptive unstructured meshes to evaluate boundary-layer momentum transfer.",
    "Modern compiler backends schedule instruction pipelines by constructing static single-assignment graphs and resolving register interference constraints.",
    "Geophysical survey teams invert travel-time seismic residuals to map crustal velocity anomalies across sedimentary basins and subduction margins.",
    "Agricultural hydrology models estimate root-zone evapotranspiration by coupling Penman-Monteith energy balance equations with soil matric potential curves.",
    "Industrial robotics calibration aligns kinematic Denavit-Hartenberg link offsets using laser-tracker metrology over full joint workspace envelopes.",
    "Urban transit scheduling optimizes headway regularity through mixed-integer linear formulations subject to fleet turnaround and crew relief constraints.",
    "Historical cartography archives digitize copperplate coastal soundings to reconstruct nineteenth-century estuarine bathymetric shifts.",
    "Acoustic room modeling combines image-source early reflections with statistical ray-tracing reverberation tails across octave frequency bands.",
)


def _load_disjoint_authentic_prose_chunks(
    authentic_mix_path: str,
    n_docs: int = 24,
    min_chars_per_doc: int = 22000,
    start_row_offset: int = 250,
) -> list[str]:
    """Load `n_docs` strictly disjoint background prose slices from `data/authentic_mix.jsonl`.

    Excludes synthetic `verified_logic` rows so background text consists of authentic math,
    algorithms, and science exposition; falls back cleanly if the file is unavailable.
    """
    pools: list[list[str]] = [[] for _ in range(n_docs)]
    pool_chars = [0] * n_docs

    if authentic_mix_path and os.path.isfile(authentic_mix_path):
        eligible_idx = 0
        with open(authentic_mix_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if all(c >= min_chars_per_doc for c in pool_chars):
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("category") == "verified_logic":
                    continue
                eligible_idx += 1
                if eligible_idx <= start_row_offset:
                    continue
                msgs = rec.get("messages", [])
                parts = [
                    str(m.get("content", "")).strip()
                    for m in msgs
                    if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()
                ]
                if not parts:
                    continue
                chunk = "\n".join(parts)
                # Assign strictly disjoint rows round-robin across docs still needing chars
                bucket = (eligible_idx - start_row_offset - 1) % n_docs
                if pool_chars[bucket] < min_chars_per_doc:
                    pools[bucket].append(chunk)
                    pool_chars[bucket] += len(chunk) + 2

    out: list[str] = []
    for di in range(n_docs):
        if pools[di]:
            txt = "\n\n".join(pools[di])
        else:
            txt = ""
        # Deterministic fallback top-up if file missing or shorter than expected
        rep_i = 0
        while len(txt) < min_chars_per_doc:
            s = _FALLBACK_BG_SENTENCES[(di * 3 + rep_i) % len(_FALLBACK_BG_SENTENCES)]
            txt += f"\n[Background Excerpt {di:02d}-{rep_i:03d}] {s}"
            rep_i += 1
        out.append(txt)
    return out


def build_24doc_library(
    tokenizer: Any,
    *,
    authentic_mix_path: str = os.path.join(ROOT, "data", "authentic_mix.jsonl"),
    target_tokens_per_doc: int = 4096,
    spec_insert_frac: float = 0.36,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build the 24-document realistic heterogeneous library (`~4,096` tokens/doc) & 48 queries."""
    n_docs = len(LIBRARY_DOC_SPECS)
    bg_slices = _load_disjoint_authentic_prose_chunks(
        authentic_mix_path,
        n_docs=n_docs,
        min_chars_per_doc=max(16000, int(target_tokens_per_doc * 6)),
    )

    sys_prefix = f"<|im_start|>system\n{DOC_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    sys_ids = tokenizer.encode(sys_prefix, add_special_tokens=False)

    docs: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []

    for idx, spec in enumerate(LIBRARY_DOC_SPECS):
        spec_text = spec["spec_block"]
        spec_ids = tokenizer.encode(spec_text, add_special_tokens=False)
        bg_budget = max(64, int(target_tokens_per_doc) - len(sys_ids) - len(spec_ids))
        pre_budget = max(32, int(bg_budget * float(spec_insert_frac)))
        post_budget = max(32, bg_budget - pre_budget)

        bg_ids = tokenizer.encode(bg_slices[idx], add_special_tokens=False)
        if len(bg_ids) < bg_budget:
            reps = (bg_budget // max(1, len(bg_ids))) + 1
            bg_ids = (bg_ids * reps)[:bg_budget]
        pre_ids = bg_ids[:pre_budget]
        post_ids = bg_ids[pre_budget : pre_budget + post_budget]

        if hasattr(tokenizer, "decode"):
            pre_txt = tokenizer.decode(pre_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            post_txt = tokenizer.decode(post_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            raw_doc_text = f"{pre_txt}\n{spec_text}\n{post_txt}"
            doc_prefix_ids = tokenizer.encode(f"{sys_prefix}{raw_doc_text}", add_special_tokens=False)
        else:
            raw_doc_text = f"{bg_slices[idx][: pre_budget * 4]}\n{spec_text}\n{bg_slices[idx][pre_budget * 4 : bg_budget * 4]}"
            doc_prefix_ids = list(sys_ids) + list(pre_ids) + list(spec_ids) + list(post_ids)

        docs.append({
            "doc_idx": idx,
            "doc_id": spec["doc_id"],
            "domain": spec["domain"],
            "title": spec["title"],
            "spec_block": spec_text,
            "raw_doc_text": raw_doc_text,
            "doc_prefix_ids": doc_prefix_ids,
            "n_tokens": len(doc_prefix_ids),
            "raw_text_bytes": len(raw_doc_text.encode("utf-8")),
        })

        queries.append({
            "query_id": f"{spec['doc_id']}_lexical",
            "query_type": "lexical",
            "target_doc_id": spec["doc_id"],
            "domain": spec["domain"],
            "query_text": spec["lexical_query"],
        })
        queries.append({
            "query_id": f"{spec['doc_id']}_paraphrase",
            "query_type": "paraphrase",
            "target_doc_id": spec["doc_id"],
            "domain": spec["domain"],
            "query_text": spec["paraphrase_query"],
        })

    return docs, queries


# ---------------------------------------------------------------------------
# Part B2: Zero-Decompression NoPE-Key MaxSim & Compact `~2.5 KB` `.q35t` Header
# ---------------------------------------------------------------------------

_ORTHO_PROJ_CACHE: dict[tuple[int, int, int, int], torch.Tensor] = {}


def get_deterministic_ortho_proj(
    layer_idx: int,
    n_heads: int,
    d_nope: int,
    d_sub: int,
) -> torch.Tensor:
    """Return deterministic seeded per-head orthonormal projection `R` of shape `[H_kv, D_nope, d_sub]`.

    Scaled by `sqrt(D_nope / d_sub)` so expected inner products are preserved under JL projection!
    Zero learned parameters, zero external model weights, identical across encode & query.
    """
    d_eff = min(int(d_sub), int(d_nope))
    key = (int(layer_idx), int(n_heads), int(d_nope), d_eff)
    cached = _ORTHO_PROJ_CACHE.get(key)
    if cached is not None:
        return cached
    mats: list[torch.Tensor] = []
    scale = math.sqrt(float(d_nope) / float(d_eff))
    for h in range(int(n_heads)):
        g = torch.Generator().manual_seed(350000 + int(layer_idx) * 1009 + h * 97 + d_nope * 7 + d_eff)
        a = torch.randn((int(d_nope), d_eff), generator=g, dtype=torch.float32)
        q_mat, _ = torch.linalg.qr(a, mode="reduced")  # [D_nope, d_eff], orthonormal columns
        mats.append(q_mat * scale)
    proj = torch.stack(mats, dim=0).contiguous()  # [H_kv, D_nope, d_eff]
    _ORTHO_PROJ_CACHE[key] = proj
    return proj


def extract_nope_k_sal_from_archive(
    archive: ExtremeNeuralArchive,
    *,
    hub_layers: Sequence[int] = HUB_LAYERS,
    rot_dim: int = NOPE_ROT_DIM,
) -> dict[int, torch.Tensor]:
    """Dequantize ONLY `k_sal[..., rot_dim:]` at hub layers directly from `.q35x` (ZERO text decompression!).

    Returns `{layer_idx: Tensor[H_kv, L_sal, D_nope]}` in FP32 on CPU.
    """
    out: dict[int, torch.Tensor] = {}
    for lid in hub_layers:
        if lid not in archive.kv_quantized:
            continue
        k_sal_entry = archive.kv_quantized[lid]["k_sal"]
        if int(k_sal_entry["numel"]) == 0:
            continue
        k_sal = MixedPrecisionKVQuantizer.dequantize_tensor(k_sal_entry, device="cpu", dtype=torch.float32)
        # k_sal shape: [B=1, H_kv, L_sal, D]
        k_nope = k_sal[0, :, :, int(rot_dim) :] if int(k_sal.shape[-1]) > int(rot_dim) else k_sal[0]
        out[int(lid)] = k_nope.contiguous()
    return out


def _spherical_kmeans_prototypes(
    k_nope: torch.Tensor,
    *,
    n_prototypes: int = 8,
    n_iters: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(mean_vec, proto_vecs)` from `k_nope` `[H_kv, L_sal, D_nope]`.

    Uses deterministic farthest-point initialization (starting from highest-norm salient key)
    followed by `n_iters` steps of spherical k-means across all KV heads jointly so each
    prototype represents a distinct semantic token cluster!

    Returns:
      - `mean_vec`: `[H_kv, D_nope]`
      - `proto_vecs`: `[K, H_kv, D_nope]` where `K = min(n_prototypes, L_sal)`
    """
    H, L, D = k_nope.shape
    kf = k_nope.detach().float()
    mean_vec = kf.mean(dim=1)  # [H, D]
    K = min(int(n_prototypes), int(L))
    if K <= 0:
        return mean_vec, torch.zeros((0, H, D), dtype=torch.float32)

    # Represent each token across all heads as [L, H*D] unit vector for clustering
    tok_raw = kf.permute(1, 0, 2).contiguous()  # [L, H, D]
    tok_unit = F.normalize(tok_raw.reshape(L, H * D), dim=-1, eps=1e-6)  # [L, H*D]

    if K == L:
        return mean_vec, tok_raw.clone()

    # Deterministic farthest-point / salience-seeded initialization:
    # Start from the token farthest from the document mean (highest distinctive salience!)
    mean_unit = F.normalize(mean_vec.reshape(1, H * D), dim=-1, eps=1e-6)
    sim_to_mean = torch.matmul(tok_unit, mean_unit.t()).squeeze(-1)  # [L]
    chosen: list[int] = [int(torch.argmin(sim_to_mean).item())]
    min_dist = 1.0 - torch.matmul(tok_unit, tok_unit[chosen[0] : chosen[0] + 1].t()).squeeze(-1)
    for _ in range(1, K):
        min_dist[chosen] = -1.0
        nxt = int(torch.argmax(min_dist).item())
        chosen.append(nxt)
        d_new = 1.0 - torch.matmul(tok_unit, tok_unit[nxt : nxt + 1].t()).squeeze(-1)
        min_dist = torch.minimum(min_dist, d_new)

    centroids_u = tok_unit[chosen].clone()  # [K, H*D]
    assign = torch.zeros((L,), dtype=torch.long)
    for _ in range(max(1, int(n_iters))):
        sims = torch.matmul(tok_unit, centroids_u.t())  # [L, K]
        assign = torch.argmax(sims, dim=-1)
        new_c = centroids_u.clone()
        for ci in range(K):
            mask = assign == ci
            if bool(mask.any()):
                new_c[ci] = F.normalize(tok_unit[mask].mean(dim=0, keepdim=True), dim=-1, eps=1e-6).squeeze(0)
        centroids_u = new_c

    # Compute cluster centroids in original unnormalized head space so head scales are preserved
    protos = torch.empty((K, H, D), dtype=torch.float32)
    for ci in range(K):
        mask = assign == ci
        if bool(mask.any()):
            protos[ci] = tok_raw[mask].mean(dim=0)
        else:
            protos[ci] = tok_raw[chosen[ci]]
    return mean_vec, protos


def extract_q35t_nope_header_2p5kb(
    archive_or_k_nope: ExtremeNeuralArchive | dict[int, torch.Tensor],
    *,
    hub_layers: Sequence[int] = HUB_LAYERS,
    n_prototypes: int = 8,
    d_sub: int = 16,
    rot_dim: int = NOPE_ROT_DIM,
) -> tuple[bytes, dict[str, Any]]:
    """Extract a standalone `~2.5 KB` `int8` NoPE Semantic Header suitable for attaching to `.q35t` files!

    For Qwen3.5-4B (`4` hub layers `(11, 15, 19, 23)`, `H_kv=4`, `1` mean + `8` spherical k-means
    prototypes = `9` vectors/layer, `d_sub=16` per KV head via deterministic orthonormal JL projection):
      - `int8` payload: `4 * 9 * 4 * 16 = 2,304` bytes
      - `FP16` per-(layer, vec, head) scales: `4 * 9 * 4 * 2 = 288` bytes
      - Binary header + layer IDs: `20` bytes
      - **Total exact size = `2,612 bytes` (`2.55 KB`)!**
    """
    t0 = time.perf_counter()
    if isinstance(archive_or_k_nope, ExtremeNeuralArchive):
        k_map = extract_nope_k_sal_from_archive(archive_or_k_nope, hub_layers=hub_layers, rot_dim=rot_dim)
    else:
        k_map = {int(k): v.detach().cpu().float() for k, v in archive_or_k_nope.items() if int(k) in set(hub_layers)}

    used_layers = sorted(k_map.keys())
    if not used_layers:
        raise ValueError("No hub layers available to build .q35t NoPE header")

    first = k_map[used_layers[0]]
    H_kv, _, D_nope = first.shape
    d_eff = min(int(d_sub), int(D_nope))
    n_vecs = 1 + int(n_prototypes)  # index 0 = mean_vec, indices 1..n_prototypes = prototypes

    scales_list: list[torch.Tensor] = []
    q_list: list[torch.Tensor] = []

    for lid in used_layers:
        k_nope = k_map[lid]  # [H_kv, L_sal, D_nope]
        mean_v, proto_v = _spherical_kmeans_prototypes(k_nope, n_prototypes=n_prototypes)
        # Pad if L_sal < n_prototypes (e.g. tiny synthetic test)
        if proto_v.shape[0] < n_prototypes:
            pad_n = n_prototypes - proto_v.shape[0]
            pad_v = mean_v.unsqueeze(0).expand(pad_n, -1, -1)
            proto_v = torch.cat([proto_v, pad_v], dim=0)
        stacked = torch.cat([mean_v.unsqueeze(0), proto_v], dim=0)  # [n_vecs, H_kv, D_nope]

        R = get_deterministic_ortho_proj(lid, H_kv, D_nope, d_eff)  # [H_kv, D_nope, d_eff]
        proj = torch.einsum("vhd,hdp->vhp", stacked, R)  # [n_vecs, H_kv, d_eff]

        max_abs = proj.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)  # [n_vecs, H_kv, 1]
        sc_fp16 = (max_abs / 127.0).to(torch.float16).squeeze(-1)  # [n_vecs, H_kv]
        sc_f = sc_fp16.float().clamp(min=1e-7).unsqueeze(-1)
        q_i8 = torch.round(proj / sc_f).clamp(-127, 127).to(torch.int8)  # [n_vecs, H_kv, d_eff]

        scales_list.append(sc_fp16.contiguous())
        q_list.append(q_i8.contiguous())

    scales_all = torch.stack(scales_list, dim=0).contiguous()  # [n_layers, n_vecs, H_kv]
    q_all = torch.stack(q_list, dim=0).contiguous()            # [n_layers, n_vecs, H_kv, d_eff]

    hdr = struct.pack(
        _Q35T_HDR_FMT,
        Q35T_HDR_MAGIC,
        Q35T_HDR_VERSION,
        len(used_layers),
        int(H_kv),
        int(n_vecs),
        int(d_eff),
        int(D_nope),
    )
    layer_bytes = struct.pack(f"<{len(used_layers)}H", *[int(l) for l in used_layers])
    payload = hdr + layer_bytes + _tensor_to_raw_bytes(scales_all) + _tensor_to_raw_bytes(q_all)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return payload, {
        "header_bytes": len(payload),
        "header_kb": round(len(payload) / 1024.0, 3),
        "hub_layers": used_layers,
        "n_heads": int(H_kv),
        "n_prototypes": int(n_prototypes),
        "d_sub": int(d_eff),
        "d_nope": int(D_nope),
        "extract_ms": round(elapsed_ms, 2),
    }


def unpack_q35t_nope_header_2p5kb(header_bytes: bytes) -> dict[str, Any]:
    """Unpack a `~2.5 KB` `.q35t` NoPE Semantic Header into `{layer_idx: Tensor[n_vecs, H_kv, d_sub]}`."""
    if len(header_bytes) < _Q35T_HDR_SIZE:
        raise ValueError("Corrupt .q35t NoPE header (too short)")
    magic, ver, n_layers, n_heads, n_vecs, d_sub, d_nope = struct.unpack(
        _Q35T_HDR_FMT, header_bytes[:_Q35T_HDR_SIZE]
    )
    if magic != Q35T_HDR_MAGIC or ver != Q35T_HDR_VERSION:
        raise ValueError(f"Invalid .q35t NoPE header: magic={magic!r}, ver={ver}")

    pos = _Q35T_HDR_SIZE
    layer_ids = list(struct.unpack(f"<{n_layers}H", header_bytes[pos : pos + 2 * n_layers]))
    pos += 2 * n_layers

    sc_nbytes = n_layers * n_vecs * n_heads * 2
    q_nbytes = n_layers * n_vecs * n_heads * d_sub
    sc_u8 = torch.frombuffer(bytearray(header_bytes[pos : pos + sc_nbytes]), dtype=torch.uint8)
    pos += sc_nbytes
    q_u8 = torch.frombuffer(bytearray(header_bytes[pos : pos + q_nbytes]), dtype=torch.uint8)

    scales = sc_u8.view(torch.float16).reshape(n_layers, n_vecs, n_heads).float()
    q_i8 = q_u8.view(torch.int8).reshape(n_layers, n_vecs, n_heads, d_sub).float()
    vecs = q_i8 * scales.unsqueeze(-1)  # [n_layers, n_vecs, H_kv, d_sub]

    return {
        "hub_layers": layer_ids,
        "n_heads": int(n_heads),
        "n_vecs": int(n_vecs),
        "d_sub": int(d_sub),
        "d_nope": int(d_nope),
        "header_bytes": len(header_bytes),
        "vectors_by_layer": {int(lid): vecs[i].contiguous() for i, lid in enumerate(layer_ids)},
    }


def compute_library_nope_key_means(
    doc_k_nope_list: Sequence[dict[int, torch.Tensor]],
    *,
    hub_layers: Sequence[int] = HUB_LAYERS,
) -> dict[int, torch.Tensor]:
    """Compute per-layer per-head library mean of archived NoPE keys (purely in compressed domain!)."""
    if len(doc_k_nope_list) < 4:
        return {}
    means: dict[int, torch.Tensor] = {}
    for lid in hub_layers:
        parts = [d[lid].float().mean(dim=1) for d in doc_k_nope_list if lid in d]  # each [H_kv, D_nope]
        if parts:
            means[int(lid)] = torch.stack(parts, dim=0).mean(dim=0).contiguous()  # [H_kv, D_nope]
    return means


def compute_library_header_means(
    unpacked_headers: Sequence[dict[str, Any]],
    *,
    hub_layers: Sequence[int] = HUB_LAYERS,
) -> dict[int, torch.Tensor]:
    """Compute per-layer per-head library mean across `~2.5 KB` `.q35t` headers (zero text!)."""
    if len(unpacked_headers) < 4:
        return {}
    means: dict[int, torch.Tensor] = {}
    for lid in hub_layers:
        parts = [
            h["vectors_by_layer"][lid][0].float()
            for h in unpacked_headers
            if lid in h["vectors_by_layer"]
        ]  # each [H_kv, d_sub]
        if parts:
            means[int(lid)] = torch.stack(parts, dim=0).mean(dim=0).contiguous()
    return means


def score_nope_maxsim_q35x(
    query_q_nope: dict[int, torch.Tensor],
    doc_k_nope: dict[int, torch.Tensor],
    *,
    key_means: dict[int, torch.Tensor] | None = None,
) -> float:
    """Late-interaction MaxSim `cos(q_nope, k_sal_nope)` across GQA groups & retrieval-hub layers.

    Inputs:
      - `query_q_nope[l]`: `[H_q, T_q, D_nope]` (or `[H_kv, T_q, D_nope]`)
      - `doc_k_nope[l]`:   `[H_kv, L_sal, D_nope]`
    """
    layer_scores: list[float] = []
    for lid, q in query_q_nope.items():
        if lid not in doc_k_nope:
            continue
        k = doc_k_nope[lid].float()  # [H_kv, L_sal, D_nope]
        qf = q.float()               # [H_q, T_q, D_nope]
        H_kv, L_sal, D = k.shape
        H_q, T_q, Dq = qf.shape
        if L_sal == 0 or T_q == 0 or D != Dq:
            continue
        assert H_q % H_kv == 0, f"Incompatible GQA heads: H_q={H_q}, H_kv={H_kv}"
        G = H_q // H_kv
        qg = qf.view(H_kv, G, T_q, D)

        if key_means is not None and lid in key_means:
            k = k - key_means[lid].to(k.device, k.dtype).unsqueeze(1)

        q_hat = F.normalize(qg, dim=-1, eps=1e-6)
        k_hat = F.normalize(k, dim=-1, eps=1e-6)
        sim = torch.einsum("hgtd,hmd->hgtm", q_hat, k_hat)  # [H_kv, G, T_q, L_sal]
        max_sim = sim.amax(dim=-1)  # [H_kv, G, T_q]
        layer_scores.append(float(max_sim.mean().item()))

    return float(sum(layer_scores) / max(1, len(layer_scores)))


def score_q35t_header_2p5kb(
    query_q_nope: dict[int, torch.Tensor],
    header_bytes_or_unpacked: bytes | dict[str, Any],
    *,
    key_means_proj: dict[int, torch.Tensor] | None = None,
    proto_weight: float = 0.70,
) -> float:
    """Score a document using ONLY its standalone `~2.5 KB` `.q35t` `int8` NoPE Semantic Header."""
    unpacked = (
        unpack_q35t_nope_header_2p5kb(header_bytes_or_unpacked)
        if isinstance(header_bytes_or_unpacked, (bytes, bytearray, memoryview))
        else header_bytes_or_unpacked
    )
    vecs_by_layer: dict[int, torch.Tensor] = unpacked["vectors_by_layer"]
    d_sub = int(unpacked["d_sub"])
    d_nope = int(unpacked["d_nope"])
    H_kv = int(unpacked["n_heads"])

    layer_scores: list[float] = []
    for lid, q in query_q_nope.items():
        if lid not in vecs_by_layer:
            continue
        qf = q.float()  # [H_q, T_q, D_nope]
        H_q, T_q, Dq = qf.shape
        if T_q == 0 or Dq != d_nope:
            continue
        assert H_q % H_kv == 0, f"Incompatible GQA heads: H_q={H_q}, H_kv={H_kv}"
        G = H_q // H_kv
        qg = qf.view(H_kv, G, T_q, d_nope)

        R = get_deterministic_ortho_proj(lid, H_kv, d_nope, d_sub).to(qf.device)  # [H_kv, d_nope, d_sub]
        q_proj = torch.einsum("hgtd,hdp->hgtp", qg, R)  # [H_kv, G, T_q, d_sub]
        q_hat = F.normalize(q_proj, dim=-1, eps=1e-6)

        h_vecs = vecs_by_layer[lid].to(qf.device, torch.float32)  # [n_vecs, H_kv, d_sub]
        if key_means_proj is not None and lid in key_means_proj:
            h_vecs = h_vecs - key_means_proj[lid].to(qf.device, torch.float32).unsqueeze(0)

        mean_v = F.normalize(h_vecs[0], dim=-1, eps=1e-6)  # [H_kv, d_sub]
        mean_sim = float(torch.einsum("hgtp,hp->hgt", q_hat, mean_v).mean().item())

        if h_vecs.shape[0] > 1:
            proto_v = F.normalize(h_vecs[1:].permute(1, 0, 2), dim=-1, eps=1e-6)  # [H_kv, K, d_sub]
            proto_sim = float(torch.einsum("hgtp,hkp->hgtk", q_hat, proto_v).amax(dim=-1).mean().item())
            score = float(proto_weight) * proto_sim + (1.0 - float(proto_weight)) * mean_sim
        else:
            score = mean_sim
        layer_scores.append(score)

    return float(sum(layer_scores) / max(1, len(layer_scores)))


@torch.no_grad()
def extract_query_nope_states(
    model: Any,
    tokenizer: Any,
    query_text: str,
    *,
    hub_layers: Sequence[int] = HUB_LAYERS,
    rot_dim: int = NOPE_ROT_DIM,
    device: str | torch.device | None = None,
    query_prefix: str = "Question: ",
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], float]:
    """Run ONE short forward pass on `query_text` and capture post-norm pre-RoPE `q_nope` & `k_nope`.

    Attaches lightweight forward hooks to `model.model.layers[l].self_attn.q_norm` (and `k_norm`),
    skipping `lm_head` completely (`model.model(..., use_cache=False)`). Always removes hooks in `finally`.
    """
    base_model = getattr(model, "model", model)
    layers = getattr(base_model, "layers", None)
    if layers is None:
        raise ValueError("Model does not expose `.layers` or `.model.layers`")

    if device is None:
        for p in base_model.parameters():
            device = p.device
            break
    dev = torch.device(device or "cpu")

    prefix_ids = tokenizer.encode(query_prefix, add_special_tokens=False) if query_prefix else []
    full_ids = tokenizer.encode(f"{query_prefix}{query_text}", add_special_tokens=False)
    if len(full_ids) <= len(prefix_ids):
        prefix_ids = []
        full_ids = tokenizer.encode(query_text, add_special_tokens=False)
    if not full_ids:
        full_ids = [0]
    slice_start = len(prefix_ids)

    q_captured: dict[int, torch.Tensor] = {}
    k_captured: dict[int, torch.Tensor] = {}
    handles: list[Any] = []

    def _make_norm_hook(store: dict[int, torch.Tensor], lid: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            # Qwen3_5Attention passes [B, T, H, D] into q_norm / k_norm!
            if t.ndim == 4:
                t_sub = t.detach()[0, slice_start:, :, :].transpose(0, 1)  # [H, T_q, D]
            elif t.ndim == 3:
                t_sub = t.detach()[0, slice_start:, :].unsqueeze(0)
            else:
                return
            t_nope = t_sub[:, :, int(rot_dim) :] if int(t_sub.shape[-1]) > int(rot_dim) else t_sub
            store[lid] = t_nope.float().cpu().contiguous()

        return _hook

    def _make_qproj_fallback_hook(store: dict[int, torch.Tensor], lid: int, attn: Any):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            t = (out[0] if isinstance(out, tuple) else out).detach()
            B, T, C = t.shape
            head_dim = int(getattr(attn, "head_dim", 256))
            if C % (2 * head_dim) == 0 and getattr(attn, "q_norm", None) is None:
                # Handle gated q_proj if present
                q_part = t.view(B, T, -1, head_dim * 2)[..., :head_dim]
            else:
                q_part = t.view(B, T, -1, head_dim)
            t_sub = q_part[0, slice_start:, :, :].transpose(0, 1)  # [H_q, T_q, D]
            t_nope = t_sub[:, :, int(rot_dim) :] if int(t_sub.shape[-1]) > int(rot_dim) else t_sub
            store[lid] = t_nope.float().cpu().contiguous()

        return _hook

    try:
        for lid in hub_layers:
            if lid >= len(layers):
                continue
            attn = getattr(layers[lid], "self_attn", None)
            if attn is None:
                continue
            q_norm = getattr(attn, "q_norm", None)
            if q_norm is not None:
                handles.append(q_norm.register_forward_hook(_make_norm_hook(q_captured, int(lid))))
            elif getattr(attn, "q_proj", None) is not None:
                handles.append(attn.q_proj.register_forward_hook(_make_qproj_fallback_hook(q_captured, int(lid), attn)))
            k_norm = getattr(attn, "k_norm", None)
            if k_norm is not None:
                handles.append(k_norm.register_forward_hook(_make_norm_hook(k_captured, int(lid))))

        inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        base_model(input_ids=inp, use_cache=False)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        encode_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        for h in handles:
            h.remove()

    return q_captured, k_captured, round(encode_ms, 3)


# ---------------------------------------------------------------------------
# Part B3: Classical Raw-Text Baselines (BM25 + TF-IDF Word/Char) & Metrics
# ---------------------------------------------------------------------------


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    """Exact Okapi BM25 baseline over full raw text (requires full text decompression!)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_ids: list[str] = []
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.avg_dl: float = 1.0
        self.idf: dict[str, float] = {}

    def fit(self, doc_ids: Sequence[str], doc_texts: Sequence[str]) -> "BM25Index":
        self.doc_ids = list(doc_ids)
        self.doc_tfs = []
        self.doc_lens = []
        df: Counter[str] = Counter()
        for txt in doc_texts:
            toks = _tokenize_words(txt)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for w in tf.keys():
                df[w] += 1
        N = max(1, len(self.doc_ids))
        self.avg_dl = max(1.0, float(sum(self.doc_lens)) / N)
        self.idf = {w: math.log(((N - c + 0.5) / (c + 0.5)) + 1.0) for w, c in df.items()}
        return self

    def score_all(self, query_text: str) -> list[tuple[str, float]]:
        q_toks = _tokenize_words(query_text)
        scores: list[tuple[str, float]] = []
        k1, b, avg_dl = self.k1, self.b, self.avg_dl
        for did, tf, dl in zip(self.doc_ids, self.doc_tfs, self.doc_lens):
            s = 0.0
            norm = k1 * (1.0 - b + b * (dl / avg_dl))
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f > 0:
                    idf = self.idf.get(qt, 0.0)
                    s += idf * (f * (k1 + 1.0)) / (f + norm)
            scores.append((did, s))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores


class TfIdfCharWordIndex:
    """Combined Word Unigram + Character 3..5-gram Sublinear TF-IDF Cosine baseline (requires full raw text!)."""

    def __init__(self, char_ngrams: tuple[int, ...] = (3, 4, 5)) -> None:
        self.char_ngrams = tuple(int(n) for n in char_ngrams)
        self.doc_ids: list[str] = []
        self.idf: dict[str, float] = {}
        self.doc_vecs: list[dict[str, float]] = []

    def _extract_features(self, text: str) -> Counter[str]:
        feats: Counter[str] = Counter()
        words = _tokenize_words(text)
        for w in words:
            feats[f"w:{w}"] += 1
            if len(w) >= 3:
                padded = f"<{w}>"
                Lp = len(padded)
                for n in self.char_ngrams:
                    if Lp >= n:
                        for i in range(Lp - n + 1):
                            feats[f"c{n}:{padded[i : i + n]}"] += 1
        return feats

    def _to_unit_tfidf(self, raw_tf: Counter[str]) -> dict[str, float]:
        vec: dict[str, float] = {}
        sq = 0.0
        for feat, cnt in raw_tf.items():
            idf = self.idf.get(feat)
            if idf is None:
                continue
            w = (1.0 + math.log(float(cnt))) * idf
            vec[feat] = w
            sq += w * w
        if sq <= 0.0:
            return {}
        inv = 1.0 / math.sqrt(sq)
        return {k: v * inv for k, v in vec.items()}

    def fit(self, doc_ids: Sequence[str], doc_texts: Sequence[str]) -> "TfIdfCharWordIndex":
        self.doc_ids = list(doc_ids)
        raw_tfs = [self._extract_features(t) for t in doc_texts]
        df: Counter[str] = Counter()
        for tf in raw_tfs:
            for feat in tf.keys():
                df[feat] += 1
        N = len(self.doc_ids)
        self.idf = {feat: math.log((1.0 + N) / (1.0 + c)) + 1.0 for feat, c in df.items()}
        self.doc_vecs = [self._to_unit_tfidf(tf) for tf in raw_tfs]
        return self

    def score_all(self, query_text: str) -> list[tuple[str, float]]:
        q_vec = self._to_unit_tfidf(self._extract_features(query_text))
        scores: list[tuple[str, float]] = []
        for did, d_vec in zip(self.doc_ids, self.doc_vecs):
            s = 0.0
            for feat, qw in q_vec.items():
                dw = d_vec.get(feat)
                if dw is not None:
                    s += qw * dw
            scores.append((did, s))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores


def compute_retrieval_metrics(
    ranked_doc_ids_list: Sequence[Sequence[str]],
    target_doc_ids_list: Sequence[str],
) -> dict[str, float]:
    """Compute exact `Recall@1`, `Recall@3`, and `MRR@10`."""
    n = max(1, len(target_doc_ids_list))
    r1 = 0
    r3 = 0
    mrr10 = 0.0
    for ranked, tgt in zip(ranked_doc_ids_list, target_doc_ids_list):
        if ranked and ranked[0] == tgt:
            r1 += 1
        if tgt in ranked[:3]:
            r3 += 1
        for rank_idx, did in enumerate(ranked[:10], start=1):
            if did == tgt:
                mrr10 += 1.0 / float(rank_idx)
                break
    return {
        "n_queries": len(target_doc_ids_list),
        "recall_at_1": round(r1 / n, 4),
        "recall_at_3": round(r3 / n, 4),
        "mrr_at_10": round(mrr10 / n, 4),
    }


def check_rag_answer(gold: str, pred_text: str) -> bool:
    """Check whether `pred_text` contains exact integer `gold` in `\\boxed{...}` or trailing text."""
    g = str(gold).strip()
    g_clean = g.replace(",", "")
    if f"\\boxed{{{g}}}" in pred_text or f"\\boxed{{{g_clean}}}" in pred_text:
        return True
    # Also allow boxed with comma-formatted thousands e.g. \boxed{48,200}
    for m in re.finditer(r"\\boxed\{([^{}]+)\}", pred_text):
        inner = m.group(1).strip().replace(",", "").replace(" ", "")
        if inner == g_clean:
            return True
    tail_norm = pred_text[-200:].replace(",", "")
    return bool(re.search(rf"\b{re.escape(g_clean)}\b", tail_norm))


# ---------------------------------------------------------------------------
# Main End-to-End GPU Benchmark Runner (Lazy GPU Imports Only Here!)
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage D-10 (Track C-2k): Zero-Decompression Compressed-Domain Semantic Search & Split-Stream .q35x v2"
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt-v2", default=os.path.join(ROOT, "adapters", "qwen35_salience_v2_prose_2mb_b1.pt"))
    ap.add_argument("--authentic-mix", default=os.path.join(ROOT, "data", "authentic_mix.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "intelligence", "qwen35_track_c2k_semantic_search_compressed.json"))
    ap.add_argument("--archive-dir", default=os.path.join(ROOT, "results", "intelligence", "track_c2k_archives"))
    ap.add_argument("--target-tokens", type=int, default=4096)
    ap.add_argument("--keep-archives", action="store_true")
    ap.add_argument("--skip-part-c", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()

    # Lazy GPU-only imports so CPU unit tests & `--help` never touch CUDA/Triton!
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb  # noqa: E402
    from eval_qwen35_kvfree_cognitive import _qwen35_device  # noqa: E402
    from eval_track_c2_data_compression import _make_template_cache  # noqa: E402
    from fast_qwen35_engine import load_fast_qwen35_marlin  # noqa: E402
    from qwen35_learned_kv_compressor import Qwen35LearnedKVBank  # noqa: E402

    torch.cuda.reset_peak_memory_stats()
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
    template_cache = _make_template_cache(model, dev)
    rotary_emb = getattr(getattr(model, "model", None), "rotary_emb", None)
    os.makedirs(args.archive_dir, exist_ok=True)

    # -----------------------------------------------------------------------
    # Build 24-Doc Heterogeneous Library (~4,096t/doc) & Compress ONCE
    # -----------------------------------------------------------------------
    print("\n=== [Stage D-10 Track C-2k: Building 24-Doc Heterogeneous Library (~98k tokens)] ===", flush=True)
    docs, eval_queries = build_24doc_library(
        tok,
        authentic_mix_path=args.authentic_mix,
        target_tokens_per_doc=int(args.target_tokens),
    )
    total_lib_tokens = sum(d["n_tokens"] for d in docs)
    total_lib_raw_mb = round(sum(d["raw_text_bytes"] for d in docs) / (1024 ** 2), 3)
    print(f"  Built {len(docs)} docs ({total_lib_tokens:,} tokens, {total_lib_raw_mb:.2f} MB raw text) + {len(eval_queries)} queries.", flush=True)

    v2_paths: dict[str, str] = {}
    q35t_headers: dict[str, bytes] = {}
    q35t_unpacked: dict[str, dict[str, Any]] = {}
    doc_k_nope: dict[str, dict[int, torch.Tensor]] = {}
    part_a_rows: list[dict[str, Any]] = []
    ingest_rows: list[dict[str, Any]] = []

    print("\n=== [Part A + Library Compression: Ingest -> PROFILE_SUB1P5MB -> Split-Stream .q35x v2 + ~2.5 KB Header] ===", flush=True)
    for d in docs:
        did = d["doc_id"]
        pkv_live, istats = ingest_document_to_o1_cache(
            model,
            d["doc_prefix_ids"],
            kv_bank=bank_v2,
            m_sal=128,
            sink=64,
            window=512,
            fold_trigger=128,
            prefill_chunk=512,
            use_dedup_nms=True,
            tau_cos=0.88,
        )
        arch = ExtremeNeuralArchive.from_qwen35_cache(
            pkv_live,
            profile=PROFILE_SUB1P5MB,
            kv_bank=bank_v2,
            archive_id=did,
            doc_tokens=istats["doc_tokens"],
            raw_text_bytes=d["raw_text_bytes"],
            apply_final_fold=True,
            use_dedup_nms=True,
            tau_cos=0.88,
        )
        del pkv_live
        _cleanup_cuda()

        # Save Split-Stream .q35x v2 to disk + verify bit-exact restoration on first 6 docs (and pack all 24!)
        p_v2 = os.path.join(args.archive_dir, f"{did}.q35x2")
        _, v2_meta = pack_split_stream_q35x_v2(arch, path=p_v2, lzma_preset=9)
        v2_paths[did] = p_v2

        # Run full v1 (none / lzma-3 / lzma-9) vs v2 split-stream comparison on first 6 docs (and PROFILE_SUB1MB on doc 0)
        if d["doc_idx"] < 6:
            cmp_row = benchmark_split_stream_vs_v1(arch, lzma_preset_v2=9)
            part_a_rows.append(cmp_row)
            print(
                f"  [Part A {did:10s}] Raw={cmp_row['v1_raw_none']['disk_mb']:.4f}MB | "
                f"v1-lz3={cmp_row['v1_lzma3_stage_d3']['disk_mb']:.4f}MB | "
                f"v1-lz9={cmp_row['v1_lzma9_raw']['disk_mb']:.4f}MB | "
                f"v2-Split={cmp_row['v2_split_stream_lzma9']['disk_mb']:.4f}MB "
                f"(vs lz3: {cmp_row['saved_pct_vs_v1_lzma3']:+.2f}%, vs lz9: {cmp_row['saved_pct_vs_v1_lzma9']:+.2f}%, exact=OK)",
                flush=True,
            )

        # Extract NoPE k_sal for Part B MaxSim + standalone ~2.5 KB .q35t header
        k_nope = extract_nope_k_sal_from_archive(arch, hub_layers=HUB_LAYERS, rot_dim=NOPE_ROT_DIM)
        hdr_bytes, hdr_meta = extract_q35t_nope_header_2p5kb(k_nope, hub_layers=HUB_LAYERS, n_prototypes=8, d_sub=16)
        doc_k_nope[did] = k_nope
        q35t_headers[did] = hdr_bytes
        q35t_unpacked[did] = unpack_q35t_nope_header_2p5kb(hdr_bytes)

        ingest_rows.append({
            "doc_id": did,
            "domain": d["domain"],
            "n_tokens": istats["doc_tokens"],
            "prefill_ms": istats["prefill_ms"],
            "raw_payload_mb": v2_meta["raw_payload_mb"],
            "v2_disk_mb": v2_meta["disk_mb"],
            "v2_encode_ms": v2_meta["encode_ms"],
            "q35t_header_bytes": hdr_meta["header_bytes"],
            "q35t_header_kb": hdr_meta["header_kb"],
        })
        if d["doc_idx"] >= 6:
            print(
                f"  [Ingest {d['doc_idx']+1:2d}/24 {did:10s}] {istats['doc_tokens']}t ({istats['prefill_ms']:.0f}ms) -> "
                f".q35x2={v2_meta['disk_mb']:.3f}MB | .q35t_hdr={hdr_meta['header_kb']:.2f}KB",
                flush=True,
            )
        del arch
        _cleanup_cuda()

    part_a_summary = {
        "n_audited_docs": len(part_a_rows),
        "all_bit_exact": all(r["v2_split_stream_lzma9"]["bit_exact"] for r in part_a_rows),
        "mean_raw_mb": round(sum(r["v1_raw_none"]["disk_mb"] for r in part_a_rows) / max(1, len(part_a_rows)), 4),
        "mean_v1_lzma3_mb": round(sum(r["v1_lzma3_stage_d3"]["disk_mb"] for r in part_a_rows) / max(1, len(part_a_rows)), 4),
        "mean_v1_lzma9_mb": round(sum(r["v1_lzma9_raw"]["disk_mb"] for r in part_a_rows) / max(1, len(part_a_rows)), 4),
        "mean_v2_split_mb": round(sum(r["v2_split_stream_lzma9"]["disk_mb"] for r in part_a_rows) / max(1, len(part_a_rows)), 4),
        "mean_saved_mb_vs_v1_lzma3": round(sum(r["saved_mb_vs_v1_lzma3"] for r in part_a_rows) / max(1, len(part_a_rows)), 4),
        "mean_saved_pct_vs_v1_lzma3": round(sum(r["saved_pct_vs_v1_lzma3"] for r in part_a_rows) / max(1, len(part_a_rows)), 2),
        "mean_saved_mb_vs_v1_lzma9": round(sum(r["saved_mb_vs_v1_lzma9"] for r in part_a_rows) / max(1, len(part_a_rows)), 4),
        "mean_saved_pct_vs_v1_lzma9": round(sum(r["saved_pct_vs_v1_lzma9"] for r in part_a_rows) / max(1, len(part_a_rows)), 2),
        "mean_float_stream_ratio": round(sum(r["v2_split_stream_lzma9"]["float_ratio"] for r in part_a_rows) / max(1, len(part_a_rows)), 3),
        "mean_int_stream_ratio": round(sum(r["v2_split_stream_lzma9"]["int_ratio"] for r in part_a_rows) / max(1, len(part_a_rows)), 3),
        "total_24doc_v2_disk_mb": round(sum(r["v2_disk_mb"] for r in ingest_rows), 3),
        "mean_q35t_header_bytes": round(sum(r["q35t_header_bytes"] for r in ingest_rows) / max(1, len(ingest_rows)), 1),
        "mean_q35t_header_kb": round(sum(r["q35t_header_kb"] for r in ingest_rows) / max(1, len(ingest_rows)), 3),
        "docs": part_a_rows,
        "all_24_ingest": ingest_rows,
        "peak_vram_mb": _peak_vram_mb(),
    }
    _save_merged_atomic(args.out, "part_a_split_stream_q35x_v2", part_a_summary)

    # -----------------------------------------------------------------------
    # Part B: 4-Way Retrieval Benchmark (48 Queries: 24 Lexical + 24 Zero-Keyword Paraphrase)
    # -----------------------------------------------------------------------
    print("\n=== [Part B: Zero-Decompression Compressed-Domain Semantic Search (48 Queries)] ===", flush=True)
    doc_ids = [d["doc_id"] for d in docs]
    doc_texts = [d["raw_doc_text"] for d in docs]

    # Fit classical raw-text baselines
    t_bm0 = time.perf_counter()
    bm25 = BM25Index().fit(doc_ids, doc_texts)
    bm25_index_ms = (time.perf_counter() - t_bm0) * 1000.0

    t_tf0 = time.perf_counter()
    tfidf = TfIdfCharWordIndex().fit(doc_ids, doc_texts)
    tfidf_index_ms = (time.perf_counter() - t_tf0) * 1000.0

    # Compressed-domain library key means (ZERO text decompression!)
    lib_key_means = compute_library_nope_key_means([doc_k_nope[did] for did in doc_ids], hub_layers=HUB_LAYERS)
    lib_hdr_means = compute_library_header_means([q35t_unpacked[did] for did in doc_ids], hub_layers=HUB_LAYERS)

    methods = (
        "bm25_raw_text",
        "tfidf_char_word_raw_text",
        "nope_maxsim_q35x_zero_decomp",
        "q35t_header_2p5kb_zero_decomp",
        "nope_maxsim_q35x_uncentered_diag",
        "nope_k2k_maxsim_q35x_diag",
    )
    rankings: dict[str, list[list[str]]] = {m: [] for m in methods}
    timings_ms: dict[str, list[float]] = {m: [] for m in methods}
    query_encode_ms_list: list[float] = []
    per_query_logs: list[dict[str, Any]] = []

    for q in eval_queries:
        qtxt = q["query_text"]
        tgt = q["target_doc_id"]

        # 1. BM25 (raw text)
        t0 = time.perf_counter()
        r_bm25 = [did for did, _ in bm25.score_all(qtxt)]
        timings_ms["bm25_raw_text"].append((time.perf_counter() - t0) * 1000.0)
        rankings["bm25_raw_text"].append(r_bm25)

        # 2. TF-IDF word+char (raw text)
        t0 = time.perf_counter()
        r_tfidf = [did for did, _ in tfidf.score_all(qtxt)]
        timings_ms["tfidf_char_word_raw_text"].append((time.perf_counter() - t0) * 1000.0)
        rankings["tfidf_char_word_raw_text"].append(r_tfidf)

        # Single short query forward pass -> q_nope (& k_nope diagnostic) at hub layers (11,15,19,23)
        q_nope, k_nope_q, enc_ms = extract_query_nope_states(
            model, tok, qtxt, hub_layers=HUB_LAYERS, rot_dim=NOPE_ROT_DIM, device=dev
        )
        query_encode_ms_list.append(enc_ms)

        # 3. NoPE MaxSim on .q35x k_sal_nope (ZERO text decompression!)
        t0 = time.perf_counter()
        sc_q35x = [(did, score_nope_maxsim_q35x(q_nope, doc_k_nope[did], key_means=lib_key_means)) for did in doc_ids]
        sc_q35x.sort(key=lambda x: (-x[1], x[0]))
        score_ms_q35x = (time.perf_counter() - t0) * 1000.0
        timings_ms["nope_maxsim_q35x_zero_decomp"].append(enc_ms + score_ms_q35x)
        r_q35x = [did for did, _ in sc_q35x]
        rankings["nope_maxsim_q35x_zero_decomp"].append(r_q35x)

        # 4. ~2.5 KB .q35t NoPE Header (ZERO text decompression!)
        t0 = time.perf_counter()
        sc_hdr = [(did, score_q35t_header_2p5kb(q_nope, q35t_unpacked[did], key_means_proj=lib_hdr_means)) for did in doc_ids]
        sc_hdr.sort(key=lambda x: (-x[1], x[0]))
        score_ms_hdr = (time.perf_counter() - t0) * 1000.0
        timings_ms["q35t_header_2p5kb_zero_decomp"].append(enc_ms + score_ms_hdr)
        r_hdr = [did for did, _ in sc_hdr]
        rankings["q35t_header_2p5kb_zero_decomp"].append(r_hdr)

        # Diagnostics: uncentered q->k and k->k
        t0 = time.perf_counter()
        sc_unc = [(did, score_nope_maxsim_q35x(q_nope, doc_k_nope[did], key_means=None)) for did in doc_ids]
        sc_unc.sort(key=lambda x: (-x[1], x[0]))
        timings_ms["nope_maxsim_q35x_uncentered_diag"].append(enc_ms + (time.perf_counter() - t0) * 1000.0)
        rankings["nope_maxsim_q35x_uncentered_diag"].append([did for did, _ in sc_unc])

        t0 = time.perf_counter()
        sc_k2k = [(did, score_nope_maxsim_q35x(k_nope_q, doc_k_nope[did], key_means=lib_key_means)) for did in doc_ids]
        sc_k2k.sort(key=lambda x: (-x[1], x[0]))
        timings_ms["nope_k2k_maxsim_q35x_diag"].append(enc_ms + (time.perf_counter() - t0) * 1000.0)
        rankings["nope_k2k_maxsim_q35x_diag"].append([did for did, _ in sc_k2k])

        per_query_logs.append({
            "query_id": q["query_id"],
            "query_type": q["query_type"],
            "target_doc_id": tgt,
            "bm25_top3": r_bm25[:3],
            "tfidf_top3": r_tfidf[:3],
            "nope_q35x_top3": r_q35x[:3],
            "q35t_hdr_top3": r_hdr[:3],
            "k2k_diag_top3": [did for did, _ in sc_k2k[:3]],
        })

    _cleanup_cuda()

    lex_idx = [i for i, q in enumerate(eval_queries) if q["query_type"] == "lexical"]
    para_idx = [i for i, q in enumerate(eval_queries) if q["query_type"] == "paraphrase"]
    all_targets = [q["target_doc_id"] for q in eval_queries]
    lex_targets = [eval_queries[i]["target_doc_id"] for i in lex_idx]
    para_targets = [eval_queries[i]["target_doc_id"] for i in para_idx]

    method_summaries: dict[str, Any] = {}
    for m in methods:
        all_r = rankings[m]
        lex_r = [all_r[i] for i in lex_idx]
        para_r = [all_r[i] for i in para_idx]
        tot_ms = sum(timings_ms[m])
        ms_per_q = tot_ms / max(1, len(eval_queries))
        ms_per_doc = ms_per_q / max(1, len(doc_ids))
        method_summaries[m] = {
            "all_48": compute_retrieval_metrics(all_r, all_targets),
            "lexical_24": compute_retrieval_metrics(lex_r, lex_targets),
            "paraphrase_24": compute_retrieval_metrics(para_r, para_targets),
            "total_retrieval_ms": round(tot_ms, 2),
            "ms_per_query": round(ms_per_q, 3),
            "ms_per_doc": round(ms_per_doc, 4),
        }
        s_lex = method_summaries[m]["lexical_24"]
        s_par = method_summaries[m]["paraphrase_24"]
        print(
            f"  [{m:34s}] LEX R@1={s_lex['recall_at_1']:.3f} R@3={s_lex['recall_at_3']:.3f} MRR={s_lex['mrr_at_10']:.3f} | "
            f"PARA(0-kw) R@1={s_par['recall_at_1']:.3f} R@3={s_par['recall_at_3']:.3f} MRR={s_par['mrr_at_10']:.3f} | "
            f"{ms_per_q:.2f}ms/q ({ms_per_doc:.3f}ms/doc)",
            flush=True,
        )

    _save_merged_atomic(args.out, "part_b_compressed_semantic_search", {
        "n_docs": len(docs),
        "n_queries": len(eval_queries),
        "total_library_tokens": total_lib_tokens,
        "total_library_raw_mb": total_lib_raw_mb,
        "hub_layers": list(HUB_LAYERS),
        "mean_query_encode_ms": round(sum(query_encode_ms_list) / max(1, len(query_encode_ms_list)), 3),
        "bm25_index_ms": round(bm25_index_ms, 2),
        "tfidf_index_ms": round(tfidf_index_ms, 2),
        "methods": method_summaries,
        "per_query": per_query_logs,
        "peak_vram_mb": _peak_vram_mb(),
    })

    # -----------------------------------------------------------------------
    # Part C: End-to-End Compressed RAG (Retrieve Top-4 .q35x -> Hot-Merge -> Zero-Prefill QA)
    # -----------------------------------------------------------------------
    if not args.skip_part_c:
        print("\n=== [Part C: End-to-End Compressed RAG (Top-4 .q35x -> Hot-Merge -> Zero-Prefill QA)] ===", flush=True)
        rag_rows: list[dict[str, Any]] = []
        for qa in RAG_QA_SPECS:
            q_text = qa["question"]
            targets = list(qa["target_doc_ids"])

            # 1. Zero-Decompression Top-4 Retrieval via nope_maxsim_q35x_zero_decomp
            q_nope, _, enc_ms = extract_query_nope_states(
                model, tok, q_text, hub_layers=HUB_LAYERS, rot_dim=NOPE_ROT_DIM, device=dev
            )
            t_sc0 = time.perf_counter()
            scored = [(did, score_nope_maxsim_q35x(q_nope, doc_k_nope[did], key_means=lib_key_means)) for did in doc_ids]
            scored.sort(key=lambda x: (-x[1], x[0]))
            score_ms = (time.perf_counter() - t_sc0) * 1000.0
            retrieval_ms = enc_ms + score_ms
            top4_ids = [did for did, _ in scored[:4]]
            all_targets_hit = all(t in top4_ids for t in targets)
            n_targets_hit = sum(1 for t in targets if t in top4_ids)

            # 2. Unpack Top-4 Split-Stream .q35x v2 archives from disk & Hot-Merge (ZERO re-prefill!)
            t_unp0 = time.perf_counter()
            top4_archives = [unpack_split_stream_q35x_v2(v2_paths[did])[0] for did in top4_ids]
            unpack_ms = (time.perf_counter() - t_unp0) * 1000.0

            merged_arch, merge_meta = merge_neural_archives(
                top4_archives,
                gdn_blend="normalized_sum",
                rotary_emb=rotary_emb,
                apply_rope_shift=True,
                dedup_cross_doc=False,
                device=dev,
                dtype=torch.bfloat16,
                archive_id=f"rag_top4_{qa['qa_id']}",
            )
            del top4_archives

            # 3. Generate answer with ZERO document re-prefill!
            q_suffix_ids = tok.encode(
                f"\n\nQuestion: {q_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                add_special_tokens=False,
            )
            q_res = query_from_archive(
                model,
                tok,
                merged_arch,
                template_cache,
                q_suffix_ids,
                max_new_tokens=256,
                dtype=torch.bfloat16,
                is_hybrid_qwen35=True,
            )
            qa_ok = check_rag_answer(qa["gold"], q_res["text"])
            del merged_arch
            _cleanup_cuda()

            row = {
                "qa_id": qa["qa_id"],
                "query_type": qa["query_type"],
                "target_doc_ids": targets,
                "retrieved_top4": top4_ids,
                "retrieval_all_hit": bool(all_targets_hit),
                "retrieval_targets_hit": n_targets_hit,
                "retrieval_targets_total": len(targets),
                "retrieval_ms": round(retrieval_ms, 2),
                "unpack_top4_ms": round(unpack_ms, 2),
                "merge_ms": float(merge_meta["hot_merge_ms"]),
                "ttft_ms": float(q_res["ttft_ms"]),
                "end_to_end_ttft_ms": round(retrieval_ms + unpack_ms + float(merge_meta["hot_merge_ms"]) + float(q_res["ttft_ms"]), 2),
                "gold": qa["gold"],
                "qa_ok": bool(qa_ok),
                "pred_tail": q_res["text"][-160:],
            }
            rag_rows.append(row)
            print(
                f"  [{qa['qa_id']:24s}] Top4={top4_ids} hit={all_targets_hit} | "
                f"QA={qa_ok} (gold={qa['gold']}) | retr={retrieval_ms:.1f}ms merge={merge_meta['hot_merge_ms']:.1f}ms ttft={q_res['ttft_ms']:.1f}ms",
                flush=True,
            )

        single_r = [r for r in rag_rows if r["query_type"] == "single_doc"]
        cross_r = [r for r in rag_rows if r["query_type"] == "cross_doc_2hop"]
        hit_r = [r for r in rag_rows if r["retrieval_all_hit"]]

        _save_merged_atomic(args.out, "part_c_end_to_end_compressed_rag", {
            "n_questions": len(rag_rows),
            "retrieval_hit_rate_all": round(sum(int(r["retrieval_all_hit"]) for r in rag_rows) / max(1, len(rag_rows)), 4),
            "retrieval_hit_rate_single": round(sum(int(r["retrieval_all_hit"]) for r in single_r) / max(1, len(single_r)), 4),
            "retrieval_hit_rate_cross": round(sum(int(r["retrieval_all_hit"]) for r in cross_r) / max(1, len(cross_r)), 4),
            "qa_accuracy_all": round(sum(int(r["qa_ok"]) for r in rag_rows) / max(1, len(rag_rows)), 4),
            "qa_accuracy_single": round(sum(int(r["qa_ok"]) for r in single_r) / max(1, len(single_r)), 4),
            "qa_accuracy_cross": round(sum(int(r["qa_ok"]) for r in cross_r) / max(1, len(cross_r)), 4),
            "qa_accuracy_given_retrieval_hit": round(sum(int(r["qa_ok"]) for r in hit_r) / max(1, len(hit_r)), 4),
            "mean_retrieval_ms": round(sum(r["retrieval_ms"] for r in rag_rows) / max(1, len(rag_rows)), 2),
            "mean_unpack_top4_ms": round(sum(r["unpack_top4_ms"] for r in rag_rows) / max(1, len(rag_rows)), 2),
            "mean_merge_ms": round(sum(r["merge_ms"] for r in rag_rows) / max(1, len(rag_rows)), 2),
            "mean_ttft_ms": round(sum(r["ttft_ms"] for r in rag_rows) / max(1, len(rag_rows)), 2),
            "questions": rag_rows,
            "peak_vram_mb": _peak_vram_mb(),
        })

    if not args.keep_archives:
        for p in v2_paths.values():
            try:
                os.remove(p)
            except OSError:
                pass

    _save_merged_atomic(args.out, "summary", {
        "status": "complete",
        "peak_vram_mb": _peak_vram_mb(),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    })
    print(f"\n[Stage D-10 Track C-2k COMPLETE] Elapsed={time.perf_counter()-t_all:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
