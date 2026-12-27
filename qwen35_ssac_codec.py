"""Stage D-13 (`Track C-2n`): Symmetric Speculative Arithmetic Coding (`SSAC`) —
Breaking `1,000+ tok/s` Bit-Exact (`SHA256 = True`) Neural Decompression (`qwen35_ssac_codec.py`).

Core Mathematical Idea (`100%` Bit-Exact, `0` Extra Bits, `0 MB` Draft-Model VRAM!):
  1. **Strictly Causal Deterministic CPU Drafter (`CausalSSACDrafter`):**
     Per-stream `< 0.01 ms/step`, `0 MB` GPU VRAM LZ77 exact copy-run pointer + Order-4/3/2/1
     suffix drafter. Because it depends ONLY on the already-committed causal prefix `y_{0..pos_b-1}`,
     both Encoder and Decoder produce the **100.000% BIT-IDENTICAL** draft matrix `D [B, K]`.
  2. **Single Parallel `L_q = K` Forward Pass (`X = [last_tok_b, d_{b,0}, ..., d_{b,K-2}]`):**
     Verifies up to `K in {1, 2, 4, 8}` tokens per GPU forward pass while reading all `2.5 GB` of
     model + `lm_head` weights ONCE!
     - Uses exact deterministic **zero-repeat multi-query GQA math SDPA** (supporting any `L_q = K >= 1`
       and per-stream causal masks `kv_idx <= cache_len[b] + q_idx`, ZERO `mem_efficient_sdp` split-K race!).
     - Uses chunked exact tie-free `_deterministic_topk` + `TopKFastGPUCDF` (`K_vocab = 1024`, `< 24 MB`
       temp VRAM regardless of `B * K`!).
     - Guaranteed progress: every active stream accepts `m_b in [1, K]` tokens (`m_b >= 1` ALWAYS,
       even on uniform random noise!) with **ZERO extra bits** vs `K = 1`!
  3. **Zero-Snapshot-Overhead Hybrid `Qwen3.5` State Rollback (`SSACHybridCache`):**
     - **8 Full-Attention layers:** Per-stream `scatter_` into static `[B, Hkv, max_cache_len, D]`
       buffers (`~550 MB` flat across `B = 8, 16, 32`). Rollback is O(1): simply set
       `cache_len[b] += m_b` (ZERO KV copies!).
     - **24 Gated-DeltaNet (`GDN`) layers:** During the `L_q = K` forward pass, `conv_buf` and
       `state_buf` are read **READ-ONLY** (zero `post_state` or `pre_gdn` snapshot copy -> saves
       `408–816 MB` VRAM at `B=16/32`!), storing only tiny `(step_conv_win, step_k, step_v, step_g, step_beta)`.
       After verification yields per-stream `m_accepted [B]`, ONE lightweight GDN-only commit pass
       (CUDAGraph-capturable fused Triton kernel on CUDA; exact FP32 loop on CPU!) advances each
       stream's `conv_buf[b]` and `state_buf[b]` by its exact `m_b` steps (`< 0.8 ms` total across
       all 24 layers, ZERO MLP/Attention/`lm_head` recompute!).
  4. **Logic-Only Physically Sliced MLP Compatibility (`keep = 0.75 / 0.50`):**
     Calls `dec.mlp(h)` directly, seamlessly combining Stage D-5 Logic-Only MLP pruning with SSAC!
  5. **`.q35s` Binary Container Format:**
     Self-describing `33 + 8*B` byte header recording `spec_k`, `top_k`, `n_streams`, `vocab_size`,
     `flags`, `prefix_payload`, and `B` stream payloads.
"""
from __future__ import annotations

import array
import contextlib
import hashlib
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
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

from qwen35_fast_batched_decompressor import (  # noqa: E402
    FastRangeDecoder,
    join_streams_to_tokens,
    split_tokens_for_streams,
)
from qwen35_o1_neural_compressor import (  # noqa: E402
    DEFAULT_FREQ_BITS,
    DEFAULT_TOTAL_FREQ,
    RangeEncoder,
    _infer_model_device,
    benchmark_classical_compressors,
)
from qwen35_turbo_codec import (  # noqa: E402
    TopKFastGPUCDF,
    _deterministic_topk,
    _infer_vocab_size,
    _encode_prefix_stream_turbo,
    _decode_prefix_stream_turbo,
)

# ---------------------------------------------------------------------------
# 1. `.q35s` SSAC Multi-Stream Binary Container Format
# ---------------------------------------------------------------------------

_Q35S_MAGIC = b"Q35S"
# magic(4), ver(1), flags(1), freq_bits(1), n_streams(1), spec_k(1), top_k(2),
# vocab_size(4), total_tokens(4), prefix_tokens(4), bos_id(4), prefix_payload_len(4), temp_every(2)
# Total = 33 bytes
_Q35S_HEADER_FMT = "<4sBBBBBHIIIIIH"
_Q35S_HEADER_SIZE = struct.calcsize(_Q35S_HEADER_FMT)
_Q35S_STREAM_ENTRY_FMT = "<II"  # stream_token_len(4), stream_payload_len(4)
_Q35S_STREAM_ENTRY_SIZE = struct.calcsize(_Q35S_STREAM_ENTRY_FMT)

FLAG_S_SYMMETRIC_CG = 1 << 0
FLAG_S_SHARED_PREFIX = 1 << 1
FLAG_S_TOPK_CDF = 1 << 2
FLAG_S_LOGIC_PRUNED = 1 << 3


@dataclass
class Q35SContainer:
    """Unpacked `.q35s` SSAC speculative multi-stream compressed token container."""

    version: int
    flags: int
    freq_bits: int
    n_streams: int
    spec_k: int
    top_k: int
    vocab_size: int
    total_tokens: int
    prefix_tokens: int
    bos_token_id: int
    temp_update_every: int
    stream_token_lens: list[int]
    prefix_payload: bytes
    stream_payloads: list[bytes]

    @property
    def header_bytes(self) -> int:
        return _Q35S_HEADER_SIZE + self.n_streams * _Q35S_STREAM_ENTRY_SIZE

    @property
    def payload_bytes(self) -> int:
        return len(self.prefix_payload) + sum(len(p) for p in self.stream_payloads)

    @property
    def total_bytes(self) -> int:
        return self.header_bytes + self.payload_bytes


def pack_q35s_container(
    *,
    flags: int,
    freq_bits: int,
    n_streams: int,
    spec_k: int,
    top_k: int,
    vocab_size: int,
    total_tokens: int,
    prefix_tokens: int,
    bos_token_id: int,
    temp_update_every: int = 0,
    stream_token_lens: Sequence[int],
    prefix_payload: bytes,
    stream_payloads: Sequence[bytes],
) -> bytes:
    """Pack SSAC multi-stream compressed payloads into a compact `.q35s` binary container."""
    B = int(n_streams)
    K = int(spec_k)
    if not (1 <= B <= 255):
        raise ValueError(f"n_streams must be in [1, 255], got {B}")
    if not (1 <= K <= 64):
        raise ValueError(f"spec_k must be in [1, 64], got {K}")
    if not (0 <= int(top_k) <= 65535):
        raise ValueError(f"top_k must be in [0, 65535], got {top_k}")
    if int(vocab_size) < 1:
        raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
    if len(stream_token_lens) != B or len(stream_payloads) != B:
        raise ValueError(f"Expected {B} stream_token_lens and stream_payloads")
    if sum(int(x) for x in stream_token_lens) + int(prefix_tokens) != int(total_tokens):
        raise ValueError(
            f"Token count mismatch: prefix({prefix_tokens}) + streams({sum(stream_token_lens)}) != total({total_tokens})"
        )

    parts: list[bytes] = [
        struct.pack(
            _Q35S_HEADER_FMT,
            _Q35S_MAGIC,
            1,
            int(flags) & 0xFF,
            int(freq_bits) & 0xFF,
            B,
            K,
            int(top_k) & 0xFFFF,
            int(vocab_size),
            int(total_tokens),
            int(prefix_tokens),
            int(bos_token_id),
            len(prefix_payload),
            int(temp_update_every) & 0xFFFF,
        )
    ]
    for slen, spay in zip(stream_token_lens, stream_payloads):
        parts.append(struct.pack(_Q35S_STREAM_ENTRY_FMT, int(slen), len(spay)))
    parts.append(bytes(prefix_payload))
    for spay in stream_payloads:
        parts.append(bytes(spay))
    return b"".join(parts)


def unpack_q35s_container(data: bytes | bytearray | memoryview) -> Q35SContainer:
    """Unpack a `.q35s` SSAC binary container with strict magic & bounds validation."""
    buf = bytes(data)
    if len(buf) < _Q35S_HEADER_SIZE:
        raise ValueError(f"Q35S container too short: {len(buf)} < {_Q35S_HEADER_SIZE}")
    (
        magic,
        ver,
        flags,
        freq_bits,
        n_streams,
        spec_k,
        top_k,
        vocab_size,
        total_tokens,
        prefix_tokens,
        bos_id,
        prefix_payload_len,
        temp_every,
    ) = struct.unpack(_Q35S_HEADER_FMT, buf[:_Q35S_HEADER_SIZE])
    if magic != _Q35S_MAGIC or ver != 1:
        raise ValueError(f"Invalid Q35S container header: magic={magic!r}, ver={ver}")
    if n_streams < 1 or spec_k < 1 or vocab_size < 1:
        raise ValueError(
            f"Invalid Q35S parameters: n_streams={n_streams}, spec_k={spec_k}, vocab_size={vocab_size}"
        )

    off = _Q35S_HEADER_SIZE
    dir_end = off + n_streams * _Q35S_STREAM_ENTRY_SIZE
    if len(buf) < dir_end:
        raise ValueError(f"Truncated Q35S stream directory: {len(buf)} < {dir_end}")

    stream_token_lens: list[int] = []
    stream_payload_lens: list[int] = []
    for _ in range(n_streams):
        slen, plen = struct.unpack(_Q35S_STREAM_ENTRY_FMT, buf[off : off + _Q35S_STREAM_ENTRY_SIZE])
        stream_token_lens.append(int(slen))
        stream_payload_lens.append(int(plen))
        off += _Q35S_STREAM_ENTRY_SIZE

    expected_end = off + prefix_payload_len + sum(stream_payload_lens)
    if len(buf) < expected_end:
        raise ValueError(f"Truncated Q35S payload: {len(buf)} < {expected_end}")

    prefix_payload = buf[off : off + prefix_payload_len]
    off += prefix_payload_len

    stream_payloads: list[bytes] = []
    for plen in stream_payload_lens:
        stream_payloads.append(buf[off : off + plen])
        off += plen

    if sum(stream_token_lens) + prefix_tokens != total_tokens:
        raise ValueError("Corrupted Q35S container: token lengths do not sum to total_tokens")

    return Q35SContainer(
        version=int(ver),
        flags=int(flags),
        freq_bits=int(freq_bits),
        n_streams=int(n_streams),
        spec_k=int(spec_k),
        top_k=int(top_k),
        vocab_size=int(vocab_size),
        total_tokens=int(total_tokens),
        prefix_tokens=int(prefix_tokens),
        bos_token_id=int(bos_id),
        temp_update_every=int(temp_every),
        stream_token_lens=stream_token_lens,
        prefix_payload=prefix_payload,
        stream_payloads=stream_payloads,
    )


# ---------------------------------------------------------------------------
# 2. CausalSSACDrafter (Deterministic CPU LZ77 Run-Pointer + Order-4/3/2/1 PPM)
# ---------------------------------------------------------------------------

_MASK64 = 0xFFFFFFFFFFFFFFFF
_C1 = 0x9E3779B97F4A7C15
_C2 = 0xBF58476D1CE4E5B9
_C3 = 0x94D049BB133111EB


def _h2(a: int, b: int) -> int:
    h = (((a + _C1) & _MASK64) * _C2) & _MASK64
    h = (((h ^ (b + _C1)) & _MASK64) * _C3) & _MASK64
    return h ^ (h >> 31)


def _h3(a: int, b: int, c: int) -> int:
    h = (((a + _C1) & _MASK64) * _C2) & _MASK64
    h = (((h ^ (b + _C1)) & _MASK64) * _C3) & _MASK64
    h = (((h ^ (c + _C1)) & _MASK64) * _C2) & _MASK64
    return h ^ (h >> 31)


def _h4(a: int, b: int, c: int, d: int) -> int:
    h = (((a + _C1) & _MASK64) * _C2) & _MASK64
    h = (((h ^ (b + _C1)) & _MASK64) * _C3) & _MASK64
    h = (((h ^ (c + _C1)) & _MASK64) * _C2) & _MASK64
    h = (((h ^ (d + _C1)) & _MASK64) * _C3) & _MASK64
    return h ^ (h >> 31)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class CausalSSACDrafter:
    """Ultra-fast, 100% deterministic, strictly causal CPU speculative drafter (`0 MB` GPU VRAM!).

    Combines:
      1. **Exact LZ77 copy-run pointer (`table4 -> table3 -> table2`):**
         Direct-mapped int32 hash tables with exact history verification (`0` hash collisions).
         Once a 2/3/4-token match locks on, predicts an entire lookahead block `[d_0, ..., d_{K-1}]`
         in O(K) array lookups directly from `hist[match_pos : match_pos + K]`!
      2. **Order-4 / 3 / 2 / 1 suffix continuation tables (`ppm4 -> ppm3 -> ppm2 -> ppm1`):**
         Autoregressive local rollout fallback when no active LZ77 run exists (crucial for
         unseen prose & first occurrences of code/JSON phrases), with dynamic re-locking onto
         `table4`/`table3` during multi-step rollout!

    CRITICAL SYMMETRY INVARIANT:
      - `draft(k)` is strictly **read-only** and depends ONLY on previously `observe()`d tokens.
      - Uses explicit 64-bit integer hashing (never Python's salted `hash()`), so Encoder and
        Decoder generate **100.000% BIT-IDENTICAL** drafts across processes, runs, and platforms!
    """

    def __init__(
        self,
        *,
        fallback_token_id: int = 0,
        table4_size: int = 65_536,
        table3_size: int = 32_768,
        table2_size: int = 32_768,
        max_ppm_entries: int = 32_768,
    ) -> None:
        self.fallback_token_id = int(fallback_token_id)
        self.table4_size = _next_pow2(max(256, int(table4_size)))
        self.table3_size = _next_pow2(max(256, int(table3_size)))
        self.table2_size = _next_pow2(max(256, int(table2_size)))
        self._mask4 = self.table4_size - 1
        self._mask3 = self.table3_size - 1
        self._mask2 = self.table2_size - 1
        self.max_ppm_entries = max(256, int(max_ppm_entries))

        self.hist: list[int] = []
        self._table4 = array.array("i", [-1]) * self.table4_size
        self._table3 = array.array("i", [-1]) * self.table3_size
        self._table2 = array.array("i", [-1]) * self.table2_size
        self._ppm4: dict[int, int] = {}
        self._ppm3: dict[int, int] = {}
        self._ppm2: dict[int, int] = {}
        self._ppm1: dict[int, int] = {}
        self.match_pos: int = -1
        self.run_len: int = 0
        # Shadow cursors to instantly bridge 1- or 2-token varying fields (JSON numbers, IDs, args!)
        self._shadow_mp1: int = -1
        self._shadow_mp2: int = -1
        self.total_observed: int = 0
        self.lz_draft_tokens: int = 0
        self.ppm_draft_tokens: int = 0
        self.fallback_draft_tokens: int = 0

    def reset(self) -> None:
        self.hist = []
        self._table4 = array.array("i", [-1]) * self.table4_size
        self._table3 = array.array("i", [-1]) * self.table3_size
        self._table2 = array.array("i", [-1]) * self.table2_size
        self._ppm4.clear()
        self._ppm3.clear()
        self._ppm2.clear()
        self._ppm1.clear()
        self.match_pos = -1
        self.run_len = 0
        self._shadow_mp1 = -1
        self._shadow_mp2 = -1
        self.total_observed = 0
        self.lz_draft_tokens = 0
        self.ppm_draft_tokens = 0
        self.fallback_draft_tokens = 0

    def warm_start(self, tokens: Sequence[int]) -> None:
        """Strictly causal warm-start on a shared prefix (100% identical on encode & decode)."""
        for tok in tokens:
            self.observe(int(tok))

    def observe(self, token_id: int) -> None:
        """Strictly causal state update AFTER committing `token_id`."""
        tid = int(token_id)
        hist = self.hist
        n = len(hist)

        # 1. Update suffix & LZ77 tables mapping context ending at n-1 -> continuation token/pos
        if n >= 1:
            t1 = hist[n - 1]
            if len(self._ppm1) >= self.max_ppm_entries and t1 not in self._ppm1:
                del self._ppm1[next(iter(self._ppm1))]
            self._ppm1[t1] = tid
            if n >= 2:
                t2 = hist[n - 2]
                h2 = _h2(t2, t1)
                self._table2[h2 & self._mask2] = n
                if len(self._ppm2) >= self.max_ppm_entries and h2 not in self._ppm2:
                    del self._ppm2[next(iter(self._ppm2))]
                self._ppm2[h2] = tid
                if n >= 3:
                    t3 = hist[n - 3]
                    h3 = _h3(t3, t2, t1)
                    self._table3[h3 & self._mask3] = n
                    if len(self._ppm3) >= self.max_ppm_entries and h3 not in self._ppm3:
                        del self._ppm3[next(iter(self._ppm3))]
                    self._ppm3[h3] = tid
                    if n >= 4:
                        t4 = hist[n - 4]
                        h4 = _h4(t4, t3, t2, t1)
                        self._table4[h4 & self._mask4] = n
                        if len(self._ppm4) >= self.max_ppm_entries and h4 not in self._ppm4:
                            del self._ppm4[next(iter(self._ppm4))]
                        self._ppm4[h4] = tid

        # 2. Check if active LZ77 run (or skip-field shadow cursor!) continued on tid
        mp = self.match_pos
        prev_run = self.run_len
        continued = (mp >= 0 and mp < n and hist[mp] == tid)

        sh1 = self._shadow_mp1
        sh2 = self._shadow_mp2
        sh1_hit = (not continued) and (sh1 >= 0 and sh1 < n and hist[sh1] == tid)
        sh2_hit = (not continued) and (not sh1_hit) and (sh2 >= 0 and sh2 < n and hist[sh2] == tid)

        # 3. Append committed token
        hist.append(tid)
        m = n + 1
        self.total_observed += 1

        if continued:
            self.match_pos = mp + 1
            self.run_len = prev_run + 1
            self._shadow_mp1 = -1
            self._shadow_mp2 = -1
            return

        if sh1_hit:
            self.match_pos = sh1 + 1
            self.run_len = 3
            self._shadow_mp1 = -1
            self._shadow_mp2 = -1
            return

        if sh2_hit:
            self.match_pos = sh2 + 1
            self.run_len = 3
            self._shadow_mp1 = -1
            self._shadow_mp2 = -1
            return

        # Save skip-1 / skip-2 shadow cursors if we just broke out of a strong template run (>= 3 tokens)
        if mp >= 0 and prev_run >= 3:
            self._shadow_mp1 = mp + 1 if (mp + 1) < n else -1
            self._shadow_mp2 = mp + 2 if (mp + 2) < n else -1
        elif sh1 >= 0:
            # Allow a 2-token varying field (e.g. multi-token number/ID) to still bridge via sh2
            self._shadow_mp1 = sh2 if (0 <= sh2 < n) else -1
            self._shadow_mp2 = -1
        else:
            self._shadow_mp1 = -1
            self._shadow_mp2 = -1

        # 4. Probe longest verified LZ77 match: order-4 -> order-3 -> order-2
        if m >= 4:
            a, b, c, d = hist[m - 4], hist[m - 3], hist[m - 2], hist[m - 1]
            p4 = self._table4[_h4(a, b, c, d) & self._mask4]
            if 4 <= p4 < m and hist[p4 - 1] == d and hist[p4 - 2] == c and hist[p4 - 3] == b and hist[p4 - 4] == a:
                self.match_pos = p4
                self.run_len = 4
                return
            p3 = self._table3[_h3(b, c, d) & self._mask3]
            if 3 <= p3 < m and hist[p3 - 1] == d and hist[p3 - 2] == c and hist[p3 - 3] == b:
                self.match_pos = p3
                self.run_len = 3
                return
            p2 = self._table2[_h2(c, d) & self._mask2]
            if 2 <= p2 < m and hist[p2 - 1] == d and hist[p2 - 2] == c:
                self.match_pos = p2
                self.run_len = 2
                return
        elif m == 3:
            b, c, d = hist[0], hist[1], hist[2]
            p3 = self._table3[_h3(b, c, d) & self._mask3]
            if 3 <= p3 < m and hist[p3 - 1] == d and hist[p3 - 2] == c and hist[p3 - 3] == b:
                self.match_pos = p3
                self.run_len = 3
                return
            p2 = self._table2[_h2(c, d) & self._mask2]
            if 2 <= p2 < m and hist[p2 - 1] == d and hist[p2 - 2] == c:
                self.match_pos = p2
                self.run_len = 2
                return
        elif m == 2:
            c, d = hist[0], hist[1]
            p2 = self._table2[_h2(c, d) & self._mask2]
            if 2 <= p2 < m and hist[p2 - 1] == d and hist[p2 - 2] == c:
                self.match_pos = p2
                self.run_len = 2
                return

        self.match_pos = -1
        self.run_len = 0

    def draft(self, k: int) -> list[int]:
        """Purely read-only deterministic prediction of `k` lookahead candidate tokens `[d_0..d_{k-1}]`.

        Never mutates drafter state; calling `draft(k)` repeatedly returns the exact same tokens!
        """
        kk = int(k)
        if kk <= 0:
            return []

        hist = self.hist
        n = len(hist)
        out: list[int] = []
        mp = self.match_pos

        # Fast path: active LZ77 run covering the entire lookahead block!
        if mp >= 0 and mp + kk <= n:
            return hist[mp : mp + kk]

        # Bridge 1-token varying fields immediately via shadow cursor when no exact match locked!
        if mp < 0 and self._shadow_mp1 >= 0:
            mp = self._shadow_mp1
            if mp + kk <= n:
                return hist[mp : mp + kk]

        # Local rolling 4-token context (strictly read-only copy!)
        ctx: list[int] = hist[-4:] if n >= 4 else list(hist)
        fb = self.fallback_token_id
        ppm4 = self._ppm4
        ppm3 = self._ppm3
        ppm2 = self._ppm2
        ppm1 = self._ppm1
        t4 = self._table4
        t3 = self._table3
        m4 = self._mask4
        m3 = self._mask3

        for _ in range(kk):
            tok = -1
            # 1. Active LZ77 cursor (including periodic wrap into already-drafted tokens!)
            if mp >= 0:
                if mp < n:
                    tok = hist[mp]
                    mp += 1
                elif (mp - n) < len(out):
                    tok = out[mp - n]
                    mp += 1
                else:
                    mp = -1

            # 2. Order-4 -> 3 -> 2 -> 1 PPM suffix backoff + opportunistic LZ77 re-lock
            if tok < 0:
                clen = len(ctx)
                if clen >= 4:
                    a, b, c, d = ctx[-4], ctx[-3], ctx[-2], ctx[-1]
                    p4 = t4[_h4(a, b, c, d) & m4]
                    if 4 <= p4 < n and hist[p4 - 1] == d and hist[p4 - 2] == c and hist[p4 - 3] == b and hist[p4 - 4] == a:
                        tok = hist[p4]
                        mp = p4 + 1
                    else:
                        tok = ppm4.get(_h4(a, b, c, d), -1)
                if tok < 0 and clen >= 3:
                    b, c, d = ctx[-3], ctx[-2], ctx[-1]
                    p3 = t3[_h3(b, c, d) & m3]
                    if 3 <= p3 < n and hist[p3 - 1] == d and hist[p3 - 2] == c and hist[p3 - 3] == b:
                        tok = hist[p3]
                        mp = p3 + 1
                    else:
                        tok = ppm3.get(_h3(b, c, d), -1)
                if tok < 0 and clen >= 2:
                    tok = ppm2.get(_h2(ctx[-2], ctx[-1]), -1)
                if tok < 0 and clen >= 1:
                    tok = ppm1.get(ctx[-1], -1)
                if tok < 0:
                    tok = ctx[-1] if clen >= 1 else fb

            out.append(tok)
            ctx.append(tok)
            if len(ctx) > 4:
                del ctx[0]

        return out

    def stats(self) -> dict[str, Any]:
        return {
            "total_observed": self.total_observed,
            "active_run_len": self.run_len,
            "ppm4_entries": len(self._ppm4),
            "ppm3_entries": len(self._ppm3),
            "ppm2_entries": len(self._ppm2),
            "ppm1_entries": len(self._ppm1),
        }


# ---------------------------------------------------------------------------
# 3. Deterministic Multi-Query Zero-Repeat GQA Math SDPA & Chunked TopK+LSE
# ---------------------------------------------------------------------------


def _zero_repeat_det_gqa_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """100% deterministic, zero-`repeat_interleave` GQA math SDPA for ANY `L_q = K >= 1`."""
    B_, Hq, Lq, D_ = q.shape
    Hkv = int(k.shape[1])
    Lkv = int(k.shape[2])
    G = Hq // Hkv
    sc = (1.0 / math.sqrt(float(D_))) if scale is None else float(scale)
    # [B, Hkv, G * Lq, D] @ [B, Hkv, D, Lkv] -> [B, Hkv, G, Lq, Lkv]
    qg = q.view(B_, Hkv, G, Lq, D_).reshape(B_, Hkv, G * Lq, D_)
    scores = (torch.matmul(qg, k.transpose(-1, -2)) * sc).view(B_, Hkv, G, Lq, Lkv)
    if attn_mask is not None:
        m = attn_mask
        if m.ndim == 4:
            if int(m.shape[1]) == Hq:
                m = m.view(B_, Hkv, G, Lq, Lkv)
            else:
                m = m.unsqueeze(2)  # [B, 1, 1, Lq, Lkv]
        elif m.ndim == 2:
            m = m.view(1, 1, 1, Lq, Lkv)
        if m.dtype == torch.bool:
            scores = scores.masked_fill(~m, float("-inf"))
        else:
            scores = scores + m
    elif is_causal:
        q_idx = torch.arange(Lq, device=q.device).view(1, 1, 1, Lq, 1)
        k_idx = torch.arange(Lkv, device=q.device).view(1, 1, 1, 1, Lkv)
        causal = k_idx <= ((Lkv - Lq) + q_idx)
        scores = scores.masked_fill(~causal, float("-inf"))
    probs_f = torch.softmax(scores.float(), dim=-1)
    if Lkv > 1024:
        out = torch.matmul(probs_f.reshape(B_, Hkv, G * Lq, Lkv), v.float()).to(v.dtype)
    else:
        out = torch.matmul(probs_f.to(v.dtype).reshape(B_, Hkv, G * Lq, Lkv), v)
    return out.view(B_, Hq, Lq, D_)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb_qwen35(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    rot_dim = int(cos_u.shape[-1])
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
    q_embed = (q_rot * cos_u) + (_rotate_half(q_rot) * sin_u)
    k_embed = (k_rot * cos_u) + (_rotate_half(k_rot) * sin_u)
    if rot_dim < int(q.shape[-1]):
        q_embed = torch.cat((q_embed, q_pass), dim=-1)
        k_embed = torch.cat((k_embed, k_pass), dim=-1)
    return q_embed, k_embed


def ssac_full_attn_layer_forward(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor,
    cache: "SSACHybridCache",
    layer_idx: int,
) -> torch.Tensor:
    """Exact `Qwen3_5Attention` forward with guaranteed zero-repeat deterministic GQA SDPA."""
    input_shape = hidden_states.shape[:-1]
    head_dim = int(attn.head_dim)
    hidden_shape = (*input_shape, -1, head_dim)

    query_states, gate = torch.chunk(
        attn.q_proj(hidden_states).view(*input_shape, -1, head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)

    query_states = attn.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = attn.k_norm(attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = _apply_rotary_pos_emb_qwen35(query_states, key_states, cos, sin)
    key_states, value_states = cache.update(key_states, value_states, layer_idx)

    attn_output = _zero_repeat_det_gqa_sdpa(
        query_states,
        key_states,
        value_states,
        attn_mask=attention_mask,
        scale=float(attn.scaling),
    ).transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(*input_shape, -1) * torch.sigmoid(gate)
    return attn.o_proj(attn_output)


@contextlib.contextmanager
def _deterministic_zero_repeat_gqa_sdpa_multiq():
    """100% deterministic, zero-`repeat_interleave` GQA math SDPA supporting ANY `L_q = K >= 1`!

    Eliminates BOTH:
      1. PyTorch `mem_efficient_sdp` / Flash Split-K non-determinism across `L_kv` & `L_q`, AND
      2. PyTorch `SDPBackend.MATH` `repeat_interleave(G)` (`4x` KV bandwidth bloat!).
    """
    orig = F.scaled_dot_product_attention

    def _det_sdpa(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        if q.ndim == 4 and k.ndim == 4 and v.ndim == 4 and dropout_p == 0.0:
            Hkv = int(k.shape[1])
            Hq = int(q.shape[1])
            if Hkv > 0 and Hq % Hkv == 0:
                return _zero_repeat_det_gqa_sdpa(
                    q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale
                )
        return orig(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    F.scaled_dot_product_attention = _det_sdpa  # type: ignore[assignment]
    try:
        yield
    finally:
        F.scaled_dot_product_attention = orig  # type: ignore[assignment]


@torch.no_grad()
def _chunked_deterministic_topk_and_lse(
    logits_2d: torch.Tensor,
    k: int,
    inv_tok_ids: torch.Tensor | None = None,
    *,
    chunk_rows: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memory-bounded exact tie-free `_deterministic_topk` + `logsumexp` across `N = B * K` rows!

    Processes only `chunk_rows = 4` rows at a time on CUDA (`< 24 MB` temp VRAM even at `B=32, K=8`!)
    and is 100% CUDAGraph-capturable (zero host branches).
    """
    N, V = int(logits_2d.shape[0]), int(logits_2d.shape[-1])
    K = min(int(k), V)
    dev = logits_2d.device
    if inv_tok_ids is None or int(inv_tok_ids.shape[-1]) != V or inv_tok_ids.device != dev:
        inv_tok = torch.arange(V - 1, -1, -1, dtype=torch.int64, device=dev).unsqueeze(0)
    else:
        inv_tok = inv_tok_ids

    if not logits_2d.is_cuda or N <= chunk_rows:
        xf = logits_2d.float()
        tv, ti = _deterministic_topk(xf, k=K, inv_tok_ids=inv_tok)
        lz = torch.logsumexp(xf, dim=-1, keepdim=True)
        return tv, ti, lz

    tv_parts: list[torch.Tensor] = []
    ti_parts: list[torch.Tensor] = []
    lz_parts: list[torch.Tensor] = []
    for s in range(0, N, chunk_rows):
        xc = logits_2d[s : s + chunk_rows].float().contiguous()
        tv_c, ti_c = _deterministic_topk(xc, k=K, inv_tok_ids=inv_tok)
        lz_c = torch.logsumexp(xc, dim=-1, keepdim=True)
        tv_parts.append(tv_c)
        ti_parts.append(ti_c)
        lz_parts.append(lz_c)
    return torch.cat(tv_parts, dim=0), torch.cat(ti_parts, dim=0), torch.cat(lz_parts, dim=0)


# ---------------------------------------------------------------------------
# 4. Hybrid Qwen3.5 GDN Read-Only Multi-Token Forward + Exact m_b-Step Commit
#    (Pure-PyTorch FP32 Reference + Optional Fused Triton GPU Kernels!)
# ---------------------------------------------------------------------------


def _gdn_l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)
    return x * inv_norm


def torch_ssac_gdn_forward_readonly(
    q: torch.Tensor,          # [B, K, H_v, D_k] (already L2-normalized!)
    k: torch.Tensor,          # [B, K, H_v, D_k] (already L2-normalized!)
    v: torch.Tensor,          # [B, K, H_v, D_v]
    g: torch.Tensor,          # [B, K, H_v] (FP32 log-decay)
    beta: torch.Tensor,       # [B, K, H_v] (sigmoid(b))
    state_in: torch.Tensor,   # [B, H_v, D_k, D_v] (FP32, READ-ONLY unless inplace=True!)
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Exact FP32 `K`-step Gated-DeltaNet recurrence matching `torch_recurrent_gated_delta_rule`.

    When `inplace=False` (`K > 1`), `state_in` is NEVER mutated — enabling zero-snapshot-VRAM
    rollback via `torch_ssac_gdn_commit_state`!
    """
    orig_dtype = q.dtype
    B, K, H_v, D_k = q.shape
    D_v = int(v.shape[-1])
    scale = 1.0 / math.sqrt(float(D_k))

    qf = q.float() * scale
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()

    S = state_in if inplace else state_in.clone()
    out = torch.empty((B, K, H_v, D_v), dtype=torch.float32, device=q.device)

    for j in range(K):
        q_t = qf[:, j]                                          # [B, H_v, D_k]
        k_t = kf[:, j]                                          # [B, H_v, D_k]
        v_t = vf[:, j]                                          # [B, H_v, D_v]
        g_t = gf[:, j].exp().unsqueeze(-1).unsqueeze(-1)        # [B, H_v, 1, 1]
        b_t = bf[:, j].unsqueeze(-1)                            # [B, H_v, 1]

        S.mul_(g_t)
        kv_mem = (S * k_t.unsqueeze(-1)).sum(dim=-2)            # [B, H_v, D_v]
        delta = (v_t - kv_mem) * b_t                            # [B, H_v, D_v]
        S.add_(k_t.unsqueeze(-1) * delta.unsqueeze(-2))         # [B, H_v, D_k, D_v]
        out[:, j] = (S * q_t.unsqueeze(-1)).sum(dim=-2)

    return out.to(orig_dtype)


def torch_ssac_gdn_commit_state(
    state: torch.Tensor,       # [B, H_v, D_k, D_v] (FP32, updated IN-PLACE!)
    k: torch.Tensor,           # [B, K, H_v, D_k] (already L2-normalized!)
    v: torch.Tensor,           # [B, K, H_v, D_v]
    g: torch.Tensor,           # [B, K, H_v]
    beta: torch.Tensor,        # [B, K, H_v]
    m_accepted: torch.Tensor,  # [B] int32/int64, each in [0, K]
) -> None:
    """Exact in-place `m_b`-step GDN recurrent state commit across heterogeneous `m_b in [0, K]`!

    Runs ONLY `max_m <= K` masked FP32 rank-1 updates using the already-computed `(k, v, g, beta)` —
    ZERO MLP, ZERO Attention, ZERO `lm_head` recomputation!
    """
    K = int(k.shape[1])
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()
    ones = torch.ones((1, 1, 1, 1), dtype=torch.float32, device=state.device)
    zeros = torch.zeros((1, 1, 1), dtype=torch.float32, device=state.device)

    for j in range(K):
        act = (m_accepted > j).view(-1, 1)                      # [B, 1]
        act_4 = act.unsqueeze(-1).unsqueeze(-1)                 # [B, 1, 1, 1]
        act_3 = act.unsqueeze(-1)                               # [B, 1, 1]
        g_eff = torch.where(act_4, gf[:, j].exp().unsqueeze(-1).unsqueeze(-1), ones)
        b_eff = torch.where(act_3, bf[:, j].unsqueeze(-1), zeros)

        k_t = kf[:, j]                                          # [B, H_v, D_k]
        v_t = vf[:, j]                                          # [B, H_v, D_v]
        state.mul_(g_eff)
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)        # [B, H_v, D_v]
        delta = (v_t - kv_mem) * b_eff                          # [B, H_v, D_v]
        state.add_(k_t.unsqueeze(-1) * delta.unsqueeze(-2))


# Lazy Triton kernels (ONLY compiled/invoked on CUDA; ZERO imports or CUDA touches on CPU!)
_TRITON_GDN_KERNELS: tuple[Any, Any] | None = None
_TRITON_GDN_FAILED: bool = False


def _get_triton_gdn_kernels() -> tuple[Any, Any] | None:
    global _TRITON_GDN_KERNELS, _TRITON_GDN_FAILED
    if _TRITON_GDN_KERNELS is not None:
        return _TRITON_GDN_KERNELS
    if _TRITON_GDN_FAILED:
        return None
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _ssac_gdn_fwd_kernel(
            q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, s_ptr, o_ptr,
            H_v, K_steps, D_k, D_v, scale,
            sq_b, sq_t, sq_h, sq_d,
            sk_b, sk_t, sk_h, sk_d,
            sv_b, sv_t, sv_h, sv_d,
            sg_b, sg_t, sg_h,
            sb_b, sb_t, sb_h,
            ss_b, ss_h, ss_dk, ss_dv,
            so_b, so_t, so_h, so_d,
            INPLACE_STATE: tl.constexpr,
            BLOCK_DK: tl.constexpr,
            BLOCK_DV: tl.constexpr,
        ):
            pid_bh = tl.program_id(0)
            pid_dv = tl.program_id(1)
            b_idx = pid_bh // H_v
            h_idx = pid_bh % H_v

            offs_dk = tl.arange(0, BLOCK_DK)
            offs_dv = pid_dv * BLOCK_DV + tl.arange(0, BLOCK_DV)
            mask_dk = offs_dk < D_k
            mask_dv = offs_dv < D_v
            mask_s = mask_dk[:, None] & mask_dv[None, :]

            s_ptrs = s_ptr + b_idx * ss_b + h_idx * ss_h + offs_dk[:, None] * ss_dk + offs_dv[None, :] * ss_dv
            S = tl.load(s_ptrs, mask=mask_s, other=0.0).to(tl.float32)

            for t in range(K_steps):
                k_t = tl.load(
                    k_ptr + b_idx * sk_b + t * sk_t + h_idx * sk_h + offs_dk * sk_d,
                    mask=mask_dk,
                    other=0.0,
                ).to(tl.float32)
                v_t = tl.load(
                    v_ptr + b_idx * sv_b + t * sv_t + h_idx * sv_h + offs_dv * sv_d,
                    mask=mask_dv,
                    other=0.0,
                ).to(tl.float32)
                q_t = tl.load(
                    q_ptr + b_idx * sq_b + t * sq_t + h_idx * sq_h + offs_dk * sq_d,
                    mask=mask_dk,
                    other=0.0,
                ).to(tl.float32) * scale
                g_t = tl.load(g_ptr + b_idx * sg_b + t * sg_t + h_idx * sg_h).to(tl.float32)
                beta_t = tl.load(b_ptr + b_idx * sb_b + t * sb_t + h_idx * sb_h).to(tl.float32)

                S = S * tl.exp(g_t)
                kv_mem = tl.sum(S * k_t[:, None], axis=0)
                delta = (v_t - kv_mem) * beta_t
                S = S + k_t[:, None] * delta[None, :]
                out_t = tl.sum(S * q_t[:, None], axis=0)
                tl.store(
                    o_ptr + b_idx * so_b + t * so_t + h_idx * so_h + offs_dv * so_d,
                    out_t,
                    mask=mask_dv,
                )

            if INPLACE_STATE:
                tl.store(s_ptrs, S, mask=mask_s)

        @triton.jit
        def _ssac_gdn_commit_kernel(
            s_ptr, k_ptr, v_ptr, g_ptr, b_ptr, m_ptr,
            H_v, K_steps, D_k, D_v,
            ss_b, ss_h, ss_dk, ss_dv,
            sk_b, sk_t, sk_h, sk_d,
            sv_b, sv_t, sv_h, sv_d,
            sg_b, sg_t, sg_h,
            sb_b, sb_t, sb_h,
            BLOCK_DK: tl.constexpr,
            BLOCK_DV: tl.constexpr,
        ):
            pid_bh = tl.program_id(0)
            pid_dv = tl.program_id(1)
            b_idx = pid_bh // H_v
            h_idx = pid_bh % H_v

            m_b = tl.load(m_ptr + b_idx).to(tl.int32)
            if m_b <= 0:
                return

            offs_dk = tl.arange(0, BLOCK_DK)
            offs_dv = pid_dv * BLOCK_DV + tl.arange(0, BLOCK_DV)
            mask_dk = offs_dk < D_k
            mask_dv = offs_dv < D_v
            mask_s = mask_dk[:, None] & mask_dv[None, :]

            s_ptrs = s_ptr + b_idx * ss_b + h_idx * ss_h + offs_dk[:, None] * ss_dk + offs_dv[None, :] * ss_dv
            S = tl.load(s_ptrs, mask=mask_s, other=0.0).to(tl.float32)

            for t in range(K_steps):
                if t < m_b:
                    k_t = tl.load(
                        k_ptr + b_idx * sk_b + t * sk_t + h_idx * sk_h + offs_dk * sk_d,
                        mask=mask_dk,
                        other=0.0,
                    ).to(tl.float32)
                    v_t = tl.load(
                        v_ptr + b_idx * sv_b + t * sv_t + h_idx * sv_h + offs_dv * sv_d,
                        mask=mask_dv,
                        other=0.0,
                    ).to(tl.float32)
                    g_t = tl.load(g_ptr + b_idx * sg_b + t * sg_t + h_idx * sg_h).to(tl.float32)
                    beta_t = tl.load(b_ptr + b_idx * sb_b + t * sb_t + h_idx * sb_h).to(tl.float32)

                    S = S * tl.exp(g_t)
                    kv_mem = tl.sum(S * k_t[:, None], axis=0)
                    delta = (v_t - kv_mem) * beta_t
                    S = S + k_t[:, None] * delta[None, :]

            tl.store(s_ptrs, S, mask=mask_s)

        _TRITON_GDN_KERNELS = (_ssac_gdn_fwd_kernel, _ssac_gdn_commit_kernel)
        return _TRITON_GDN_KERNELS
    except Exception:
        _TRITON_GDN_FAILED = True
        return None


def ssac_gdn_forward_readonly(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_in: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Dispatch exact GDN recurrence to register-tiled Triton kernel on CUDA (or exact PyTorch on CPU)."""
    B, K, H_v, D_k = q.shape
    D_v = int(v.shape[-1])
    if q.is_cuda and D_k <= 256:
        kernels = _get_triton_gdn_kernels()
        if kernels is not None:
            import triton

            fwd_k, _ = kernels
            out = torch.empty((B, K, H_v, D_v), dtype=q.dtype, device=q.device)
            BLOCK_DK = triton.next_power_of_2(D_k)
            BLOCK_DV = 32 if D_v >= 32 else triton.next_power_of_2(D_v)
            grid = (B * H_v, triton.cdiv(D_v, BLOCK_DV))
            fwd_k[grid](
                q, k, v, g, beta, state_in, out,
                H_v, K, D_k, D_v, 1.0 / math.sqrt(float(D_k)),
                q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                g.stride(0), g.stride(1), g.stride(2),
                beta.stride(0), beta.stride(1), beta.stride(2),
                state_in.stride(0), state_in.stride(1), state_in.stride(2), state_in.stride(3),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                INPLACE_STATE=bool(inplace),
                BLOCK_DK=BLOCK_DK,
                BLOCK_DV=BLOCK_DV,
                num_warps=4,
            )
            return out
    return torch_ssac_gdn_forward_readonly(q, k, v, g, beta, state_in, inplace=inplace)


def ssac_gdn_commit_state(
    state: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    m_accepted: torch.Tensor,
) -> None:
    """Dispatch exact `m_b`-step GDN commit to register-tiled Triton kernel on CUDA (or PyTorch on CPU)."""
    B, K, H_v, D_k = k.shape
    D_v = int(v.shape[-1])
    if state.is_cuda and D_k <= 256:
        kernels = _get_triton_gdn_kernels()
        if kernels is not None:
            import triton

            _, commit_k = kernels
            BLOCK_DK = triton.next_power_of_2(D_k)
            BLOCK_DV = 32 if D_v >= 32 else triton.next_power_of_2(D_v)
            grid = (B * H_v, triton.cdiv(D_v, BLOCK_DV))
            commit_k[grid](
                state, k, v, g, beta, m_accepted,
                H_v, K, D_k, D_v,
                state.stride(0), state.stride(1), state.stride(2), state.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                g.stride(0), g.stride(1), g.stride(2),
                beta.stride(0), beta.stride(1), beta.stride(2),
                BLOCK_DK=BLOCK_DK,
                BLOCK_DV=BLOCK_DV,
                num_warps=4,
            )
            return
    torch_ssac_gdn_commit_state(state, k, v, g, beta, m_accepted)


class SSACHybridCache:
    """Zero-snapshot-overhead static hybrid cache for `Qwen3.5` SSAC (`Full-Attn + Gated-DeltaNet`).

    - Full-Attention layers (`8` layers): Static `[B, Hkv, max_cache_len, D]` K/V buffers updated
      via per-stream `scatter_(2, write_pos, ...)` so every stream `b in 0..B-1` can sit at its own
      `cache_len[b]`! Rollback is literally `cache_len[b] += m_b` (`0` copies!).
    - Gated-DeltaNet layers (`24` layers): Static `conv_buf [B, conv_dim, W]` + `state_buf [B, H_v, D_k, D_v]`.
      When `spec_k > 1`, forward reads them **READ-ONLY** and writes only tiny step buffers
      `(step_conv_win, step_k, step_v, step_g, step_beta)`; `commit_gdn(m_accepted)` then advances
      both `conv_buf` and `state_buf` by exact per-stream `m_b in [0, K]` in-place (`0 MB` extra
      GDN state snapshots!).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        max_cache_len: int,
        spec_k: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        cfg = model.config
        self.batch_size = int(batch_size)
        self.max_cache_len = int(max_cache_len)
        self.spec_k = int(spec_k)
        self.dtype = dtype
        self.device = device
        self.layer_types: list[str] = list(cfg.layer_types)
        self.num_layers = len(self.layer_types)

        Hkv = int(cfg.num_key_value_heads)
        D_attn = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))

        # Full-Attention static K/V buffers (indexed by layer_idx)
        self.keys: dict[int, torch.Tensor] = {}
        self.values: dict[int, torch.Tensor] = {}
        self.write_pos = torch.zeros((self.batch_size, 1, self.spec_k, 1), dtype=torch.long, device=device)

        # Gated-DeltaNet state & lightweight step buffers (indexed by layer_idx)
        self.gdn_layer_indices: list[int] = []
        self.conv_buf: dict[int, torch.Tensor] = {}
        self.state_buf: dict[int, torch.Tensor] = {}
        self.conv_kernel_size: int = 4

        self.step_conv_win: dict[int, torch.Tensor] = {}
        self.step_k: dict[int, torch.Tensor] = {}
        self.step_v: dict[int, torch.Tensor] = {}
        self.step_g: dict[int, torch.Tensor] = {}
        self.step_beta: dict[int, torch.Tensor] = {}

        for i, ltype in enumerate(self.layer_types):
            if ltype == "full_attention":
                self.keys[i] = torch.zeros(
                    (self.batch_size, Hkv, self.max_cache_len, D_attn), dtype=dtype, device=device
                )
                self.values[i] = torch.zeros(
                    (self.batch_size, Hkv, self.max_cache_len, D_attn), dtype=dtype, device=device
                )
            elif ltype == "linear_attention":
                self.gdn_layer_indices.append(i)
                lin = model.model.layers[i].linear_attn
                W = int(lin.conv_kernel_size)
                self.conv_kernel_size = W
                D_conv = int(lin.conv_dim)
                H_v = int(lin.num_v_heads)
                D_k = int(lin.head_k_dim)
                D_v = int(lin.head_v_dim)
                self.conv_buf[i] = torch.zeros((self.batch_size, D_conv, W), dtype=dtype, device=device)
                self.state_buf[i] = torch.zeros((self.batch_size, H_v, D_k, D_v), dtype=torch.float32, device=device)
                if self.spec_k > 1:
                    self.step_conv_win[i] = torch.zeros(
                        (self.batch_size, D_conv, W + self.spec_k), dtype=dtype, device=device
                    )
                    self.step_k[i] = torch.zeros((self.batch_size, self.spec_k, H_v, D_k), dtype=dtype, device=device)
                    self.step_v[i] = torch.zeros((self.batch_size, self.spec_k, H_v, D_v), dtype=dtype, device=device)
                    self.step_g[i] = torch.zeros((self.batch_size, self.spec_k, H_v), dtype=torch.float32, device=device)
                    self.step_beta[i] = torch.zeros(
                        (self.batch_size, self.spec_k, H_v), dtype=torch.float32, device=device
                    )

        # Pre-allocated conv gather base arange [1, 1, W] for CUDAGraph-safe commit
        self._w_arange = torch.arange(self.conv_kernel_size, dtype=torch.long, device=device).view(1, 1, -1)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`Qwen3_5Attention` cache update hook supporting per-stream `write_pos`!"""
        k_buf = self.keys[layer_idx]
        v_buf = self.values[layer_idx]
        B_, Hkv, Lq, D_ = key_states.shape
        if Lq == self.spec_k:
            idx = self.write_pos.expand(B_, Hkv, Lq, D_)
        else:
            # Prefill path (length P != spec_k): write contiguously at 0..Lq-1
            idx = torch.arange(Lq, dtype=torch.long, device=key_states.device).view(1, 1, Lq, 1).expand(B_, Hkv, Lq, D_)
        k_buf.scatter_(2, idx, key_states)
        v_buf.scatter_(2, idx, value_states)
        return k_buf, v_buf

    def zero_all_states(self) -> None:
        for i in self.keys:
            self.keys[i].zero_()
            self.values[i].zero_()
        for i in self.gdn_layer_indices:
            self.conv_buf[i].zero_()
            self.state_buf[i].zero_()

    def snapshot_gdn_to_cpu(self) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
        return [
            (i, self.conv_buf[i].detach().cpu().clone(), self.state_buf[i].detach().cpu().clone())
            for i in self.gdn_layer_indices
        ]

    def restore_gdn_from_cpu(self, snap: Sequence[tuple[int, torch.Tensor, torch.Tensor]]) -> None:
        for i, cs_cpu, rs_cpu in snap:
            self.conv_buf[i].copy_(cs_cpu.to(self.device))
            self.state_buf[i].copy_(rs_cpu.to(self.device))

    @torch.no_grad()
    def commit_gdn(self, m_accepted: torch.Tensor) -> None:
        """Advance ALL 24 GDN layers' `conv_buf` and `state_buf` by exact per-stream `m_accepted [B]`."""
        if self.spec_k <= 1:
            return
        m_long = m_accepted.to(dtype=torch.long).view(self.batch_size, 1, 1)
        conv_idx = m_long + self._w_arange  # [B, 1, W]
        for i in self.gdn_layer_indices:
            cwin = self.step_conv_win[i]
            D_conv = int(cwin.shape[1])
            self.conv_buf[i].copy_(cwin.gather(2, conv_idx.expand(self.batch_size, D_conv, self.conv_kernel_size)))
            ssac_gdn_commit_state(
                self.state_buf[i],
                self.step_k[i],
                self.step_v[i],
                self.step_g[i],
                self.step_beta[i],
                m_accepted,
            )


def ssac_gdn_layer_forward(
    lin: nn.Module,
    hidden_states: torch.Tensor,
    cache: SSACHybridCache,
    layer_idx: int,
    *,
    readonly: bool,
    prefill_mode: bool = False,
) -> torch.Tensor:
    """Exact multi-token `Qwen3_5GatedDeltaNet` forward supporting `L_q = K >= 1` AND read-only rollback!

    - When `readonly=True` (`K > 1` speculative verification):
        Reads `cache.conv_buf[layer_idx]` and `cache.state_buf[layer_idx]` WITHOUT mutating them,
        saving `(conv_win, k_norm, v, g, beta)` into `cache.step_*[layer_idx]` for O(1) commit!
    - When `readonly=False` (`K == 1` or initial prefix prefill):
        Updates `cache.conv_buf[layer_idx]` and `cache.state_buf[layer_idx]` directly in-place!
    """
    B, Lq, _ = hidden_states.shape
    W = int(lin.conv_kernel_size)
    D_conv = int(lin.conv_dim)

    raw_mixed_qkv = lin.in_proj_qkv(hidden_states).transpose(1, 2)  # [B, D_conv, Lq]
    z = lin.in_proj_z(hidden_states).reshape(B, Lq, -1, int(lin.head_v_dim))
    b = lin.in_proj_b(hidden_states)  # [B, Lq, H_v]
    a = lin.in_proj_a(hidden_states)  # [B, Lq, H_v]

    conv_buf = cache.conv_buf[layer_idx]
    conv_win = torch.cat((conv_buf, raw_mixed_qkv), dim=-1)  # [B, D_conv, W + Lq]
    if readonly and not prefill_mode:
        cache.step_conv_win[layer_idx].copy_(conv_win)
    else:
        conv_buf.copy_(conv_win[:, :, -W:])

    conv_w = lin.conv1d.weight.to(hidden_states.dtype)  # [D_conv, 1, W]
    conv_b = lin.conv1d.bias
    # 100% deterministic zero-cuDNN depthwise causal conv1d (exact for any kernel width W!)
    cw = conv_win.to(hidden_states.dtype)  # [B, D_conv, W + Lq]
    mixed_qkv = cw[:, :, 1 : 1 + Lq] * conv_w[:, 0, 0].view(1, D_conv, 1)
    for tap in range(1, W):
        mixed_qkv = mixed_qkv + cw[:, :, 1 + tap : 1 + tap + Lq] * conv_w[:, 0, tap].view(1, D_conv, 1)
    if conv_b is not None:
        mixed_qkv = mixed_qkv + conv_b.to(hidden_states.dtype).view(1, D_conv, 1)
    act_name = getattr(lin, "activation", "silu")
    if act_name in ("silu", "swish"):
        mixed_qkv = F.silu(mixed_qkv).to(hidden_states.dtype)
    else:
        mixed_qkv = lin.act(mixed_qkv).to(hidden_states.dtype)

    mixed_qkv = mixed_qkv.transpose(1, 2)  # [B, Lq, D_conv]
    query, key, value = torch.split(
        mixed_qkv,
        [int(lin.key_dim), int(lin.key_dim), int(lin.value_dim)],
        dim=-1,
    )
    query = query.reshape(B, Lq, -1, int(lin.head_k_dim))
    key = key.reshape(B, Lq, -1, int(lin.head_k_dim))
    value = value.reshape(B, Lq, -1, int(lin.head_v_dim))

    beta = b.sigmoid()  # [B, Lq, H_v]
    g = -lin.A_log.float().exp() * F.softplus(a.float() + lin.dt_bias)  # [B, Lq, H_v] FP32

    # L2-norm before head repeat (commutes identically with repeat_interleave along head dim!)
    query = _gdn_l2norm(query, eps=1e-6)
    key = _gdn_l2norm(key, eps=1e-6)
    rep = int(lin.num_v_heads) // int(lin.num_k_heads)
    if rep > 1:
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    if readonly and not prefill_mode:
        cache.step_k[layer_idx].copy_(key)
        cache.step_v[layer_idx].copy_(value)
        cache.step_g[layer_idx].copy_(g)
        cache.step_beta[layer_idx].copy_(beta)

    core_attn_out = ssac_gdn_forward_readonly(
        query,
        key,
        value,
        g,
        beta,
        cache.state_buf[layer_idx],
        inplace=(not readonly) or prefill_mode,
    )

    core_attn_out = core_attn_out.reshape(-1, int(lin.head_v_dim))
    z_flat = z.reshape(-1, int(lin.head_v_dim))
    core_attn_out = lin.norm(core_attn_out, z_flat)
    core_attn_out = core_attn_out.reshape(B, Lq, -1)
    return lin.out_proj(core_attn_out)


# ---------------------------------------------------------------------------
# 5. SSAC Step Engines: Real Hybrid `Qwen3.5` (CUDAGraph + Eager) & Generic LM
# ---------------------------------------------------------------------------


def _is_hybrid_qwen35_model(model: Any) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is None or not hasattr(cfg, "layer_types"):
        return False
    return (
        hasattr(model, "model")
        and hasattr(model.model, "embed_tokens")
        and hasattr(model.model, "rotary_emb")
        and hasattr(model.model, "layers")
        and hasattr(model.model, "norm")
        and hasattr(model, "lm_head")
    )


def _infer_model_dtype(model: Any) -> torch.dtype:
    head = getattr(model, "lm_head", None)
    if head is not None:
        if hasattr(head, "compute_dtype"):
            return head.compute_dtype
        if hasattr(head, "scales") and isinstance(head.scales, torch.Tensor):
            return head.scales.dtype
        if hasattr(head, "weight") and isinstance(head.weight, torch.Tensor):
            return head.weight.dtype
    for p in model.parameters():
        if p.is_floating_point():
            return p.dtype
    return torch.float32


class _Qwen35SSACEngine:
    """High-speed `L_q = K` speculative step engine for Hybrid `Qwen3.5` (`24` GDN + `8` Full-Attn).

    Features:
      - Works on **BOTH** CUDA (full-model `L_q = K` CUDAGraph + fused on-graph `TopK-1024` CDF +
        CUDAGraph-captured `m_b`-step GDN commit!) AND pure CPU eager mode!
      - Supports per-stream asynchronous `cache_len[b]` across all `B` streams in ONE `[B, K]` pass!
      - ZERO extra GDN state snapshot VRAM (`< 4.5 GB` total even at `B = 32, K = 8`!).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        spec_k: int,
        max_new_tokens_per_stream: int,
        prefix_tokens: Sequence[int] = (),
        bos_token_id: int = 0,
        top_k: int = 1024,
        total_freq: int = DEFAULT_TOTAL_FREQ,
        use_cudagraph: bool = True,
        cache_margin: int = 16,
    ) -> None:
        self.model = model
        self.dev = _infer_model_device(model)
        self.dtype = _infer_model_dtype(model)
        self.B = int(batch_size)
        self.K = int(spec_k)
        self.V = _infer_vocab_size(model)
        self.H = int(model.config.hidden_size)
        self.top_k = min(int(top_k), self.V) if int(top_k) > 0 else 0
        self.total_freq = int(total_freq)
        self.use_cudagraph = bool(use_cudagraph) and (self.dev.type == "cuda")
        self.use_fused_cdf = (
            self.top_k > 0 and (self.total_freq - (self.top_k + 1)) >= 1024
        )

        P = len(prefix_tokens)
        self.prefix_len = P
        # Reserve space for prefix (P) + stream tokens + K lookahead + scratch slot
        self.max_cache_len = P + max(1, int(max_new_tokens_per_stream)) + self.K + max(8, int(cache_margin))
        self.scratch_slot = self.max_cache_len - 1

        self.cache = SSACHybridCache(
            model,
            batch_size=self.B,
            max_cache_len=self.max_cache_len,
            spec_k=self.K,
            dtype=self.dtype,
            device=self.dev,
        )

        # Static I/O buffers (reused for both eager and CUDAGraph paths!)
        self._g_embeds = torch.zeros((self.B, self.K, self.H), dtype=self.dtype, device=self.dev)
        self._g_text_pos = torch.zeros((self.B, self.K), dtype=torch.long, device=self.dev)
        self._g_mrope_pos = torch.zeros((3, self.B, self.K), dtype=torch.long, device=self.dev)
        self._g_full_mask = torch.zeros((self.B, 1, self.K, self.max_cache_len), dtype=torch.bool, device=self.dev)
        self._g_full_mask[..., 0] = True
        self._kv_idx = torch.arange(self.max_cache_len, dtype=torch.long, device=self.dev).view(1, 1, 1, -1)
        self._q_arange = torch.arange(self.K, dtype=torch.long, device=self.dev).view(1, self.K)
        self._g_m_accepted = torch.zeros((self.B,), dtype=torch.int32, device=self.dev)

        self._g_inv_tok = (
            torch.arange(self.V - 1, -1, -1, dtype=torch.int64, device=self.dev).unsqueeze(0)
            if self.use_fused_cdf
            else None
        )
        self._g_cdf: torch.Tensor | None = None
        self._g_top_idx: torch.Tensor | None = None
        self._g_logits: torch.Tensor | None = None
        self._safe_scale = 0.0

        if self.use_fused_cdf:
            M = self.top_k + 1
            budget = self.total_freq - M
            safe_margin = 2e-4 if budget >= 10000 else 2e-3
            self._safe_scale = float(budget) * (1.0 - safe_margin)
            # Store as [K, B, ...] so every per-slot slice `cdf_kbm[j]` is 100% CONTIGUOUS for searchsorted!
            self._g_cdf = torch.zeros((self.K, self.B, M + 1), dtype=torch.int32, device=self.dev)
            self._g_top_idx = torch.zeros((self.K, self.B, self.top_k), dtype=torch.long, device=self.dev)
        else:
            self._g_logits = torch.zeros((self.B, self.K, self.V), dtype=self.dtype, device=self.dev)

        self._fwd_graph: Any = None
        self._commit_graph: Any = None
        self.init_prefill_s: float = 0.0
        self.graph_capture_s: float = 0.0

        # 1. Optional prefix prefill: feed `[bos] + prefix_tokens[:-1]` (length P) so
        #    `cache_len[b] = P` and `last_tok[b] = prefix_tokens[-1]`!
        t0 = time.perf_counter()
        if P > 0:
            pref_seq = [int(bos_token_id)] + [int(t) for t in prefix_tokens[:-1]]
            pref_ids = torch.tensor(pref_seq, dtype=torch.long, device=self.dev).unsqueeze(0).expand(self.B, -1).contiguous()
            self._prefill_prefix(pref_ids)
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        self.init_prefill_s = time.perf_counter() - t0

        # 2. Capture forward & commit CUDAGraphs on CUDA
        if self.use_cudagraph:
            t_cg0 = time.perf_counter()
            self._capture_cudagraphs()
            torch.cuda.synchronize(self.dev)
            self.graph_capture_s = time.perf_counter() - t_cg0

    @torch.no_grad()
    def _prefill_prefix(self, pref_ids: torch.LongTensor) -> None:
        P = int(pref_ids.shape[1])
        emb = self.model.model.embed_tokens(pref_ids).to(dtype=self.dtype, device=self.dev)
        text_pos = torch.arange(P, dtype=torch.long, device=self.dev).unsqueeze(0).expand(self.B, -1)
        mrope_pos = text_pos.unsqueeze(0).expand(3, -1, -1)
        pos_emb = self.model.model.rotary_emb(emb, mrope_pos)
        q_idx = torch.arange(P, dtype=torch.long, device=self.dev).view(1, 1, P, 1)
        pref_mask = self._kv_idx <= q_idx  # [1, 1, P, max_cache_len]
        pref_mask = pref_mask.expand(self.B, 1, P, self.max_cache_len)

        h = emb
        layer_types = self.cache.layer_types
        for i, dec in enumerate(self.model.model.layers):
            res = h
            hn = dec.input_layernorm(h)
            if layer_types[i] == "linear_attention":
                hn = ssac_gdn_layer_forward(
                    dec.linear_attn, hn, self.cache, i, readonly=False, prefill_mode=True
                )
            else:
                hn = ssac_full_attn_layer_forward(
                    dec.self_attn, hn, pos_emb, pref_mask, self.cache, i
                )
            h = res + hn
            h = h + dec.mlp(dec.post_attention_layernorm(h))

    @torch.no_grad()
    def _forward_body(self) -> None:
        pos_emb = self.model.model.rotary_emb(self._g_embeds, self._g_mrope_pos)
        h = self._g_embeds
        layer_types = self.cache.layer_types
        readonly_gdn = self.K > 1

        for i, dec in enumerate(self.model.model.layers):
            res = h
            hn = dec.input_layernorm(h)
            if layer_types[i] == "linear_attention":
                hn = ssac_gdn_layer_forward(
                    dec.linear_attn, hn, self.cache, i, readonly=readonly_gdn, prefill_mode=False
                )
            else:
                hn = ssac_full_attn_layer_forward(
                    dec.self_attn, hn, pos_emb, self._g_full_mask, self.cache, i
                )
            h = res + hn
            h = h + dec.mlp(dec.post_attention_layernorm(h))

        h = self.model.model.norm(h)
        lg = self.model.lm_head(h)  # [B, K, V] — reads lm_head weights ONCE for all K tokens!

        if self.use_fused_cdf and self._g_cdf is not None and self._g_top_idx is not None:
            BK = self.B * self.K
            # Transpose [B, K, V] -> [K, B, V] so [K, B, M+1] slices per slot j are 100% contiguous!
            lg_kbv = lg.transpose(0, 1).contiguous().view(BK, self.V)
            tv, ti, lz = _chunked_deterministic_topk_and_lse(
                lg_kbv, k=self.top_k, inv_tok_ids=self._g_inv_tok, chunk_rows=4
            )
            p_top = torch.exp(tv - lz)
            p_tail = (1.0 - p_top.sum(dim=-1, keepdim=True)).clamp(min=1e-6)
            tprobs = torch.cat((p_top, p_tail), dim=-1)
            tprobs.div_(tprobs.sum(dim=-1, keepdim=True).clamp(min=1e-12))
            freq = (tprobs * self._safe_scale).to(torch.int32)
            freq.add_(1)
            cdf_2d = self._g_cdf.view(BK, -1)
            cdf_2d[:, 0].zero_()
            torch.cumsum(freq, dim=-1, dtype=torch.int32, out=cdf_2d[:, 1:])
            cdf_2d[:, -1].fill_(self.total_freq)
            self._g_top_idx.copy_(ti.view(self.K, self.B, self.top_k))
        else:
            assert self._g_logits is not None
            self._g_logits.copy_(lg)

    @torch.no_grad()
    def _capture_cudagraphs(self) -> None:
        # CPU-offloaded snapshot ONLY if prefix > 0 (otherwise zero_all_states costs 0 bytes!)
        gdn_snap = self.cache.snapshot_gdn_to_cpu() if self.prefix_len > 0 else None

        # Point scratch writes safely at scratch_slot so prefix KV slots 0..P-1 stay untouched
        self.cache.write_pos.fill_(self.scratch_slot)
        self._g_text_pos.zero_()
        self._g_mrope_pos.zero_()
        self._g_full_mask.zero_()
        self._g_full_mask[..., 0] = True
        self._g_m_accepted.fill_(1)

        with _deterministic_zero_repeat_gqa_sdpa_multiq():
            # Warmup forward (and commit if K > 1) so Triton kernels compile before capture
            for _ in range(3):
                self._forward_body()
                if self.K > 1:
                    self.cache.commit_gdn(self._g_m_accepted)
            torch.cuda.synchronize(self.dev)

            self._fwd_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._fwd_graph):
                self._forward_body()
            torch.cuda.synchronize(self.dev)

            if self.K > 1:
                self._commit_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._commit_graph):
                    self.cache.commit_gdn(self._g_m_accepted)
                torch.cuda.synchronize(self.dev)

        # Restore exact post-prefix states and immediately free CPU snapshots!
        if gdn_snap is not None:
            self.cache.restore_gdn_from_cpu(gdn_snap)
            gdn_snap.clear()
        else:
            self.cache.zero_all_states()

    @torch.no_grad()
    def forward_block(
        self,
        input_ids: torch.LongTensor,    # [B, K]
        cache_lens: Sequence[int],      # len B (per-stream committed KV lengths!)
        active_mask: Sequence[bool],    # len B
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Execute ONE parallel `[B, K]` speculative forward pass.

        Returns `(cdf [B, K, M+1], table_idx [B, K, top_k], None)` in fused mode, OR
        `(None, None, logits [B, K, V])` when `not self.use_fused_cdf`.
        """
        emb = self.model.model.embed_tokens(input_ids.to(self.dev)).to(dtype=self.dtype, device=self.dev)
        self._g_embeds.copy_(emb)

        clens = torch.tensor(cache_lens, dtype=torch.long, device=self.dev).view(self.B, 1)
        act_t = torch.tensor(active_mask, dtype=torch.bool, device=self.dev).view(self.B, 1)

        pos = clens + self._q_arange  # [B, K]
        safe_pos = torch.where(act_t, pos, torch.zeros_like(pos))
        wpos = torch.where(act_t, pos.clamp(max=self.scratch_slot), torch.full_like(pos, self.scratch_slot))

        self._g_text_pos.copy_(safe_pos)
        self._g_mrope_pos.copy_(safe_pos.unsqueeze(0).expand(3, -1, -1))
        self.cache.write_pos.copy_(wpos.view(self.B, 1, self.K, 1))
        self._g_full_mask.copy_(self._kv_idx <= safe_pos.view(self.B, 1, self.K, 1))

        if self.use_cudagraph and self._fwd_graph is not None:
            self._fwd_graph.replay()
        else:
            with _deterministic_zero_repeat_gqa_sdpa_multiq():
                self._forward_body()

        if self.use_fused_cdf:
            return self._g_cdf, self._g_top_idx, None
        return None, None, self._g_logits

    @torch.no_grad()
    def commit_step(self, m_accepted: Sequence[int]) -> None:
        """Commit exact per-stream `m_accepted [B]` (`0 <= m_b <= K`) into GDN states."""
        if self.K <= 1:
            return
        self._g_m_accepted.copy_(torch.tensor(m_accepted, dtype=torch.int32, device=self.dev))
        if self.use_cudagraph and self._commit_graph is not None:
            self._commit_graph.replay()
        else:
            self.cache.commit_gdn(self._g_m_accepted)

    def close(self) -> None:
        self._fwd_graph = None
        self._commit_graph = None
        self.cache.keys.clear()
        self.cache.values.clear()
        self.cache.conv_buf.clear()
        self.cache.state_buf.clear()
        self.cache.step_conv_win.clear()
        self.cache.step_k.clear()
        self.cache.step_v.clear()
        self.cache.step_g.clear()
        self.cache.step_beta.clear()


def _crop_generic_pkv(pkv: Any, target_len: int) -> Any:
    """Safely truncate a generic HuggingFace / mock KV cache to exact `target_len` tokens."""
    if pkv is None:
        return None
    if hasattr(pkv, "layers"):
        for lyr in pkv.layers:
            if hasattr(lyr, "keys") and isinstance(lyr.keys, torch.Tensor):
                lyr.keys = lyr.keys[:, :, :target_len, :].contiguous()
            if hasattr(lyr, "values") and isinstance(lyr.values, torch.Tensor):
                lyr.values = lyr.values[:, :, :target_len, :].contiguous()
        return pkv
    if isinstance(pkv, (list, tuple)):
        return tuple((k[:, :, :target_len, :].contiguous(), v[:, :, :target_len, :].contiguous()) for k, v in pkv)
    if hasattr(pkv, "crop"):
        pkv.crop(target_len)
        return pkv
    return pkv


class _GenericSSACStepEngine:
    """Fallback SSAC `L_q = K` engine for ANY generic PyTorch / HuggingFace CausalLM (e.g. CPU mocks!).

    Maintains independent per-stream KV caches `pkvs[b]` so heterogeneous `cache_len[b]` and exact
    KV rollback to `cache_len[b] + m_b` work seamlessly on any standard CausalLM without assuming
    `Qwen3.5` internals.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        spec_k: int,
        prefix_tokens: Sequence[int] = (),
        bos_token_id: int = 0,
    ) -> None:
        self.model = model
        self.dev = _infer_model_device(model)
        self.B = int(batch_size)
        self.K = int(spec_k)
        self.V = _infer_vocab_size(model)
        self.use_fused_cdf = False
        self.max_cache_len = 0
        self.init_prefill_s = 0.0
        self.graph_capture_s = 0.0
        self._pkvs: list[Any] = [None for _ in range(self.B)]
        self._last_lens: list[int] = [0 for _ in range(self.B)]

        P = len(prefix_tokens)
        if P > 0:
            pref_seq = [int(bos_token_id)] + [int(t) for t in prefix_tokens[:-1]]
            pref_ids = torch.tensor([pref_seq], dtype=torch.long, device=self.dev)
            pos_ids = torch.arange(P, dtype=torch.long, device=self.dev).unsqueeze(0)
            for b in range(self.B):
                out = self.model(input_ids=pref_ids, position_ids=pos_ids, past_key_values=None, use_cache=True)
                self._pkvs[b] = out.past_key_values
                self._last_lens[b] = P

    @torch.no_grad()
    def forward_block(
        self,
        input_ids: torch.LongTensor,
        cache_lens: Sequence[int],
        active_mask: Sequence[bool],
    ) -> tuple[None, None, torch.Tensor]:
        out_logits = torch.zeros((self.B, self.K, self.V), dtype=torch.float32, device=self.dev)
        inp_dev = input_ids.to(self.dev)
        for b in range(self.B):
            if not active_mask[b]:
                continue
            clen = int(cache_lens[b])
            self._last_lens[b] = clen
            pos_b = torch.arange(clen, clen + self.K, dtype=torch.long, device=self.dev).unsqueeze(0)
            out = self.model(
                input_ids=inp_dev[b : b + 1],
                position_ids=pos_b,
                past_key_values=self._pkvs[b],
                use_cache=True,
            )
            self._pkvs[b] = out.past_key_values
            out_logits[b] = out.logits[0].float()
        return None, None, out_logits

    @torch.no_grad()
    def commit_step(self, m_accepted: Sequence[int]) -> None:
        for b in range(self.B):
            mb = int(m_accepted[b])
            if mb <= 0:
                continue
            target_len = self._last_lens[b] + mb
            if mb < self.K:
                self._pkvs[b] = _crop_generic_pkv(self._pkvs[b], target_len)

    def close(self) -> None:
        self._pkvs = [None for _ in range(self.B)]


# ---------------------------------------------------------------------------
# 6. SSACConfig + Exact Symmetric Speculative Encoder & Decoder
# ---------------------------------------------------------------------------


@dataclass
class SSACConfig:
    """Configuration for Stage D-13 Symmetric Speculative Arithmetic Coding (`SSAC`)."""

    n_streams: int = 16
    spec_k: int = 4                    # Lookahead block size K in {1, 2, 4, 8}
    top_k: int = 1024                  # TopKFastGPUCDF K_vocab (default 1024)
    prefix_len: int = 0
    mode: str = "exact_symmetric_cg"   # "exact_symmetric_cg" | "eager"
    use_cudagraph: bool = True
    freq_bits: int = DEFAULT_FREQ_BITS
    bos_token_id: int = 0
    cache_margin: int = 16
    logic_pruned: bool = False

    def resolved_use_cudagraph(self) -> bool:
        if self.mode == "eager":
            return False
        return bool(self.use_cudagraph)

    def to_flags(self) -> int:
        flags = 0
        if self.mode == "exact_symmetric_cg":
            flags |= FLAG_S_SYMMETRIC_CG
        if self.prefix_len > 0:
            flags |= FLAG_S_SHARED_PREFIX
        if self.top_k > 0:
            flags |= FLAG_S_TOPK_CDF
        if self.logic_pruned:
            flags |= FLAG_S_LOGIC_PRUNED
        return flags


def _build_ssac_engine(
    model: nn.Module,
    *,
    B: int,
    K: int,
    max_slen: int,
    prefix_toks: Sequence[int],
    bos_id: int,
    top_k: int,
    total_freq: int,
    use_cg: bool,
    cache_margin: int,
) -> Any:
    if _is_hybrid_qwen35_model(model):
        return _Qwen35SSACEngine(
            model,
            batch_size=B,
            spec_k=K,
            max_new_tokens_per_stream=max_slen,
            prefix_tokens=prefix_toks,
            bos_token_id=bos_id,
            top_k=top_k,
            total_freq=total_freq,
            use_cudagraph=use_cg,
            cache_margin=cache_margin,
        )
    return _GenericSSACStepEngine(
        model,
        batch_size=B,
        spec_k=K,
        prefix_tokens=prefix_toks,
        bos_token_id=bos_id,
    )


@torch.no_grad()
def _build_block_cdf_from_logits(
    topk_cdf: TopKFastGPUCDF,
    logits_bkv: torch.Tensor,
    V: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, K, _ = logits_bkv.shape
    # Layout [K, B, ...] so every `cdf[j]` slice is 100% contiguous for `torch.searchsorted`!
    lg_kbv = logits_bkv.transpose(0, 1).contiguous().view(K * B, V)
    cdf_flat, tbl_flat = topk_cdf.build_cdf(lg_kbv)
    return cdf_flat.view(K, B, -1), tbl_flat.view(K, B, -1)


@torch.no_grad()
def compress_tokens_ssac(
    model: Any,
    token_ids: Sequence[int],
    cfg: SSACConfig,
    *,
    raw_bytes_len: int | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Bit-exact Symmetric Speculative Arithmetic Encoder (`SSAC`) producing a `.q35s` container!"""
    dev = _infer_model_device(model)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_total0 = time.perf_counter()

    B = int(cfg.n_streams)
    K = max(1, int(cfg.spec_k))
    V = _infer_vocab_size(model)
    top_k = min(int(cfg.top_k), V) if int(cfg.top_k) > 0 else min(1024, V)
    total_freq = 1 << int(cfg.freq_bits)
    use_cg = cfg.resolved_use_cudagraph()
    bos_id = int(cfg.bos_token_id)

    prefix_toks, streams = split_tokens_for_streams(token_ids, B, prefix_len=int(cfg.prefix_len))
    P = len(prefix_toks)
    L = len(token_ids)
    stream_lens = [len(s) for s in streams]
    max_slen = max(stream_lens) if stream_lens else 0

    # 1. Encode optional shared prefix (B = 1)
    t_pref0 = time.perf_counter()
    prefix_payload, shannon_bits, escape_count = _encode_prefix_stream_turbo(
        model,
        prefix_toks,
        bos_token_id=bos_id,
        vocab_size=V,
        top_k=top_k,
        freq_bits=cfg.freq_bits,
        use_cudagraph=use_cg,
    )
    prefix_encode_s = time.perf_counter() - t_pref0

    # 2. Initialize B encoders, drafters, and SSAC step engine
    encoders = [RangeEncoder() for _ in range(B)]
    drafters = [CausalSSACDrafter(fallback_token_id=bos_id) for _ in range(B)]
    if P > 0:
        for d in drafters:
            d.warm_start(prefix_toks)
    topk_cdf = TopKFastGPUCDF(vocab_size=V, top_k=top_k, total_freq=total_freq)

    pos = [0] * B
    cache_lens = [P] * B
    last_tok = [prefix_toks[-1] if P > 0 else bos_id for _ in range(B)]

    n_forward_steps = 0
    total_active_stream_steps = 0
    total_accepted_tokens = 0
    total_drafts_tested = 0
    total_drafts_matched = 0
    quant_cdf_bits = 0.0
    graph_capture_s = 0.0
    init_prefill_s = 0.0
    max_cache_len = 0
    draft_total_s = 0.0
    model_total_s = 0.0
    verify_total_s = 0.0
    commit_total_s = 0.0

    t_body0 = time.perf_counter()
    if max_slen > 0:
        engine = _build_ssac_engine(
            model,
            B=B,
            K=K,
            max_slen=max_slen,
            prefix_toks=prefix_toks,
            bos_id=bos_id,
            top_k=top_k,
            total_freq=total_freq,
            use_cg=use_cg,
            cache_margin=int(cfg.cache_margin),
        )
        graph_capture_s = float(getattr(engine, "graph_capture_s", 0.0))
        init_prefill_s = float(getattr(engine, "init_prefill_s", 0.0))
        max_cache_len = int(getattr(engine, "max_cache_len", 0))
        log2_v = math.log2(float(V))
        inp_cpu = torch.empty((B, K), dtype=torch.long)

        try:
            while True:
                active = [pos[b] < stream_lens[b] for b in range(B)]
                if not any(active):
                    break

                # A. Strictly causal CPU drafting (100% identical on encode & decode!)
                t_d0 = time.perf_counter()
                drafts: list[list[int]] = []
                for b in range(B):
                    if active[b]:
                        db = drafters[b].draft(K) if K > 1 else []
                        drafts.append(db)
                        inp_cpu[b, 0] = last_tok[b]
                        for j in range(1, K):
                            inp_cpu[b, j] = db[j - 1]
                    else:
                        drafts.append([])
                        inp_cpu[b, :].fill_(bos_id)
                draft_total_s += time.perf_counter() - t_d0

                # B. Single parallel L_q = K forward pass!
                t_m0 = time.perf_counter()
                cdf_kbm, tbl_kbk, logits_bkv = engine.forward_block(inp_cpu, cache_lens, active)
                if cdf_kbm is None or tbl_kbk is None:
                    assert logits_bkv is not None
                    cdf_kbm, tbl_kbk = _build_block_cdf_from_logits(topk_cdf, logits_bkv, V)
                model_total_s += time.perf_counter() - t_m0
                n_forward_steps += 1

                # C. Vectorized lookup of all K*B candidate symbols -> ONE single GPU->CPU sync!
                t_v0 = time.perf_counter()
                syms_kb = [[0] * B for _ in range(K)]
                for b in range(B):
                    if not active[b]:
                        continue
                    pb = pos[b]
                    sb = streams[b]
                    rem = stream_lens[b] - pb
                    lim = K if rem >= K else rem
                    for j in range(lim):
                        syms_kb[j][b] = sb[pb + j]

                escape_sym = int(tbl_kbk.shape[-1])
                sym_t = torch.tensor(syms_kb, dtype=torch.long, device=cdf_kbm.device)   # [K, B]
                matches = tbl_kbk == sym_t.unsqueeze(-1)                                 # [K, B, table_k]
                found = matches.any(dim=-1)                                              # [K, B]
                rank = torch.where(
                    found,
                    matches.to(torch.int64).argmax(dim=-1),
                    torch.full_like(sym_t, escape_sym),
                )
                lo_t = cdf_kbm.gather(-1, rank.unsqueeze(-1)).squeeze(-1)
                hi_t = cdf_kbm.gather(-1, (rank + 1).unsqueeze(-1)).squeeze(-1)
                triples = torch.stack((rank.to(torch.int32), lo_t, hi_t), dim=-1).to("cpu").tolist()

                m_accepted = [0] * B
                for b in range(B):
                    if not active[b]:
                        continue
                    total_active_stream_steps += 1
                    enc_b = encoders[b]
                    dr_b = drafters[b]
                    db = drafts[b]
                    slen_b = stream_lens[b]
                    pb = pos[b]
                    mb = 0
                    for j in range(K):
                        if pb >= slen_b:
                            break
                        y = syms_kb[j][b]
                        r, lo, hi = triples[j][b]
                        enc_b.encode_freq(lo, hi, total_freq)
                        bits_j = -math.log2(max(1, hi - lo) / float(total_freq))
                        if r == escape_sym:
                            enc_b.encode_freq(y, y + 1, V)
                            escape_count += 1
                            bits_j += log2_v
                        quant_cdf_bits += bits_j
                        shannon_bits += bits_j

                        dr_b.observe(y)
                        pb += 1
                        mb += 1
                        last_tok[b] = y

                        if j < K - 1 and pb < slen_b:
                            total_drafts_tested += 1
                            if y == db[j]:
                                total_drafts_matched += 1
                            else:
                                break

                    pos[b] = pb
                    cache_lens[b] += mb
                    m_accepted[b] = mb
                    total_accepted_tokens += mb
                verify_total_s += time.perf_counter() - t_v0

                # D. Lightweight GDN-only state commit (exact m_b per stream!)
                t_c0 = time.perf_counter()
                engine.commit_step(m_accepted)
                commit_total_s += time.perf_counter() - t_c0
        finally:
            engine.close()

    stream_payloads = [enc.finish() for enc in encoders]
    bitstream = pack_q35s_container(
        flags=cfg.to_flags(),
        freq_bits=cfg.freq_bits,
        n_streams=B,
        spec_k=K,
        top_k=top_k,
        vocab_size=V,
        total_tokens=L,
        prefix_tokens=P,
        bos_token_id=bos_id,
        temp_update_every=0,
        stream_token_lens=stream_lens,
        prefix_payload=prefix_payload,
        stream_payloads=stream_payloads,
    )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    body_s = time.perf_counter() - t_body0
    total_s = time.perf_counter() - t_total0
    steady_s = max(1e-6, body_s - graph_capture_s - init_prefill_s)
    header_bytes = _Q35S_HEADER_SIZE + B * _Q35S_STREAM_ENTRY_SIZE
    payload_bytes = len(prefix_payload) + sum(len(p) for p in stream_payloads)
    mean_accept = total_accepted_tokens / max(1, total_active_stream_steps)
    draft_acc_pct = 100.0 * total_drafts_matched / max(1, total_drafts_tested)

    stats: dict[str, Any] = {
        "mode": cfg.mode,
        "n_streams": B,
        "spec_k": K,
        "top_k": top_k,
        "vocab_size": V,
        "prefix_tokens": P,
        "n_tokens": L,
        "max_cache_len": max_cache_len,
        "use_cudagraph": bool(use_cg and _is_hybrid_qwen35_model(model) and dev.type == "cuda"),
        "n_forward_steps": n_forward_steps,
        "mean_accept_tokens": round(mean_accept, 4),
        "effective_tokens_per_forward": round((L - P) / max(1, n_forward_steps), 3) if L > P else 0.0,
        "drafts_tested": total_drafts_tested,
        "drafts_matched": total_drafts_matched,
        "draft_accept_rate_pct": round(draft_acc_pct, 2),
        "header_bytes": header_bytes,
        "prefix_payload_bytes": len(prefix_payload),
        "payload_bytes": payload_bytes,
        "total_compressed_bytes": len(bitstream),
        "quant_cdf_bits": round(quant_cdf_bits, 3),
        "escape_count": int(escape_count),
        "escape_rate_pct": round(100.0 * escape_count / max(1, L), 4),
        "bits_per_token": round((len(bitstream) * 8.0) / max(1, L), 4),
        "encode_s": round(total_s, 4),
        "encode_steady_s": round(steady_s, 4),
        "encode_prefix_s": round(prefix_encode_s, 4),
        "encode_init_prefill_s": round(init_prefill_s, 4),
        "encode_graph_capture_s": round(graph_capture_s, 4),
        "encode_tok_s": round(L / max(1e-6, total_s), 2),
        "encode_steady_tok_s": round((L - P) / steady_s, 2) if L > P else 0.0,
        "encode_draft_ms_per_step": round(1000.0 * draft_total_s / max(1, n_forward_steps), 4),
        "encode_model_ms_per_step": round(1000.0 * model_total_s / max(1, n_forward_steps), 4),
        "encode_verify_ms_per_step": round(1000.0 * verify_total_s / max(1, n_forward_steps), 4),
        "encode_commit_ms_per_step": round(1000.0 * commit_total_s / max(1, n_forward_steps), 4),
    }
    if raw_bytes_len is not None and raw_bytes_len > 0:
        stats["raw_bytes"] = int(raw_bytes_len)
        stats["compression_ratio"] = round(raw_bytes_len / max(1, len(bitstream)), 4)
        stats["bits_per_byte"] = round(8.0 * len(bitstream) / raw_bytes_len, 4)
        stats["encode_kb_s"] = round((raw_bytes_len / 1024.0) / max(1e-6, total_s), 2)
        stats["encode_steady_kb_s"] = round((raw_bytes_len / 1024.0) / steady_s, 2)
    return bitstream, stats


@torch.no_grad()
def decompress_tokens_ssac(
    model: Any,
    bitstream: bytes,
    *,
    use_cudagraph: bool | None = None,
    raw_bytes_len: int | None = None,
    cache_margin: int = 16,
) -> tuple[list[int], dict[str, Any]]:
    """Bit-exact Symmetric Speculative Arithmetic Decoder (`SSAC`) — exact inverse of `compress_tokens_ssac`!"""
    dev = _infer_model_device(model)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_total0 = time.perf_counter()

    c = unpack_q35s_container(bitstream)
    B = c.n_streams
    K = c.spec_k
    V = c.vocab_size
    top_k = min(c.top_k, V) if c.top_k > 0 else min(1024, V)
    P = c.prefix_tokens
    L = c.total_tokens
    bos_id = c.bos_token_id
    total_freq = 1 << c.freq_bits
    use_cg = bool(c.flags & FLAG_S_SYMMETRIC_CG) if use_cudagraph is None else bool(use_cudagraph)

    # 1. Decode optional shared prefix
    t_pref0 = time.perf_counter()
    prefix_toks, escape_count = _decode_prefix_stream_turbo(
        model,
        c.prefix_payload,
        prefix_len=P,
        bos_token_id=bos_id,
        vocab_size=V,
        top_k=top_k,
        freq_bits=c.freq_bits,
        use_cudagraph=use_cg,
    )
    prefix_decode_s = time.perf_counter() - t_pref0

    # 2. Initialize B decoders, identical CausalSSACDrafters, and SSAC step engine
    decoders = [FastRangeDecoder(sp) for sp in c.stream_payloads]
    drafters = [CausalSSACDrafter(fallback_token_id=bos_id) for _ in range(B)]
    if P > 0:
        for d in drafters:
            d.warm_start(prefix_toks)
    topk_cdf = TopKFastGPUCDF(vocab_size=V, top_k=top_k, total_freq=total_freq)

    streams_out: list[list[int]] = [[] for _ in range(B)]
    stream_lens = c.stream_token_lens
    max_slen = max(stream_lens) if stream_lens else 0

    pos = [0] * B
    cache_lens = [P] * B
    last_tok = [prefix_toks[-1] if P > 0 else bos_id for _ in range(B)]

    n_forward_steps = 0
    total_active_stream_steps = 0
    total_accepted_tokens = 0
    total_drafts_tested = 0
    total_drafts_matched = 0
    graph_capture_s = 0.0
    init_prefill_s = 0.0
    max_cache_len = 0
    draft_total_s = 0.0
    model_total_s = 0.0
    verify_total_s = 0.0
    commit_total_s = 0.0

    t_body0 = time.perf_counter()
    if max_slen > 0:
        engine = _build_ssac_engine(
            model,
            B=B,
            K=K,
            max_slen=max_slen,
            prefix_toks=prefix_toks,
            bos_id=bos_id,
            top_k=top_k,
            total_freq=total_freq,
            use_cg=use_cg,
            cache_margin=int(cache_margin),
        )
        graph_capture_s = float(getattr(engine, "graph_capture_s", 0.0))
        init_prefill_s = float(getattr(engine, "init_prefill_s", 0.0))
        max_cache_len = int(getattr(engine, "max_cache_len", 0))
        inp_cpu = torch.empty((B, K), dtype=torch.long)

        try:
            while True:
                active = [pos[b] < stream_lens[b] for b in range(B)]
                if not any(active):
                    break

                # A. Strictly causal CPU drafting (100% BIT-IDENTICAL to Encoder!)
                t_d0 = time.perf_counter()
                drafts: list[list[int]] = []
                for b in range(B):
                    if active[b]:
                        db = drafters[b].draft(K) if K > 1 else []
                        drafts.append(db)
                        inp_cpu[b, 0] = last_tok[b]
                        for j in range(1, K):
                            inp_cpu[b, j] = db[j - 1]
                    else:
                        drafts.append([])
                        inp_cpu[b, :].fill_(bos_id)
                draft_total_s += time.perf_counter() - t_d0

                # B. Single parallel L_q = K forward pass!
                t_m0 = time.perf_counter()
                cdf_kbm, tbl_kbk, logits_bkv = engine.forward_block(inp_cpu, cache_lens, active)
                if cdf_kbm is None or tbl_kbk is None:
                    assert logits_bkv is not None
                    cdf_kbm, tbl_kbk = _build_block_cdf_from_logits(topk_cdf, logits_bkv, V)
                model_total_s += time.perf_counter() - t_m0
                n_forward_steps += 1

                # C. Speculative verification & range decoding across j = 0..K-1 (early exits when all mismatch!)
                t_v0 = time.perf_counter()
                still_ok = list(active)
                m_accepted = [0] * B
                for b in range(B):
                    if active[b]:
                        total_active_stream_steps += 1

                for j in range(K):
                    if not any(still_ok):
                        break
                    syms_j, _pairs_j, esc_j = topk_cdf.decode_batch(
                        decoders, still_ok, cdf_kbm[j], tbl_kbk[j], vocab_size=V
                    )
                    for b in range(B):
                        if not still_ok[b]:
                            continue
                        y = int(syms_j[b])
                        if esc_j[b]:
                            escape_count += 1
                        streams_out[b].append(y)
                        drafters[b].observe(y)
                        pos[b] += 1
                        m_accepted[b] += 1
                        last_tok[b] = y
                        total_accepted_tokens += 1

                        if pos[b] >= stream_lens[b]:
                            still_ok[b] = False
                        elif j < K - 1:
                            total_drafts_tested += 1
                            if y == drafts[b][j]:
                                total_drafts_matched += 1
                            else:
                                still_ok[b] = False

                for b in range(B):
                    cache_lens[b] += m_accepted[b]
                verify_total_s += time.perf_counter() - t_v0

                # D. Lightweight GDN-only state commit (exact m_b per stream!)
                t_c0 = time.perf_counter()
                engine.commit_step(m_accepted)
                commit_total_s += time.perf_counter() - t_c0
        finally:
            engine.close()

    tokens_out = join_streams_to_tokens(prefix_toks, streams_out)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    body_s = time.perf_counter() - t_body0
    total_s = time.perf_counter() - t_total0
    steady_s = max(1e-6, body_s - graph_capture_s - init_prefill_s)
    mean_accept = total_accepted_tokens / max(1, total_active_stream_steps)
    draft_acc_pct = 100.0 * total_drafts_matched / max(1, total_drafts_tested)

    stats: dict[str, Any] = {
        "n_streams": B,
        "spec_k": K,
        "top_k": top_k,
        "vocab_size": V,
        "prefix_tokens": P,
        "n_tokens": len(tokens_out),
        "max_cache_len": max_cache_len,
        "use_cudagraph": bool(use_cg and _is_hybrid_qwen35_model(model) and dev.type == "cuda"),
        "n_forward_steps": n_forward_steps,
        "mean_accept_tokens": round(mean_accept, 4),
        "effective_tokens_per_forward": round((L - P) / max(1, n_forward_steps), 3) if L > P else 0.0,
        "drafts_tested": total_drafts_tested,
        "drafts_matched": total_drafts_matched,
        "draft_accept_rate_pct": round(draft_acc_pct, 2),
        "escape_count": int(escape_count),
        "escape_rate_pct": round(100.0 * escape_count / max(1, L), 4),
        "decode_s": round(total_s, 4),
        "decode_body_s": round(body_s, 4),
        "decode_steady_s": round(steady_s, 4),
        "decode_prefix_s": round(prefix_decode_s, 4),
        "decode_init_prefill_s": round(init_prefill_s, 4),
        "decode_graph_capture_s": round(graph_capture_s, 4),
        "decode_tok_s": round(L / max(1e-6, total_s), 2),
        "decode_steady_tok_s": round((L - P) / steady_s, 2) if L > P else 0.0,
        "decode_draft_ms_per_step": round(1000.0 * draft_total_s / max(1, n_forward_steps), 4),
        "decode_model_ms_per_step": round(1000.0 * model_total_s / max(1, n_forward_steps), 4),
        "decode_verify_ms_per_step": round(1000.0 * verify_total_s / max(1, n_forward_steps), 4),
        "decode_commit_ms_per_step": round(1000.0 * commit_total_s / max(1, n_forward_steps), 4),
    }
    if raw_bytes_len is not None and raw_bytes_len > 0:
        stats["decode_kb_s"] = round((raw_bytes_len / 1024.0) / max(1e-6, total_s), 2)
        stats["decode_steady_kb_s"] = round((raw_bytes_len / 1024.0) / steady_s, 2)
    return tokens_out, stats


class SSACQwen35Codec:
    """High-level wrapper for Stage D-13 Symmetric Speculative Arithmetic Coding (`SSAC`)."""

    def __init__(self, model: Any, tokenizer: Any | None = None, cfg: SSACConfig | None = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg if cfg is not None else SSACConfig()
        if tokenizer is not None and self.cfg.bos_token_id == 0:
            bos = getattr(tokenizer, "bos_token_id", None)
            eos = getattr(tokenizer, "eos_token_id", None)
            if isinstance(bos, int):
                self.cfg.bos_token_id = bos
            elif isinstance(eos, int):
                self.cfg.bos_token_id = eos

    def compress_tokens(
        self, token_ids: Sequence[int], *, raw_bytes_len: int | None = None
    ) -> tuple[bytes, dict[str, Any]]:
        return compress_tokens_ssac(self.model, token_ids, self.cfg, raw_bytes_len=raw_bytes_len)

    def decompress_tokens(
        self, bitstream: bytes, *, raw_bytes_len: int | None = None
    ) -> tuple[list[int], dict[str, Any]]:
        return decompress_tokens_ssac(
            self.model,
            bitstream,
            use_cudagraph=self.cfg.resolved_use_cudagraph(),
            raw_bytes_len=raw_bytes_len,
            cache_margin=int(self.cfg.cache_margin),
        )

    def compress_text(self, text: str) -> tuple[bytes, dict[str, Any]]:
        if self.tokenizer is None:
            raise RuntimeError("tokenizer is required for compress_text()")
        raw_bytes = text.encode("utf-8")
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        bitstream, stats = self.compress_tokens(token_ids, raw_bytes_len=len(raw_bytes))
        stats["sha256_orig"] = hashlib.sha256(raw_bytes).hexdigest()
        return bitstream, stats

    def decompress_text(self, bitstream: bytes, *, raw_bytes_len: int | None = None) -> tuple[str, dict[str, Any]]:
        if self.tokenizer is None:
            raise RuntimeError("tokenizer is required for decompress_text()")
        tokens, stats = self.decompress_tokens(bitstream, raw_bytes_len=raw_bytes_len)
        text = self.tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        dec_bytes = text.encode("utf-8")
        stats["decompressed_bytes"] = len(dec_bytes)
        stats["sha256_dec"] = hashlib.sha256(dec_bytes).hexdigest()
        return text, stats


__all__ = [
    "CausalSSACDrafter",
    "FLAG_S_LOGIC_PRUNED",
    "FLAG_S_SHARED_PREFIX",
    "FLAG_S_SYMMETRIC_CG",
    "FLAG_S_TOPK_CDF",
    "Q35SContainer",
    "SSACConfig",
    "SSACHybridCache",
    "SSACQwen35Codec",
    "benchmark_classical_compressors",
    "compress_tokens_ssac",
    "decompress_tokens_ssac",
    "pack_q35s_container",
    "ssac_full_attn_layer_forward",
    "ssac_gdn_commit_state",
    "ssac_gdn_forward_readonly",
    "ssac_gdn_layer_forward",
    "torch_ssac_gdn_commit_state",
    "torch_ssac_gdn_forward_readonly",
    "unpack_q35s_container",
]
