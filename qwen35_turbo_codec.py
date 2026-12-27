"""Stage D-8 (`Track C-2i`): Turbo Bit-Exact Lossless Compression & Decompression Codec
(`qwen35_turbo_codec.py`).

Pushes bit-exact (`SHA-256 == EXACT`) neural lossless LLM compression/decompression well past
Stage D-4's `179.9 tok/s` (`B=8`, full-248k CDF) via four complementary systems advances:

  1. **`TopKFastGPUCDF` (`K = 1024` Exact Top-K + Uniform-Tail Bit-Exact Range Coder):**
     - Replaces full `V = 248,320` softmax + int32 cumsum + searchsorted (`248,321` entries/stream)
       with a tiny `K + 2 = 1,026`-entry integer CDF (**`242x` smaller!**) using exact
       `top_vals, top_idx = torch.topk(logits.float(), K, dim=-1)` and exact
       `log_Z = torch.logsumexp(logits.float(), dim=-1, keepdim=True)`:
         * Slots `0..K-1`: quantized `p_top = exp(top_vals - log_Z)` (each `>= 1`)
         * Slot `K` (`ESCAPE_SYM`): quantized `p_tail = (1 - sum(p_top)).clamp(min=1e-6)` (`>= 1`)
     - Encoding: in-top-K symbols (`~99.7%+`) code directly in the tiny `1,025`-symbol CDF; rare
       out-of-top-K symbols (`< 0.3%`) emit `ESCAPE_SYM` followed by the exact uniform token ID
       `RangeEncoder.encode_freq(y_b, y_b + 1, V)` (`100%` bit-exact, `< 0.5%` amortized overhead!).
     - Optional zero-VRAM `CausalSuffixMatchMixer` (Suffix/LZ77) integration: blends up to 2 causal
       suffix/LZ77 candidates directly into the tiny `K + 2` table (`K + 4` CDF entries) with ZERO
       `[B, V]` allocation!

  2. **`TurboBatchedQwen35Codec` (`B = 8, 16, 32` Multi-Stream `StaticCache + CUDAGraph`):**
     - Scales `create_qwen35_cudagraph_decode_step` to `B = 8, 16, 32` parallel streams in
       `exact_symmetric_cg` mode (`100%` bit-exact `SHA-256 == True` under BF16!).
     - Constant total KV token budget across `B = 8 (2048t -> max_cache_len=2080)`,
       `B = 16 (1024t -> max_cache_len=1056)`, and `B = 32 (512t -> max_cache_len=544)` keeps
       Full-Attn KV VRAM flat (`~520-570 MB`) while quadrupling GPU batch parallelism!

  3. **`measure_turbo_batched_prefill_speed` (Batched-Prefill Streaming Encoder):**
     - Benchmarks parallel multi-chunk prefill throughput at `B_prefill in (1, 4, 8)` (`chunk = 512`
       -> `512 / 2,048 / 4,096` tokens/forward pass) with sliced `lm_head` for safe `< 5 GB` VRAM.

  4. **`apply_physically_sliced_logic_mlps` (Logic-Only `keep=0.75` Physically Sliced MLP Turbo):**
     - Applies Stage D-5 `LogicOnlyMLPPruner` (`keep = 0.75`, `PhysicallySlicedSwiGLUMLP`, `d_ff = 6912`,
       Ridge-repaired) and optionally packs the sliced `[6912, 2560]` / `[2560, 6912]` weights into
       Marlin INT4 on CUDA for genuine `-25%` MLP memory-bandwidth speedup inside `B = 16` CUDAGraph!

  5. **`.q35t` Turbo Multi-Stream Binary Container Format:**
     - Compact `32 + 8*B` byte self-describing header storing `top_k`, `vocab_size`, `n_streams`,
       `flags`, `prefix_payload`, and `B` stream payloads.
"""
from __future__ import annotations

import contextlib
import gc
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
    FastVectorizedCDF,
    _apply_temp_and_suffix_to_probs,
    _can_use_qwen35_cudagraph,
    _forward_prefill_last_logits,
    _observe_causal_temps_batched,
    _observe_suffix_mixers_from_cdf_pairs,
    _warm_suffix_mixer_with_prefix,
    join_streams_to_tokens,
    split_tokens_for_streams,
)
from qwen35_o1_neural_compressor import (  # noqa: E402
    CODE_QUARTER,
    DEFAULT_FREQ_BITS,
    DEFAULT_TOTAL_FREQ,
    RangeEncoder,
    _infer_model_device,
    benchmark_classical_compressors,
)
from qwen35_o1_neural_compressor_v2 import (  # noqa: E402
    CausalOnlineTemperature,
    CausalSuffixMatchMixer,
)

# ---------------------------------------------------------------------------
# 1. `.q35t` Turbo Multi-Stream Binary Container Format
# ---------------------------------------------------------------------------

_Q35T_MAGIC = b"Q35T"
# magic(4), ver(1), flags(1), freq_bits(1), n_streams(1), top_k(2),
# vocab_size(4), total_tokens(4), prefix_tokens(4), bos_id(4), prefix_payload_len(4), temp_every(2)
# Total = 32 bytes
_Q35T_HEADER_FMT = "<4sBBBBHIIIIIH"
_Q35T_HEADER_SIZE = struct.calcsize(_Q35T_HEADER_FMT)
_Q35T_STREAM_ENTRY_FMT = "<II"  # stream_token_len(4), stream_payload_len(4)
_Q35T_STREAM_ENTRY_SIZE = struct.calcsize(_Q35T_STREAM_ENTRY_FMT)

FLAG_T_CAUSAL_TEMP = 1 << 0
FLAG_T_SUFFIX_MIXER = 1 << 1
FLAG_T_SYMMETRIC_CG = 1 << 2
FLAG_T_SHARED_PREFIX = 1 << 3
FLAG_T_TOPK_CDF = 1 << 4
FLAG_T_LOGIC_PRUNED = 1 << 5


@dataclass
class Q35TContainer:
    """Unpacked `.q35t` turbo multi-stream compressed token container."""

    version: int
    flags: int
    freq_bits: int
    n_streams: int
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
        return _Q35T_HEADER_SIZE + self.n_streams * _Q35T_STREAM_ENTRY_SIZE

    @property
    def payload_bytes(self) -> int:
        return len(self.prefix_payload) + sum(len(p) for p in self.stream_payloads)

    @property
    def total_bytes(self) -> int:
        return self.header_bytes + self.payload_bytes


def pack_q35t_container(
    *,
    flags: int,
    freq_bits: int,
    n_streams: int,
    top_k: int,
    vocab_size: int,
    total_tokens: int,
    prefix_tokens: int,
    bos_token_id: int,
    temp_update_every: int,
    stream_token_lens: Sequence[int],
    prefix_payload: bytes,
    stream_payloads: Sequence[bytes],
) -> bytes:
    """Pack turbo multi-stream compressed payloads into a compact `.q35t` binary container."""
    B = int(n_streams)
    if not (1 <= B <= 255):
        raise ValueError(f"n_streams must be in [1, 255], got {B}")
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
            _Q35T_HEADER_FMT,
            _Q35T_MAGIC,
            1,
            int(flags) & 0xFF,
            int(freq_bits) & 0xFF,
            B,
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
        parts.append(struct.pack(_Q35T_STREAM_ENTRY_FMT, int(slen), len(spay)))
    parts.append(bytes(prefix_payload))
    for spay in stream_payloads:
        parts.append(bytes(spay))
    return b"".join(parts)


def unpack_q35t_container(data: bytes | bytearray | memoryview) -> Q35TContainer:
    """Unpack a `.q35t` turbo binary container with strict magic & bounds validation."""
    buf = bytes(data)
    if len(buf) < _Q35T_HEADER_SIZE:
        raise ValueError(f"Q35T container too short: {len(buf)} < {_Q35T_HEADER_SIZE}")
    (
        magic,
        ver,
        flags,
        freq_bits,
        n_streams,
        top_k,
        vocab_size,
        total_tokens,
        prefix_tokens,
        bos_id,
        prefix_payload_len,
        temp_every,
    ) = struct.unpack(_Q35T_HEADER_FMT, buf[:_Q35T_HEADER_SIZE])
    if magic != _Q35T_MAGIC or ver != 1:
        raise ValueError(f"Invalid Q35T container header: magic={magic!r}, ver={ver}")
    if n_streams < 1 or vocab_size < 1:
        raise ValueError(f"Invalid Q35T parameters: n_streams={n_streams}, vocab_size={vocab_size}")

    off = _Q35T_HEADER_SIZE
    dir_end = off + n_streams * _Q35T_STREAM_ENTRY_SIZE
    if len(buf) < dir_end:
        raise ValueError(f"Truncated Q35T stream directory: {len(buf)} < {dir_end}")

    stream_token_lens: list[int] = []
    stream_payload_lens: list[int] = []
    for _ in range(n_streams):
        slen, plen = struct.unpack(_Q35T_STREAM_ENTRY_FMT, buf[off : off + _Q35T_STREAM_ENTRY_SIZE])
        stream_token_lens.append(int(slen))
        stream_payload_lens.append(int(plen))
        off += _Q35T_STREAM_ENTRY_SIZE

    expected_end = off + prefix_payload_len + sum(stream_payload_lens)
    if len(buf) < expected_end:
        raise ValueError(f"Truncated Q35T payload: {len(buf)} < {expected_end}")

    prefix_payload = buf[off : off + prefix_payload_len]
    off += prefix_payload_len

    stream_payloads: list[bytes] = []
    for plen in stream_payload_lens:
        stream_payloads.append(buf[off : off + plen])
        off += plen

    if sum(stream_token_lens) + prefix_tokens != total_tokens:
        raise ValueError("Corrupted Q35T container: token lengths do not sum to total_tokens")

    return Q35TContainer(
        version=int(ver),
        flags=int(flags),
        freq_bits=int(freq_bits),
        n_streams=int(n_streams),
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
# 2. TopKFastGPUCDF (`K = 1024` Exact Top-K + Uniform-Tail Bit-Exact Range Coder)
# ---------------------------------------------------------------------------


def _deterministic_topk(
    xf: torch.Tensor,
    k: int,
    inv_tok_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100% mathematically tie-free deterministic `topk` across ALL `V` tokens with `< 23 MB` VRAM!

    BF16 logits have only 7 mantissa bits, so hundreds of tokens can share the exact same value at
    rank `K = 1024`, making CUDA `torch.topk` non-deterministic across encode/decode CUDAGraphs.
      - On **CUDA**: processes `xf [B, V]` in micro-chunks of `4` rows (`chunk_b = 4`, only `~23 MB`
        temp VRAM even at `B = 64` — `16x` smaller than unchunked `[64, V]` int64!), packing the
        exact IEEE-754 order-preserving key `(ordered_u32(xf) << 20) | (V - 1 - tok_id)` across all
        `V` tokens. 100% CUDAGraph-capturable (zero host branches) and 100% tie-free even if all
        `V` logits are identical!
      - On **CPU**: fast 2-stage `k_ext = min(V, K + 256)` with automatic exact full-vocab tie-break
        fallback whenever `v_ext[:, K - 1] == v_ext[:, -1]`.
    """
    B, V = int(xf.shape[0]), int(xf.shape[-1])
    K = int(k)
    dev = xf.device
    if inv_tok_ids is None or int(inv_tok_ids.shape[-1]) != V or inv_tok_ids.device != dev:
        inv_tok = torch.arange(V - 1, -1, -1, dtype=torch.int64, device=dev).unsqueeze(0)
    else:
        inv_tok = inv_tok_ids

    if xf.is_cuda:
        chunk_b = 4
        if B <= chunk_b:
            xc = xf.contiguous()
            bits = xc.view(torch.int32).to(torch.int64)
            ordered_u32 = torch.where(bits < 0, (~bits) & 0xFFFFFFFF, (bits ^ 0x80000000) & 0xFFFFFFFF)
            key = (ordered_u32 << 20) | inv_tok
            _, ti = torch.topk(key, k=K, dim=-1, largest=True, sorted=True)
            tv = xc.gather(-1, ti)
            return tv, ti
        tv_parts: list[torch.Tensor] = []
        ti_parts: list[torch.Tensor] = []
        for s in range(0, B, chunk_b):
            xc = xf[s : s + chunk_b].contiguous()
            bits = xc.view(torch.int32).to(torch.int64)
            ordered_u32 = torch.where(bits < 0, (~bits) & 0xFFFFFFFF, (bits ^ 0x80000000) & 0xFFFFFFFF)
            key = (ordered_u32 << 20) | inv_tok
            _, ti_c = torch.topk(key, k=K, dim=-1, largest=True, sorted=True)
            tv_parts.append(xc.gather(-1, ti_c))
            ti_parts.append(ti_c)
        return torch.cat(tv_parts, dim=0), torch.cat(ti_parts, dim=0)

    k_ext = min(V, K + 256)
    v_ext, i_ext = torch.topk(xf, k=k_ext, dim=-1, largest=True, sorted=True)
    if k_ext < V and bool((v_ext[:, K - 1] == v_ext[:, -1]).any().item()):
        xc = xf.contiguous()
        bits = xc.view(torch.int32).to(torch.int64)
        ordered_u32 = torch.where(bits < 0, (~bits) & 0xFFFFFFFF, (bits ^ 0x80000000) & 0xFFFFFFFF)
        key = (ordered_u32 << 20) | inv_tok
        _, ti = torch.topk(key, k=K, dim=-1, largest=True, sorted=True)
        tv = xc.gather(-1, ti)
        return tv, ti
    vc = v_ext.contiguous()
    bits = vc.view(torch.int32).to(torch.int64)
    ordered_u32 = torch.where(bits < 0, (~bits) & 0xFFFFFFFF, (bits ^ 0x80000000) & 0xFFFFFFFF)
    key = (ordered_u32 << 20) | ((V - 1) - i_ext.to(torch.int64))
    _, sel = torch.topk(key, k=K, dim=-1, largest=True, sorted=True)
    ti = i_ext.gather(-1, sel)
    tv = vc.gather(-1, sel)
    return tv, ti


class TopKFastGPUCDF:
    """Ultra-fast on-device `Top-K + Uniform-Tail` bit-exact integer CDF builder (`242x` smaller!).

    For vocabulary `V = 248,320` and `K = 1024`:
      1. `top_vals, top_idx = torch.topk(logits.float(), K, dim=-1, sorted=True)`
      2. `log_z = torch.logsumexp(logits.float(), dim=-1, keepdim=True)`
      3. Exact probabilities: `p_top = exp(top_vals - log_z)` and
         `p_tail = (1.0 - p_top.sum(dim=-1, keepdim=True)).clamp(min=1e-6)`
      4. Builds a tiny `[B, K + 2]` int32 CDF (`1,026` entries instead of `248,321`!) with
         `TOTAL_FREQ = 2^28` (`slots 0..K-1` for top-K, `slot K = ESCAPE_SYM` for tail).
      5. Encoding token `y_b`:
         - If `y_b` is in `table_idx[b]` at rank `r`: encode symbol `r` in the tiny CDF.
         - Else (`< 0.3%` rare tail tokens): encode `ESCAPE_SYM`, then encode raw `y_b`
           uniformly via `RangeEncoder.encode_freq(y_b, y_b + 1, V)` (`100%` bit-exact!).
      6. Optional zero-VRAM `CausalSuffixMatchMixer` (Suffix/LZ77) boost:
         - Expands the tiny table by 2 boost slots (`table_k = K + 2`, `ESCAPE_SYM = K + 2`,
           CDF size `K + 4 = 1,028`) so even out-of-top-K LZ77/suffix matches are promoted into
           the tiny CDF with ZERO `[B, V]` allocation!
    """

    def __init__(
        self,
        vocab_size: int | None = None,
        *,
        top_k: int = 1024,
        total_freq: int = DEFAULT_TOTAL_FREQ,
    ) -> None:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if total_freq <= 0 or total_freq > CODE_QUARTER:
            raise ValueError(f"total_freq ({total_freq}) must be in (0, {CODE_QUARTER}]")
        if vocab_size is not None and (vocab_size < 1 or vocab_size > CODE_QUARTER):
            raise ValueError(f"vocab_size ({vocab_size}) must be in [1, {CODE_QUARTER}]")
        self.vocab_size: int | None = int(vocab_size) if vocab_size is not None else None
        self.top_k: int = int(top_k)
        self.total_freq: int = int(total_freq)
        self._cdf_buf: torch.Tensor | None = None
        self._rows_cache: tuple[int, torch.device, torch.Tensor] | None = None
        self._inv_tok_cache: tuple[int, torch.device, torch.Tensor] | None = None
        self._esc_cache: tuple[int, int, torch.device, torch.Tensor] | None = None

    def _get_cdf_buf(self, B: int, M: int, device: torch.device) -> torch.Tensor:
        if (
            self._cdf_buf is None
            or self._cdf_buf.shape != (B, M + 1)
            or self._cdf_buf.device != device
        ):
            self._cdf_buf = torch.empty((B, M + 1), dtype=torch.int32, device=device)
            self._cdf_buf[:, 0] = 0
        return self._cdf_buf

    def _get_rows(self, B: int, device: torch.device) -> torch.Tensor:
        if self._rows_cache is None or self._rows_cache[0] != B or self._rows_cache[1] != device:
            self._rows_cache = (B, device, torch.arange(B, dtype=torch.long, device=device))
        return self._rows_cache[2]

    def _get_esc_vec(self, B: int, escape_sym: int, device: torch.device) -> torch.Tensor:
        if (
            self._esc_cache is None
            or self._esc_cache[0] != B
            or self._esc_cache[1] != escape_sym
            or self._esc_cache[2] != device
        ):
            self._esc_cache = (B, escape_sym, device, torch.full((B,), escape_sym, dtype=torch.long, device=device))
        return self._esc_cache[3]

    @torch.no_grad()
    def extract_topk(
        self,
        logits: torch.Tensor,
        *,
        inv_temps: Sequence[float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract exact `(top_vals [B, K], top_idx [B, K], log_z [B, 1], scaled_logits_f32 [B, V])`.

        `K = min(self.top_k, V)`. Sorted descending for cache-friendly CDF layout.
        """
        x = logits.unsqueeze(0) if logits.ndim == 1 else logits
        if x.ndim != 2:
            raise ValueError(f"Expected 1D or 2D logits, got shape {tuple(logits.shape)}")
        B, V = int(x.shape[0]), int(x.shape[1])
        if self.vocab_size is None:
            self.vocab_size = V
        K = min(self.top_k, V)
        dev = x.device

        xf = x.float()
        if inv_temps is not None and any(abs(float(v) - 1.0) >= 1e-12 for v in inv_temps):
            inv_t = torch.tensor([float(v) for v in inv_temps], dtype=torch.float32, device=dev).view(B, 1)
            xf = xf * inv_t

        if self._inv_tok_cache is None or self._inv_tok_cache[0] != V or self._inv_tok_cache[1] != dev:
            self._inv_tok_cache = (
                V,
                dev,
                torch.arange(V - 1, -1, -1, dtype=torch.int64, device=dev).unsqueeze(0),
            )
        top_vals, top_idx = _deterministic_topk(xf, k=K, inv_tok_ids=self._inv_tok_cache[2])
        log_z = torch.logsumexp(xf, dim=-1, keepdim=True)
        return top_vals, top_idx, log_z, xf

    @torch.no_grad()
    def build_cdf_from_topk(
        self,
        top_vals: torch.Tensor,
        top_idx: torch.Tensor,
        log_z: torch.Tensor,
        *,
        vocab_size: int | None = None,
        suffix_queries: Sequence[tuple[int | None, int, int, float]] | None = None,
        suffix_recency_weights: Sequence[tuple[float, float]] | None = None,
        scaled_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the tiny `[B, table_k + 2]` int32 CDF & `[B, table_k]` token-ID table from
        `(top_vals, top_idx, log_z)`.

        When `suffix_queries` is `None`:
          - `table_k = K`, `ESCAPE_SYM = K`, CDF shape `[B, K + 2]`.
        When `suffix_queries` is provided:
          - `table_k = K + 2`, `ESCAPE_SYM = K + 2`, CDF shape `[B, K + 4]` (2 extra boost slots
            so out-of-top-K suffix/LZ77 predictions are promoted cleanly with ZERO `[B, V]` buffers!).
        """
        B, K = int(top_vals.shape[0]), int(top_vals.shape[1])
        dev = top_vals.device
        V = int(vocab_size) if vocab_size is not None else (self.vocab_size or K)

        p_top = torch.exp(top_vals.float() - log_z.float())  # [B, K]
        p_tail = (1.0 - p_top.sum(dim=-1, keepdim=True)).clamp(min=1e-6)  # [B, 1]

        if suffix_queries is not None:
            table_k = K + 2
            escape_sym = table_k
            table_idx = torch.full((B, table_k), -1, dtype=torch.long, device=dev)
            table_idx[:, :K] = top_idx
            table_probs = torch.zeros((B, table_k + 1), dtype=torch.float32, device=dev)
            table_probs[:, :K] = p_top
            table_probs[:, escape_sym : escape_sym + 1] = p_tail

            scales = [1.0] * B
            cand_ids = [[-1, -1] for _ in range(B)]
            cand_ws = [[0.0, 0.0] for _ in range(B)]
            any_match = False

            for b in range(B):
                k_match, c1, c2, alpha = suffix_queries[b]
                if k_match is None or alpha <= 0.0:
                    continue
                any_match = True
                scales[b] = 1.0 - float(alpha)
                if c2 < 0 or c2 == c1:
                    if 0 <= c1 < V:
                        cand_ids[b][0] = int(c1)
                        cand_ws[b][0] = float(alpha)
                else:
                    w1, w2 = suffix_recency_weights[b] if suffix_recency_weights is not None else (0.75, 0.25)
                    if 0 <= c1 < V:
                        cand_ids[b][0] = int(c1)
                        cand_ws[b][0] = float(alpha) * float(w1)
                    if 0 <= c2 < V:
                        cand_ids[b][1] = int(c2)
                        cand_ws[b][1] = float(alpha) * float(w2)

            if any_match:
                rows = self._get_rows(B, dev)
                scales_t = torch.tensor(scales, dtype=torch.float32, device=dev).view(B, 1)
                table_probs.mul_(scales_t)
                cid_t = torch.tensor(cand_ids, dtype=torch.long, device=dev)       # [B, 2]
                cw_t = torch.tensor(cand_ws, dtype=torch.float32, device=dev)      # [B, 2]

                # Vectorized match lookup against top_idx [B, K] (zero per-row host sync!)
                matches = top_idx.unsqueeze(1) == cid_t.unsqueeze(-1)              # [B, 2, K]
                found = matches.any(dim=-1)                                        # [B, 2]
                pos = matches.to(torch.int64).argmax(dim=-1)                       # [B, 2]

                for j in (0, 1):
                    cj = cid_t[:, j]
                    wj = cw_t[:, j]
                    valid = (cj >= 0) & (wj > 0.0)
                    hit = valid & found[:, j]
                    miss = valid & (~found[:, j])

                    if bool(hit.any().item()):
                        r_h = rows[hit]
                        p_h = pos[hit, j]
                        table_probs.index_put_((r_h, p_h), wj[hit], accumulate=True)

                    if bool(miss.any().item()):
                        r_m = rows[miss]
                        c_m = cj[miss]
                        slot_col = K + j
                        table_idx[r_m, slot_col] = c_m
                        extra_p = wj[miss]
                        if scaled_logits is not None:
                            p_llm_c = torch.exp(scaled_logits[r_m, c_m] - log_z[r_m, 0]) * scales_t[r_m, 0]
                            extra_p = extra_p + p_llm_c
                            table_probs[r_m, escape_sym] = (table_probs[r_m, escape_sym] - p_llm_c).clamp(min=1e-6)
                        table_probs[r_m, slot_col] = extra_p
        else:
            table_k = K
            table_idx = top_idx
            table_probs = torch.cat((p_top, p_tail), dim=-1)  # [B, K + 1]

        M = table_k + 1  # number of coded symbols including ESCAPE_SYM
        total = self.total_freq
        if total < M:
            raise ValueError(f"total_freq ({total}) must be >= table symbols ({M})")
        budget = total - M
        cdf = self._get_cdf_buf(B, M, dev)

        # Normalize probabilities cleanly so sum == 1.0 even after tail clamp / suffix mix
        p_sum = table_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        table_probs.div_(p_sum)

        if budget >= 1024:
            safe_margin = 2e-4 if budget >= 10000 else 2e-3
            safe_scale = float(budget) * (1.0 - safe_margin)
            freq = (table_probs * safe_scale).to(torch.int32)
            freq.add_(1)
            torch.cumsum(freq, dim=-1, dtype=torch.int32, out=cdf[:, 1:])
            cdf[:, -1] = total
        else:
            p_cpu = table_probs.detach().to(device="cpu", dtype=torch.float64)
            freq_cpu = torch.floor(p_cpu * float(budget)).to(torch.int32).clamp(min=0) + 1
            for b in range(B):
                rem = total - int(freq_cpu[b].sum().item())
                if rem > 0:
                    freq_cpu[b, int(p_cpu[b].argmax().item())] += rem
                elif rem < 0:
                    need = -rem
                    order = torch.argsort(freq_cpu[b], descending=True)
                    for idx_t in order:
                        if need <= 0:
                            break
                        ii = int(idx_t.item())
                        take = min(need, int(freq_cpu[b, ii].item()) - 1)
                        freq_cpu[b, ii] -= take
                        need -= take
            torch.cumsum(freq_cpu.to(dev), dim=-1, dtype=torch.int32, out=cdf[:, 1:])

        return cdf, table_idx

    @torch.no_grad()
    def build_cdf(
        self,
        logits: torch.Tensor,
        *,
        inv_temps: Sequence[float] | None = None,
        suffix_queries: Sequence[tuple[int | None, int, int, float]] | None = None,
        suffix_recency_weights: Sequence[tuple[float, float]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One-call convenience: extract top-K + `log_Z` from `logits [B, V]` and build tiny CDF."""
        x = logits.unsqueeze(0) if logits.ndim == 1 else logits
        V = int(x.shape[-1])
        top_vals, top_idx, log_z, xf = self.extract_topk(x, inv_temps=inv_temps)
        return self.build_cdf_from_topk(
            top_vals,
            top_idx,
            log_z,
            vocab_size=V,
            suffix_queries=suffix_queries,
            suffix_recency_weights=suffix_recency_weights,
            scaled_logits=xf if suffix_queries is not None else None,
        )

    @torch.no_grad()
    def encode_batch(
        self,
        encoders: Sequence[RangeEncoder],
        syms: Sequence[int],
        active_mask: Sequence[bool],
        cdf: torch.Tensor,
        table_idx: torch.Tensor,
        *,
        vocab_size: int | None = None,
    ) -> tuple[list[tuple[int, int]], list[bool]]:
        """Encode `B` active tokens using the tiny `[B, table_k + 2]` CDF + exact uniform escape.

        Transfers only `B * 3` int32s (`384 bytes` at `B = 32`) from GPU -> CPU!
        """
        B = len(encoders)
        V = int(vocab_size) if vocab_size is not None else int(self.vocab_size or 0)
        if V < 1:
            raise ValueError("vocab_size must be set before encode_batch")
        dev = cdf.device
        rows = self._get_rows(B, dev)
        escape_sym = int(table_idx.shape[1])
        esc_vec = self._get_esc_vec(B, escape_sym, dev)

        sym_t = torch.tensor(syms, dtype=torch.long, device=dev)
        matches = table_idx == sym_t.unsqueeze(1)  # [B, table_k]
        found = matches.any(dim=-1)                # [B]
        rank = torch.where(found, matches.to(torch.int64).argmax(dim=-1), esc_vec)
        triples_t = torch.stack((rank.to(torch.int32), cdf[rows, rank], cdf[rows, rank + 1]), dim=-1)
        triples: list[list[int]] = triples_t.to("cpu").tolist()

        total = self.total_freq
        out_pairs: list[tuple[int, int]] = [None] * B  # type: ignore[list-item]
        escaped_flags: list[bool] = [False] * B
        for b in range(B):
            row_b = triples[b]
            r, lo, hi = row_b[0], row_b[1], row_b[2]
            out_pairs[b] = (lo, hi)
            if active_mask[b]:
                enc_b = encoders[b]
                enc_b.encode_freq(lo, hi, total)
                if r == escape_sym:
                    y_b = int(syms[b])
                    if not (0 <= y_b < V):
                        raise ValueError(f"Token id {y_b} out of range [0, {V})")
                    enc_b.encode_freq(y_b, y_b + 1, V)
                    escaped_flags[b] = True
        return out_pairs, escaped_flags

    @torch.no_grad()
    def decode_batch(
        self,
        decoders: Sequence[FastRangeDecoder],
        active_mask: Sequence[bool],
        cdf: torch.Tensor,
        table_idx: torch.Tensor,
        *,
        vocab_size: int | None = None,
    ) -> tuple[list[int], list[tuple[int, int]], list[bool]]:
        """Decode `B` active tokens via ONE vectorized GPU `searchsorted` over `1,026` entries!

        Transfers only `B` ints CPU->GPU (`256 bytes` at `B=64`) and `B * 4` ints GPU->CPU (`1 KB` at `B=64`)!
        """
        B = len(decoders)
        V = int(vocab_size) if vocab_size is not None else int(self.vocab_size or 0)
        if V < 1:
            raise ValueError("vocab_size must be set before decode_batch")
        dev = cdf.device
        total = self.total_freq
        rows = self._get_rows(B, dev)
        escape_sym = int(table_idx.shape[1])
        M = int(cdf.shape[-1]) - 1

        scaled_vals = [decoders[b].peek_scaled(total) if active_mask[b] else 0 for b in range(B)]
        scaled_t = torch.tensor(scaled_vals, dtype=torch.int32, device=dev).unsqueeze(1)
        idx_t = (torch.searchsorted(cdf, scaled_t, right=True).squeeze(1) - 1).clamp_(0, M - 1)
        safe_idx = idx_t.clamp(max=escape_sym - 1)
        tok_lookup = table_idx[rows, safe_idx]
        quads_t = torch.stack(
            (idx_t.to(torch.int32), cdf[rows, idx_t], cdf[rows, idx_t + 1], tok_lookup.to(torch.int32)),
            dim=-1,
        )
        quads: list[list[int]] = quads_t.to("cpu").tolist()

        syms: list[int] = [0] * B
        pairs: list[tuple[int, int]] = [None] * B  # type: ignore[list-item]
        escaped_flags: list[bool] = [False] * B
        for b in range(B):
            row_b = quads[b]
            r, lo, hi, tok_id = row_b[0], row_b[1], row_b[2], row_b[3]
            pairs[b] = (lo, hi)
            if not active_mask[b]:
                continue
            dec_b = decoders[b]
            dec_b.consume_freq(lo, hi, total)
            if r < escape_sym:
                syms[b] = tok_id
            else:
                y_b = dec_b.peek_scaled(V)
                dec_b.consume_freq(y_b, y_b + 1, V)
                syms[b] = y_b
                escaped_flags[b] = True
        return syms, pairs, escaped_flags


def _observe_suffix_mixers_from_topk_pairs(
    mixers: Sequence[CausalSuffixMatchMixer],
    queries: Sequence[tuple[int | None, int, int, float]],
    syms: Sequence[int],
    lo_hi_pairs: Sequence[tuple[int, int]],
    escaped_flags: Sequence[bool],
    active_mask: Sequence[bool],
    total_freq: int,
    vocab_size: int,
) -> None:
    """Strictly causal post-step update for `B` suffix mixers (100% identical on encode & decode!)."""
    inv_total = 1.0 / float(total_freq)
    inv_v = 1.0 / float(max(1, vocab_size))
    for b, mixer in enumerate(mixers):
        if not active_mask[b]:
            continue
        tid = int(syms[b])
        q = queries[b]
        k_match, c1, c2, alpha = q
        lo, hi = lo_hi_pairs[b]
        p_sym = max(1e-15, float(hi - lo) * inv_total)
        p_mix_est = max(1e-15, p_sym * inv_v) if escaped_flags[b] else p_sym
        if k_match is not None and alpha > 0.0:
            p_m = 0.0
            if c2 < 0 or c2 == c1:
                if tid == c1:
                    p_m = 1.0
            else:
                if tid == c1:
                    p_m = mixer.recency_w1
                elif tid == c2:
                    p_m = mixer.recency_w2
            if p_m > 0.0:
                p_llm_est = max(1e-15, (p_mix_est - alpha * p_m) / max(1e-9, 1.0 - alpha))
            else:
                p_llm_est = p_mix_est
        else:
            p_llm_est = p_mix_est
        mixer.observe(tid, p_llm_est, q)


# ---------------------------------------------------------------------------
# 3. High-Batch `B = 8..96` Multi-Stream StaticCache + Fused TopK CUDAGraph Engine
# ---------------------------------------------------------------------------


def _infer_vocab_size(model: Any) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "vocab_size"):
        return int(cfg.vocab_size)
    head = getattr(model, "lm_head", None)
    if head is not None:
        if hasattr(head, "out_features"):
            return int(head.out_features)
        if hasattr(head, "weight") and isinstance(head.weight, torch.Tensor):
            return int(head.weight.shape[0])
    raise AttributeError(f"Cannot infer vocab_size from {type(model).__name__}")


@contextlib.contextmanager
def _deterministic_zero_repeat_gqa_sdpa():
    """Temporarily replace `F.scaled_dot_product_attention` during `L_q = 1` CUDAGraph capture
    with 100% deterministic, zero-`repeat_interleave` GQA math attention!

    Avoids BOTH:
      1. PyTorch `mem_efficient_sdp` Split-K non-determinism across `L_kv > 128` (`t = 129`), AND
      2. PyTorch `SDPBackend.MATH`'s `repeat_interleave(G)` (`4x` memory bandwidth & `+570 MB`
         VRAM WDDM spill at `B = 64`!).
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
        if q.ndim == 4 and int(q.shape[-2]) == 1 and k.ndim == 4 and v.ndim == 4 and dropout_p == 0.0:
            B_, Hq, _, D_ = q.shape
            Hkv = int(k.shape[1])
            if Hkv > 0 and Hq % Hkv == 0:
                G = Hq // Hkv
                sc = (1.0 / math.sqrt(float(D_))) if scale is None else float(scale)
                qg = q.view(B_, Hkv, G, D_)
                scores = torch.matmul(qg, k.transpose(-1, -2)) * sc
                if attn_mask is not None:
                    m = attn_mask
                    if m.ndim == 4 and int(m.shape[1]) == Hq:
                        m = m.view(B_, Hkv, G, -1)
                    if m.dtype == torch.bool:
                        scores = scores.masked_fill(~m, float("-inf"))
                    else:
                        scores = scores + m
                probs = torch.softmax(scores.float(), dim=-1).to(v.dtype)
                return torch.matmul(probs, v).view(B_, Hq, 1, D_)
        return orig(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
        )

    F.scaled_dot_product_attention = _det_sdpa  # type: ignore[assignment]
    try:
        yield
    finally:
        F.scaled_dot_product_attention = orig  # type: ignore[assignment]


@torch.no_grad()
def create_turbo_qwen35_cudagraph_decode_step(
    model: nn.Module,
    static_cache: Any,
    *,
    max_cache_len: int,
    batch_size: int,
    dtype: torch.dtype = torch.bfloat16,
    fused_topk: int = 0,
    total_freq: int = DEFAULT_TOTAL_FREQ,
) -> Any:
    """High-batch (`B = 8..96`) VRAM-optimized `CUDAGraph` capture for hybrid `Qwen3.5-4B`.

    Two critical systems upgrades over `create_qwen35_cudagraph_decode_step` (without modifying it!):
      1. **CPU-offloaded pre-capture GDN state snapshot (immediately freed after capture!):**
         Saves **`1.61 GB` VRAM at `B=64`** and **`2.42 GB` VRAM at `B=96`** so ultra-high-batch
         decompression fits comfortably inside an 8 GB RTX 4070 (`8,188 MiB`)!
      2. **Optional Fused On-Graph `TopK-1024 + logsumexp + int32 Tiny CDF` (`fused_topk > 0`):**
         Fuses `lm_head -> topk -> logsumexp -> p_top/p_tail -> int32 cumsum` directly inside the
         single CUDAGraph replay — zero extra kernel launches, returning `(g_cdf, g_top_idx, g_top_vals, g_log_z)`!
    """
    dev = (
        next(model.lm_head.buffers()).device
        if len(list(model.lm_head.buffers())) > 0
        else next(model.lm_head.parameters()).device
    )
    B = int(batch_size)
    H = int(model.config.hidden_size)
    max_len = int(max_cache_len)
    vocab_size = int(model.config.vocab_size)
    use_fused_cdf = int(fused_topk) > 0 and (int(total_freq) - (min(int(fused_topk), vocab_size) + 1)) >= 1024

    g_embeds = torch.zeros((B, 1, H), dtype=dtype, device=dev)
    g_text_pos = torch.zeros((B, 1), dtype=torch.long, device=dev)
    g_mrope_pos = torch.zeros((3, B, 1), dtype=torch.long, device=dev)
    scratch_slot = max(0, max_len - 1)
    g_cpos = torch.full((1,), scratch_slot, dtype=torch.long, device=dev)
    g_full_mask = torch.zeros((B, 1, 1, max_len), dtype=torch.bool, device=dev)
    g_full_mask[..., 0] = True
    kv_idx = torch.arange(max_len, device=dev, dtype=torch.long).view(1, 1, 1, -1)

    g_logits: torch.Tensor | None = None
    g_cdf: torch.Tensor | None = None
    g_top_idx: torch.Tensor | None = None
    g_top_vals: torch.Tensor | None = None
    g_log_z: torch.Tensor | None = None
    K = min(int(fused_topk), vocab_size) if use_fused_cdf else 0
    safe_scale = 0.0
    g_inv_tok_ids = (
        torch.arange(vocab_size - 1, -1, -1, dtype=torch.int64, device=dev).unsqueeze(0)
        if use_fused_cdf
        else None
    )
    if use_fused_cdf:
        M = K + 1
        budget = int(total_freq) - M
        safe_margin = 2e-4 if budget >= 10000 else 2e-3
        safe_scale = float(budget) * (1.0 - safe_margin)
        g_cdf = torch.zeros((B, M + 1), dtype=torch.int32, device=dev)
        g_top_idx = torch.zeros((B, K), dtype=torch.long, device=dev)
        g_top_vals = torch.zeros((B, K), dtype=torch.float32, device=dev)
        g_log_z = torch.zeros((B, 1), dtype=torch.float32, device=dev)
    else:
        g_logits = torch.zeros((B, vocab_size), dtype=dtype, device=dev)

    # Snapshot ALL StaticCache layer states to CPU (0 GPU VRAM overhead at B=64/96!)
    saved_full_cumlens: list[tuple[Any, torch.Tensor]] = []
    saved_gdn_states_cpu: list[tuple[Any, torch.Tensor, torch.Tensor, bool]] = []
    for layer in static_cache.layers:
        if hasattr(layer, "cumulative_length") and getattr(layer, "is_initialized", False):
            saved_full_cumlens.append((layer, layer.cumulative_length.detach().cpu().clone()))
        if hasattr(layer, "conv_states"):
            cs_attr = layer.conv_states
            rs_attr = layer.recurrent_states
            if isinstance(cs_attr, (list, dict)):
                cs = cs_attr[0] if (0 in cs_attr if isinstance(cs_attr, dict) else len(cs_attr) > 0) else None
                rs = rs_attr[0] if (0 in rs_attr if isinstance(rs_attr, dict) else len(rs_attr) > 0) else None
                if cs is not None and rs is not None:
                    saved_gdn_states_cpu.append((layer, cs.detach().cpu().clone(), rs.detach().cpu().clone(), True))
            elif isinstance(cs_attr, torch.Tensor) and isinstance(rs_attr, torch.Tensor):
                saved_gdn_states_cpu.append((layer, cs_attr.detach().cpu().clone(), rs_attr.detach().cpu().clone(), False))

    def _restore_states() -> None:
        for layer, sv_cpu in saved_full_cumlens:
            layer.cumulative_length.copy_(sv_cpu.to(dev))
        for layer, cs_cpu, rs_cpu, is_seq in saved_gdn_states_cpu:
            if is_seq:
                layer.conv_states[0].copy_(cs_cpu.to(dev))
                layer.recurrent_states[0].copy_(rs_cpu.to(dev))
            else:
                layer.conv_states.copy_(cs_cpu.to(dev))
                layer.recurrent_states.copy_(rs_cpu.to(dev))

    def _reset_to_scratch() -> None:
        g_cpos.fill_(scratch_slot)
        for layer, _ in saved_full_cumlens:
            layer.cumulative_length.fill_(scratch_slot)

    layer_types = model.config.layer_types
    dec_layers = model.model.layers

    def _body() -> None:
        pos_emb = model.model.rotary_emb(g_embeds, g_mrope_pos)
        h = g_embeds
        for i, dec in enumerate(dec_layers):
            amask = g_full_mask if layer_types[i] == "full_attention" else None
            h = dec(
                h,
                position_embeddings=pos_emb,
                attention_mask=amask,
                position_ids=g_text_pos,
                past_key_values=static_cache,
                use_cache=True,
                cache_position=g_cpos,
            )
        h = model.model.norm(h)
        lg = model.lm_head(h[:, -1:, :])[:, -1, :]
        if use_fused_cdf and g_cdf is not None and g_top_idx is not None and g_top_vals is not None and g_log_z is not None:
            lg_f = lg.float()
            tv, ti = _deterministic_topk(lg_f, k=K, inv_tok_ids=g_inv_tok_ids)
            lz = torch.logsumexp(lg_f, dim=-1, keepdim=True)
            g_top_vals.copy_(tv)
            g_top_idx.copy_(ti)
            g_log_z.copy_(lz)
            p_top = torch.exp(tv - lz)
            p_tail = (1.0 - p_top.sum(dim=-1, keepdim=True)).clamp(min=1e-6)
            tprobs = torch.cat((p_top, p_tail), dim=-1)
            tprobs.div_(tprobs.sum(dim=-1, keepdim=True).clamp(min=1e-12))
            freq = (tprobs * safe_scale).to(torch.int32)
            freq.add_(1)
            torch.cumsum(freq, dim=-1, dtype=torch.int32, out=g_cdf[:, 1:])
            g_cdf[:, -1].fill_(int(total_freq))
        else:
            assert g_logits is not None
            g_logits.copy_(lg)

    with _deterministic_zero_repeat_gqa_sdpa():
        for _ in range(3):
            _reset_to_scratch()
            _body()
        torch.cuda.synchronize(dev)

        _reset_to_scratch()
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _body()
        torch.cuda.synchronize(dev)

    _restore_states()
    # Immediately release CPU snapshots (0 retained GPU or CPU snapshot overhead!)
    saved_full_cumlens.clear()
    saved_gdn_states_cpu.clear()

    _keepalive = (
        g_embeds, g_text_pos, g_mrope_pos, g_cpos, g_full_mask, kv_idx,
        g_logits, g_cdf, g_top_idx, g_top_vals, g_log_z, g_inv_tok_ids, static_cache,
    )

    def _replay(tok_ids: torch.LongTensor, text_pos: torch.LongTensor, cpos_val: int) -> Any:
        _ = _keepalive
        emb = model.model.embed_tokens(tok_ids)
        g_embeds.copy_(emb)
        g_text_pos.copy_(text_pos)
        g_mrope_pos.copy_(text_pos.unsqueeze(0).expand(3, -1, -1))
        g_cpos.fill_(int(cpos_val))
        g_full_mask.copy_(kv_idx <= int(cpos_val))
        graph.replay()
        if use_fused_cdf:
            return g_cdf, g_top_idx, g_top_vals, g_log_z
        return g_logits

    return _replay


class _TurboStepEngine:
    """High-batch (`B = 1..96+`) autoregressive stepper for BOTH:
      - Real `Qwen3.5-4B` `StaticCache + Turbo CUDAGraph` (CPU-offloaded GDN snapshot + optional
        fused on-graph `TopK-1024` tiny CDF!)
      - Exact eager stepping on CUDA or CPU mock CausalLMs!
    """

    def __init__(
        self,
        model: Any,
        init_ids: torch.LongTensor,
        *,
        max_new_steps: int,
        use_cudagraph: bool = True,
        cache_margin: int = 32,
        fused_topk: int = 0,
        total_freq: int = DEFAULT_TOTAL_FREQ,
    ) -> None:
        self.model = model
        self.dev = _infer_model_device(model)
        self.B, self.L0 = int(init_ids.shape[0]), int(init_ids.shape[1])
        self.use_cudagraph = bool(use_cudagraph) and _can_use_qwen35_cudagraph(model, self.dev)
        self.fused_topk: int = int(fused_topk) if self.use_cudagraph else 0
        self.total_freq: int = int(total_freq)
        self._cg_step: Any = None
        self._pkv: Any = None
        self._cpos: int = self.L0
        self._cur_pos = torch.full((self.B, 1), self.L0 - 1, dtype=torch.long, device=self.dev)
        self._tok_buf = torch.empty((self.B, 1), dtype=torch.long, device=self.dev)
        self.graph_capture_s: float = 0.0
        self.init_prefill_s: float = 0.0
        self.max_cache_len: int = 0
        self.cur_fused_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        init_dev = init_ids.to(device=self.dev, dtype=torch.long).contiguous()
        pos_pre = (
            torch.arange(self.L0, dtype=torch.long, device=self.dev)
            .unsqueeze(0)
            .expand(self.B, -1)
            .contiguous()
        )

        t0 = time.perf_counter()
        if self.use_cudagraph:
            from transformers.cache_utils import StaticCache

            # Tight VRAM-safe cache size: for L0=1 & cache_margin=32 -> 2080 (B=8), 1056 (B=16), 544 (B=32/64)
            pad_slots = max(16, int(cache_margin) - self.L0)
            max_cache_len = self.L0 + max(1, int(max_new_steps)) + pad_slots
            self.max_cache_len = max_cache_len

            sc = StaticCache(config=model.config, max_cache_len=max_cache_len)
            next_logits, self._pkv = _forward_prefill_last_logits(
                model, init_dev, pos_pre, sc, use_static_cache=True
            )
            torch.cuda.synchronize(self.dev)
            self.init_prefill_s = time.perf_counter() - t0

            t_cg0 = time.perf_counter()
            self._cg_step = create_turbo_qwen35_cudagraph_decode_step(
                model,
                sc,
                max_cache_len=max_cache_len,
                batch_size=self.B,
                dtype=next_logits.dtype,
                fused_topk=self.fused_topk,
                total_freq=self.total_freq,
            )
            torch.cuda.synchronize(self.dev)
            self.graph_capture_s = time.perf_counter() - t_cg0
        else:
            next_logits, self._pkv = _forward_prefill_last_logits(
                model, init_dev, pos_pre, None, use_static_cache=False
            )
            if self.dev.type == "cuda":
                torch.cuda.synchronize(self.dev)
            self.init_prefill_s = time.perf_counter() - t0

        self.cur_logits: torch.Tensor = next_logits

    @torch.no_grad()
    def step(self, next_token_ids: Sequence[int]) -> Any:
        """Advance all `B` streams by 1 token.

        When `self.fused_topk > 0` (CUDA fused mode), updates `self.cur_fused_out`
        `(g_cdf, g_top_idx, g_top_vals, g_log_z)` directly from the single CUDAGraph replay!
        Otherwise updates and returns `self.cur_logits [B, V]`.
        """
        self._cur_pos.add_(1)
        self._tok_buf.copy_(torch.tensor(next_token_ids, dtype=torch.long, device=self.dev).view(self.B, 1))
        if self.use_cudagraph:
            assert self._cg_step is not None
            out = self._cg_step(self._tok_buf, self._cur_pos, self._cpos)
            self._cpos += 1
            if self.fused_topk > 0:
                self.cur_fused_out = out
                return out
            self.cur_logits = out
            return self.cur_logits

        if hasattr(self.model, "model") and hasattr(self.model, "lm_head"):
            out_m = self.model.model(
                input_ids=self._tok_buf,
                position_ids=self._cur_pos,
                past_key_values=self._pkv,
                use_cache=True,
            )
            self._pkv = out_m.past_key_values
            self.cur_logits = self.model.lm_head(out_m.last_hidden_state[:, -1:, :])[:, -1, :]
            self._cpos += 1
            return self.cur_logits

        kwargs: dict[str, Any] = {
            "input_ids": self._tok_buf,
            "position_ids": self._cur_pos,
            "past_key_values": self._pkv,
            "use_cache": True,
        }
        try:
            out = self.model(**kwargs, logits_to_keep=1)
        except TypeError:
            out = self.model(**kwargs)
        self._pkv = out.past_key_values
        self.cur_logits = out.logits[:, -1, :]
        self._cpos += 1
        return self.cur_logits

    def close(self) -> None:
        self._cg_step = None
        self._pkv = None
        self.cur_logits = torch.empty(0)
        self.cur_fused_out = None


# ---------------------------------------------------------------------------
# 4. Turbo Multi-Stream Lossless Codec (`TurboCodecConfig` & `TurboBatchedQwen35Codec`)
# ---------------------------------------------------------------------------


@dataclass
class TurboCodecConfig:
    """Configuration for Stage D-8 Turbo Multi-Stream Bit-Exact Lossless Codec."""

    n_streams: int = 16
    top_k: int = 1024  # >0: TopKFastGPUCDF(K=top_k); 0: full-V FastVectorizedCDF reference
    prefix_len: int = 0
    mode: str = "exact_symmetric_cg"  # "exact_symmetric_cg" | "eager"
    use_cudagraph: bool = True
    use_causal_temp: bool = False
    temp_update_every: int = 64
    use_suffix_mixer: bool = False
    freq_bits: int = DEFAULT_FREQ_BITS
    bos_token_id: int = 0
    cache_margin: int = 32
    logic_pruned: bool = False

    def resolved_use_cudagraph(self) -> bool:
        if self.mode == "eager":
            return False
        return bool(self.use_cudagraph)

    def to_flags(self) -> int:
        flags = 0
        if self.use_causal_temp:
            flags |= FLAG_T_CAUSAL_TEMP
        if self.use_suffix_mixer:
            flags |= FLAG_T_SUFFIX_MIXER
        if self.mode == "exact_symmetric_cg":
            flags |= FLAG_T_SYMMETRIC_CG
        if self.prefix_len > 0:
            flags |= FLAG_T_SHARED_PREFIX
        if self.top_k > 0:
            flags |= FLAG_T_TOPK_CDF
        if self.logic_pruned:
            flags |= FLAG_T_LOGIC_PRUNED
        return flags


@torch.no_grad()
def _encode_prefix_stream_turbo(
    model: Any,
    prefix_tokens: Sequence[int],
    *,
    bos_token_id: int,
    vocab_size: int,
    top_k: int,
    freq_bits: int,
    use_cudagraph: bool,
) -> tuple[bytes, float, int]:
    """Losslessly compress optional shared prefix (`P` tokens) on `B=1` using matching CDF mode."""
    P = len(prefix_tokens)
    if P == 0:
        return b"", 0.0, 0
    dev = _infer_model_device(model)
    total_freq = 1 << int(freq_bits)
    enc = RangeEncoder()
    use_topk = int(top_k) > 0
    topk_cdf = TopKFastGPUCDF(vocab_size=vocab_size, top_k=int(top_k), total_freq=total_freq) if use_topk else None
    full_cdf = FastVectorizedCDF(total_freq=total_freq) if not use_topk else None

    init_ids = torch.tensor([[int(bos_token_id)]], dtype=torch.long, device=dev)
    engine = _TurboStepEngine(model, init_ids, max_new_steps=P, use_cudagraph=use_cudagraph)
    shannon_bits = 0.0
    esc_count = 0
    try:
        for t in range(P):
            tok_id = int(prefix_tokens[t])
            lg = engine.cur_logits  # [1, V]
            log_p = F.log_softmax(lg.float(), dim=-1)
            shannon_bits += float(-log_p[0, tok_id].item() / math.log(2.0))
            if use_topk and topk_cdf is not None:
                cdf, tbl_idx = topk_cdf.build_cdf(lg)
                _, esc = topk_cdf.encode_batch([enc], [tok_id], [True], cdf, tbl_idx, vocab_size=vocab_size)
                if esc[0]:
                    esc_count += 1
            else:
                assert full_cdf is not None
                cdf = full_cdf.build_cdf(lg, is_logits=True)
                full_cdf.encode_batch([enc], [tok_id], [True], cdf)
            if t < P - 1:
                engine.step([tok_id])
    finally:
        engine.close()
    return enc.finish(), shannon_bits, esc_count


@torch.no_grad()
def _decode_prefix_stream_turbo(
    model: Any,
    prefix_payload: bytes,
    *,
    prefix_len: int,
    bos_token_id: int,
    vocab_size: int,
    top_k: int,
    freq_bits: int,
    use_cudagraph: bool,
) -> tuple[list[int], int]:
    """Exact bit-for-bit inverse of `_encode_prefix_stream_turbo`."""
    P = int(prefix_len)
    if P == 0:
        return [], 0
    dev = _infer_model_device(model)
    total_freq = 1 << int(freq_bits)
    dec = FastRangeDecoder(prefix_payload)
    use_topk = int(top_k) > 0
    topk_cdf = TopKFastGPUCDF(vocab_size=vocab_size, top_k=int(top_k), total_freq=total_freq) if use_topk else None
    full_cdf = FastVectorizedCDF(total_freq=total_freq) if not use_topk else None

    init_ids = torch.tensor([[int(bos_token_id)]], dtype=torch.long, device=dev)
    engine = _TurboStepEngine(model, init_ids, max_new_steps=P, use_cudagraph=use_cudagraph)
    out: list[int] = []
    esc_count = 0
    try:
        for t in range(P):
            lg = engine.cur_logits
            if use_topk and topk_cdf is not None:
                cdf, tbl_idx = topk_cdf.build_cdf(lg)
                syms, _, esc = topk_cdf.decode_batch([dec], [True], cdf, tbl_idx, vocab_size=vocab_size)
                if esc[0]:
                    esc_count += 1
            else:
                assert full_cdf is not None
                cdf = full_cdf.build_cdf(lg, is_logits=True)
                syms, _ = full_cdf.decode_batch([dec], [True], cdf)
            tok_id = int(syms[0])
            out.append(tok_id)
            if t < P - 1:
                engine.step([tok_id])
    finally:
        engine.close()
    return out, esc_count


@torch.no_grad()
def compress_tokens_turbo(
    model: Any,
    token_ids: Sequence[int],
    cfg: TurboCodecConfig,
    *,
    raw_bytes_len: int | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Compress `token_ids` into a `.q35t` container using `B = 8 / 16 / 32` parallel streams +
    `TopKFastGPUCDF` (`K = 1024`) or Full-V reference (`top_k = 0`) in `exact_symmetric_cg` mode."""
    dev = _infer_model_device(model)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_total0 = time.perf_counter()

    B = int(cfg.n_streams)
    V = _infer_vocab_size(model)
    top_k = int(cfg.top_k)
    use_topk = top_k > 0
    total_freq = 1 << int(cfg.freq_bits)
    use_cg = cfg.resolved_use_cudagraph()
    bos_id = int(cfg.bos_token_id)

    prefix_toks, streams = split_tokens_for_streams(token_ids, B, prefix_len=int(cfg.prefix_len))
    P = len(prefix_toks)
    L = len(token_ids)
    stream_lens = [len(s) for s in streams]
    max_slen = max(stream_lens) if stream_lens else 0

    # 1. Encode optional shared prefix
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

    # 2. Initialize B encoders, CDF engine, and causal adapters
    encoders = [RangeEncoder() for _ in range(B)]
    topk_cdf = TopKFastGPUCDF(vocab_size=V, top_k=top_k, total_freq=total_freq) if use_topk else None
    full_cdf = FastVectorizedCDF(total_freq=total_freq) if not use_topk else None
    temps = (
        [CausalOnlineTemperature(update_every=int(cfg.temp_update_every)) for _ in range(B)]
        if cfg.use_causal_temp
        else None
    )
    mixers = [CausalSuffixMatchMixer() for _ in range(B)] if cfg.use_suffix_mixer else None
    if mixers is not None and P > 0:
        for m in mixers:
            _warm_suffix_mixer_with_prefix(m, prefix_toks)
    recency_ws = [(m.recency_w1, m.recency_w2) for m in mixers] if mixers is not None else None

    quant_cdf_bits = 0.0
    graph_capture_s = 0.0
    init_prefill_s = 0.0
    max_cache_len = 0
    cdf_total_s = 0.0
    model_step_s = 0.0
    t_body0 = time.perf_counter()

    if max_slen > 0:
        init_seq = [bos_id] + prefix_toks
        init_ids = torch.tensor(init_seq, dtype=torch.long, device=dev).unsqueeze(0).expand(B, -1).contiguous()
        use_fused_cg = bool(use_topk and (mixers is None) and (temps is None))
        engine = _TurboStepEngine(
            model,
            init_ids,
            max_new_steps=max_slen,
            use_cudagraph=use_cg,
            cache_margin=int(cfg.cache_margin),
            fused_topk=(top_k if use_fused_cg else 0),
            total_freq=total_freq,
        )
        graph_capture_s = engine.graph_capture_s
        init_prefill_s = engine.init_prefill_s
        max_cache_len = engine.max_cache_len
        log2_v = math.log2(float(V))
        min_slen = min(stream_lens)
        all_true_mask = [True] * B
        all_rows = list(range(B))

        try:
            for t in range(max_slen):
                if t < min_slen:
                    active = all_true_mask
                    syms = [streams[b][t] for b in range(B)]
                    rows_a = all_rows
                else:
                    active = [t < stream_lens[b] for b in range(B)]
                    syms = [streams[b][t] if active[b] else bos_id for b in range(B)]
                    rows_a = [b for b in range(B) if active[b]]

                t_c0 = time.perf_counter()
                if use_topk and topk_cdf is not None:
                    if engine.fused_topk > 0 and engine.cur_fused_out is not None:
                        cdf, tbl_idx, _tv, _lz = engine.cur_fused_out
                        lo_hi, esc_flags = topk_cdf.encode_batch(
                            encoders, syms, active, cdf, tbl_idx, vocab_size=V
                        )
                        for b in rows_a:
                            sf = max(1, lo_hi[b][1] - lo_hi[b][0])
                            bits_b = -math.log2(sf / float(total_freq))
                            if esc_flags[b]:
                                escape_count += 1
                                bits_b += log2_v
                            quant_cdf_bits += bits_b
                            shannon_bits += bits_b
                    else:
                        raw_lg = engine.cur_logits
                        inv_t = [1.0 / temps[b].temperature for b in range(B)] if temps is not None else None
                        queries = (
                            [mixers[b].lookup() if active[b] else (None, -1, -1, 0.0) for b in range(B)]
                            if mixers is not None
                            else None
                        )
                        top_vals, top_idx, log_z, xf = topk_cdf.extract_topk(raw_lg, inv_temps=inv_t)
                        if rows_a:
                            r_t = torch.tensor(rows_a, dtype=torch.long, device=dev)
                            s_t = torch.tensor([syms[b] for b in rows_a], dtype=torch.long, device=dev)
                            nll_nats = (log_z[r_t, 0] - xf[r_t, s_t]).clamp(min=0.0)
                            shannon_bits += float((nll_nats / math.log(2.0)).sum().item())

                        cdf, tbl_idx = topk_cdf.build_cdf_from_topk(
                            top_vals,
                            top_idx,
                            log_z,
                            vocab_size=V,
                            suffix_queries=queries,
                            suffix_recency_weights=recency_ws,
                            scaled_logits=xf if queries is not None else None,
                        )
                        lo_hi, esc_flags = topk_cdf.encode_batch(
                            encoders, syms, active, cdf, tbl_idx, vocab_size=V
                        )
                        for b in rows_a:
                            sf = max(1, lo_hi[b][1] - lo_hi[b][0])
                            bits_b = -math.log2(sf / float(total_freq))
                            if esc_flags[b]:
                                escape_count += 1
                                bits_b += log2_v
                            quant_cdf_bits += bits_b

                        if mixers is not None and queries is not None:
                            _observe_suffix_mixers_from_topk_pairs(
                                mixers, queries, syms, lo_hi, esc_flags, active, total_freq, V
                            )
                        if temps is not None:
                            _observe_causal_temps_batched(temps, raw_lg, syms, active)
                else:
                    assert full_cdf is not None
                    raw_lg = engine.cur_logits
                    probs, queries = _apply_temp_and_suffix_to_probs(
                        raw_lg, temps=temps, mixers=mixers, active_mask=active
                    )
                    if rows_a:
                        p_sel = probs[
                            torch.tensor(rows_a, dtype=torch.long, device=dev),
                            torch.tensor([syms[b] for b in rows_a], dtype=torch.long, device=dev),
                        ].clamp(min=1e-30)
                        shannon_bits += float((-torch.log2(p_sel)).sum().item())
                    cdf = full_cdf.build_cdf(probs, is_logits=False, assume_normalized=True, inplace_probs=True)
                    lo_hi = full_cdf.encode_batch(encoders, syms, active, cdf)
                    for b in rows_a:
                        sf = max(1, lo_hi[b][1] - lo_hi[b][0])
                        quant_cdf_bits += -math.log2(sf / float(total_freq))
                    if mixers is not None and queries is not None:
                        _observe_suffix_mixers_from_cdf_pairs(mixers, queries, syms, lo_hi, active, total_freq)
                    if temps is not None:
                        _observe_causal_temps_batched(temps, raw_lg, syms, active)
                cdf_total_s += time.perf_counter() - t_c0

                if t < max_slen - 1:
                    t_m0 = time.perf_counter()
                    engine.step(syms)
                    model_step_s += time.perf_counter() - t_m0
        finally:
            engine.close()

    stream_payloads = [enc.finish() for enc in encoders]
    bitstream = pack_q35t_container(
        flags=cfg.to_flags(),
        freq_bits=cfg.freq_bits,
        n_streams=B,
        top_k=top_k,
        vocab_size=V,
        total_tokens=L,
        prefix_tokens=P,
        bos_token_id=bos_id,
        temp_update_every=int(cfg.temp_update_every),
        stream_token_lens=stream_lens,
        prefix_payload=prefix_payload,
        stream_payloads=stream_payloads,
    )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    body_s = time.perf_counter() - t_body0
    total_s = time.perf_counter() - t_total0
    steady_s = max(1e-6, body_s - graph_capture_s - init_prefill_s)
    header_bytes = _Q35T_HEADER_SIZE + B * _Q35T_STREAM_ENTRY_SIZE
    payload_bytes = len(prefix_payload) + sum(len(p) for p in stream_payloads)
    payload_bits = payload_bytes * 8
    overhead_pct = 100.0 * (payload_bits - shannon_bits) / max(1e-9, shannon_bits) if L > 0 else 0.0

    stats: dict[str, Any] = {
        "mode": cfg.mode,
        "n_streams": B,
        "top_k": top_k,
        "vocab_size": V,
        "prefix_tokens": P,
        "n_tokens": L,
        "max_cache_len": max_cache_len,
        "use_cudagraph": bool(use_cg and _can_use_qwen35_cudagraph(model, dev)),
        "use_causal_temp": bool(cfg.use_causal_temp),
        "use_suffix_mixer": bool(cfg.use_suffix_mixer),
        "header_bytes": header_bytes,
        "prefix_payload_bytes": len(prefix_payload),
        "payload_bytes": payload_bytes,
        "total_compressed_bytes": len(bitstream),
        "shannon_bits": round(shannon_bits, 3),
        "quant_cdf_bits": round(quant_cdf_bits, 3),
        "coding_overhead_pct": round(overhead_pct, 4),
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
        "encode_cdf_ms_per_step": round(1000.0 * cdf_total_s / max(1, max_slen), 4),
        "encode_model_ms_per_step": round(1000.0 * model_step_s / max(1, max(1, max_slen - 1)), 4),
    }
    if raw_bytes_len is not None and raw_bytes_len > 0:
        stats["raw_bytes"] = int(raw_bytes_len)
        stats["compression_ratio"] = round(raw_bytes_len / max(1, len(bitstream)), 4)
        stats["bits_per_byte"] = round(8.0 * len(bitstream) / raw_bytes_len, 4)
        stats["encode_kb_s"] = round((raw_bytes_len / 1024.0) / max(1e-6, total_s), 2)
        stats["encode_steady_kb_s"] = round((raw_bytes_len / 1024.0) / steady_s, 2)
    return bitstream, stats


@torch.no_grad()
def decompress_tokens_turbo(
    model: Any,
    bitstream: bytes,
    *,
    use_cudagraph: bool | None = None,
    raw_bytes_len: int | None = None,
    cache_margin: int = 32,
) -> tuple[list[int], dict[str, Any]]:
    """Decompress a `.q35t` container using `B = 8 / 16 / 32` batched `StaticCache + CUDAGraph`
    + `TopKFastGPUCDF` (`K = 1024`) or Full-V reference (`top_k = 0`)."""
    dev = _infer_model_device(model)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_total0 = time.perf_counter()

    c = unpack_q35t_container(bitstream)
    B = c.n_streams
    V = c.vocab_size
    top_k = c.top_k
    use_topk = bool(c.flags & FLAG_T_TOPK_CDF) and (top_k > 0)
    P = c.prefix_tokens
    L = c.total_tokens
    bos_id = c.bos_token_id
    total_freq = 1 << c.freq_bits
    use_causal_temp = bool(c.flags & FLAG_T_CAUSAL_TEMP)
    use_suffix_mixer = bool(c.flags & FLAG_T_SUFFIX_MIXER)
    use_cg = bool(c.flags & FLAG_T_SYMMETRIC_CG) if use_cudagraph is None else bool(use_cudagraph)

    # 1. Decode optional shared prefix
    t_pref0 = time.perf_counter()
    prefix_toks, escape_count = _decode_prefix_stream_turbo(
        model,
        c.prefix_payload,
        prefix_len=P,
        bos_token_id=bos_id,
        vocab_size=V,
        top_k=(top_k if use_topk else 0),
        freq_bits=c.freq_bits,
        use_cudagraph=use_cg,
    )
    prefix_decode_s = time.perf_counter() - t_pref0

    # 2. Decode all B body streams in parallel
    decoders = [FastRangeDecoder(sp) for sp in c.stream_payloads]
    topk_cdf = TopKFastGPUCDF(vocab_size=V, top_k=top_k, total_freq=total_freq) if use_topk else None
    full_cdf = FastVectorizedCDF(total_freq=total_freq) if not use_topk else None
    temps = (
        [CausalOnlineTemperature(update_every=int(c.temp_update_every)) for _ in range(B)]
        if use_causal_temp
        else None
    )
    mixers = [CausalSuffixMatchMixer() for _ in range(B)] if use_suffix_mixer else None
    if mixers is not None and P > 0:
        for m in mixers:
            _warm_suffix_mixer_with_prefix(m, prefix_toks)
    recency_ws = [(m.recency_w1, m.recency_w2) for m in mixers] if mixers is not None else None

    streams_out: list[list[int]] = [[] for _ in range(B)]
    max_slen = max(c.stream_token_lens) if c.stream_token_lens else 0
    graph_capture_s = 0.0
    init_prefill_s = 0.0
    max_cache_len = 0
    cdf_total_s = 0.0
    model_step_s = 0.0
    t_body0 = time.perf_counter()

    if max_slen > 0:
        init_seq = [bos_id] + prefix_toks
        init_ids = torch.tensor(init_seq, dtype=torch.long, device=dev).unsqueeze(0).expand(B, -1).contiguous()
        use_fused_cg = bool(use_topk and (mixers is None) and (temps is None))
        engine = _TurboStepEngine(
            model,
            init_ids,
            max_new_steps=max_slen,
            use_cudagraph=use_cg,
            cache_margin=int(cache_margin),
            fused_topk=(top_k if use_fused_cg else 0),
            total_freq=total_freq,
        )
        graph_capture_s = engine.graph_capture_s
        init_prefill_s = engine.init_prefill_s
        max_cache_len = engine.max_cache_len
        min_slen = min(c.stream_token_lens)
        all_true_mask = [True] * B
        try:
            for t in range(max_slen):
                all_act = t < min_slen
                active = all_true_mask if all_act else [t < c.stream_token_lens[b] for b in range(B)]

                t_c0 = time.perf_counter()
                if use_topk and topk_cdf is not None:
                    if engine.fused_topk > 0 and engine.cur_fused_out is not None:
                        cdf, tbl_idx, _tv, _lz = engine.cur_fused_out
                        syms, _lo_hi, esc_flags = topk_cdf.decode_batch(
                            decoders, active, cdf, tbl_idx, vocab_size=V
                        )
                        if all_act:
                            step_syms = syms
                            for b in range(B):
                                streams_out[b].append(syms[b])
                                if esc_flags[b]:
                                    escape_count += 1
                        else:
                            step_syms = [syms[b] if active[b] else bos_id for b in range(B)]
                            for b in range(B):
                                if active[b]:
                                    streams_out[b].append(syms[b])
                                    if esc_flags[b]:
                                        escape_count += 1
                    else:
                        raw_lg = engine.cur_logits
                        inv_t = [1.0 / temps[b].temperature for b in range(B)] if temps is not None else None
                        queries = (
                            [mixers[b].lookup() if active[b] else (None, -1, -1, 0.0) for b in range(B)]
                            if mixers is not None
                            else None
                        )
                        top_vals, top_idx, log_z, xf = topk_cdf.extract_topk(raw_lg, inv_temps=inv_t)
                        cdf, tbl_idx = topk_cdf.build_cdf_from_topk(
                            top_vals,
                            top_idx,
                            log_z,
                            vocab_size=V,
                            suffix_queries=queries,
                            suffix_recency_weights=recency_ws,
                            scaled_logits=xf if queries is not None else None,
                        )
                        syms, lo_hi, esc_flags = topk_cdf.decode_batch(
                            decoders, active, cdf, tbl_idx, vocab_size=V
                        )
                        step_syms = syms if all_act else [syms[b] if active[b] else bos_id for b in range(B)]
                        for b in range(B):
                            if active[b]:
                                streams_out[b].append(syms[b])
                                if esc_flags[b]:
                                    escape_count += 1
                        if mixers is not None and queries is not None:
                            _observe_suffix_mixers_from_topk_pairs(
                                mixers, queries, step_syms, lo_hi, esc_flags, active, total_freq, V
                            )
                        if temps is not None:
                            _observe_causal_temps_batched(temps, raw_lg, step_syms, active)
                else:
                    assert full_cdf is not None
                    raw_lg = engine.cur_logits
                    probs, queries = _apply_temp_and_suffix_to_probs(
                        raw_lg, temps=temps, mixers=mixers, active_mask=active
                    )
                    cdf = full_cdf.build_cdf(probs, is_logits=False, assume_normalized=True, inplace_probs=True)
                    syms, lo_hi = full_cdf.decode_batch(decoders, active, cdf)
                    step_syms = syms if all_act else [syms[b] if active[b] else bos_id for b in range(B)]
                    for b in range(B):
                        if active[b]:
                            streams_out[b].append(syms[b])
                    if mixers is not None and queries is not None:
                        _observe_suffix_mixers_from_cdf_pairs(mixers, queries, step_syms, lo_hi, active, total_freq)
                    if temps is not None:
                        _observe_causal_temps_batched(temps, raw_lg, step_syms, active)
                cdf_total_s += time.perf_counter() - t_c0

                if t < max_slen - 1:
                    t_m0 = time.perf_counter()
                    engine.step(step_syms)
                    model_step_s += time.perf_counter() - t_m0
        finally:
            engine.close()

    tokens_out = join_streams_to_tokens(prefix_toks, streams_out)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    body_s = time.perf_counter() - t_body0
    total_s = time.perf_counter() - t_total0
    steady_s = max(1e-6, body_s - graph_capture_s - init_prefill_s)

    stats: dict[str, Any] = {
        "n_streams": B,
        "top_k": top_k if use_topk else 0,
        "vocab_size": V,
        "prefix_tokens": P,
        "n_tokens": len(tokens_out),
        "max_cache_len": max_cache_len,
        "use_cudagraph": bool(use_cg and _can_use_qwen35_cudagraph(model, dev)),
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
        "decode_cdf_ms_per_step": round(1000.0 * cdf_total_s / max(1, max_slen), 4),
        "decode_model_ms_per_step": round(1000.0 * model_step_s / max(1, max(1, max_slen - 1)), 4),
    }
    if raw_bytes_len is not None and raw_bytes_len > 0:
        stats["decode_kb_s"] = round((raw_bytes_len / 1024.0) / max(1e-6, total_s), 2)
        stats["decode_steady_kb_s"] = round((raw_bytes_len / 1024.0) / steady_s, 2)
    return tokens_out, stats


class TurboBatchedQwen35Codec:
    """High-level class wrapper for Stage D-8 Turbo Multi-Stream Bit-Exact Codec."""

    def __init__(self, model: Any, tokenizer: Any | None = None, cfg: TurboCodecConfig | None = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg if cfg is not None else TurboCodecConfig()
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
        return compress_tokens_turbo(self.model, token_ids, self.cfg, raw_bytes_len=raw_bytes_len)

    def decompress_tokens(
        self, bitstream: bytes, *, raw_bytes_len: int | None = None
    ) -> tuple[list[int], dict[str, Any]]:
        return decompress_tokens_turbo(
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


# ---------------------------------------------------------------------------
# 5. Turbo Batched-Prefill Streaming Encoder (`measure_turbo_batched_prefill_speed`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def measure_turbo_batched_prefill_speed(
    model: Any,
    token_ids: Sequence[int],
    *,
    raw_bytes_len: int | None = None,
    batch_sizes: Sequence[int] = (1, 4, 8),
    chunk_len: int = 512,
    bos_token_id: int = 0,
    top_k: int = 1024,
    lm_head_slice: int = 64,
    include_topk_cdf: bool = True,
    warmup_batches: int = 1,
) -> dict[str, Any]:
    """Benchmark parallel multi-chunk prefill encoding throughput at `B_prefill in (1, 4, 8)`
    (`chunk = 512` -> `512 / 2,048 / 4,096` tokens/forward pass) on GPU or CPU!

    Uses sliced `lm_head` projection (`lm_head_slice` tokens at a time) so even `B_prefill = 8 x 512`
    (`4,096` tokens/forward) stays safely under `5 GB` VRAM on an 8 GB RTX 4070!
    """
    dev = _infer_model_device(model)
    V = _infer_vocab_size(model)
    toks = [int(t) for t in token_ids]
    n_tot = len(toks)
    clen = max(2, int(chunk_len))
    has_split_head = hasattr(model, "model") and hasattr(model, "lm_head")
    bytes_per_tok = (float(raw_bytes_len) / max(1, n_tot)) if (raw_bytes_len and raw_bytes_len > 0) else 3.5

    # Partition token_ids into contiguous chunks of `clen` tokens: each chunk predicts all `clen` tokens
    # conditioned on `[bos] + chunk[:-1]` (zero KV growth across multi-MB streams!).
    chunks: list[list[int]] = []
    for s0 in range(0, n_tot, clen):
        seg = toks[s0 : s0 + clen]
        if len(seg) == clen:
            chunks.append(seg)
    if not chunks and n_tot >= 2:
        clen = n_tot
        chunks = [toks]

    results: dict[str, Any] = {
        "chunk_len": clen,
        "num_full_chunks": len(chunks),
        "tokens_evaluated_per_arm": len(chunks) * clen,
        "bytes_per_token": round(bytes_per_tok, 4),
        "top_k": int(top_k),
        "lm_head_slice": int(lm_head_slice),
        "arms": {},
    }

    for B_p in batch_sizes:
        B = int(B_p)
        arm_key = f"b{B}_chunk{clen}"
        if dev.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

        # Group chunks into batches of size B
        n_batches = max(1, len(chunks) // B)
        batches: list[tuple[torch.LongTensor, torch.LongTensor]] = []
        for bi in range(n_batches):
            sub = chunks[bi * B : (bi + 1) * B]
            if len(sub) < B:
                # Pad with wrapped chunks so batch shape is exact [B, clen]
                while len(sub) < B:
                    sub.append(chunks[len(sub) % len(chunks)])
            tgt_mat = torch.tensor(sub, dtype=torch.long)  # [B, clen]
            inp_mat = torch.empty_like(tgt_mat)
            inp_mat[:, 0] = int(bos_token_id)
            inp_mat[:, 1:] = tgt_mat[:, :-1]
            batches.append((inp_mat, tgt_mat))

        pos_ids = torch.arange(clen, dtype=torch.long, device=dev).unsqueeze(0).expand(B, -1).contiguous()
        amask = torch.ones((B, clen), dtype=torch.long, device=dev)
        topk_cdf = TopKFastGPUCDF(vocab_size=V, top_k=int(top_k)) if (include_topk_cdf and int(top_k) > 0) else None
        slice_t = max(1, min(clen, int(lm_head_slice)))

        try:
            # Warmup
            for wi in range(min(int(warmup_batches), len(batches))):
                inp_w = batches[wi][0].to(dev)
                if has_split_head:
                    out_w = model.model(input_ids=inp_w, position_ids=pos_ids, attention_mask=amask, use_cache=False)
                    _ = model.lm_head(out_w.last_hidden_state[:, :slice_t, :])
                else:
                    _ = model(input_ids=inp_w, position_ids=pos_ids, use_cache=False)
                del inp_w
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

            total_toks = 0
            total_nll_bits = 0.0
            fwd_only_s = 0.0
            t_all0 = time.perf_counter()

            for inp_cpu, tgt_cpu in batches:
                inp = inp_cpu.to(dev)
                tgt = tgt_cpu.to(dev)

                t_f0 = time.perf_counter()
                if has_split_head:
                    out_m = model.model(
                        input_ids=inp,
                        position_ids=pos_ids,
                        attention_mask=amask,
                        use_cache=False,
                    )
                    h = out_m.last_hidden_state  # [B, clen, H]
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    fwd_only_s += time.perf_counter() - t_f0

                    for c0 in range(0, clen, slice_t):
                        c1 = min(clen, c0 + slice_t)
                        t_h0 = time.perf_counter()
                        lg = model.lm_head(h[:, c0:c1, :])  # [B, s, V]
                        if dev.type == "cuda":
                            torch.cuda.synchronize(dev)
                        fwd_only_s += time.perf_counter() - t_h0

                        lg_2d = lg.reshape(-1, V)
                        tgt_1d = tgt[:, c0:c1].reshape(-1)
                        if topk_cdf is not None:
                            tv, ti, lz, xf = topk_cdf.extract_topk(lg_2d)
                            nll = (lz[:, 0] - xf[torch.arange(lg_2d.shape[0], device=dev), tgt_1d]).clamp(min=0.0)
                            total_nll_bits += float((nll / math.log(2.0)).sum().item())
                            _cdf, _tidx = topk_cdf.build_cdf_from_topk(tv, ti, lz, vocab_size=V)
                        else:
                            log_p = F.log_softmax(lg_2d.float(), dim=-1)
                            nll = -log_p[torch.arange(lg_2d.shape[0], device=dev), tgt_1d]
                            total_nll_bits += float((nll / math.log(2.0)).sum().item())
                        del lg, lg_2d
                    del out_m, h
                else:
                    out = model(input_ids=inp, position_ids=pos_ids, use_cache=False)
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    fwd_only_s += time.perf_counter() - t_f0
                    lg_2d = out.logits.reshape(-1, V)
                    tgt_1d = tgt.reshape(-1)
                    if topk_cdf is not None:
                        tv, ti, lz, xf = topk_cdf.extract_topk(lg_2d)
                        nll = (lz[:, 0] - xf[torch.arange(lg_2d.shape[0], device=dev), tgt_1d]).clamp(min=0.0)
                        total_nll_bits += float((nll / math.log(2.0)).sum().item())
                        _cdf, _tidx = topk_cdf.build_cdf_from_topk(tv, ti, lz, vocab_size=V)
                    else:
                        log_p = F.log_softmax(lg_2d.float(), dim=-1)
                        nll = -log_p[torch.arange(lg_2d.shape[0], device=dev), tgt_1d]
                        total_nll_bits += float((nll / math.log(2.0)).sum().item())
                    del out, lg_2d

                total_toks += B * clen
                del inp, tgt

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            total_s = max(1e-6, time.perf_counter() - t_all0)
            fwd_only_s = max(1e-6, fwd_only_s)
            est_raw_bytes = total_toks * bytes_per_tok
            peak_vram_mb = (
                round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1)
                if dev.type == "cuda"
                else 0.0
            )
            bpt = total_nll_bits / max(1, total_toks)
            bpb = bpt / max(1e-6, bytes_per_tok)

            results["arms"][arm_key] = {
                "status": "ok",
                "batch_size": B,
                "chunk_len": clen,
                "tokens_per_forward": B * clen,
                "total_tokens": total_toks,
                "forward_only_s": round(fwd_only_s, 4),
                "end_to_end_s": round(total_s, 4),
                "forward_only_tok_s": round(total_toks / fwd_only_s, 2),
                "forward_only_kb_s": round((est_raw_bytes / 1024.0) / fwd_only_s, 2),
                "encode_tok_s": round(total_toks / total_s, 2),
                "encode_kb_s": round((est_raw_bytes / 1024.0) / total_s, 2),
                "bits_per_token": round(bpt, 4),
                "bits_per_byte": round(bpb, 4),
                "est_compression_ratio": round(8.0 / max(1e-6, bpb), 4),
                "peak_vram_mb": peak_vram_mb,
            }
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                results["arms"][arm_key] = {
                    "status": "oom",
                    "batch_size": B,
                    "chunk_len": clen,
                    "tokens_per_forward": B * clen,
                    "error": str(exc)[:200],
                }
            else:
                raise
        finally:
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# 6. Logic-Only Physically Sliced MLP Installation (BF16 / Marlin INT4 on CUDA!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def apply_physically_sliced_logic_mlps(
    pruner: Any,
    *,
    keep_ratio: float = 0.75,
    repair_mode: str = "ridge_repaired",
    selection_mode: str = "logic_wanda",
    ridge_alpha: float = 0.05,
    weight_format: str = "auto",  # "auto" | "bf16" | "marlin_int4"
    quantize_marlin_if_cuda: bool = True,
    marlin_group_size: int = 64,
) -> tuple[dict[str, Any], list[tuple[int, nn.Module, torch.device]]]:
    """Replace all decoder MLPs with exact physically sliced `PhysicallySlicedSwiGLUMLP`
    (e.g. `keep = 0.75 -> d_ff=6912`, `0.50 -> 4608`, `0.25 -> 2304`) with zero wrapper overhead.

    Weight format selection on CUDA (`weight_format`):
      - `"bf16"`: native BF16 `nn.Linear` cuBLAS Tensor-Core GEMMs (ZERO dequant overhead! At
        `keep = 0.25`, all 32 MLPs are only `1.13 GB` — smaller than full Marlin W4's `1.16 GB`
        with `4x` fewer FLOPs!).
      - `"marlin_int4"`: packs sliced Marlin-128 aligned weights into INT4 `MarlinLinear`
        (minimal VRAM, e.g. `0.91 GB` at `keep = 0.75`!).
      - `"auto"`: uses `"bf16"` when `keep_ratio <= 0.50` (`<= 2.26 GB`, max Tensor-Core speed)
        and `"marlin_int4"` when `keep_ratio > 0.50` (`0.91 GB` at `0.75`, safe `< 5.5 GB` VRAM!).

    Offloads each `orig_mlp` to CPU layer-by-layer BEFORE placing the sliced MLP on GPU so swap
    VRAM spikes by at most 1 single layer (`< 100 MB`)!
    """
    t0 = time.perf_counter()
    pruner.restore_original_mlps()

    fmt = str(weight_format).strip().lower()
    if fmt not in ("auto", "bf16", "marlin_int4"):
        raise ValueError(f"Unsupported weight_format={weight_format!r}; expected 'auto', 'bf16', or 'marlin_int4'")
    if fmt == "auto":
        use_marlin = bool(quantize_marlin_if_cuda) and (float(keep_ratio) > 0.50 + 1e-6)
    elif fmt == "marlin_int4":
        use_marlin = bool(quantize_marlin_if_cuda)
    else:
        use_marlin = False

    marlin_cls = None
    quant_fn = None
    if use_marlin:
        try:
            from marlin_qwen3 import MarlinLinear, quantize_linear_weight_to_marlin
            marlin_cls = MarlinLinear
            quant_fn = quantize_linear_weight_to_marlin
        except Exception:
            marlin_cls = None
            quant_fn = None

    restore_records: list[tuple[int, nn.Module, torch.device]] = []
    marlin_layers = 0
    bf16_layers = 0
    d_ff_orig = 0
    d_ff_kept = 0
    sliced_weight_bytes = 0

    for lidx in range(pruner.num_layers):
        orig_mlp = pruner.decoder_layers[lidx].mlp
        if hasattr(orig_mlp.down_proj, "scales"):
            dev, dt = orig_mlp.down_proj.scales.device, orig_mlp.down_proj.scales.dtype
        elif hasattr(orig_mlp.down_proj, "weight"):
            dev, dt = orig_mlp.down_proj.weight.device, orig_mlp.down_proj.weight.dtype
        else:
            dev, dt = torch.device("cpu"), torch.float32

        # Build sliced layer, then immediately offload orig_mlp to CPU to keep VRAM flat!
        sliced_mlp = pruner.export_physically_sliced_layer(
            lidx,
            keep_ratio=float(keep_ratio),
            repair_mode=repair_mode,
            selection_mode=selection_mode,
            ridge_alpha=float(ridge_alpha),
        )
        d_ff_orig = int(pruner._calib_stats[lidx].d_ff)
        d_ff_kept = int(sliced_mlp.intermediate_size)
        h_sz = int(sliced_mlp.hidden_size)

        if dev.type == "cuda":
            orig_mlp.to("cpu")

        if (
            marlin_cls is not None
            and quant_fn is not None
            and dev.type == "cuda"
            and (h_sz % 128 == 0)
            and (d_ff_kept % 128 == 0)
            and (h_sz % marlin_group_size == 0)
            and (d_ff_kept % marlin_group_size == 0)
            and sliced_mlp.gate_proj.bias is None
            and sliced_mlp.up_proj.bias is None
            and sliced_mlp.down_proj.bias is None
        ):
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                lin = getattr(sliced_mlp, proj_name)
                w = lin.weight.detach().to(device=dev, dtype=dt)
                out_f, in_f = int(w.shape[0]), int(w.shape[1])
                ml = marlin_cls(
                    in_f,
                    out_f,
                    group_size=int(marlin_group_size),
                    has_zp=True,
                    has_bias=False,
                    dtype=dt,
                ).to(dev)
                qw, sc, qz, _ = quant_fn(
                    w, group_size=int(marlin_group_size), has_zp=True, mse_grid=8, scale_dtype=dt
                )
                ml.qweight.copy_(qw)
                ml.scales.copy_(sc)
                ml.qzeros.copy_(qz)
                sliced_weight_bytes += int(
                    ml.qweight.numel() * ml.qweight.element_size()
                    + ml.scales.numel() * ml.scales.element_size()
                    + ml.qzeros.numel() * ml.qzeros.element_size()
                )
                setattr(sliced_mlp, proj_name, ml)
                del lin, w, qw, sc, qz
            marlin_layers += 1
        else:
            sliced_mlp = sliced_mlp.to(device=dev, dtype=dt)
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                lin = getattr(sliced_mlp, proj_name)
                sliced_weight_bytes += int(lin.weight.numel() * lin.weight.element_size())
            bf16_layers += 1

        restore_records.append((lidx, orig_mlp, dev))
        pruner.decoder_layers[lidx].mlp = sliced_mlp
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    resolved_fmt = "marlin_int4" if marlin_layers == pruner.num_layers else (
        "bf16_tensorcore" if bf16_layers == pruner.num_layers else "mixed"
    )
    return (
        {
            "keep_ratio": round(float(keep_ratio), 4),
            "repair_mode": repair_mode,
            "selection_mode": selection_mode,
            "weight_format": resolved_fmt,
            "d_ff_orig": d_ff_orig,
            "d_ff_kept": d_ff_kept,
            "num_layers": pruner.num_layers,
            "marlin_int4_layers": marlin_layers,
            "bf16_layers": bf16_layers,
            "sliced_mlp_vram_mb": round(sliced_weight_bytes / (1024 ** 2), 2),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
        restore_records,
    )


@torch.no_grad()
def restore_physically_sliced_logic_mlps(
    pruner: Any,
    restore_records: Sequence[tuple[int, nn.Module, torch.device]],
) -> None:
    """Restore original unpruned MLPs back onto their original devices and release sliced modules."""
    for lidx, orig_mlp, orig_dev in restore_records:
        cur_mlp = pruner.decoder_layers[lidx].mlp
        pruner.decoder_layers[lidx].mlp = orig_mlp.to(orig_dev)
        del cur_mlp
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


__all__ = [
    "FLAG_T_CAUSAL_TEMP",
    "FLAG_T_LOGIC_PRUNED",
    "FLAG_T_SHARED_PREFIX",
    "FLAG_T_SUFFIX_MIXER",
    "FLAG_T_SYMMETRIC_CG",
    "FLAG_T_TOPK_CDF",
    "Q35TContainer",
    "TopKFastGPUCDF",
    "TurboBatchedQwen35Codec",
    "TurboCodecConfig",
    "apply_physically_sliced_logic_mlps",
    "benchmark_classical_compressors",
    "compress_tokens_turbo",
    "create_turbo_qwen35_cudagraph_decode_step",
    "decompress_tokens_turbo",
    "measure_turbo_batched_prefill_speed",
    "pack_q35t_container",
    "restore_physically_sliced_logic_mlps",
    "unpack_q35t_container",
]
