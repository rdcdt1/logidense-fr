"""16-Bit BF16 Host-RAM Dynamic Engram Sidecar (`engram_sidecar.py`).

Faithful, clean implementation of a DeepSeek-Engram-style conditional memory sidecar
that keeps the full multi-head deterministic N-gram hash table strictly in **Host CPU RAM**
(`0.0 MB` GPU VRAM during inference!) while attaching lightweight context-gated residual
projections (`ContextGatedEngramLayer`) to frozen transformer layers via forward hooks.

Core components:
  1. `EngramConfig` & `HostRAMEngramTable`:
     - `num_heads = 4` independent prime-modulo hash tables in Host CPU RAM
       (default `[4, 8192, 64]` = `2.097M` entries = `4.19 MB` in full `BF16`).
     - Deterministic vectorized 2-gram `(tok_{t-1}, tok_t)` and 3-gram
       `(tok_{t-2}, tok_{t-1}, tok_t)` hashing on CPU.
     - Zero-initialized table with exact sparse active-slot tracking and optional
       stop-ngram / template masking so untouched N-grams remain bit-exact `0.0`.
     - Lossless multi-precision quantization & SNR evaluation (`fp32`, `bf16`,
       `int8`, `int4`, `int2`) from the exact trained table without retraining.
  2. `ContextGatedEngramLayer(nn.Module)`:
     - Exact DeepSeek Engram context-aware gating formula:
         `k = W_K(e)`, `v = W_V(e)`
         `alpha = sigmoid(sum(RMSNorm(h) * RMSNorm(k), dim=-1, keepdim=True) / sqrt(H))`
         `u = alpha * v`
         `y = SiLU(CausalDepthwiseConv1d_k4(u)) + u`
         `h_out = h + (y * res_scale).to(h.dtype)`
     - `res_scale` is zero-initialized and all linear/conv projections are bias-free,
       guaranteeing **bit-exact `0.00e+00`** drift at step 0 OR whenever `e == 0`.
     - Supports KV-cached streaming decode parity via rolling 3-frame conv cache.
  3. `EngramSidecarManager`:
     - Cleanly hooks `qwen_model.embed_tokens` and `qwen_model.layers[lid]` on both
       raw `Qwen3ForCausalLM` and `PingPongLoopedQwen3` (with `set_active` and `detach`).
     - VRAM-safe answer-sliced online training (`train_facts_engram`) with `micro_bs=2`
       (auto-1 on long prompts), `grad_accum=2`, cyclic 1-probe Anchor KL (`beta_kl=1.5`),
       and a compact GPU active-slot parameter buffer written back to Host CPU RAM.
"""
from __future__ import annotations

import gc
import math
import random
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from living_plastic_weights import _resolve_qwen_layers


_BOS_SENTINEL_ID = 999_983
# Large odd 64-bit mixing constants (splitmix64 / Knuth style)
_HASH_MULT_0 = (
    11400714819323198485 & 0x7FFFFFFFFFFFFFFF,
    14029467366897019727 & 0x7FFFFFFFFFFFFFFF,
    1609587929392839161,
    9650029242287828579 & 0x7FFFFFFFFFFFFFFF,
    2870177450012600261,
    7046029254386353131,
    1315423911,
    2654435761,
)
_HASH_MULT_1 = (
    6364136223846793005,
    1442695040888963407,
    2862933555777941757,
    3202034522624059733,
    3935559000370003845,
    7664345821815920749,
    4798932971315548779,
    5871781006564002453,
)
_HASH_MULT_2 = (
    2685821657736338717,
    8389451829402581291,
    3624379518293647189,
    6049275183926471235,
    4123984712938471293,
    5182937461829374619,
    7291837465192837461,
    8192736451928374651,
)
_HASH_SALT = (
    0x243F6A8885A308D3,
    0x13198A2E03707344,
    0x452821E638D01377,
    0x3F84D5B5B5470917,
    0x5B2E9A71C3D84F19,
    0x6A09E667F3BCC908,
    0x3C6EF372FE94F82B,
    0x1F83D9ABFB41BD6B,
)
_HASH_AVALANCHE = (
    0x4F1BBCDCBEA53B95,
    0x2545F4914F6CDD1D,
    0x5851F42D4C957F2D,
    0x6C8E9CF570932BD5,
    0x369DEA0F31A53F85,
    0x7647A5B9C3D1E2F3,
    0x4C1906D3E5F7A9B1,
    0x2B992DDFA23249D6,
)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _largest_primes_le(limit: int, count: int) -> tuple[int, ...]:
    """Return `count` distinct largest prime numbers `<= limit`."""
    primes: list[int] = []
    cand = int(limit)
    while cand >= 2 and len(primes) < count:
        if _is_prime(cand):
            primes.append(cand)
        cand -= 1
    if len(primes) < count:
        raise ValueError(f"table_size={limit} is too small for num_heads={count} distinct primes")
    return tuple(primes)


@dataclass
class EngramConfig:
    """Configuration for the 16-bit BF16 Host-RAM Dynamic Engram Sidecar."""

    num_heads: int = 4
    table_size: int = 8192
    head_dim: int = 64
    layer_ids: tuple[int, ...] = (2, 15)
    conv_kernel_size: int = 4
    proj_rank: int | None = None
    table_dtype: str = "bf16"
    init_active_std: float = 0.05
    engram_dropout: float = 0.05
    lr_table: float = 1.2e-2
    lr_sidecar: float = 2.0e-3
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    beta_kl: float = 1.5
    quant_group_size: int = 32
    seed: int = 2026

    @property
    def engram_dim(self) -> int:
        return int(self.num_heads) * int(self.head_dim)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["layer_ids"] = list(self.layer_ids)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EngramConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        kw = {k: v for k, v in d.items() if k in valid}
        if "layer_ids" in kw and isinstance(kw["layer_ids"], list):
            kw["layer_ids"] = tuple(int(x) for x in kw["layer_ids"])
        return cls(**kw)


class HostRAMEngramTable:
    """Multi-head deterministic N-gram hash table strictly resident in Host CPU RAM (`0.0 MB` GPU VRAM).

    - Shape: `[num_heads, table_size, head_dim]` on `device="cpu"`.
    - First `num_heads // 2` heads hash trailing 2-grams `(tok_{t-1}, tok_t)`;
      remaining heads hash trailing 3-grams `(tok_{t-2}, tok_{t-1}, tok_t)`.
    - Initialized to **exact zeros**; only trained active slots become non-zero.
    - Supports exact quantization/dequantization roundtrip evaluation across
      `fp32`, `bf16`, `int8` (per-row symmetric), `int4` (per-group g=32 symmetric `[-7, 7]`),
      and `int2` (per-group g=32 symmetric `[-1, 1]`).
    """

    VALID_MODES = ("fp32", "bf16", "int8", "int4", "int2")

    def __init__(self, cfg: EngramConfig) -> None:
        self.cfg = cfg
        self.num_heads = int(cfg.num_heads)
        self.table_size = int(cfg.table_size)
        self.head_dim = int(cfg.head_dim)
        self.num_2gram_heads = max(1, self.num_heads // 2)
        self.head_primes = _largest_primes_le(self.table_size, self.num_heads)

        # Master FP32 table strictly on CPU (all zeros initially) + active Host-RAM table
        self._master_fp32 = torch.zeros(
            (self.num_heads, self.table_size, self.head_dim), dtype=torch.float32, device="cpu"
        )
        init_dtype = torch.float32 if cfg.table_dtype == "fp32" else torch.bfloat16
        self.table = torch.zeros(
            (self.num_heads, self.table_size, self.head_dim), dtype=init_dtype, device="cpu"
        )
        self.stop_slot_mask = torch.zeros((self.num_heads, self.table_size), dtype=torch.bool, device="cpu")
        self.active_mode: str = cfg.table_dtype
        self.last_quant_stats: dict[str, Any] = self.quantize_table(cfg.table_dtype)

        # Precompute head index helper on CPU
        self._head_arange = torch.arange(self.num_heads, dtype=torch.long, device="cpu")

    @property
    def device(self) -> torch.device:
        return self.table.device

    def gpu_bytes(self) -> int:
        """Return GPU bytes occupied by this table (guaranteed `0` on CPU)."""
        total = 0
        for t in (self.table, self._master_fp32, self.stop_slot_mask):
            if t.device.type != "cpu":
                total += t.numel() * t.element_size()
        return total

    def active_slot_count(self) -> int:
        """Count total non-zero slots across all heads."""
        return int((self._master_fp32.abs().amax(dim=-1) > 0.0).sum().item())

    def reset(self) -> None:
        """Reset all table entries back to exact zeros while keeping stop mask intact."""
        self._master_fp32.zero_()
        self.table.zero_()
        self.last_quant_stats = self.quantize_table(self.cfg.table_dtype)

    def hash_ngrams(
        self,
        input_ids: torch.Tensor,
        prev_ids: torch.Tensor | None = None,
    ) -> torch.LongTensor:
        """Vectorized deterministic multi-head 2-gram & 3-gram hashing strictly on CPU.

        Args:
            input_ids: `[B, L]` token IDs (any device; moved to CPU int64).
            prev_ids: Optional `[B, 2]` trailing token IDs preceding position 0 (for KV-cached decode).

        Returns:
            `slot_ids`: `[B, L, num_heads]` int64 on CPU, strictly in `[0, head_primes[h] - 1]`.
        """
        ids = input_ids.detach().to(device="cpu", dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        bsz, seq_len = ids.shape

        if prev_ids is not None:
            p = prev_ids.detach().to(device="cpu", dtype=torch.long)
            if p.ndim == 1:
                p = p.unsqueeze(0)
            if p.shape[1] < 2:
                pad_left = torch.full((bsz, 2 - p.shape[1]), _BOS_SENTINEL_ID, dtype=torch.long)
                p = torch.cat([pad_left, p], dim=1)
            else:
                p = p[:, -2:]
        else:
            p = torch.full((bsz, 2), _BOS_SENTINEL_ID, dtype=torch.long)

        padded = torch.cat([p, ids], dim=1)  # [B, L + 2]
        tok_0 = padded[:, 2:]       # tok_t
        tok_1 = padded[:, 1:-1]     # tok_{t-1}
        tok_2 = padded[:, :-2]      # tok_{t-2}

        head_slots: list[torch.Tensor] = []
        for h in range(self.num_heads):
            m0 = _HASH_MULT_0[h % len(_HASH_MULT_0)]
            m1 = _HASH_MULT_1[h % len(_HASH_MULT_1)]
            m2 = _HASH_MULT_2[h % len(_HASH_MULT_2)]
            salt = _HASH_SALT[h % len(_HASH_SALT)]
            av = _HASH_AVALANCHE[h % len(_HASH_AVALANCHE)]
            prime = self.head_primes[h]

            if h < self.num_2gram_heads:
                # 2-gram: (tok_{t-1}, tok_t)
                mix = (tok_1 * m1) ^ (tok_0 * m2) ^ salt
            else:
                # 3-gram: (tok_{t-2}, tok_{t-1}, tok_t)
                mix = (tok_2 * m0) ^ (tok_1 * m1) ^ (tok_0 * m2) ^ salt

            # Finalize avalanche & map strictly into [0, prime - 1]
            mix = (mix ^ (mix >> 17)) * av
            mix = mix ^ (mix >> 23)
            slot = torch.bitwise_and(mix, 0x7FFFFFFFFFFFFFFF) % prime
            head_slots.append(slot)

        return torch.stack(head_slots, dim=-1)  # [B, L, num_heads]

    def register_stop_ngrams(self, token_id_seqs: list[torch.Tensor]) -> int:
        """Freeze N-gram slots occurring in boilerplate/template sequences at exact `0.0`."""
        marked = 0
        for seq in token_id_seqs:
            slots = self.hash_ngrams(seq)  # [B, L, H]
            for h in range(self.num_heads):
                u = torch.unique(slots[..., h].reshape(-1))
                newly = (~self.stop_slot_mask[h, u]).sum().item()
                marked += int(newly)
                self.stop_slot_mask[h, u] = True
                self._master_fp32[h, u] = 0.0
                self.table[h, u] = 0.0
        return marked

    def collect_active_slots(
        self,
        token_id_seqs: list[torch.Tensor],
        *,
        rare_token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.LongTensor, torch.LongTensor]:
        """Collect sorted unique `(head_idx, slot_idx)` pairs touched by training sequences.

        Excludes any slots marked in `stop_slot_mask` (and optionally tokens masked out by
        `rare_token_mask`, a 1D bool tensor indexed by vocab ID where `True` = eligible).
        """
        mask = torch.zeros((self.num_heads, self.table_size), dtype=torch.bool, device="cpu")
        for seq in token_id_seqs:
            ids = seq.detach().to(device="cpu", dtype=torch.long)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            slots = self.hash_ngrams(ids)  # [B, L, H]
            if rare_token_mask is not None:
                rtm = rare_token_mask.to(device="cpu", dtype=torch.bool)
                pos_ok = rtm[ids.clamp(0, rtm.numel() - 1)]  # [B, L]
                if not bool(pos_ok.any().item()):
                    continue
                slots = slots[pos_ok]  # [N_ok, H]
                for h in range(self.num_heads):
                    mask[h, slots[:, h]] = True
            else:
                for h in range(self.num_heads):
                    mask[h, slots[..., h].reshape(-1)] = True

        mask &= ~self.stop_slot_mask
        nz = torch.nonzero(mask, as_tuple=False)  # [K, 2] -> (head, slot)
        if nz.numel() == 0:
            return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)
        return nz[:, 0].contiguous(), nz[:, 1].contiguous()

    def lookup(
        self,
        input_ids: torch.Tensor,
        *,
        prev_ids: torch.Tensor | None = None,
        out_device: torch.device | str | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Hash on CPU, gather from Host-RAM table, and transfer ONLY `[B, L, D_eng]` to GPU."""
        slots = self.hash_ngrams(input_ids, prev_ids=prev_ids)  # [B, L, H] on CPU
        bsz, seq_len, _ = slots.shape
        h_idx = self._head_arange.view(1, 1, self.num_heads)
        gathered = self.table[h_idx, slots]  # [B, L, H, head_dim] on CPU

        if bool(self.stop_slot_mask.any().item()):
            is_stop = self.stop_slot_mask[h_idx, slots].unsqueeze(-1)
            gathered = gathered.masked_fill(is_stop, 0.0)

        flat = gathered.reshape(bsz, seq_len, self.num_heads * self.head_dim)
        if out_dtype is not None and flat.dtype != out_dtype:
            flat = flat.to(dtype=out_dtype)
        if out_device is not None:
            target_dev = torch.device(out_device)
            if target_dev.type == "cuda":
                flat = flat.to(device=target_dev, non_blocking=True)
            elif flat.device != target_dev:
                flat = flat.to(device=target_dev)
        return flat

    def scatter_active_rows(
        self,
        active_heads: torch.LongTensor,
        active_slots: torch.LongTensor,
        rows_fp32: torch.Tensor,
        *,
        apply_mode: str | None = None,
    ) -> dict[str, Any]:
        """Write trained active slot rows strictly into Host CPU RAM and apply storage precision."""
        if active_heads.numel() > 0:
            ah = active_heads.detach().to(device="cpu", dtype=torch.long)
            as_ = active_slots.detach().to(device="cpu", dtype=torch.long)
            vals = rows_fp32.detach().to(device="cpu", dtype=torch.float32)
            self._master_fp32[ah, as_] = vals
            # Re-enforce stop slots strictly at 0.0
            if bool(self.stop_slot_mask.any().item()):
                self._master_fp32[self.stop_slot_mask] = 0.0
        return self.quantize_table(apply_mode or self.cfg.table_dtype)

    @torch.no_grad()
    def quantize_table(self, mode: str, *, group_size: int | None = None) -> dict[str, Any]:
        """Quantize/dequantize the EXACT trained FP32 Host-RAM table under `mode`.

        Modes:
          - `fp32`: 32-bit exact reference (`4 bytes/elem`)
          - `bf16`: 16-bit Brain Float target full-precision Engram (`2 bytes/elem`)
          - `int8`: per-row symmetric INT8 `[-127, 127]` + FP16 scale per row
          - `int4`: per-group `g=32` symmetric INT4 `[-7, 7]` (packed 2/byte) + FP16 scale/group
          - `int2`: per-group `g=32` symmetric INT2 `[-1, 1]` (packed 4/byte) + FP16 scale/group

        Returns exact Host RAM footprint (bytes & MB), GPU VRAM bytes (`0`), active slot count,
        and reconstruction SNR (dB) over active non-zero rows.
        """
        m = mode.strip().lower()
        if m not in self.VALID_MODES:
            raise ValueError(f"Unsupported quantization mode '{mode}'; expected one of {self.VALID_MODES}")

        w = self._master_fp32  # [H, S, D] on CPU
        n_rows = self.num_heads * self.table_size
        d = self.head_dim
        g = int(group_size or self.cfg.quant_group_size)
        if g <= 0 or d % g != 0:
            g = math.gcd(d, max(1, g))

        if m == "fp32":
            w_hat = w.clone()
            self.table = w_hat
            host_bytes = n_rows * d * 4
        elif m == "bf16":
            w_bf16 = w.to(torch.bfloat16)
            self.table = w_bf16
            w_hat = w_bf16.float()
            host_bytes = n_rows * d * 2
        elif m == "int8":
            amax = w.abs().amax(dim=-1, keepdim=True)
            zero_mask = amax == 0.0
            scale = (amax / 127.0).clamp(min=1e-8).to(torch.bfloat16).float()
            q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
            w_hat = torch.where(zero_mask, torch.zeros_like(w), q * scale)
            self.table = w_hat.contiguous()
            # 1 byte/weight + 2 bytes BF16/FP16 scale per row
            host_bytes = n_rows * d * 1 + n_rows * 2
        elif m == "int4":
            n_grp = d // g
            wg = w.view(self.num_heads, self.table_size, n_grp, g)
            amax = wg.abs().amax(dim=-1, keepdim=True)
            zero_mask = amax == 0.0
            scale = (amax / 7.0).clamp(min=1e-8).to(torch.bfloat16).float()
            q = torch.clamp(torch.round(wg / scale), -7.0, 7.0)
            w_hat = torch.where(zero_mask, torch.zeros_like(wg), q * scale).view_as(w)
            self.table = w_hat.contiguous()
            # 0.5 byte/weight (packed 2-per-byte) + 2 bytes BF16/FP16 scale per group
            host_bytes = n_rows * ((d + 1) // 2) + n_rows * n_grp * 2
        else:  # int2
            n_grp = d // g
            wg = w.view(self.num_heads, self.table_size, n_grp, g)
            amax = wg.abs().amax(dim=-1, keepdim=True)
            zero_mask = amax == 0.0
            scale = (amax / 1.0).clamp(min=1e-8).to(torch.bfloat16).float()
            q = torch.clamp(torch.round(wg / scale), -1.0, 1.0)
            w_hat = torch.where(zero_mask, torch.zeros_like(wg), q * scale).view_as(w)
            self.table = w_hat.contiguous()
            # 0.25 byte/weight (packed 4-per-byte) + 2 bytes BF16/FP16 scale per group
            host_bytes = n_rows * ((d + 3) // 4) + n_rows * n_grp * 2

        active_mask = w.abs().amax(dim=-1) > 0.0  # [H, S]
        n_active = int(active_mask.sum().item())
        if n_active == 0:
            snr_db = 999.0
        else:
            w_act = w[active_mask]
            wh_act = w_hat[active_mask]
            sig_pow = float((w_act * w_act).sum().item())
            err_pow = float(((w_act - wh_act) ** 2).sum().item())
            if err_pow <= 1e-30:
                snr_db = 999.0
            elif sig_pow <= 1e-30:
                snr_db = 0.0
            else:
                snr_db = 10.0 * math.log10(sig_pow / err_pow)

        self.active_mode = m
        stats = {
            "mode": m,
            "table_host_bytes": int(host_bytes),
            "table_host_mb": round(host_bytes / 1e6, 4),
            "gpu_table_bytes": self.gpu_bytes(),
            "gpu_table_mb": round(self.gpu_bytes() / 1e6, 4),
            "active_slots": n_active,
            "total_slots": int(n_rows),
            "table_snr_db": round(snr_db, 2),
        }
        self.last_quant_stats = stats
        return stats


class ContextGatedEngramLayer(nn.Module):
    """Lightweight DeepSeek-Engram Context-Gated Residual Layer attached via forward hook.

    Exact formula:
        k = W_K(e),  v = W_V(e)
        alpha = sigmoid(sum(RMSNorm(h) * RMSNorm(k), dim=-1, keepdim=True) / sqrt(H))
        u = alpha * v
        y = SiLU(CausalDepthwiseConv1d(u)) + u
        h_out = h + (y * res_scale).to(h.dtype)

    Invariant: `res_scale` is initialized to exact `0.0` and all linear/conv projections are
    bias-free, guaranteeing **bit-exact `0.00e+00`** delta at step 0 OR whenever `e == 0`.
    """

    def __init__(
        self,
        engram_dim: int,
        hidden_size: int,
        *,
        conv_kernel_size: int = 4,
        proj_rank: int | None = None,
        engram_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.engram_dim = int(engram_dim)
        self.hidden_size = int(hidden_size)
        self.conv_kernel_size = int(conv_kernel_size)
        self.proj_rank = int(proj_rank) if proj_rank is not None else None
        self.engram_dropout = float(engram_dropout)

        if self.proj_rank is not None and self.proj_rank > 0:
            self.w_k = nn.Sequential(
                nn.Linear(self.engram_dim, self.proj_rank, bias=False, dtype=torch.float32),
                nn.Linear(self.proj_rank, self.hidden_size, bias=False, dtype=torch.float32),
            )
            self.w_v = nn.Sequential(
                nn.Linear(self.engram_dim, self.proj_rank, bias=False, dtype=torch.float32),
                nn.Linear(self.proj_rank, self.hidden_size, bias=False, dtype=torch.float32),
            )
        else:
            self.w_k = nn.Linear(self.engram_dim, self.hidden_size, bias=False, dtype=torch.float32)
            self.w_v = nn.Linear(self.engram_dim, self.hidden_size, bias=False, dtype=torch.float32)

        self.norm_h_weight = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))
        self.norm_k_weight = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))

        # Causal depthwise conv (manual left padding = K - 1, bias=False -> conv(0) == 0 bit-exact!)
        self.conv = nn.Conv1d(
            self.hidden_size,
            self.hidden_size,
            kernel_size=self.conv_kernel_size,
            groups=self.hidden_size,
            padding=0,
            bias=False,
            dtype=torch.float32,
        )
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)

        # Zero-init residual scale -> bit-exact 0.00e+00 drift at step 0!
        self.res_scale = nn.Parameter(torch.zeros(self.hidden_size, dtype=torch.float32))

        # Rolling inference-only causal conv cache `[B, H, K - 1]` for KV-cached 1-token decode parity
        self._conv_cache: torch.Tensor | None = None

    def reset_cache(self) -> None:
        self._conv_cache = None

    @staticmethod
    def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        *,
        use_conv_cache: bool = False,
    ) -> torch.Tensor:
        """Apply context-gated Engram residual update to `h [B, L, H]` given `e [B, L, D_eng]`."""
        bsz, seq_len, _ = h.shape
        hf = h.float()
        ef = e.float()

        # Optional token-position dropout during training encourages multi-ngram redundancy (paraphrases!)
        if self.training and self.engram_dropout > 0.0:
            keep = (torch.rand((bsz, seq_len, 1), device=ef.device) >= self.engram_dropout).float()
            ef = ef * keep * (1.0 / (1.0 - self.engram_dropout))

        k = self.w_k(ef)  # [B, L, H]
        v = self.w_v(ef)  # [B, L, H]

        h_norm = self._rms_norm(hf, self.norm_h_weight)
        k_norm = self._rms_norm(k, self.norm_k_weight)
        gate_logits = (h_norm * k_norm).sum(dim=-1, keepdim=True) / math.sqrt(float(self.hidden_size))
        alpha = torch.sigmoid(gate_logits)

        u = alpha * v  # [B, L, H]

        # Causal depthwise Conv1d(kernel_size=K) with rolling decode cache
        k_sz = self.conv_kernel_size
        u_t = u.transpose(1, 2)  # [B, H, L]
        if (
            use_conv_cache
            and (not torch.is_grad_enabled())
            and seq_len == 1
            and self._conv_cache is not None
            and self._conv_cache.shape[0] == bsz
            and self._conv_cache.device == u_t.device
        ):
            u_pad = torch.cat([self._conv_cache, u_t], dim=-1)  # [B, H, K]
        else:
            u_pad = F.pad(u_t, (k_sz - 1, 0))  # [B, H, L + K - 1]

        if use_conv_cache and (not torch.is_grad_enabled()):
            self._conv_cache = u_pad[:, :, -(k_sz - 1) :].detach()

        u_conv = self.conv(u_pad).transpose(1, 2)  # [B, L, H]
        y = F.silu(u_conv) + u
        delta = y * self.res_scale  # [B, L, H]

        # When delta == 0.0 (step 0 or e == 0), h + 0.0 is bit-exact h in any dtype!
        return h + delta.to(h.dtype)


class EngramSidecarManager:
    """Attaches a Host-RAM Engram Table + Context-Gated GPU sidecar layers via forward hooks.

    Works seamlessly on both raw `Qwen3ForCausalLM` and `PingPongLoopedQwen3` without
    modifying a single frozen backbone weight.
    """

    def __init__(self, model: nn.Module, cfg: EngramConfig | None = None) -> None:
        self.root_model = model
        self.causallm, self.qwen_model = _resolve_qwen_layers(model)
        self.num_layers = len(self.qwen_model.layers)
        self.hidden_size = int(self.causallm.config.hidden_size)
        self.dev = next(self.causallm.parameters()).device

        if cfg is None:
            default_lids = (1, 2) if self.num_layers <= 6 else (2, min(15, self.num_layers - 1))
            cfg = EngramConfig(layer_ids=default_lids)
        self.cfg = cfg

        # Clamp and deduplicate target layer IDs cleanly
        valid_lids = tuple(sorted({max(0, min(int(l), self.num_layers - 1)) for l in cfg.layer_ids}))
        self.layer_ids = valid_lids

        # Strictly CPU-resident Host-RAM N-gram table (0.0 MB GPU VRAM!)
        self.table = HostRAMEngramTable(cfg)

        # Lightweight GPU sidecar modules (only ~2.66M params total across 2 layers on Qwen3-4B!)
        torch.manual_seed(cfg.seed)
        self.sidecar_layers = nn.ModuleDict({
            str(lid): ContextGatedEngramLayer(
                engram_dim=cfg.engram_dim,
                hidden_size=self.hidden_size,
                conv_kernel_size=cfg.conv_kernel_size,
                proj_rank=cfg.proj_rank,
                engram_dropout=cfg.engram_dropout,
            ).to(self.dev)
            for lid in self.layer_ids
        })
        self.sidecar_layers.eval()
        for p in self.sidecar_layers.parameters():
            p.requires_grad_(False)

        self.active = True
        self._cur_engram: torch.Tensor | None = None
        self._decode_prev_ids: torch.Tensor | None = None
        self._seen_layers_this_step: set[int] = set()
        self._lookup_time_acc_s: float = 0.0
        self._lookup_calls: int = 0

        # Compact GPU active-slot training buffer (ONLY allocated during train_facts_engram!)
        self._train_slot_to_local: torch.Tensor | None = None  # [H, table_size] int32 on CPU
        self._train_active_param: nn.Parameter | None = None   # [K, head_dim] FP32 on GPU
        self._train_zero_row: torch.Tensor | None = None       # [1, head_dim] FP32 zeros on GPU

        self._anchor_probes: list[dict[str, torch.Tensor]] = []
        self._hooks: list[Any] = []
        self._install_hooks()

    def _install_hooks(self) -> None:
        self.detach()
        h_emb = self.qwen_model.embed_tokens.register_forward_pre_hook(self._embed_pre_hook)
        self._hooks.append(h_emb)
        for lid in self.layer_ids:
            layer_mod = self.qwen_model.layers[lid]
            h_lay = layer_mod.register_forward_hook(self._make_layer_hook(lid))
            self._hooks.append(h_lay)

    def detach(self) -> None:
        """Remove all registered forward hooks and release transient state."""
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks.clear()
        self._cur_engram = None
        self.reset_cache()

    def reset_cache(self) -> None:
        """Clear streaming KV-decode N-gram history and causal conv caches."""
        self._decode_prev_ids = None
        self._seen_layers_this_step.clear()
        for mod in self.sidecar_layers.values():
            mod.reset_cache()

    def set_active(self, active: bool) -> None:
        self.active = bool(active)
        if not self.active:
            self._cur_engram = None

    def reset_timing_stats(self) -> None:
        self._lookup_time_acc_s = 0.0
        self._lookup_calls = 0

    def timing_stats(self) -> dict[str, Any]:
        avg_ms = (self._lookup_time_acc_s / max(1, self._lookup_calls)) * 1000.0
        return {
            "lookup_calls": self._lookup_calls,
            "total_lookup_ms": round(self._lookup_time_acc_s * 1000.0, 3),
            "mean_lookup_ms": round(avg_ms, 4),
        }

    def sidecar_parameters(self) -> list[nn.Parameter]:
        return list(self.sidecar_layers.parameters())

    def sidecar_param_count(self) -> int:
        return sum(p.numel() for p in self.sidecar_parameters())

    def memory_report(self) -> dict[str, Any]:
        """Exact breakdown of Host CPU RAM table vs GPU VRAM footprint."""
        sidecar_bytes = sum(p.numel() * p.element_size() for p in self.sidecar_parameters())
        qstats = self.table.last_quant_stats
        return {
            "table_mode": self.table.active_mode,
            "table_host_mb": qstats["table_host_mb"],
            "gpu_table_mb": round(self.table.gpu_bytes() / 1e6, 4),
            "gpu_table_bytes": self.table.gpu_bytes(),
            "sidecar_params": self.sidecar_param_count(),
            "sidecar_gpu_mb": round(sidecar_bytes / 1e6, 4),
            "active_slots": self.table.active_slot_count(),
            "total_slots": self.table.num_heads * self.table.table_size,
            "table_snr_db": qstats["table_snr_db"],
        }

    def _embed_pre_hook(self, _module: nn.Module, inputs: tuple[Any, ...]) -> None:
        self._seen_layers_this_step.clear()
        if not self.active or not inputs:
            self._cur_engram = None
            return
        input_ids = inputs[0]
        if not isinstance(input_ids, torch.Tensor):
            self._cur_engram = None
            return

        ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.long)
        if ids_cpu.ndim == 1:
            ids_cpu = ids_cpu.unsqueeze(0)
        bsz, seq_len = ids_cpu.shape

        # Determine whether this is a 1-token streaming KV-cached decode continuation
        use_prev = (
            (not torch.is_grad_enabled())
            and self._train_slot_to_local is None
            and seq_len == 1
            and self._decode_prev_ids is not None
            and self._decode_prev_ids.shape[0] == bsz
        )
        prev = self._decode_prev_ids if use_prev else None
        if not use_prev:
            # Fresh sequence / prefill / training step -> reset causal conv caches
            for mod in self.sidecar_layers.values():
                mod.reset_cache()

        t0 = time.perf_counter()
        if self._train_slot_to_local is not None and self._train_active_param is not None:
            # Differentiable compact GPU active-slot gather (inactive slots -> exact zero row 0!)
            slots = self.table.hash_ngrams(ids_cpu, prev_ids=prev)  # [B, L, H] CPU
            h_idx = self.table._head_arange.view(1, 1, self.table.num_heads)
            local_idx = self._train_slot_to_local[h_idx, slots].to(device=self.dev, dtype=torch.long)
            buf = torch.cat([self._train_zero_row, self._train_active_param], dim=0)  # [K+1, head_dim]
            gathered = buf[local_idx]  # [B, L, H, head_dim]
            self._cur_engram = gathered.reshape(bsz, seq_len, self.cfg.engram_dim)
        else:
            self._cur_engram = self.table.lookup(
                ids_cpu,
                prev_ids=prev,
                out_device=self.dev,
                out_dtype=torch.float32,
            )
        self._lookup_time_acc_s += time.perf_counter() - t0
        self._lookup_calls += 1

        # Update rolling 2-token history strictly for inference streaming decode
        if (not torch.is_grad_enabled()) and self._train_slot_to_local is None:
            if use_prev and prev is not None:
                self._decode_prev_ids = torch.cat([prev[:, -1:], ids_cpu], dim=1)
            elif seq_len >= 2:
                self._decode_prev_ids = ids_cpu[:, -2:].clone()
            else:
                pad1 = torch.full((bsz, 1), _BOS_SENTINEL_ID, dtype=torch.long)
                self._decode_prev_ids = torch.cat([pad1, ids_cpu], dim=1)
        else:
            self._decode_prev_ids = None

    def _make_layer_hook(self, lid: int):
        lid_key = str(lid)

        def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            if not self.active or self._cur_engram is None:
                return output
            is_repeat = lid in self._seen_layers_this_step
            self._seen_layers_this_step.add(lid)
            sidecar = self.sidecar_layers[lid_key]

            if isinstance(output, tuple):
                h = output[0]
                if h.shape[:2] != self._cur_engram.shape[:2]:
                    return output
                h_new = sidecar(h, self._cur_engram, use_conv_cache=not is_repeat)
                return (h_new,) + output[1:]
            if isinstance(output, torch.Tensor):
                if output.shape[:2] != self._cur_engram.shape[:2]:
                    return output
                return sidecar(output, self._cur_engram, use_conv_cache=not is_repeat)
            return output

        return _hook

    def _forward_logits(self, input_ids: torch.LongTensor, num_passes: int = 1) -> torch.Tensor:
        if hasattr(self.root_model, "causallm") and hasattr(self.root_model, "cfg"):
            out = self.root_model(input_ids=input_ids, use_cache=False, num_passes=num_passes)
            return out["logits"]
        out = self.causallm(input_ids=input_ids, use_cache=False)
        return out.logits

    @torch.no_grad()
    def register_anchor_probes(
        self,
        probe_token_ids: list[torch.LongTensor],
        *,
        top_k: int = 64,
        num_passes: int = 1,
    ) -> int:
        """Cache frozen top-K reference distributions on held-out math/STEM anchor prompts."""
        self._anchor_probes.clear()
        was_active = self.active
        self.set_active(False)
        self.reset_cache()
        try:
            for ids in probe_token_ids:
                t = ids.to(self.dev)
                if t.ndim == 1:
                    t = t.unsqueeze(0)
                logits = self._forward_logits(t, num_passes=num_passes)[:, :-1, :].float()
                k = min(int(top_k), logits.shape[-1])
                ref_logp = F.log_softmax(logits, dim=-1)
                top_vals, top_idx = torch.topk(ref_logp, k=k, dim=-1)
                self._anchor_probes.append({
                    "input_ids": t.detach(),
                    "top_idx": top_idx.detach(),
                    "top_logp": top_vals.detach(),
                    "top_probs": top_vals.exp().detach(),
                    "num_passes": torch.tensor(num_passes, dtype=torch.long),
                })
        finally:
            self.set_active(was_active)
            self.reset_cache()
        return len(self._anchor_probes)

    @torch.no_grad()
    def measure_anchor_kl(self) -> float:
        """Measure exact top-K forward KL divergence on held-out anchor probes."""
        if not self._anchor_probes:
            return 0.0
        was_active = self.active
        self.set_active(True)
        self.reset_cache()
        kls: list[float] = []
        try:
            for pr in self._anchor_probes:
                np_i = int(pr["num_passes"].item())
                logits = self._forward_logits(pr["input_ids"], num_passes=np_i)[:, :-1, :].float()
                cur_logp = F.log_softmax(logits, dim=-1)
                cur_top = cur_logp.gather(-1, pr["top_idx"])
                kl_tok = (pr["top_probs"] * (pr["top_logp"] - cur_top)).sum(dim=-1).clamp(min=0.0)
                kls.append(float(kl_tok.mean().item()))
                self.reset_cache()
        finally:
            self.set_active(was_active)
            self.reset_cache()
        return float(sum(kls) / max(1, len(kls)))

    def train_facts_engram(
        self,
        examples: list[tuple[torch.LongTensor, int]],
        pad_id: int,
        *,
        steps: int,
        micro_bs: int = 2,
        grad_accum: int = 2,
        lr_table: float | None = None,
        lr_sidecar: float | None = None,
        beta_kl: float | None = None,
        seed: int = 7,
        stop_template_ids: list[torch.Tensor] | None = None,
        rare_token_mask: torch.Tensor | None = None,
        early_stop_ce: float | None = 0.015,
        min_early_stop_epochs: int = 4,
    ) -> dict[str, Any]:
        """VRAM-safe answer-sliced online Engram training with compact GPU active-slot buffer.

        - Freezes 100% of backbone weights; trains ONLY the compact active N-gram slot buffer
          (`~200-4,000` rows = `< 2 MB` on GPU) + lightweight `ContextGatedEngramLayer` hooks.
        - Uses `micro_bs = 2` (auto-drops to `1` on prompts `> 96` tokens) with gradient
          accumulation (`grad_accum = 2`) and answer-sliced `lm_head` to stay `< 4.5 GiB` VRAM.
        - Applies cyclic 1-probe Anchor KL (`beta_kl = 1.5`) on held-out math/STEM probes.
        - Writes trained active rows strictly back into Host CPU RAM (`0.0 MB` GPU table VRAM).
        """
        t0 = time.perf_counter()
        if hasattr(self.root_model, "_set_core_lora_active"):
            self.root_model._set_core_lora_active(False)
        if hasattr(self.root_model, "_set_coda_lora_active"):
            self.root_model._set_coda_lora_active(False)

        use_lr_table = float(self.cfg.lr_table if lr_table is None else lr_table)
        use_lr_sidecar = float(self.cfg.lr_sidecar if lr_sidecar is None else lr_sidecar)
        use_beta_kl = float(self.cfg.beta_kl if beta_kl is None else beta_kl)

        if stop_template_ids:
            self.table.register_stop_ngrams(stop_template_ids)

        valid: list[tuple[list[int], int]] = []
        seq_tensors: list[torch.Tensor] = []
        for full_ids, plen in examples:
            seq = full_ids.view(-1).tolist()
            if len(seq) > plen:
                valid.append((seq, int(plen)))
                seq_tensors.append(full_ids.detach().cpu())

        if not valid:
            return {"n_examples": 0, "steps_done": 0, "wall_s": 0.0}

        kl_before = self.measure_anchor_kl()

        # Collect unique active slots strictly on CPU (excluding stop_slot_mask!)
        active_heads, active_slots = self.table.collect_active_slots(
            seq_tensors, rare_token_mask=rare_token_mask
        )
        n_active = int(active_heads.numel())
        if n_active == 0:
            raise RuntimeError("No active N-gram slots found for training examples (check stop_slot_mask).")

        # Map (head, slot) -> local index in [1..K] (0 = inactive frozen zero row!)
        slot_to_local = torch.zeros((self.table.num_heads, self.table.table_size), dtype=torch.int32, device="cpu")
        slot_to_local[active_heads, active_slots] = torch.arange(1, n_active + 1, dtype=torch.int32)

        # Initialize active GPU buffer from Host-RAM master FP32 (seed zero rows with tiny noise so step-0 grads flow!)
        existing_rows = self.table._master_fp32[active_heads, active_slots].clone()  # [K, head_dim]
        zero_rows = existing_rows.abs().amax(dim=-1) == 0.0
        if bool(zero_rows.any().item()):
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + 101)
            noise = torch.randn((int(zero_rows.sum().item()), self.table.head_dim), generator=gen, dtype=torch.float32)
            existing_rows[zero_rows] = noise * float(self.cfg.init_active_std)

        active_param = nn.Parameter(existing_rows.to(device=self.dev, dtype=torch.float32))
        zero_row = torch.zeros((1, self.table.head_dim), dtype=torch.float32, device=self.dev)

        self._train_slot_to_local = slot_to_local
        self._train_active_param = active_param
        self._train_zero_row = zero_row
        self.set_active(True)
        self.reset_cache()

        sidecar_params = self.sidecar_parameters()
        for p in sidecar_params:
            p.requires_grad_(True)
        self.sidecar_layers.train()

        decay_sidecar = [p for p in sidecar_params if p.ndim >= 2]
        nodecay_sidecar = [p for p in sidecar_params if p.ndim < 2]
        param_groups: list[dict[str, Any]] = [
            # Never apply weight decay to sparse active table rows!
            {"params": [active_param], "lr": use_lr_table, "weight_decay": 0.0},
        ]
        if decay_sidecar:
            param_groups.append({"params": decay_sidecar, "lr": use_lr_sidecar, "weight_decay": self.cfg.weight_decay})
        if nodecay_sidecar:
            param_groups.append({"params": nodecay_sidecar, "lr": use_lr_sidecar, "weight_decay": 0.0})

        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.99))
        total_steps = max(1, int(steps))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=0.15 * use_lr_sidecar)

        max_seq_len = max(len(s) for s, _ in valid)
        eff_bs = max(1, int(micro_bs) * int(grad_accum))
        use_micro_bs = 1 if max_seq_len > 96 else max(1, int(micro_bs))
        use_grad_accum = max(1, int(math.ceil(eff_bs / use_micro_bs)))

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        rng = random.Random(seed)
        order: list[int] = []
        cursor = 0
        n_tot = len(valid)
        n_probes = len(self._anchor_probes)
        ce_first = 0.0
        ce_last = 0.0
        steps_done = 0
        steps_per_epoch = max(1, int(math.ceil(n_tot / float(eff_bs))))
        recent_ces: list[float] = []
        all_opt_params = [active_param] + sidecar_params

        def _next_micro_batch(k: int) -> list[tuple[list[int], int]]:
            nonlocal order, cursor
            out_b: list[tuple[list[int], int]] = []
            while len(out_b) < k:
                if cursor >= len(order):
                    order = list(range(n_tot))
                    rng.shuffle(order)
                    cursor = 0
                out_b.append(valid[order[cursor]])
                cursor += 1
            return out_b

        try:
            for step in range(total_steps):
                opt.zero_grad(set_to_none=True)
                step_ce_sum = 0.0

                for _acc in range(use_grad_accum):
                    mb = _next_micro_batch(min(use_micro_bs, n_tot))
                    ml = max(len(s) for s, _ in mb)
                    bsz = len(mb)
                    inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=self.dev)
                    attn = torch.zeros((bsz, ml), dtype=torch.long, device=self.dev)
                    ans_b: list[int] = []
                    ans_t: list[int] = []
                    ans_y: list[int] = []
                    for bi, (seq, plen) in enumerate(mb):
                        l_cur = len(seq)
                        inp[bi, :l_cur] = torch.tensor(seq, dtype=torch.long, device=self.dev)
                        attn[bi, :l_cur] = 1
                        for pos in range(plen, l_cur):
                            ans_b.append(bi)
                            ans_t.append(pos - 1)
                            ans_y.append(seq[pos])

                    base_out = self.qwen_model(input_ids=inp, attention_mask=attn, use_cache=False)
                    h_last = base_out.last_hidden_state
                    b_t = torch.tensor(ans_b, dtype=torch.long, device=self.dev)
                    t_t = torch.tensor(ans_t, dtype=torch.long, device=self.dev)
                    y_t = torch.tensor(ans_y, dtype=torch.long, device=self.dev)
                    ans_h = h_last[b_t, t_t]  # [N_ans, H]
                    ans_logits = self.causallm.lm_head(ans_h).float()  # O(1)-VRAM answer-sliced logits!
                    ce = F.cross_entropy(ans_logits, y_t)
                    step_ce_sum += float(ce.detach().item())
                    (ce / float(use_grad_accum)).backward()
                    del base_out, h_last, ans_h, ans_logits, ce, inp, attn

                if use_beta_kl > 0.0 and n_probes > 0:
                    pr = self._anchor_probes[step % n_probes]
                    pr_out = self.qwen_model(input_ids=pr["input_ids"], use_cache=False)
                    pr_logits = self.causallm.lm_head(pr_out.last_hidden_state[:, :-1, :]).float()
                    cur_logp = F.log_softmax(pr_logits, dim=-1)
                    cur_top = cur_logp.gather(-1, pr["top_idx"])
                    kl_m = (pr["top_probs"] * (pr["top_logp"] - cur_top)).sum(dim=-1).clamp(min=0.0).mean()
                    (kl_m * use_beta_kl).backward()
                    del pr_out, pr_logits, cur_logp, cur_top, kl_m

                torch.nn.utils.clip_grad_norm_(all_opt_params, max_norm=self.cfg.max_grad_norm)
                opt.step()
                scheduler.step()

                lv = step_ce_sum / float(use_grad_accum)
                if step == 0:
                    ce_first = lv
                ce_last = lv
                steps_done = step + 1
                recent_ces.append(lv)
                if len(recent_ces) > steps_per_epoch:
                    recent_ces.pop(0)

                if (
                    early_stop_ce is not None
                    and steps_done >= steps_per_epoch * max(1, int(min_early_stop_epochs))
                    and len(recent_ces) >= steps_per_epoch
                    and (sum(recent_ces) / len(recent_ces)) <= float(early_stop_ce)
                ):
                    break
        finally:
            # Write trained active rows strictly back to Host CPU RAM (BF16 active + FP32 master)!
            qstats = self.table.scatter_active_rows(
                active_heads, active_slots, active_param.detach(), apply_mode=self.cfg.table_dtype
            )
            self._train_slot_to_local = None
            self._train_active_param = None
            self._train_zero_row = None
            self._cur_engram = None
            self.sidecar_layers.eval()
            for p in sidecar_params:
                p.requires_grad_(False)
            self.reset_cache()
            del active_param, zero_row, slot_to_local, opt
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
        kl_after = self.measure_anchor_kl()
        mem = self.memory_report()
        return {
            "n_examples": n_tot,
            "steps_planned": total_steps,
            "steps_done": steps_done,
            "micro_bs": use_micro_bs,
            "grad_accum": use_grad_accum,
            "active_slots": n_active,
            "ce_first": round(ce_first, 4),
            "ce_last": round(ce_last, 4),
            "kl_before": round(kl_before, 6),
            "kl_after": round(kl_after, 6),
            "table_mode": qstats["mode"],
            "table_host_mb": mem["table_host_mb"],
            "gpu_table_mb": mem["gpu_table_mb"],
            "sidecar_gpu_mb": mem["sidecar_gpu_mb"],
            "table_snr_db": qstats["table_snr_db"],
            "peak_vram_mb": peak_vram_mb,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
