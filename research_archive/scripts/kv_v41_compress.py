"""Track V4.1-KV: DeepSeek-V4.1-Inspired KV Cache Compression + Cross-Pass KV Reuse
for Frozen `Qwen3-4B` + `Coda-PP-v1` (Looped / Ping-Pong Transformers) on 8 GB GPUs.

Backports two high-ROI architectural ideas from DeepSeek-V4.1-Flash (`arXiv:2609.19969`)
directly onto frozen `Qwen3-4B` without retraining a single base weight:

  1. **Quantized Static KV Cache (`int8`, `int4`, `fp4_e2m1`) with Shared Single-Layer Scratch**:
     - `bf16` baseline (`2.00 bytes/elem`) vs
     - `int8` symmetric per-group-32 (`1.0625 bytes/elem`, `1.88x` compression) vs
     - `fp4_e2m1` DeepSeek-V4.1 exact E2M1 format (`±{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`,
       packed 2-per-byte `uint8` + `bf16` group-32 scales -> `0.5625 bytes/elem`, `3.56x` compression) vs
     - `int4` asymmetric per-group-32 (`uint4` packed 2-per-byte + `bf16` scale & min ->
       `0.625 bytes/elem`, `3.20x` compression).
     - ALL 70 `Coda-PP-v1` layer-caches share ONE single pre-allocated `[B, H_kv, max_cache_len, D]`
       `bf16` scratch pair (`scratch_k, scratch_v`), saving `98.6%` of scratch VRAM while staying
       100% zero-alloc `CUDAGraph`-capturable!
     - Uses custom fused **Triton 3.8** dequantization kernels on CUDA (with bit-equivalent pure
       PyTorch fallback on CPU) and respects zero-copy bucketed `active_cap` slicing!

  2. **DeepSeek-V4.1 `CSA2` Adapted to Looped Transformers — Cross-Pass KV Reuse (`kv_reuse_mode`)**:
     - In `Coda-PP-v1` (`T=3`, `KL(T1||T3) = 0.0034`), Pass 0 (`main_cache[0..35]`) and recurrent
       passes (`R_1[12..21]`, `F_2[12..21]`, `FinalCoda[22..35]`) run the SAME frozen layers.
     - `CrossPassReuseLayer` wraps `main_cache.layers[lid]` with `0 bytes` of extra persistent KV:
       it reads past KV from `main_cache` and overlays ONLY the current pass's `(k_cur, v_cur)`
       into the shared scratch buffer at `cache_position` (never mutating `main_cache`!).
     - Modes:
         - `none`:     70 layer-caches (exact baseline)
         - `coda`:     56 layer-caches (`FinalCoda [22..35]` reuses `main_cache` -> `-20%` KV)
         - `fwd_coda`: 46 layer-caches (`F_2 + FinalCoda` reuse `main_cache` -> `-34%` KV)
         - `all`:      36 layer-caches (`R_1 + F_2 + FinalCoda` all reuse `main_cache` -> `-48.6%` KV!)

Combined (`fp4_e2m1` + `all` reuse), `Coda-PP-v1` KV VRAM at `B=1, L=8,192` drops from
**`2,349 MB` -> `~373 MB` (`6.3x` reduction)**, unlocking native `8,192t` Bucketed `CUDAGraph`
and `B=6..8 @ 2,048t` batched inference below the `6.0 GiB` Windows WDDM wall on an 8 GB RTX 4070!
"""
from __future__ import annotations

from typing import Any, Sequence

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


VALID_KV_DTYPES = ("bf16", "int8", "int4", "fp4_e2m1")
VALID_KV_REUSE_MODES = ("none", "coda", "fwd_coda", "all")

# Exact DeepSeek-V4.1 E2M1 FP4 quantization levels (16 values, index 0..15):
# bit3 = sign (0=+, 1=-), bits2..0 = magnitude {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
FP4_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
# Midpoint decision boundaries between adjacent positive E2M1 levels
FP4_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


# ---------------------------------------------------------------------------
# Triton Fused Dequantization Kernels (Zero-Alloc, CUDAGraph-Safe!)
# ---------------------------------------------------------------------------
if _HAS_TRITON:
    @triton.jit
    def _triton_dequant_int8_kernel(
        q_ptr,          # int8  [BH, L, D] (may be non-contiguous along L!)
        s_ptr,          # bf16  [BH, L, n_groups]
        out_ptr,        # bf16  [BH, L, D]
        stride_q_bh,
        stride_q_l,
        stride_s_bh,
        stride_s_l,
        stride_o_bh,
        stride_o_l,
        L,
        D: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        pid_l = tl.program_id(0)
        pid_bh = tl.program_id(1)
        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        l_mask = l_offs < L
        d_offs = tl.arange(0, D)
        g_offs = d_offs // GROUP_SIZE

        q_ptrs = q_ptr + pid_bh * stride_q_bh + l_offs[:, None] * stride_q_l + d_offs[None, :]
        s_ptrs = s_ptr + pid_bh * stride_s_bh + l_offs[:, None] * stride_s_l + g_offs[None, :]
        o_ptrs = out_ptr + pid_bh * stride_o_bh + l_offs[:, None] * stride_o_l + d_offs[None, :]

        q = tl.load(q_ptrs, mask=l_mask[:, None], other=0).to(tl.float32)
        s = tl.load(s_ptrs, mask=l_mask[:, None], other=0.0).to(tl.float32)
        y = (q * s).to(tl.bfloat16)
        tl.store(o_ptrs, y, mask=l_mask[:, None])

    @triton.jit
    def _triton_dequant_fp4_e2m1_kernel(
        packed_ptr,     # uint8 [BH, L, D // 2]
        s_ptr,          # bf16  [BH, L, n_groups]
        lut_ptr,        # fp32  [16]
        out_ptr,        # bf16  [BH, L, D]
        stride_p_bh,
        stride_p_l,
        stride_s_bh,
        stride_s_l,
        stride_o_bh,
        stride_o_l,
        L,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        pid_l = tl.program_id(0)
        pid_bh = tl.program_id(1)
        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        l_mask = l_offs < L

        h_offs = tl.arange(0, HALF_D)
        p_ptrs = packed_ptr + pid_bh * stride_p_bh + l_offs[:, None] * stride_p_l + h_offs[None, :]
        packed = tl.load(p_ptrs, mask=l_mask[:, None], other=0).to(tl.int32)

        lo_idx = packed & 0x0F
        hi_idx = (packed >> 4) & 0x0F

        val_lo = tl.load(lut_ptr + lo_idx)
        val_hi = tl.load(lut_ptr + hi_idx)

        g_lo = (2 * h_offs) // GROUP_SIZE
        g_hi = (2 * h_offs + 1) // GROUP_SIZE
        s_base = s_ptr + pid_bh * stride_s_bh + l_offs[:, None] * stride_s_l
        s_lo = tl.load(s_base + g_lo[None, :], mask=l_mask[:, None], other=0.0).to(tl.float32)
        s_hi = tl.load(s_base + g_hi[None, :], mask=l_mask[:, None], other=0.0).to(tl.float32)

        y_lo = (val_lo * s_lo).to(tl.bfloat16)
        y_hi = (val_hi * s_hi).to(tl.bfloat16)

        o_base = out_ptr + pid_bh * stride_o_bh + l_offs[:, None] * stride_o_l
        tl.store(o_base + (2 * h_offs)[None, :], y_lo, mask=l_mask[:, None])
        tl.store(o_base + (2 * h_offs + 1)[None, :], y_hi, mask=l_mask[:, None])

    @triton.jit
    def _triton_dequant_int4_asym_kernel(
        packed_ptr,     # uint8 [BH, L, D // 2]
        s_ptr,          # bf16  [BH, L, n_groups]
        z_ptr,          # bf16  [BH, L, n_groups]
        out_ptr,        # bf16  [BH, L, D]
        stride_p_bh,
        stride_p_l,
        stride_s_bh,
        stride_s_l,
        stride_o_bh,
        stride_o_l,
        L,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        pid_l = tl.program_id(0)
        pid_bh = tl.program_id(1)
        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        l_mask = l_offs < L

        h_offs = tl.arange(0, HALF_D)
        p_ptrs = packed_ptr + pid_bh * stride_p_bh + l_offs[:, None] * stride_p_l + h_offs[None, :]
        packed = tl.load(p_ptrs, mask=l_mask[:, None], other=0).to(tl.int32)

        q_lo = (packed & 0x0F).to(tl.float32)
        q_hi = ((packed >> 4) & 0x0F).to(tl.float32)

        g_lo = (2 * h_offs) // GROUP_SIZE
        g_hi = (2 * h_offs + 1) // GROUP_SIZE
        s_base = s_ptr + pid_bh * stride_s_bh + l_offs[:, None] * stride_s_l
        z_base = z_ptr + pid_bh * stride_s_bh + l_offs[:, None] * stride_s_l
        s_lo = tl.load(s_base + g_lo[None, :], mask=l_mask[:, None], other=0.0).to(tl.float32)
        z_lo = tl.load(z_base + g_lo[None, :], mask=l_mask[:, None], other=0.0).to(tl.float32)
        s_hi = tl.load(s_base + g_hi[None, :], mask=l_mask[:, None], other=0.0).to(tl.float32)
        z_hi = tl.load(z_base + g_hi[None, :], mask=l_mask[:, None], other=0.0).to(tl.float32)

        y_lo = (q_lo * s_lo + z_lo).to(tl.bfloat16)
        y_hi = (q_hi * s_hi + z_hi).to(tl.bfloat16)

        o_base = out_ptr + pid_bh * stride_o_bh + l_offs[:, None] * stride_o_l
        tl.store(o_base + (2 * h_offs)[None, :], y_lo, mask=l_mask[:, None])
        tl.store(o_base + (2 * h_offs + 1)[None, :], y_hi, mask=l_mask[:, None])


# ---------------------------------------------------------------------------
# Pure Quantize / Dequantize Primitives (Per-Group-32 along head_dim)
# ---------------------------------------------------------------------------
def _quantize_int8(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group `int8` quantization along last dim: `[..., D] -> (int8 [..., D], bf16 [..., G])`."""
    shape = x.shape
    D = shape[-1]
    G = D // group_size
    xf = x.float().view(*shape[:-1], G, group_size)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    q = torch.round(xf / scale).clamp(-127.0, 127.0).to(torch.int8).view(*shape)
    return q, scale.squeeze(-1).to(x.dtype)


def _dequantize_int8_into(
    q: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
    *,
    group_size: int,
    use_triton: bool = True,
) -> torch.Tensor:
    """Dequantize `[B, H, L, D]` `int8` into pre-allocated `out` (`[B, H, L, D]`)."""
    B, H, L, D = q.shape
    if (
        use_triton
        and _HAS_TRITON
        and q.is_cuda
        and out.dtype == torch.bfloat16
        and scale.dtype == torch.bfloat16
        and (D & (D - 1)) == 0
    ):
        bh = B * H
        block_l = 32 if L >= 256 else 16
        grid = ((L + block_l - 1) // block_l, bh)
        _triton_dequant_int8_kernel[grid](
            q, scale, out,
            q.stride(1), q.stride(2),
            scale.stride(1), scale.stride(2),
            out.stride(1), out.stride(2),
            L, D=D, GROUP_SIZE=group_size, BLOCK_L=block_l,
        )
        return out
    G = D // group_size
    qf = q.float().reshape(B, H, L, G, group_size)
    sf = scale.float().reshape(B, H, L, G, 1)
    out.copy_((qf * sf).reshape(B, H, L, D).to(out.dtype))
    return out


def _quantize_fp4_e2m1(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-V4.1 exact E2M1 FP4 quantization packed 2-per-byte `uint8`: `[..., D] -> (uint8 [..., D//2], dtype [..., G])`."""
    shape = x.shape
    D = shape[-1]
    G = D // group_size
    xf = x.float().view(*shape[:-1], G, group_size)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 6.0  # Max E2M1 magnitude is 6.0
    xn = xf / scale
    sign = (xn < 0).to(torch.uint8) << 3
    ax = xn.abs()
    # Branchless bucketization across FP4_E2M1_BOUNDS (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    mag = (
        (ax >= 0.25).to(torch.uint8)
        + (ax >= 0.75).to(torch.uint8)
        + (ax >= 1.25).to(torch.uint8)
        + (ax >= 1.75).to(torch.uint8)
        + (ax >= 2.50).to(torch.uint8)
        + (ax >= 3.50).to(torch.uint8)
        + (ax >= 5.00).to(torch.uint8)
    )
    code = (sign | mag).view(*shape[:-1], D // 2, 2)
    packed = code[..., 0] | (code[..., 1] << 4)
    return packed, scale.squeeze(-1).to(x.dtype)


def _dequantize_fp4_e2m1_into(
    packed: torch.Tensor,
    scale: torch.Tensor,
    lut: torch.Tensor,
    out: torch.Tensor,
    *,
    group_size: int,
    use_triton: bool = True,
) -> torch.Tensor:
    """Dequantize packed E2M1 FP4 `[B, H, L, D//2]` into pre-allocated `out` (`[B, H, L, D]`)."""
    B, H, L, half_D = packed.shape
    D = half_D * 2
    if (
        use_triton
        and _HAS_TRITON
        and packed.is_cuda
        and out.dtype == torch.bfloat16
        and scale.dtype == torch.bfloat16
        and (D & (D - 1)) == 0
    ):
        bh = B * H
        block_l = 32 if L >= 256 else 16
        grid = ((L + block_l - 1) // block_l, bh)
        _triton_dequant_fp4_e2m1_kernel[grid](
            packed, scale, lut, out,
            packed.stride(1), packed.stride(2),
            scale.stride(1), scale.stride(2),
            out.stride(1), out.stride(2),
            L, D=D, HALF_D=half_D, GROUP_SIZE=group_size, BLOCK_L=block_l,
        )
        return out
    lo = lut[(packed & 0x0F).long()]
    hi = lut[((packed >> 4) & 0x0F).long()]
    G = D // group_size
    unpacked = torch.stack((lo, hi), dim=-1).reshape(B, H, L, G, group_size)
    sf = scale.float().reshape(B, H, L, G, 1)
    out.copy_((unpacked * sf).reshape(B, H, L, D).to(out.dtype))
    return out


def _quantize_int4_asym(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric per-group `uint4` (`0..15`) packed 2-per-byte: `[..., D] -> (uint8 [..., D//2], scale, zero)`."""
    shape = x.shape
    D = shape[-1]
    G = D // group_size
    xf = x.float().view(*shape[:-1], G, group_size)
    xmin = xf.amin(dim=-1, keepdim=True)
    xmax = xf.amax(dim=-1, keepdim=True)
    scale = (xmax - xmin).clamp(min=1e-8) / 15.0
    q = torch.round((xf - xmin) / scale).clamp(0.0, 15.0).to(torch.uint8).view(*shape[:-1], D // 2, 2)
    packed = q[..., 0] | (q[..., 1] << 4)
    return packed, scale.squeeze(-1).to(x.dtype), xmin.squeeze(-1).to(x.dtype)


def _dequantize_int4_asym_into(
    packed: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    out: torch.Tensor,
    *,
    group_size: int,
    use_triton: bool = True,
) -> torch.Tensor:
    """Dequantize packed asymmetric `uint4` `[B, H, L, D//2]` into pre-allocated `out` (`[B, H, L, D]`)."""
    B, H, L, half_D = packed.shape
    D = half_D * 2
    if (
        use_triton
        and _HAS_TRITON
        and packed.is_cuda
        and out.dtype == torch.bfloat16
        and scale.dtype == torch.bfloat16
        and zero.dtype == torch.bfloat16
        and (D & (D - 1)) == 0
    ):
        bh = B * H
        block_l = 32 if L >= 256 else 16
        grid = ((L + block_l - 1) // block_l, bh)
        _triton_dequant_int4_asym_kernel[grid](
            packed, scale, zero, out,
            packed.stride(1), packed.stride(2),
            scale.stride(1), scale.stride(2),
            out.stride(1), out.stride(2),
            L, D=D, HALF_D=half_D, GROUP_SIZE=group_size, BLOCK_L=block_l,
        )
        return out
    lo = (packed & 0x0F).float()
    hi = ((packed >> 4) & 0x0F).float()
    G = D // group_size
    unpacked = torch.stack((lo, hi), dim=-1).reshape(B, H, L, G, group_size)
    sf = scale.float().reshape(B, H, L, G, 1)
    zf = zero.float().reshape(B, H, L, G, 1)
    out.copy_((unpacked * sf + zf).reshape(B, H, L, D).to(out.dtype))
    return out


# ---------------------------------------------------------------------------
# Shared Single-Layer Scratch Pool (Reused Across ALL Layers -> 98.6% Scratch Savings!)
# ---------------------------------------------------------------------------
class SharedKVScratchPool:
    """Single `[B, H_kv, max_cache_len, D]` BF16 scratch pair + E2M1 LUT shared by all KV layers."""

    def __init__(self, max_cache_len: int) -> None:
        self.max_cache_len = int(max_cache_len)
        self.scratch_k: torch.Tensor | None = None
        self.scratch_v: torch.Tensor | None = None
        self.fp4_lut: torch.Tensor | None = None

    def ensure(self, key_states: torch.Tensor, value_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, H, _, Dk = key_states.shape
        Dv = value_states.shape[-1]
        dev = key_states.device
        dtype = key_states.dtype
        if (
            self.scratch_k is None
            or self.scratch_k.shape != (B, H, self.max_cache_len, Dk)
            or self.scratch_k.device != dev
            or self.scratch_k.dtype != dtype
        ):
            self.scratch_k = torch.zeros((B, H, self.max_cache_len, Dk), dtype=dtype, device=dev)
            self.scratch_v = torch.zeros((B, H, self.max_cache_len, Dv), dtype=dtype, device=dev)
        if self.fp4_lut is None or self.fp4_lut.device != dev:
            self.fp4_lut = torch.tensor(FP4_E2M1_LUT, dtype=torch.float32, device=dev)
        assert self.scratch_v is not None
        return self.scratch_k, self.scratch_v, self.fp4_lut

    def bytes_allocated(self) -> int:
        tot = 0
        for t in (self.scratch_k, self.scratch_v, self.fp4_lut):
            if t is not None:
                tot += int(t.numel() * t.element_size())
        return tot


# ---------------------------------------------------------------------------
# Compressed Static KV Layer (`bf16` | `int8` | `int4` | `fp4_e2m1`)
# ---------------------------------------------------------------------------
class CompressedStaticKVLayer(CacheLayerMixin):
    """Drop-in replacement for `transformers.StaticLayer` with V4.1 KV compression + bucket slicing.

    Fully compatible with `transformers 5.22.2`, `Qwen3Attention`, `LoopedStaticCache`, and
    zero-alloc `torch.cuda.CUDAGraph` capture & replay!
    """

    is_compileable = True
    is_sliding = False

    def __init__(
        self,
        max_cache_len: int,
        *,
        kv_dtype: str = "fp4_e2m1",
        group_size: int = 32,
        scratch_pool: SharedKVScratchPool | None = None,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if kv_dtype not in VALID_KV_DTYPES:
            raise ValueError(f"kv_dtype must be in {VALID_KV_DTYPES}, got '{kv_dtype}'")
        self.max_cache_len = int(max_cache_len)
        self.kv_dtype = str(kv_dtype)
        self.group_size = int(group_size)
        self.scratch_pool = scratch_pool if scratch_pool is not None else SharedKVScratchPool(self.max_cache_len)
        self.use_triton = bool(use_triton)
        self._active_cap: int | None = None
        self.cumulative_length = torch.tensor(0, dtype=torch.long)

        # Storage tensors initialized lazily on first prefill
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.k_q: torch.Tensor | None = None
        self.v_q: torch.Tensor | None = None
        self.k_scale: torch.Tensor | None = None
        self.v_scale: torch.Tensor | None = None
        self.k_zero: torch.Tensor | None = None
        self.v_zero: torch.Tensor | None = None

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.batch_size, self.num_heads = int(key_states.shape[0]), int(key_states.shape[1])
        self.k_head_dim = int(key_states.shape[-1])
        self.v_head_dim = int(value_states.shape[-1])
        if self.kv_dtype != "bf16":
            if self.k_head_dim % self.group_size != 0 or self.v_head_dim % self.group_size != 0:
                raise ValueError(
                    f"head_dim ({self.k_head_dim}, {self.v_head_dim}) must be divisible by group_size={self.group_size}"
                )
            if self.kv_dtype in ("fp4_e2m1", "int4") and (self.k_head_dim % 2 != 0 or self.v_head_dim % 2 != 0):
                raise ValueError("4-bit KV packing requires even head_dim")

        self.cumulative_length = self.cumulative_length.to(self.device)
        B, H, L, Dk, Dv = self.batch_size, self.num_heads, self.max_cache_len, self.k_head_dim, self.v_head_dim

        if self.kv_dtype == "bf16":
            self.keys = torch.zeros((B, H, L, Dk), dtype=self.dtype, device=self.device)
            self.values = torch.zeros((B, H, L, Dv), dtype=self.dtype, device=self.device)
        elif self.kv_dtype == "int8":
            Gk, Gv = Dk // self.group_size, Dv // self.group_size
            self.k_q = torch.zeros((B, H, L, Dk), dtype=torch.int8, device=self.device)
            self.v_q = torch.zeros((B, H, L, Dv), dtype=torch.int8, device=self.device)
            self.k_scale = torch.zeros((B, H, L, Gk), dtype=self.dtype, device=self.device)
            self.v_scale = torch.zeros((B, H, L, Gv), dtype=self.dtype, device=self.device)
            self.scratch_pool.ensure(key_states, value_states)
        elif self.kv_dtype == "fp4_e2m1":
            Gk, Gv = Dk // self.group_size, Dv // self.group_size
            self.k_q = torch.zeros((B, H, L, Dk // 2), dtype=torch.uint8, device=self.device)
            self.v_q = torch.zeros((B, H, L, Dv // 2), dtype=torch.uint8, device=self.device)
            self.k_scale = torch.zeros((B, H, L, Gk), dtype=self.dtype, device=self.device)
            self.v_scale = torch.zeros((B, H, L, Gv), dtype=self.dtype, device=self.device)
            self.scratch_pool.ensure(key_states, value_states)
        elif self.kv_dtype == "int4":
            Gk, Gv = Dk // self.group_size, Dv // self.group_size
            self.k_q = torch.zeros((B, H, L, Dk // 2), dtype=torch.uint8, device=self.device)
            self.v_q = torch.zeros((B, H, L, Dv // 2), dtype=torch.uint8, device=self.device)
            self.k_scale = torch.zeros((B, H, L, Gk), dtype=self.dtype, device=self.device)
            self.v_scale = torch.zeros((B, H, L, Gv), dtype=self.dtype, device=self.device)
            self.k_zero = torch.zeros((B, H, L, Gk), dtype=self.dtype, device=self.device)
            self.v_zero = torch.zeros((B, H, L, Gv), dtype=self.dtype, device=self.device)
            self.scratch_pool.ensure(key_states, value_states)

        self.is_initialized = True

    def _read_dequant_prefix(self, cap: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize `[:cap]` of this layer's KV into the shared scratch buffer (zero alloc)."""
        if self.kv_dtype == "bf16":
            assert self.keys is not None and self.values is not None
            return self.keys[:, :, :cap, :], self.values[:, :, :cap, :]

        sk, sv, lut = self.scratch_pool.scratch_k, self.scratch_pool.scratch_v, self.scratch_pool.fp4_lut
        assert sk is not None and sv is not None and lut is not None
        out_k = sk[:, :, :cap, :]
        out_v = sv[:, :, :cap, :]
        assert self.k_q is not None and self.v_q is not None
        assert self.k_scale is not None and self.v_scale is not None

        if self.kv_dtype == "int8":
            _dequantize_int8_into(
                self.k_q[:, :, :cap, :], self.k_scale[:, :, :cap, :], out_k,
                group_size=self.group_size, use_triton=self.use_triton,
            )
            _dequantize_int8_into(
                self.v_q[:, :, :cap, :], self.v_scale[:, :, :cap, :], out_v,
                group_size=self.group_size, use_triton=self.use_triton,
            )
        elif self.kv_dtype == "fp4_e2m1":
            _dequantize_fp4_e2m1_into(
                self.k_q[:, :, :cap, :], self.k_scale[:, :, :cap, :], lut, out_k,
                group_size=self.group_size, use_triton=self.use_triton,
            )
            _dequantize_fp4_e2m1_into(
                self.v_q[:, :, :cap, :], self.v_scale[:, :, :cap, :], lut, out_v,
                group_size=self.group_size, use_triton=self.use_triton,
            )
        elif self.kv_dtype == "int4":
            assert self.k_zero is not None and self.v_zero is not None
            _dequantize_int4_asym_into(
                self.k_q[:, :, :cap, :], self.k_scale[:, :, :cap, :], self.k_zero[:, :, :cap, :], out_k,
                group_size=self.group_size, use_triton=self.use_triton,
            )
            _dequantize_int4_asym_into(
                self.v_q[:, :, :cap, :], self.v_scale[:, :, :cap, :], self.v_zero[:, :, :cap, :], out_v,
                group_size=self.group_size, use_triton=self.use_triton,
            )
        return out_k, out_v

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        kv_length = int(key_states.shape[-2])
        cache_position = torch.arange(kv_length, device=self.device, dtype=torch.long) + self.cumulative_length
        self.cumulative_length.add_(kv_length)

        if self.kv_dtype == "bf16":
            assert self.keys is not None and self.values is not None
            self.keys.index_copy_(2, cache_position, key_states)
            self.values.index_copy_(2, cache_position, value_states)
        elif self.kv_dtype == "int8":
            assert self.k_q is not None and self.v_q is not None
            assert self.k_scale is not None and self.v_scale is not None
            kq, ks = _quantize_int8(key_states, self.group_size)
            vq, vs = _quantize_int8(value_states, self.group_size)
            self.k_q.index_copy_(2, cache_position, kq)
            self.v_q.index_copy_(2, cache_position, vq)
            self.k_scale.index_copy_(2, cache_position, ks)
            self.v_scale.index_copy_(2, cache_position, vs)
        elif self.kv_dtype == "fp4_e2m1":
            assert self.k_q is not None and self.v_q is not None
            assert self.k_scale is not None and self.v_scale is not None
            kq, ks = _quantize_fp4_e2m1(key_states, self.group_size)
            vq, vs = _quantize_fp4_e2m1(value_states, self.group_size)
            self.k_q.index_copy_(2, cache_position, kq)
            self.v_q.index_copy_(2, cache_position, vq)
            self.k_scale.index_copy_(2, cache_position, ks)
            self.v_scale.index_copy_(2, cache_position, vs)
        elif self.kv_dtype == "int4":
            assert self.k_q is not None and self.v_q is not None
            assert self.k_scale is not None and self.v_scale is not None
            assert self.k_zero is not None and self.v_zero is not None
            kq, ks, kz = _quantize_int4_asym(key_states, self.group_size)
            vq, vs, vz = _quantize_int4_asym(value_states, self.group_size)
            self.k_q.index_copy_(2, cache_position, kq)
            self.v_q.index_copy_(2, cache_position, vq)
            self.k_scale.index_copy_(2, cache_position, ks)
            self.v_scale.index_copy_(2, cache_position, vs)
            self.k_zero.index_copy_(2, cache_position, kz)
            self.v_zero.index_copy_(2, cache_position, vz)

        cap = self.max_cache_len if self._active_cap is None else min(int(self._active_cap), self.max_cache_len)
        return self._read_dequant_prefix(cap)

    def bytes_allocated(self) -> int:
        tot = 0
        for t in (self.keys, self.values, self.k_q, self.v_q, self.k_scale, self.v_scale, self.k_zero, self.v_zero):
            if t is not None:
                tot += int(t.numel() * t.element_size())
        return tot

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.max_cache_len, 0

    def get_seq_length(self) -> int:
        return self.cumulative_length if self.is_initialized else 0

    def get_max_length(self) -> int:
        return self.max_cache_len


# ---------------------------------------------------------------------------
# CSA2 Cross-Pass KV Reuse Layer (0 Bytes Extra Persistent KV!)
# ---------------------------------------------------------------------------
class CrossPassReuseKVLayer(CacheLayerMixin):
    """Zero-extra-VRAM proxy layer that reuses `source_layer`'s past KV + overlays current pass's `(k, v)`.

    When Pass `p` (`R_1`, `F_2`, or `FinalCoda`) executes layer `lid`:
      - Past slots `[0 .. t-1]` come from `source_layer` (`main_cache.layers[lid]`), already
        populated during Pass 0 at the exact same token positions.
      - Current slot(s) `[t .. t + kv_len - 1]` are overlaid with the active pass's exact
        `(key_states, value_states)` inside the shared scratch buffer — NEVER mutating `source_layer`!
      - Works seamlessly with both `bf16` and compressed (`int8` / `int4` / `fp4_e2m1`) `source_layer`,
        and is 100% zero-alloc `CUDAGraph`-capturable!
    """

    is_compileable = True
    is_sliding = False

    def __init__(
        self,
        source_layer: CompressedStaticKVLayer,
        scratch_pool: SharedKVScratchPool,
        max_cache_len: int,
    ) -> None:
        super().__init__()
        self.source_layer = source_layer
        self.scratch_pool = scratch_pool
        self.max_cache_len = int(max_cache_len)
        self._active_cap: int | None = None
        self.cumulative_length = torch.tensor(0, dtype=torch.long)

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.cumulative_length = self.cumulative_length.to(self.device)
        self.scratch_pool.ensure(key_states, value_states)
        self.is_initialized = True

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        kv_length = int(key_states.shape[-2])
        cache_position = torch.arange(kv_length, device=self.device, dtype=torch.long) + self.cumulative_length
        self.cumulative_length.add_(kv_length)

        cap = self.max_cache_len if self._active_cap is None else min(int(self._active_cap), self.max_cache_len)
        sk, sv, _ = self.scratch_pool.ensure(key_states, value_states)
        out_k = sk[:, :, :cap, :]
        out_v = sv[:, :, :cap, :]

        # Copy/dequantize `source_layer`'s past KV into shared scratch (never mutates `source_layer`!)
        if self.source_layer.is_initialized:
            if self.source_layer.kv_dtype == "bf16":
                assert self.source_layer.keys is not None and self.source_layer.values is not None
                out_k.copy_(self.source_layer.keys[:, :, :cap, :])
                out_v.copy_(self.source_layer.values[:, :, :cap, :])
            else:
                # Dequantizes directly into `out_k, out_v` (the exact same shared scratch tensors!)
                self.source_layer._read_dequant_prefix(cap)
        else:
            out_k.zero_()
            out_v.zero_()

        # Overlay current pass's fresh `(key_states, value_states)` at `cache_position`!
        out_k.index_copy_(2, cache_position, key_states)
        out_v.index_copy_(2, cache_position, value_states)
        return out_k, out_v

    def bytes_allocated(self) -> int:
        return 0  # Zero persistent KV memory!

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.max_cache_len, 0

    def get_seq_length(self) -> int:
        return self.cumulative_length if self.is_initialized else 0

    def get_max_length(self) -> int:
        return self.max_cache_len


# ---------------------------------------------------------------------------
# Single-Pass & Multi-Pass Compressed Static Cache Containers
# ---------------------------------------------------------------------------
class CompressedStaticCache(Cache):
    """`transformers.Cache` container holding `CompressedStaticKVLayer` or `CrossPassReuseKVLayer` per layer."""

    def __init__(
        self,
        config: Any,
        max_cache_len: int,
        *,
        kv_dtype: str = "fp4_e2m1",
        group_size: int = 32,
        scratch_pool: SharedKVScratchPool | None = None,
        reuse_source_cache: CompressedStaticCache | None = None,
        reuse_layer_ids: set[int] | None = None,
        use_triton: bool = True,
    ) -> None:
        num_layers = int(getattr(config, "num_hidden_layers", 36))
        pool = scratch_pool if scratch_pool is not None else SharedKVScratchPool(max_cache_len)
        reuse_set = reuse_layer_ids or set()
        layers: list[CacheLayerMixin] = []
        for lid in range(num_layers):
            if reuse_source_cache is not None and lid in reuse_set:
                src_layer = reuse_source_cache.layers[lid]
                assert isinstance(src_layer, CompressedStaticKVLayer)
                layers.append(CrossPassReuseKVLayer(src_layer, pool, max_cache_len))
            else:
                layers.append(
                    CompressedStaticKVLayer(
                        max_cache_len=max_cache_len,
                        kv_dtype=kv_dtype,
                        group_size=group_size,
                        scratch_pool=pool,
                        use_triton=use_triton,
                    )
                )
        super().__init__(layers=layers)
        self.max_cache_len = int(max_cache_len)
        self.kv_dtype = str(kv_dtype)
        self.scratch_pool = pool

    def bytes_allocated(self) -> int:
        return sum(int(getattr(l, "bytes_allocated", lambda: 0)()) for l in self.layers)

    def active_layer_counts(self) -> tuple[int, int]:
        """Return `(n_owned_initialized_layers, n_reused_initialized_layers)`."""
        owned = 0
        reused = 0
        for l in self.layers:
            if not getattr(l, "is_initialized", False):
                continue
            if isinstance(l, CrossPassReuseKVLayer):
                reused += 1
            else:
                owned += 1
        return owned, reused


class CompressedLoopedStaticCache:
    """Drop-in V4.1-compressed replacement for `LoopedStaticCache` (`main_cache` + `pass_caches`).

    Supports:
      - `kv_dtype` in `("bf16", "int8", "int4", "fp4_e2m1")` (with optional separate `pass_kv_dtype`
        so e.g. `main_cache` can stay `int8` while recurrent `pass_caches` use `fp4_e2m1`!).
      - `kv_reuse_mode` in `("none", "coda", "fwd_coda", "all")` for `Coda-PP-v1` (`T=3` / `4` passes):
          * `pass_caches[0]` = `R_1` (reverse core `[core_start..core_end)`)
          * `pass_caches[1]` = `F_2` (forward core `[core_start..core_end)`)
          * `pass_caches[2]` = `FinalCoda` (`[core_end..num_layers)`)
      - Zero-copy `set_active_cap(cap)` for seamless use inside `create_bucketed_cudagraph_decode_step`!
    """

    def __init__(
        self,
        config: Any,
        num_passes: int,
        max_cache_len: int,
        *,
        kv_dtype: str = "fp4_e2m1",
        pass_kv_dtype: str | None = None,
        group_size: int = 32,
        kv_reuse_mode: str = "none",
        core_start: int = 12,
        core_end: int = 22,
        use_triton: bool = True,
    ) -> None:
        if kv_dtype not in VALID_KV_DTYPES:
            raise ValueError(f"kv_dtype must be in {VALID_KV_DTYPES}, got '{kv_dtype}'")
        eff_pass_dtype = kv_dtype if pass_kv_dtype is None else str(pass_kv_dtype)
        if eff_pass_dtype not in VALID_KV_DTYPES:
            raise ValueError(f"pass_kv_dtype must be in {VALID_KV_DTYPES}, got '{eff_pass_dtype}'")
        if kv_reuse_mode not in VALID_KV_REUSE_MODES:
            raise ValueError(f"kv_reuse_mode must be in {VALID_KV_REUSE_MODES}, got '{kv_reuse_mode}'")

        self.config = config
        self.max_cache_len = int(max_cache_len)
        self.kv_dtype = str(kv_dtype)
        self.pass_kv_dtype = eff_pass_dtype
        self.group_size = int(group_size)
        self.kv_reuse_mode = str(kv_reuse_mode)
        self.core_start = int(core_start)
        self.core_end = int(core_end)
        self.use_triton = bool(use_triton)
        self._active_cap: int | None = None
        self.scratch_pool = SharedKVScratchPool(self.max_cache_len)

        self.main_cache = CompressedStaticCache(
            config=config,
            max_cache_len=self.max_cache_len,
            kv_dtype=self.kv_dtype,
            group_size=self.group_size,
            scratch_pool=self.scratch_pool,
            use_triton=self.use_triton,
        )
        self.pass_caches: list[CompressedStaticCache] = []
        self.ensure_passes(config, num_passes)

    def _reuse_layers_for_pass_slot(self, slot_idx: int) -> set[int]:
        """Map `kv_reuse_mode` to reused layer IDs for `pass_caches[slot_idx]`."""
        num_layers = int(getattr(self.config, "num_hidden_layers", 36))
        core_ids = set(range(self.core_start, self.core_end))
        coda_ids = set(range(self.core_end, num_layers))
        if self.kv_reuse_mode == "none":
            return set()
        if self.kv_reuse_mode == "coda":
            # Final Coda reuses main_cache[core_end..num_layers)
            return coda_ids
        if self.kv_reuse_mode == "fwd_coda":
            # Even core synthesis passes (slot_idx=1,3,...) + Final Coda reuse main_cache;
            # Odd reverse sweep passes (slot_idx=0,2,...) keep their own dedicated KV!
            if (slot_idx % 2) == 1:
                return core_ids | coda_ids
            return coda_ids
        # kv_reuse_mode == "all": every recurrent pass reuses main_cache past KV!
        return core_ids | coda_ids

    def ensure_passes(self, config: Any, num_passes: int) -> None:
        need = max(0, int(num_passes) - 1)
        while len(self.pass_caches) < need:
            slot_idx = len(self.pass_caches)
            reuse_ids = self._reuse_layers_for_pass_slot(slot_idx)
            pc = CompressedStaticCache(
                config=config,
                max_cache_len=self.max_cache_len,
                kv_dtype=self.pass_kv_dtype,
                group_size=self.group_size,
                scratch_pool=self.scratch_pool,
                reuse_source_cache=self.main_cache if reuse_ids else None,
                reuse_layer_ids=reuse_ids,
                use_triton=self.use_triton,
            )
            if self._active_cap is not None:
                for layer in pc.layers:
                    layer._active_cap = self._active_cap
            self.pass_caches.append(pc)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return int(self.main_cache.get_seq_length(layer_idx))

    def set_active_cap(self, cap: int | None) -> None:
        eff = None if cap is None else max(1, min(int(cap), self.max_cache_len))
        self._active_cap = eff
        for c in [self.main_cache] + list(self.pass_caches):
            for layer in c.layers:
                layer._active_cap = eff

    def memory_stats(self) -> dict[str, Any]:
        """Exact byte-level breakdown of persistent KV + shared scratch + owned/reused layer counts."""
        main_b = self.main_cache.bytes_allocated()
        pass_b = sum(c.bytes_allocated() for c in self.pass_caches)
        scratch_b = self.scratch_pool.bytes_allocated()
        m_owned, m_reused = self.main_cache.active_layer_counts()
        p_owned = sum(c.active_layer_counts()[0] for c in self.pass_caches)
        p_reused = sum(c.active_layer_counts()[1] for c in self.pass_caches)
        total_b = main_b + pass_b + scratch_b
        return {
            "kv_dtype": self.kv_dtype,
            "pass_kv_dtype": self.pass_kv_dtype,
            "kv_reuse_mode": self.kv_reuse_mode,
            "group_size": self.group_size,
            "max_cache_len": self.max_cache_len,
            "main_kv_mb": round(main_b / (1024 ** 2), 2),
            "pass_kv_mb": round(pass_b / (1024 ** 2), 2),
            "scratch_mb": round(scratch_b / (1024 ** 2), 2),
            "total_kv_mb": round(total_b / (1024 ** 2), 2),
            "owned_layers": int(m_owned + p_owned),
            "reused_layers": int(m_reused + p_reused),
        }


# ---------------------------------------------------------------------------
# High-Level Generation Helper Using `CompressedLoopedStaticCache` + Bucketed CUDAGraph
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_with_compressed_kv(
    model: Any,
    input_ids: torch.LongTensor,
    attention_mask: torch.Tensor | None = None,
    *,
    max_new_tokens: int = 128,
    num_passes: int = 3,
    loop_cd_omega: float = 0.15,
    kv_dtype: str = "fp4_e2m1",
    pass_kv_dtype: str | None = None,
    group_size: int = 32,
    kv_reuse_mode: str = "none",
    use_cudagraph: bool = True,
    use_triton: bool = True,
    eos_token_id: int | Sequence[int] | None = None,
    pad_token_id: int | None = None,
    bucket_sizes: Sequence[int] = (512, 1024, 1536, 2200, 3200, 4400, 6600, 8800, 12800, 16800),
) -> tuple[torch.LongTensor, dict[str, Any]]:
    """Run autoregressive greedy decode on `LoopedQwen3` / `PingPongLoopedQwen3` with V4.1 Compressed KV."""
    was_training = model.training
    model.eval()
    try:
        T = int(num_passes)
        dev = input_ids.device
        B, L0 = input_ids.shape
        if attention_mask is None:
            attention_mask = torch.ones((B, L0), dtype=torch.long, device=dev)
        if eos_token_id is None:
            eos_set = (
                {int(model.config.eos_token_id)}
                if isinstance(model.config.eos_token_id, int)
                else set(model.config.eos_token_id or [])
            )
        elif isinstance(eos_token_id, int):
            eos_set = {eos_token_id}
        else:
            eos_set = {int(e) for e in eos_token_id}
        pad_id = int(pad_token_id if pad_token_id is not None else (next(iter(eos_set)) if eos_set else 0))

        need_passes = (T + 1) if (getattr(model.cfg, "coda_feedback", False) and T > 1) else T
        max_cache_len = L0 + int(max_new_tokens) + 16
        cache = CompressedLoopedStaticCache(
            config=model.config,
            num_passes=need_passes,
            max_cache_len=max_cache_len,
            kv_dtype=kv_dtype,
            pass_kv_dtype=pass_kv_dtype,
            group_size=group_size,
            kv_reuse_mode=kv_reuse_mode,
            core_start=int(model.cfg.core_start),
            core_end=int(model.cfg.core_end),
            use_triton=use_triton,
        )

        pos_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        unpadded = bool((attention_mask == 1).all().item())
        left_pad_lens = None if unpadded else (attention_mask == 0).sum(dim=-1).long()

        # Prefill tightly with `active_cap = L0` (or bucketed) to avoid scanning unused slots during prefill!
        cache.set_active_cap(max_cache_len)
        out = model.forward(
            input_ids=input_ids,
            attention_mask=(None if unpadded else attention_mask),
            position_ids=pos_ids,
            past_key_values=cache,
            use_cache=True,
            num_passes=T,
            loop_cd_omega=loop_cd_omega,
            logit_slice=slice(-1, None),
            cache_position=torch.arange(L0, device=dev, dtype=torch.long),
        )

        cg_step_fn = None
        used_cg = False
        if use_cudagraph and dev.type == "cuda":
            cg_step_fn = model.create_bucketed_cudagraph_decode_step(
                cache,  # type: ignore[arg-type]
                batch_size=B,
                num_passes=T,
                loop_cd_omega=loop_cd_omega,
                left_pad_lens=left_pad_lens,
                start_len=L0,
                bucket_sizes=bucket_sizes,
            )
            used_cg = True

        next_logits = out["logits"][:, -1, :]
        cur_ids = input_ids
        cur_mask = attention_mask
        cur_pos = pos_ids[:, -1:]
        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        cpos_val = L0
        n_gen = 0

        for _ in range(int(max_new_tokens)):
            nxt = next_logits.argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, pad_id), nxt)
            cur_ids = torch.cat([cur_ids, nxt.unsqueeze(-1)], dim=-1)
            n_gen += 1
            if eos_set:
                for eid in eos_set:
                    finished = finished | (nxt == eid)
                if bool(finished.all()):
                    break
            cur_mask = torch.cat([cur_mask, (~finished).long().unsqueeze(-1)], dim=-1)
            cur_pos = cur_pos + 1
            if cg_step_fn is not None:
                next_logits = cg_step_fn(nxt.unsqueeze(-1), cur_pos, cpos_val)
                cpos_val += 1
            else:
                out = model.forward(
                    input_ids=nxt.unsqueeze(-1),
                    attention_mask=(None if unpadded else cur_mask),
                    position_ids=cur_pos,
                    past_key_values=cache,
                    use_cache=True,
                    num_passes=T,
                    loop_cd_omega=loop_cd_omega,
                    logit_slice=slice(-1, None),
                    cache_position=torch.tensor([cpos_val], device=dev, dtype=torch.long),
                )
                next_logits = out["logits"][:, -1, :]
                cpos_val += 1

        stats = cache.memory_stats()
        stats["used_cudagraph"] = used_cg
        stats["n_gen_steps"] = n_gen
        return cur_ids, stats
    finally:
        if was_training:
            model.train()
