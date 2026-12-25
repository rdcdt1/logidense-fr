"""Track Q35-SVD: Solving Law #17 — Low-Rank SVD + INT8/BF16 Compression & True `O(1)` Analytic
Superposition (`S_A + S_B + S_C`) of Hybrid Gated-DeltaNet `Qwen3.5-4B` Fast-Weight States!

Why this solves Law #17:
  - In Track Q35-KVFree, we discovered that `Qwen3.5-4B`'s 24 Gated-DeltaNet layers store FP32
    `[1, 32, 128, 128]` recurrent states (`48.0 MB` + `1.5 MB` conv = `49.50 MB`), making short
    50-token Tier-1 slots `50.81 MB` (`3.95x` larger than `Qwen3-4B`'s `12.85 MB` KV!).
  - Key mathematical insight: a short `L_slot ~ 40-80` token episodic write updates each `128x128`
    DeltaNet state matrix via `L_slot` rank-1 Delta-Rule steps starting from `S_0 = 0`, so its
    numerical rank is strictly `<= L_slot` (and effective energy concentrates in top `r = 8..16`
    singular vectors!).
  - Batched per-head SVD `S_h ≈ U_r @ V_r` (`BF16` or symmetric per-channel `INT8`) compresses
    the `48.0 MB` DeltaNet state down to **`1.5–6.0 MB` (`8x–32x` smaller!)** with zero training!
  - Furthermore, because Gated-DeltaNet recurrent states `S_h` are linear associative key-value
    matrices, we can analytically **superpose `K` independent memories in `O(1)` memory** via
    `S_merged = S_1 + S_2 + ... + S_K` (zero RoPE shift on 24/32 layers!), paired optionally
    with partial-RoPE-shifted concatenation on ONLY the `8` Full-Attention layers!
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch


def _quantize_int8_symmetric(t: torch.Tensor, dim: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-singular-vector symmetric INT8 quantization (`[-127, 127]`, FP16 scales, only 1.5% scale overhead!)."""
    tf = t.float()
    max_abs = tf.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8)
    scale = (max_abs / 127.0).to(torch.float16)
    q = torch.round(tf / scale.float()).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def _dequantize_int8_symmetric(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale.float()


def _tensor_nbytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_nbytes(x) for x in obj)
    if isinstance(obj, dict):
        return sum(_tensor_nbytes(v) for v in obj.values())
    return 0


@dataclass
class CompressedHybridSlot:
    """Compact CPU-resident representation of a `Qwen3.5-4B` hybrid fast-weight state (`24` GDN + `8` KV)."""

    slot_id: str
    rank: int  # 0 = uncompressed FP32
    quant: str  # "fp32", "bf16", "int8"
    seq_len: int
    # layer_idx -> compressed GDN state dict (either raw tensor or SVD U/V factors)
    gdn_states: dict[int, dict[str, Any]] = field(default_factory=dict)
    # layer_idx -> compressed conv state (optional; None if zeroed)
    conv_states: dict[int, Any] = field(default_factory=dict)
    # layer_idx -> (keys_bf16, values_bf16) for ONLY the 8 Full-Attn layers
    full_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    gdn_bytes: int = 0
    gdn_uv_bytes: int = 0
    gdn_scale_bytes: int = 0
    conv_bytes: int = 0
    kv_bytes: int = 0
    rel_frob_err: float = 0.0

    @property
    def total_bytes(self) -> int:
        return self.gdn_bytes + self.conv_bytes + self.kv_bytes

    @property
    def total_mb(self) -> float:
        return round(self.total_bytes / (1024 ** 2), 3)


@torch.no_grad()
def compress_qwen35_cache_svd(
    cache: Any,
    *,
    slot_id: str = "slot",
    rank: int = 16,
    quant: str = "bf16",  # "fp32" (exact), "bf16", "int8"
    keep_conv: bool = True,
    keep_kv: bool = True,
) -> CompressedHybridSlot:
    """Compress a `Qwen3.5` `DynamicCache` (`24` GDN `LinearAttentionLayer` + `8` Full-Attn `DynamicLayer`)
    into a compact CPU `CompressedHybridSlot` using exact batched per-head SVD + BF16/INT8 quantization!"""
    gdn_states: dict[int, dict[str, Any]] = {}
    conv_states: dict[int, Any] = {}
    full_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    seq_len = 0
    frob_errs: list[float] = []

    for idx, lyr in enumerate(getattr(cache, "layers", [])):
        # 1. Full-Attention DynamicLayer
        ks = getattr(lyr, "keys", None)
        vs = getattr(lyr, "values", None)
        if isinstance(ks, torch.Tensor) and ks.ndim == 4 and ks.numel() > 0:
            seq_len = int(ks.shape[-2])
            if keep_kv:
                full_kv[idx] = (
                    ks.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                    vs.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                )
            continue

        # 2. Gated-DeltaNet LinearAttentionLayer
        rs_box = getattr(lyr, "recurrent_states", None)
        cs_box = getattr(lyr, "conv_states", None)
        rs = None
        if isinstance(rs_box, list) and rs_box:
            rs = rs_box[0]
        elif isinstance(rs_box, dict) and 0 in rs_box:
            rs = rs_box[0]

        if isinstance(rs, torch.Tensor):
            # rs shape: [B, H, Dk, Dv] (e.g. [1, 32, 128, 128])
            sf = rs.detach().float()
            if rank <= 0:
                if quant == "fp32":
                    gdn_states[idx] = {"mode": "raw_fp32", "s": sf.cpu().contiguous()}
                elif quant == "bf16":
                    gdn_states[idx] = {"mode": "raw_bf16", "s": sf.to(torch.bfloat16).cpu().contiguous()}
                    frob_errs.append(float((sf - gdn_states[idx]["s"].to(sf.device).float()).norm() / sf.norm().clamp(min=1e-8)))
                else:
                    q, sc = _quantize_int8_symmetric(sf)
                    gdn_states[idx] = {"mode": "raw_int8", "q": q.cpu(), "sc": sc.cpu()}
                    rec = _dequantize_int8_symmetric(q, sc)
                    frob_errs.append(float((sf - rec).norm() / sf.norm().clamp(min=1e-8)))
            else:
                # Batched SVD on GPU (fast!) or CPU
                u, sig, vt = torch.linalg.svd(sf, full_matrices=False)
                r_eff = min(int(rank), int(sig.shape[-1]))
                sqrt_s = sig[..., :r_eff].clamp(min=0.0).sqrt()
                u_r = u[..., :r_eff] * sqrt_s.unsqueeze(-2)   # [B, H, Dk, r]
                v_r = vt[..., :r_eff, :] * sqrt_s.unsqueeze(-1)  # [B, H, r, Dv]
                if quant == "int8":
                    uq, usc = _quantize_int8_symmetric(u_r, dim=-2)
                    vq, vsc = _quantize_int8_symmetric(v_r, dim=-1)
                    gdn_states[idx] = {
                        "mode": "svd_int8",
                        "uq": uq.cpu(), "usc": usc.cpu(),
                        "vq": vq.cpu(), "vsc": vsc.cpu(),
                    }
                    rec = torch.matmul(_dequantize_int8_symmetric(uq, usc), _dequantize_int8_symmetric(vq, vsc))
                else:
                    dt = torch.float32 if quant == "fp32" else torch.bfloat16
                    u_c = u_r.to(dt)
                    v_c = v_r.to(dt)
                    gdn_states[idx] = {"mode": f"svd_{quant}", "u": u_c.cpu().contiguous(), "v": v_c.cpu().contiguous()}
                    rec = torch.matmul(u_c.float(), v_c.float())
                frob_errs.append(float((sf - rec).norm() / sf.norm().clamp(min=1e-8)))

        if keep_conv and cs_box is not None:
            cs = cs_box[0] if (isinstance(cs_box, list) and cs_box) else (cs_box.get(0) if isinstance(cs_box, dict) else None)
            if isinstance(cs, torch.Tensor):
                if quant == "int8":
                    cq, csc = _quantize_int8_symmetric(cs.detach())
                    conv_states[idx] = {"mode": "int8", "q": cq.cpu(), "sc": csc.cpu()}
                else:
                    conv_states[idx] = {"mode": "bf16", "c": cs.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()}

    gdn_uv_b = sum(
        _tensor_nbytes(v)
        for d in gdn_states.values()
        for k, v in d.items()
        if k in ("u", "v", "uq", "vq", "s", "q")
    )
    gdn_sc_b = sum(
        _tensor_nbytes(v)
        for d in gdn_states.values()
        for k, v in d.items()
        if k in ("usc", "vsc", "sc")
    )
    slot = CompressedHybridSlot(
        slot_id=slot_id,
        rank=int(rank),
        quant=str(quant),
        seq_len=seq_len,
        gdn_states=gdn_states,
        conv_states=conv_states,
        full_kv=full_kv,
        gdn_bytes=_tensor_nbytes(gdn_states),
        gdn_uv_bytes=gdn_uv_b,
        gdn_scale_bytes=gdn_sc_b,
        conv_bytes=_tensor_nbytes(conv_states),
        kv_bytes=_tensor_nbytes(full_kv),
        rel_frob_err=round(sum(frob_errs) / max(1, len(frob_errs)), 5),
    )
    return slot


def _reconstruct_gdn_matrix(entry: dict[str, Any], device: torch.device) -> torch.Tensor:
    mode = entry["mode"]
    if mode == "raw_fp32":
        return entry["s"].to(device=device, dtype=torch.float32).clone()
    if mode == "raw_bf16":
        return entry["s"].to(device=device, dtype=torch.float32)
    if mode == "raw_int8":
        return _dequantize_int8_symmetric(entry["q"].to(device), entry["sc"].to(device))
    if mode in ("svd_bf16", "svd_fp32"):
        return torch.matmul(entry["u"].to(device=device, dtype=torch.float32), entry["v"].to(device=device, dtype=torch.float32))
    if mode == "svd_int8":
        u = _dequantize_int8_symmetric(entry["uq"].to(device), entry["usc"].to(device))
        v = _dequantize_int8_symmetric(entry["vq"].to(device), entry["vsc"].to(device))
        return torch.matmul(u, v)
    raise ValueError(f"Unknown GDN compression mode: {mode}")


def _reconstruct_conv(entry: dict[str, Any], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if entry["mode"] == "int8":
        return _dequantize_int8_symmetric(entry["q"].to(device), entry["sc"].to(device)).to(dtype)
    return entry["c"].to(device=device, dtype=dtype).clone()


@torch.no_grad()
def decompress_slot_to_qwen35_cache(
    slot: CompressedHybridSlot,
    template_cache: Any,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    drop_kv: bool = False,
) -> Any:
    """Reconstruct a live `Qwen3.5` `DynamicCache` on `device` from a `CompressedHybridSlot`."""
    dev = torch.device(device)
    out = copy.deepcopy(template_cache)
    for idx, lyr in enumerate(getattr(out, "layers", [])):
        if idx in slot.full_kv and not drop_kv:
            k_cpu, v_cpu = slot.full_kv[idx]
            lyr.keys = k_cpu.to(device=dev, dtype=dtype).clone()
            lyr.values = v_cpu.to(device=dev, dtype=dtype).clone()
            lyr.is_initialized = True
            lyr.device = dev
            lyr.dtype = dtype
        elif hasattr(lyr, "keys") and drop_kv:
            # Drop KV completely (empty initialized tensor -> 0 past KV tokens!)
            lyr.keys = torch.empty((0,), dtype=dtype, device=dev)
            lyr.values = torch.empty((0,), dtype=dtype, device=dev)
            lyr.is_initialized = False
            lyr.device = dev
        if idx in slot.gdn_states:
            s_rec = _reconstruct_gdn_matrix(slot.gdn_states[idx], dev)
            if isinstance(lyr.recurrent_states, list):
                lyr.recurrent_states[0] = s_rec
            elif isinstance(lyr.recurrent_states, dict):
                lyr.recurrent_states[0] = s_rec
            lyr.is_recurrent_states_initialized[0] = True
            if idx in slot.conv_states:
                c_rec = _reconstruct_conv(slot.conv_states[idx], dev, dtype)
            else:
                c0 = lyr.conv_states[0]
                c_rec = torch.zeros_like(c0, device=dev, dtype=dtype)
            if isinstance(lyr.conv_states, list):
                lyr.conv_states[0] = c_rec
            elif isinstance(lyr.conv_states, dict):
                lyr.conv_states[0] = c_rec
            lyr.is_conv_states_initialized[0] = True
            lyr.has_previous_state[0] = True
            lyr.device = dev
    return out


def rope_shift_partial_key(
    k: torch.Tensor,
    delta_pos: int,
    rotary_emb: Any,
) -> torch.Tensor:
    """Exact analytic RoPE shift for `Qwen3.5` partial-RoPE keys (`head_dim=256`, `rotary_dim=64`, `NoPE=192`).

    Because `R(p + delta) = R(delta) @ R(p)`, shifting a post-RoPE key forward by `delta_pos`
    rotates ONLY the first `rotary_dim` dimensions (`cos_d, sin_d` at position `delta_pos`) and
    leaves the remaining `head_dim - rotary_dim` NoPE dimensions 100% untouched!
    """
    if int(delta_pos) == 0:
        return k.clone()
    dev = k.device
    dt = k.dtype
    pos = torch.tensor([[int(delta_pos)]], dtype=torch.long, device=dev)  # (1, 1)
    dummy_x = torch.empty((1, 1, 1), dtype=torch.float32, device=dev)
    cos_d, sin_d = rotary_emb(dummy_x, pos)  # [1, 1, rotary_dim]
    rot_dim = int(cos_d.shape[-1])
    cos_b = cos_d.float().view(1, 1, 1, rot_dim)
    sin_b = sin_d.float().view(1, 1, 1, rot_dim)

    kf = k.float()
    k_rot = kf[..., :rot_dim]
    k_pass = kf[..., rot_dim:]
    half = rot_dim // 2
    x1 = k_rot[..., :half]
    x2 = k_rot[..., half:]
    k_rot_half = torch.cat((-x2, x1), dim=-1)
    k_shifted = (k_rot * cos_b) + (k_rot_half * sin_b)
    return torch.cat((k_shifted, k_pass), dim=-1).to(dt)


@torch.no_grad()
def superpose_qwen35_slots(
    slots: Sequence[CompressedHybridSlot],
    template_cache: Any,
    rotary_emb: Any,
    *,
    mode: str = "gdn_plus_rope_kv",  # "gdn_only_zero_kv" or "gdn_plus_rope_kv"
    gdn_scale: float = 1.0,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Any, dict[str, Any]]:
    """Compose `K` independent `Qwen3.5-4B` episodic slots with ZERO re-prefill!

    - On ALL `24` Gated-DeltaNet layers: TRUE `O(1)` analytic matrix superposition
      `S_merged = gdn_scale * sum_k S_k` (zero memory growth with `K`!) + zeroed conv boundary!
    - On the `8` Full-Attention layers:
      - `mode="gdn_only_zero_kv"`: `0` KV tokens (pure `24L` DeltaNet `O(1)` associative memory!)
      - `mode="gdn_plus_rope_kv"`: exact partial-RoPE-shifted concatenation across ONLY those 8 layers!
    """
    t0 = time.perf_counter()
    assert len(slots) >= 1
    dev = torch.device(device)
    out = copy.deepcopy(template_cache)
    merged_kv_len = 0

    for idx, lyr in enumerate(getattr(out, "layers", [])):
        # 24 Gated-DeltaNet layers -> True O(1) linear matrix superposition!
        if idx in slots[0].gdn_states:
            s_acc = None
            for sl in slots:
                s_k = _reconstruct_gdn_matrix(sl.gdn_states[idx], dev)
                s_acc = s_k if s_acc is None else (s_acc + s_k)
            assert s_acc is not None
            if float(gdn_scale) != 1.0:
                s_acc = s_acc * float(gdn_scale)
            if isinstance(lyr.recurrent_states, list):
                lyr.recurrent_states[0] = s_acc
            elif isinstance(lyr.recurrent_states, dict):
                lyr.recurrent_states[0] = s_acc
            lyr.is_recurrent_states_initialized[0] = True
            # Zero conv_states at slot boundary to avoid cross-slot conv bleed
            c0 = lyr.conv_states[0]
            c_zero = torch.zeros_like(c0, device=dev, dtype=dtype)
            if isinstance(lyr.conv_states, list):
                lyr.conv_states[0] = c_zero
            elif isinstance(lyr.conv_states, dict):
                lyr.conv_states[0] = c_zero
            lyr.is_conv_states_initialized[0] = True
            lyr.has_previous_state[0] = True
            lyr.device = dev
            continue

        # 8 Full-Attention layers
        if idx in slots[0].full_kv:
            if mode == "gdn_only_zero_kv":
                lyr.keys = torch.empty((0,), dtype=dtype, device=dev)
                lyr.values = torch.empty((0,), dtype=dtype, device=dev)
                lyr.is_initialized = False
                lyr.device = dev
            else:
                k_parts: list[torch.Tensor] = []
                v_parts: list[torch.Tensor] = []
                offset = 0
                for sl in slots:
                    k_cpu, v_cpu = sl.full_kv[idx]
                    k_g = k_cpu.to(device=dev, dtype=dtype)
                    v_g = v_cpu.to(device=dev, dtype=dtype)
                    if offset > 0:
                        k_g = rope_shift_partial_key(k_g, offset, rotary_emb)
                    k_parts.append(k_g)
                    v_parts.append(v_g)
                    offset += int(k_g.shape[-2])
                lyr.keys = torch.cat(k_parts, dim=-2).contiguous()
                lyr.values = torch.cat(v_parts, dim=-2).contiguous()
                lyr.is_initialized = True
                lyr.device = dev
                lyr.dtype = dtype
                merged_kv_len = offset

    return out, {
        "mode": mode,
        "n_slots": len(slots),
        "merged_kv_len": merged_kv_len,
        "merge_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@torch.no_grad()
def superpose_qwen35_slots_delta_centered(
    slots: Sequence[CompressedHybridSlot],
    sys_slot: CompressedHybridSlot,
    template_cache: Any,
    rotary_emb: Any,
    *,
    sys_prefix_len: int = 0,
    mode: str = "gdn_plus_dedup_rope_kv",  # "gdn_only_zero_kv" or "gdn_plus_dedup_rope_kv"
    delta_scale: float = 1.0,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Any, dict[str, Any]]:
    """Solving Law #19: Delta-Centered O(1) Analytic DeltaNet Superposition!

    On all `24` Gated-DeltaNet layers:
        S_merged = S_sys + delta_scale * sum_k (S_k - S_sys)
    eliminating the `K x S_sys` shared-prefix norm blowup!

    On the `8` Full-Attention layers (when `mode == "gdn_plus_dedup_rope_kv"`):
      - Slot 0 retains its full `[0 : L_0]` keys & values (including the shared system prompt once).
      - Slots k >= 1 strip the duplicated `sys_prefix_len` prefix tokens and apply exact
        partial-RoPE shift `delta = offset - sys_prefix_len` so keys sit at contiguous positions!
    """
    t0 = time.perf_counter()
    assert len(slots) >= 1
    dev = torch.device(device)
    out = copy.deepcopy(template_cache)
    merged_kv_len = 0

    for idx, lyr in enumerate(getattr(out, "layers", [])):
        if idx in slots[0].gdn_states:
            s_sys = _reconstruct_gdn_matrix(sys_slot.gdn_states[idx], dev)
            delta_acc = torch.zeros_like(s_sys)
            for sl in slots:
                s_k = _reconstruct_gdn_matrix(sl.gdn_states[idx], dev)
                delta_acc = delta_acc + (s_k - s_sys)
            s_merged = s_sys + float(delta_scale) * delta_acc
            if isinstance(lyr.recurrent_states, list):
                lyr.recurrent_states[0] = s_merged
            elif isinstance(lyr.recurrent_states, dict):
                lyr.recurrent_states[0] = s_merged
            lyr.is_recurrent_states_initialized[0] = True
            c0 = lyr.conv_states[0]
            c_zero = torch.zeros_like(c0, device=dev, dtype=dtype)
            if isinstance(lyr.conv_states, list):
                lyr.conv_states[0] = c_zero
            elif isinstance(lyr.conv_states, dict):
                lyr.conv_states[0] = c_zero
            lyr.is_conv_states_initialized[0] = True
            lyr.has_previous_state[0] = True
            lyr.device = dev
            continue

        if idx in slots[0].full_kv:
            if mode == "gdn_only_zero_kv":
                lyr.keys = torch.empty((0,), dtype=dtype, device=dev)
                lyr.values = torch.empty((0,), dtype=dtype, device=dev)
                lyr.is_initialized = False
                lyr.device = dev
            else:
                k_parts: list[torch.Tensor] = []
                v_parts: list[torch.Tensor] = []
                offset = 0
                for si, sl in enumerate(slots):
                    k_cpu, v_cpu = sl.full_kv[idx]
                    k_g = k_cpu.to(device=dev, dtype=dtype)
                    v_g = v_cpu.to(device=dev, dtype=dtype)
                    if si > 0 and sys_prefix_len > 0 and k_g.shape[-2] > sys_prefix_len:
                        k_g = k_g[:, :, sys_prefix_len:, :]
                        v_g = v_g[:, :, sys_prefix_len:, :]
                        shift = offset - sys_prefix_len
                        if shift != 0:
                            k_g = rope_shift_partial_key(k_g, shift, rotary_emb)
                    elif offset > 0:
                        k_g = rope_shift_partial_key(k_g, offset, rotary_emb)
                    k_parts.append(k_g)
                    v_parts.append(v_g)
                    offset += int(k_g.shape[-2])
                lyr.keys = torch.cat(k_parts, dim=-2).contiguous()
                lyr.values = torch.cat(v_parts, dim=-2).contiguous()
                lyr.is_initialized = True
                lyr.device = dev
                lyr.dtype = dtype
                merged_kv_len = offset

    return out, {
        "mode": mode,
        "n_slots": len(slots),
        "delta_scale": float(delta_scale),
        "sys_prefix_len": int(sys_prefix_len),
        "merged_kv_len": merged_kv_len,
        "merge_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@torch.no_grad()
def delta_compress_qwen35_fact(
    full_cache: Any,
    sys_cache: Any,
    *,
    slot_id: str = "delta_slot",
    rank: int = 4,
    quant: str = "int8",
) -> CompressedHybridSlot:
    """Law #19 Fix: Store ONLY the bare-fact delta `ΔS_k = S_k - S_sys` (SVD+INT8) and bare-fact
    8L KV slice `K[:, :, L_sys:, :]` (eliminating duplicate `<|im_start|>system` headers & 3x S_sys blowup!)."""
    gdn_states: dict[int, dict[str, Any]] = {}
    full_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    fact_len = 0
    frob_errs: list[float] = []

    for idx, (lyr, sys_lyr) in enumerate(zip(getattr(full_cache, "layers", []), getattr(sys_cache, "layers", []))):
        # 8 Full-Attention layers: slice ONLY the new bare-fact tokens after `L_sys`!
        ks = getattr(lyr, "keys", None)
        vs = getattr(lyr, "values", None)
        sys_ks = getattr(sys_lyr, "keys", None)
        if isinstance(ks, torch.Tensor) and ks.ndim == 4 and ks.numel() > 0:
            l_sys = int(sys_ks.shape[-2]) if (isinstance(sys_ks, torch.Tensor) and sys_ks.ndim == 4) else 0
            k_fact = ks[:, :, l_sys:, :].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            v_fact = vs[:, :, l_sys:, :].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            fact_len = int(k_fact.shape[-2])
            full_kv[idx] = (k_fact, v_fact)
            continue

        # 24 Gated-DeltaNet layers: compute delta `ΔS = S_full - S_sys` (rank <= fact_len ~ 12!)
        rs_box = getattr(lyr, "recurrent_states", None)
        srs_box = getattr(sys_lyr, "recurrent_states", None)
        rs = rs_box[0] if (isinstance(rs_box, list) and rs_box) else (rs_box.get(0) if isinstance(rs_box, dict) else None)
        srs = srs_box[0] if (isinstance(srs_box, list) and srs_box) else (srs_box.get(0) if isinstance(srs_box, dict) else None)
        if isinstance(rs, torch.Tensor) and isinstance(srs, torch.Tensor):
            ds = rs.detach().float() - srs.detach().to(device=rs.device, dtype=torch.float32)
            if rank <= 0:
                gdn_states[idx] = {"mode": "raw_fp32", "s": ds.cpu().contiguous()}
            else:
                u, sig, vt = torch.linalg.svd(ds, full_matrices=False)
                r_eff = min(int(rank), int(sig.shape[-1]))
                sqrt_s = sig[..., :r_eff].clamp(min=0.0).sqrt()
                u_r = u[..., :r_eff] * sqrt_s.unsqueeze(-2)
                v_r = vt[..., :r_eff, :] * sqrt_s.unsqueeze(-1)
                if quant == "int8":
                    uq, usc = _quantize_int8_symmetric(u_r, dim=-2)
                    vq, vsc = _quantize_int8_symmetric(v_r, dim=-1)
                    gdn_states[idx] = {
                        "mode": "svd_int8",
                        "uq": uq.cpu(), "usc": usc.cpu(),
                        "vq": vq.cpu(), "vsc": vsc.cpu(),
                    }
                    rec = torch.matmul(_dequantize_int8_symmetric(uq, usc), _dequantize_int8_symmetric(vq, vsc))
                else:
                    dt = torch.float32 if quant == "fp32" else torch.bfloat16
                    u_c, v_c = u_r.to(dt), v_r.to(dt)
                    gdn_states[idx] = {"mode": f"svd_{quant}", "u": u_c.cpu().contiguous(), "v": v_c.cpu().contiguous()}
                    rec = torch.matmul(u_c.float(), v_c.float())
                frob_errs.append(float((ds - rec).norm() / ds.norm().clamp(min=1e-8)))

    return CompressedHybridSlot(
        slot_id=slot_id,
        rank=int(rank),
        quant=str(quant),
        seq_len=fact_len,
        gdn_states=gdn_states,
        conv_states={},
        full_kv=full_kv,
        gdn_bytes=_tensor_nbytes(gdn_states),
        conv_bytes=0,
        kv_bytes=_tensor_nbytes(full_kv),
        rel_frob_err=round(sum(frob_errs) / max(1, len(frob_errs)), 5),
    )


@torch.no_grad()
def delta_superpose_qwen35_slots(
    sys_cache: Any,
    delta_slots: Sequence[CompressedHybridSlot],
    rotary_emb: Any,
    *,
    mode: str = "delta_gdn_plus_rope_kv",  # "delta_gdn_only_zero_fact_kv" or "delta_gdn_plus_rope_kv"
    delta_scale: float = 1.0,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Any, dict[str, Any]]:
    """Law #19 Fix: Delta-Centered `O(1)` Superposition!

      - On ALL `24` DeltaNet layers: `S_merged = S_sys + delta_scale * sum_k ΔS_k` (EXACT `1x S_sys`!)
      - On ONLY the `8` Full-Attn layers: `[K_sys, K_f1, R(L_f1)K_f2, R(L_f1+L_f2)K_f3]` — ONE clean
        system header + contiguous partial-RoPE-shifted bare facts!
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    out = copy.deepcopy(sys_cache)
    merged_kv_len = 0

    for idx, lyr in enumerate(getattr(out, "layers", [])):
        # 24 Gated-DeltaNet layers -> S_sys + sum_k ΔS_k!
        if idx in delta_slots[0].gdn_states:
            s_base = lyr.recurrent_states[0].detach().to(device=dev, dtype=torch.float32).clone()
            for sl in delta_slots:
                ds_k = _reconstruct_gdn_matrix(sl.gdn_states[idx], dev)
                s_base = s_base + float(delta_scale) * ds_k
            lyr.recurrent_states[0] = s_base
            lyr.is_recurrent_states_initialized[0] = True
            c0 = lyr.conv_states[0].detach().to(device=dev, dtype=dtype)
            lyr.conv_states[0] = torch.zeros_like(c0)
            lyr.is_conv_states_initialized[0] = True
            lyr.has_previous_state[0] = True
            lyr.device = dev
            continue

        # 8 Full-Attention layers -> [K_sys, bare_fact_1, R(L1) bare_fact_2, ...]
        if idx in delta_slots[0].full_kv:
            k_sys = lyr.keys.detach().to(device=dev, dtype=dtype).clone()
            v_sys = lyr.values.detach().to(device=dev, dtype=dtype).clone()
            if mode == "delta_gdn_only_zero_fact_kv":
                lyr.keys = k_sys
                lyr.values = v_sys
                merged_kv_len = int(k_sys.shape[-2])
            else:
                k_parts = [k_sys]
                v_parts = [v_sys]
                fact_offset = 0
                for sl in delta_slots:
                    k_f, v_f = sl.full_kv[idx]
                    k_fg = k_f.to(device=dev, dtype=dtype)
                    v_fg = v_f.to(device=dev, dtype=dtype)
                    if fact_offset > 0:
                        k_fg = rope_shift_partial_key(k_fg, fact_offset, rotary_emb)
                    k_parts.append(k_fg)
                    v_parts.append(v_fg)
                    fact_offset += int(k_fg.shape[-2])
                lyr.keys = torch.cat(k_parts, dim=-2).contiguous()
                lyr.values = torch.cat(v_parts, dim=-2).contiguous()
                merged_kv_len = int(lyr.keys.shape[-2])
            lyr.is_initialized = True
            lyr.device = dev
            lyr.dtype = dtype

    return out, {
        "mode": mode,
        "n_slots": len(delta_slots),
        "merged_kv_len": merged_kv_len,
        "merge_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
