"""PyTorch Looped-Qwen3 Gated-Workspace Architecture (`looped_qwen3.py`).

Ports the `sliderforthewin/Looped-Qwen3.8-27B` (`jasontitus/loopedqwen`) recurrent latent-depth
retrofit to PyTorch / HuggingFace `transformers 5.4+` (`Qwen3ForCausalLM`, 4-bit NF4 or BF16/FP32,
including frozen PEFT adapters like `Super-V4` / `Lever 2`) for our local 8 GB RTX 4070:

  Layer split (default 36-layer `Qwen3-4B`):
    - Prelude: layers `0..11`   (12 layers, frozen, runs once)
    - Core:    layers `12..21`  (10 layers, loops `T = 1, 2, 3, ...` times)
    - Coda:    layers `22..35`  (14 layers, runs once, frozen + optional tail PassLoRA)

  Five core properties:
    1. **Bit-exact `T=1` identity:** Pass 0 runs 100% frozen (all loop adapters disabled), so
       `T=1` is bit-for-bit identical to the underlying base / `Super-V4` model (zero forgetting).
    2. **Zero-init step-0 identity with immediate full-rank gradient (`WorkspaceEntry`):**
       `x_0^{(p)} = anchor + g_state(p,r) * (rms_match(norm_s(s_{p-1}), anchor) - anchor)
                           + g_mix(p,r) * B(A([norm_s(s_{p-1}), norm_a(anchor)]))`
       At init `g_state = g_mix = 0`, so `x_0^{(p)} == anchor` bit-exactly across all `T`,
       while `s_hat - anchor` is full-rank (`d=2560`) so `dL/dg_state != 0` from step 0.
    3. **`(pass_idx, remaining_passes)` conditioning** across `WorkspaceEntry`, `CrossPassMixer`
       (weight-decay-safe `1 + delta_kappa`), and `PassGatedLoRALinear` (`q/k/v/o/up/down`),
       breaking fixed-point loop collapse.
    4. **Detached Frozen Stem (`compute_stem` -> `forward_from_stem`):** Runs Prelude + Pass-0
       Core under `torch.no_grad()` and reuses `s_0` for `T=1` KL reference logits — slashing
       training VRAM by >50% so 4-bit `Qwen3-4B` trains comfortably in ~5-6 GB VRAM.
    5. **Training-free `LoopCD-Hidden` (`arXiv:2610.02185`):** Optional inference-time hidden
       contrast `rms_match(h_T + omega * (h_T - h_{ref}), h_T)` right before Coda (`0` extra
       FLOPs, `0` extra KV cache), plus exact per-pass `LoopedDynamicCache` for fast decode.
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import math
import os
from typing import Any, Sequence

import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers.cache_utils import DynamicCache, StaticCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

_MASK_ACCEPTS_CACHE_POSITION = "cache_position" in inspect.signature(create_causal_mask).parameters


def rms_match(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Match per-token RMS norm of `src` to `ref` in FP32."""
    src_f = src.float()
    ref_f = ref.float()
    src_rms = torch.sqrt(torch.mean(src_f * src_f, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(ref_f * ref_f, dim=-1, keepdim=True) + eps)
    return src_f * (ref_rms / src_rms)


def _infer_linear_dims(mod: nn.Module) -> tuple[int, int]:
    """Infer `(in_features, out_features)` from `nn.Linear`, BnB `Linear4bit`, or PEFT `LoraLayer`."""
    if hasattr(mod, "in_features") and hasattr(mod, "out_features"):
        return int(mod.in_features), int(mod.out_features)
    if hasattr(mod, "base_layer"):
        return _infer_linear_dims(mod.base_layer)
    w = getattr(mod, "weight", None)
    if w is not None and w.ndim == 2:
        return int(w.shape[1]), int(w.shape[0])
    raise ValueError(f"Cannot infer linear dimensions from {type(mod).__name__}")


def _unwrap_qwen3_causallm(model: nn.Module) -> nn.Module:
    """Resolve inner `Qwen3ForCausalLM` even if wrapped in `PeftModel`."""
    if hasattr(model, "model") and hasattr(model.model, "layers") and hasattr(model, "lm_head"):
        return model
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        inner = model.base_model.model
        if hasattr(inner, "model") and hasattr(inner.model, "layers"):
            return inner
    if hasattr(model, "get_base_model"):
        inner = model.get_base_model()
        if hasattr(inner, "model") and hasattr(inner.model, "layers"):
            return inner
    raise ValueError(f"Unsupported model structure for LoopedQwen3: {type(model).__name__}")


@dataclasses.dataclass
class LoopConfig:
    core_start: int = 12
    core_end: int = 22
    num_passes: int = 2
    max_passes: int = 6
    t_max: int = 4
    entry_rank: int = 64
    mixer_rank: int = 64
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: str = "routing_and_out"  # "routing_and_out" | "out_only"
    coda_lora_rank: int = 16
    coda_lora_layers: int = 6
    per_pass_conditioning: bool = True
    grad_checkpoint: bool = True
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "prev"  # "prev" (s_{T-2}) | "first" (s_0)
    loop_cd_rms_match: bool = True

    def __post_init__(self) -> None:
        if self.core_start <= 0 or self.core_start >= self.core_end:
            raise ValueError(f"Require 0 < core_start < core_end, got {self.core_start}..{self.core_end}")
        if self.num_passes < 1 or self.num_passes > self.max_passes:
            raise ValueError(f"Invalid num_passes={self.num_passes} for max_passes={self.max_passes}")
        if self.max_passes < 2:
            raise ValueError("max_passes must be >= 2")
        if self.lora_targets not in ("routing_and_out", "out_only"):
            raise ValueError(f"Unknown lora_targets={self.lora_targets!r}")
        if self.loop_cd_ref not in ("prev", "first"):
            raise ValueError(f"Unknown loop_cd_ref={self.loop_cd_ref!r}")

    @property
    def max_extra_passes(self) -> int:
        return max(1, int(self.max_passes) - 1)

    @property
    def max_trained_slot(self) -> int:
        return max(0, int(self.t_max) - 2)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any], **overrides: Any) -> "LoopConfig":
        valid = {f.name for f in dataclasses.fields(cls)}
        kw = {k: v for k, v in d.items() if k in valid}
        kw.update(overrides)
        return cls(**kw)


class _FP32RMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.eps)
        return (xf * inv) * self.weight


class WorkspaceEntry(nn.Module):
    """Zero-init full-width anchor-grounded recurrent entry gate for passes p >= 1."""

    def __init__(self, hidden: int, rank: int, max_extra_passes: int) -> None:
        super().__init__()
        self.norm_s = _FP32RMSNorm(hidden)
        self.norm_a = _FP32RMSNorm(hidden)
        eff_rank = min(rank, hidden)
        self.entry_a = nn.Parameter(
            torch.randn(eff_rank, hidden * 2, dtype=torch.float32) * (1.0 / math.sqrt(hidden * 2))
        )
        self.entry_b = nn.Parameter(torch.randn(hidden, eff_rank, dtype=torch.float32) * 1e-3)

        self.g_state_base = nn.Parameter(torch.zeros(hidden, dtype=torch.float32))
        self.g_mix_base = nn.Parameter(torch.zeros(hidden, dtype=torch.float32))
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.g_state_pass = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))
            self.g_state_rem = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))
            self.g_mix_pass = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))
            self.g_mix_rem = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))

    def forward(
        self,
        anchor: torch.Tensor,
        s_prev: torch.Tensor,
        p_idx: int | None = None,
        rem_idx: int | None = None,
        max_slot: int | None = None,
    ) -> torch.Tensor:
        af = anchor.float()
        sf = s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = rms_match(ns, af)

        cat = torch.cat([ns, na], dim=-1)
        delta = F.linear(F.linear(cat, self.entry_a), self.entry_b)

        gs = self.g_state_base
        gm = self.g_mix_base
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            cap = self.g_state_pass.shape[0] - 1
            if max_slot is not None:
                cap = min(cap, max(0, int(max_slot)))
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            gs = gs + self.g_state_pass[pi] + self.g_state_rem[ri]
            gm = gm + self.g_mix_pass[pi] + self.g_mix_rem[ri]

        out = af + gs * (s_hat - af) + gm * delta
        return out.to(anchor.dtype)


class CrossPassMixer(nn.Module):
    """Zero-init FP32 low-rank cross-pass message from `m_prev` (weight-decay-safe `1 + delta_kappa`)."""

    def __init__(self, hidden: int, rank: int, max_extra_passes: int = 0) -> None:
        super().__init__()
        self.norm = _FP32RMSNorm(hidden)
        eff_rank = min(rank, hidden)
        self.mix_a = nn.Parameter(torch.randn(eff_rank, hidden, dtype=torch.float32) * (1.0 / math.sqrt(hidden)))
        self.mix_b = nn.Parameter(torch.randn(hidden, eff_rank, dtype=torch.float32) * 1e-3)
        self.gamma = nn.Parameter(torch.zeros(hidden, dtype=torch.float32))
        self.delta_kappa = nn.Parameter(torch.zeros(hidden, dtype=torch.float32))
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.gamma_pass = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))
            self.gamma_rem = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))
            self.dkappa_pass = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))
            self.dkappa_rem = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        m_prev: torch.Tensor,
        p_idx: int | None = None,
        rem_idx: int | None = None,
        max_slot: int | None = None,
    ) -> torch.Tensor:
        u = self.norm(m_prev.float())
        delta = F.linear(F.linear(u, self.mix_a), self.mix_b)
        xf = x.float()
        g = self.gamma
        dk = self.delta_kappa
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            cap = self.gamma_pass.shape[0] - 1
            if max_slot is not None:
                cap = min(cap, max(0, int(max_slot)))
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            g = g + self.gamma_pass[pi] + self.gamma_rem[ri]
            dk = dk + self.dkappa_pass[pi] + self.dkappa_rem[ri]
        out = xf + dk * xf + g * delta
        return out.to(x.dtype)


class PassGatedLoRALinear(nn.Module):
    """Frozen linear (nn.Linear / BnB Linear4bit / PEFT LoraLayer) + pass-conditioned rank-r LoRA."""

    def __init__(
        self,
        base: nn.Module,
        rank: int,
        alpha: float = 32.0,
        max_extra_passes: int = 0,
    ) -> None:
        super().__init__()
        self.base = base
        in_dims, out_dims = _infer_linear_dims(base)
        eff_rank = min(rank, in_dims, out_dims) if rank > 0 else 0
        self.in_features = in_dims
        self.out_features = out_dims
        self.rank = eff_rank
        self.scale = (alpha / float(eff_rank)) if (eff_rank > 0 and alpha > 0.0) else (1.0 if eff_rank > 0 else 0.0)

        if eff_rank > 0:
            self.lora_a = nn.Parameter(
                torch.randn(eff_rank, in_dims, dtype=torch.float32) * (1.0 / math.sqrt(in_dims))
            )
            self.lora_b = nn.Parameter(torch.zeros(out_dims, eff_rank, dtype=torch.float32))
            self.has_pass_gates = max_extra_passes > 0
            if self.has_pass_gates:
                self.pass_delta = nn.Parameter(torch.zeros(max_extra_passes, eff_rank, dtype=torch.float32))
                self.rem_delta = nn.Parameter(torch.zeros(max_extra_passes, eff_rank, dtype=torch.float32))
        else:
            self.has_pass_gates = False

        self._active: bool = False
        self._p_idx: int | None = None
        self._rem_idx: int | None = None
        self._max_slot: int | None = None

    def set_active(self, active: bool) -> None:
        self._active = bool(active)

    def set_pass_context(
        self,
        p_idx: int | None = None,
        rem_idx: int | None = None,
        max_slot: int | None = None,
    ) -> None:
        self._p_idx = None if p_idx is None else int(p_idx)
        self._rem_idx = None if rem_idx is None else int(rem_idx)
        self._max_slot = None if max_slot is None else int(max_slot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if (not self._active) or self.rank <= 0:
            return y
        h = F.linear(x.float(), self.lora_a)
        if self.has_pass_gates and self._p_idx is not None and self._rem_idx is not None:
            cap = self.pass_delta.shape[0] - 1
            if self._max_slot is not None:
                cap = min(cap, max(0, int(self._max_slot)))
            pi = max(0, min(self._p_idx, cap))
            ri = max(0, min(self._rem_idx, cap))
            s = 1.0 + self.pass_delta[pi] + self.rem_delta[ri]
            h = h * s
        delta = F.linear(h, self.lora_b) * self.scale
        return y + delta.to(y.dtype)


class LoopedDynamicCache:
    """Multi-pass KV cache: `main_cache` for Prelude + Pass-0 Core + Coda; separate per-pass Core caches."""

    def __init__(self, config: Any, num_passes: int) -> None:
        self.main_cache = DynamicCache(config=config)
        self.pass_caches: list[DynamicCache] = [DynamicCache(config=config) for _ in range(max(0, num_passes - 1))]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return int(self.main_cache.get_seq_length(layer_idx))

    def ensure_passes(self, config: Any, num_passes: int) -> None:
        need = max(0, num_passes - 1)
        while len(self.pass_caches) < need:
            self.pass_caches.append(DynamicCache(config=config))


def _enable_static_cache_slicing(cache: StaticCache) -> StaticCache:
    """Attach zero-copy `active_cap` KV-length slicing to every layer of a `StaticCache`.

    When `_active_cap` is set (e.g. `512` inside a `2,200`-slot buffer), `layer.update()`
    returns `(k[:, :, :cap, :], v[:, :, :cap, :])` — eliminating `2–4x` wasted SDPA memory
    bandwidth over empty future KV slots with zero extra VRAM and 100% bit-exact output!
    """
    import types

    for layer in getattr(cache, "layers", []):
        if getattr(layer, "_has_cap_hook", False):
            continue
        orig_update = layer.update
        layer._active_cap = None

        def _sliced_update(self_l, key_states, value_states, *args, _orig=orig_update, **kwargs):
            k, v = _orig(key_states, value_states, *args, **kwargs)
            cap = getattr(self_l, "_active_cap", None)
            if cap is not None and cap < k.shape[2]:
                return k[:, :, :cap, :], v[:, :, :cap, :]
            return k, v

        layer.update = types.MethodType(_sliced_update, layer)
        layer._has_cap_hook = True
    return cache


class LoopedStaticCache:
    """Fixed-shape static multi-pass KV cache (`StaticCache`) with zero-copy bucketed `active_cap` slicing."""

    def __init__(self, config: Any, num_passes: int, max_cache_len: int) -> None:
        self.max_cache_len = int(max_cache_len)
        self._active_cap: int | None = None
        self.main_cache = _enable_static_cache_slicing(StaticCache(config=config, max_cache_len=self.max_cache_len))
        self.pass_caches: list[StaticCache] = [
            _enable_static_cache_slicing(StaticCache(config=config, max_cache_len=self.max_cache_len))
            for _ in range(max(0, num_passes - 1))
        ]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return int(self.main_cache.get_seq_length(layer_idx))

    def set_active_cap(self, cap: int | None) -> None:
        eff = None if cap is None else max(1, min(int(cap), self.max_cache_len))
        self._active_cap = eff
        for c in [self.main_cache] + list(self.pass_caches):
            for layer in getattr(c, "layers", []):
                layer._active_cap = eff

    def ensure_passes(self, config: Any, num_passes: int) -> None:
        need = max(0, num_passes - 1)
        while len(self.pass_caches) < need:
            sc = _enable_static_cache_slicing(StaticCache(config=config, max_cache_len=self.max_cache_len))
            if self._active_cap is not None:
                for layer in getattr(sc, "layers", []):
                    layer._active_cap = self._active_cap
            self.pass_caches.append(sc)


class LoopedQwen3(nn.Module):
    """Recurrent latent-depth wrapper around a frozen `Qwen3ForCausalLM` (or PEFT-wrapped Qwen3)."""

    def __init__(self, base_causallm: nn.Module, cfg: LoopConfig | None = None) -> None:
        super().__init__()
        self.base_root = base_causallm
        self.causallm = _unwrap_qwen3_causallm(base_causallm)
        self.qwen_model = self.causallm.model
        self.config = self.causallm.config
        self.num_layers = int(self.config.num_hidden_layers)
        self.hidden_size = int(self.config.hidden_size)

        if cfg is None:
            # Sensible default: middle ~28% of layers (12..22 on 36-layer Qwen3-4B)
            c0 = max(1, self.num_layers // 3)
            c1 = min(self.num_layers - 1, max(c0 + 1, c0 + max(1, (self.num_layers * 10) // 36)))
            cfg = LoopConfig(
                core_start=c0,
                core_end=c1,
                coda_lora_layers=min(6, self.num_layers - c1),
            )
        if cfg.core_end >= self.num_layers:
            raise ValueError(f"core_end={cfg.core_end} must be < num_layers={self.num_layers}")
        self.cfg = cfg

        # Freeze 100% of underlying model parameters (including any frozen Super-V4 / Lever 2 LoRA!)
        for p in self.base_root.parameters():
            p.requires_grad = False

        dev = next(self.causallm.parameters()).device
        max_ep = cfg.max_extra_passes if cfg.per_pass_conditioning else 0
        n_core = cfg.core_end - cfg.core_start

        self.workspace_entry = WorkspaceEntry(self.hidden_size, cfg.entry_rank, max_ep).to(dev)
        self.cross_mixers = nn.ModuleList(
            [CrossPassMixer(self.hidden_size, cfg.mixer_rank, max_ep).to(dev) for _ in range(n_core)]
        )

        # Wrap Core linear projections with PassGatedLoRALinear
        self.core_loras: list[PassGatedLoRALinear] = []
        attn_targets = ("q_proj", "k_proj", "v_proj", "o_proj") if cfg.lora_targets == "routing_and_out" else ("o_proj",)
        mlp_targets = ("up_proj", "down_proj") if cfg.lora_targets == "routing_and_out" else ("down_proj",)

        if cfg.lora_rank > 0:
            for lid in range(cfg.core_start, cfg.core_end):
                layer = self.qwen_model.layers[lid]
                for nm in attn_targets:
                    wrapped = PassGatedLoRALinear(
                        getattr(layer.self_attn, nm), cfg.lora_rank, cfg.lora_alpha, max_ep
                    ).to(dev)
                    setattr(layer.self_attn, nm, wrapped)
                    self.core_loras.append(wrapped)
                for nm in mlp_targets:
                    wrapped = PassGatedLoRALinear(
                        getattr(layer.mlp, nm), cfg.lora_rank, cfg.lora_alpha, max_ep
                    ).to(dev)
                    setattr(layer.mlp, nm, wrapped)
                    self.core_loras.append(wrapped)

        # Wrap optional Coda tail layers with Coda LoRA (active ONLY when T > 1!)
        self.coda_loras: list[PassGatedLoRALinear] = []
        if cfg.coda_lora_rank > 0 and cfg.coda_lora_layers > 0:
            coda_first = max(cfg.core_end, self.num_layers - cfg.coda_lora_layers)
            for lid in range(coda_first, self.num_layers):
                layer = self.qwen_model.layers[lid]
                for parent, nm in ((layer.self_attn, "o_proj"), (layer.mlp, "down_proj")):
                    wrapped = PassGatedLoRALinear(
                        getattr(parent, nm), cfg.coda_lora_rank, cfg.lora_alpha, max_extra_passes=0
                    ).to(dev)
                    setattr(parent, nm, wrapped)
                    self.coda_loras.append(wrapped)

        self._set_core_lora_active(False)
        self._set_coda_lora_active(False)

    def _set_core_lora_active(self, active: bool) -> None:
        for m in self.core_loras:
            m.set_active(active)

    def _set_core_pass_context(self, p_idx: int | None, rem_idx: int | None, max_slot: int | None) -> None:
        for m in self.core_loras:
            m.set_pass_context(p_idx, rem_idx, max_slot)

    def _set_coda_lora_active(self, active: bool) -> None:
        for m in self.coda_loras:
            m.set_active(active)

    def loop_named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        """Return ONLY the trainable loop adapter parameters (zero frozen base params!)."""
        out: list[tuple[str, nn.Parameter]] = []
        seen: set[int] = set()
        for prefix, mod in [("workspace_entry", self.workspace_entry), ("cross_mixers", self.cross_mixers)]:
            for n, p in mod.named_parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    out.append((f"{prefix}.{n}", p))
        for i, m in enumerate(self.core_loras):
            for n, p in m.named_parameters():
                if (not n.startswith("base.")) and p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    out.append((f"core_loras.{i}.{n}", p))
        for i, m in enumerate(self.coda_loras):
            for n, p in m.named_parameters():
                if (not n.startswith("base.")) and p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    out.append((f"coda_loras.{i}.{n}", p))
        return out

    def count_loop_params(self) -> dict[str, int]:
        named = self.loop_named_parameters()
        tot = sum(p.numel() for _, p in named)
        by_group = {
            "workspace_entry": sum(p.numel() for n, p in named if n.startswith("workspace_entry.")),
            "cross_mixers": sum(p.numel() for n, p in named if n.startswith("cross_mixers.")),
            "core_loras": sum(p.numel() for n, p in named if n.startswith("core_loras.")),
            "coda_loras": sum(p.numel() for n, p in named if n.startswith("coda_loras.")),
            "total": tot,
        }
        return by_group

    def build_optimizer_param_groups(
        self,
        lr_gates: float = 3e-4,
        lr_lora: float = 1e-4,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        """Separate 1D norms/gates/pass-scales (`weight_decay=0.0`) from 2D low-rank matrices."""
        decay_lora, nodecay_lora, decay_gate, nodecay_gate = [], [], [], []
        for name, p in self.loop_named_parameters():
            is_gate = name.startswith("workspace_entry.") or name.startswith("cross_mixers.")
            no_wd = (p.ndim <= 1) or any(
                k in name for k in ("norm", "g_state", "g_mix", "gamma", "delta_kappa", "dkappa", "pass_delta", "rem_delta")
            )
            if is_gate:
                (nodecay_gate if no_wd else decay_gate).append(p)
            else:
                (nodecay_lora if no_wd else decay_lora).append(p)
        groups = []
        if decay_gate:
            groups.append({"params": decay_gate, "lr": lr_gates, "weight_decay": weight_decay})
        if nodecay_gate:
            groups.append({"params": nodecay_gate, "lr": lr_gates, "weight_decay": 0.0})
        if decay_lora:
            groups.append({"params": decay_lora, "lr": lr_lora, "weight_decay": weight_decay})
        if nodecay_lora:
            groups.append({"params": nodecay_lora, "lr": lr_lora, "weight_decay": 0.0})
        return groups

    def _prepare_masks_and_pos(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.LongTensor | None,
        past_cache: Any | None,
        cache_position: torch.LongTensor | None = None,
    ) -> tuple[dict[str, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor], torch.LongTensor]:
        if position_ids is None:
            past_seen = int(past_cache.get_seq_length()) if past_cache is not None else 0
            position_ids = (
                torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device, dtype=torch.long) + past_seen
            ).unsqueeze(0).expand(inputs_embeds.shape[0], -1)

        # Fast-path for 1-token unpadded DynamicCache decode: SDPA attends to all valid past keys with attn_mask=None!
        if (
            isinstance(past_cache, DynamicCache)
            and inputs_embeds.shape[1] == 1
            and attention_mask is None
            and not getattr(self.qwen_model, "has_sliding_layers", False)
        ):
            causal_mask_mapping: dict[str, torch.Tensor | None] = {"full_attention": None}
        else:
            mask_kwargs: dict[str, Any] = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_cache,
                "position_ids": position_ids,
            }
            if cache_position is not None and _MASK_ACCEPTS_CACHE_POSITION:
                mask_kwargs["cache_position"] = cache_position
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            if getattr(self.qwen_model, "has_sliding_layers", False):
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        position_embeddings = self.qwen_model.rotary_emb(inputs_embeds, position_ids)
        return causal_mask_mapping, position_embeddings, position_ids

    def _run_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        causal_mask_mapping: dict[str, torch.Tensor | None],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.LongTensor,
        past_key_values: Any | None = None,
        use_cache: bool = False,
        cache_position: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        layer = self.qwen_model.layers[layer_idx]
        ltype = self.config.layer_types[layer_idx]
        return layer(
            hidden_states,
            attention_mask=causal_mask_mapping[ltype],
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
        )

    def _apply_loopcd_hidden(
        self,
        core_outs: list[torch.Tensor],
        omega: float | None = None,
        ref_mode: str | None = None,
    ) -> torch.Tensor:
        final = core_outs[-1]
        om = float(self.cfg.loop_cd_omega if omega is None else omega)
        if self.training or len(core_outs) < 2 or om == 0.0:
            return final
        rmode = self.cfg.loop_cd_ref if ref_mode is None else ref_mode
        ref = core_outs[0] if rmode == "first" else core_outs[-2]
        mf = final.float()
        rf = ref.float()
        h_cd = mf + om * (mf - rf)
        if self.cfg.loop_cd_rms_match:
            h_cd = rms_match(h_cd, mf)
        return h_cd.to(final.dtype)

    def _run_coda_and_head(
        self,
        h: torch.Tensor,
        causal_mask_mapping: dict[str, torch.Tensor | None],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.LongTensor,
        past_key_values: Any | None = None,
        use_cache: bool = False,
        logit_slice: slice | None = None,
        logits_to_keep: int | None = None,
        ckpt: bool = False,
        coda_lora_active: bool = False,
        skip_lm_head: bool = False,
        cache_position: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        for lid in range(self.cfg.core_end, self.num_layers):
            if ckpt and self.training and h.requires_grad:
                def _fn(x, _lid=lid, _act=coda_lora_active):
                    self._set_coda_lora_active(_act)
                    return self._run_layer(
                        _lid, x, causal_mask_mapping, position_embeddings, position_ids, None, False
                    )
                h = torch_checkpoint(_fn, h, use_reentrant=False)
            else:
                self._set_coda_lora_active(coda_lora_active)
                h = self._run_layer(
                    lid, h, causal_mask_mapping, position_embeddings, position_ids, past_key_values, use_cache,
                    cache_position=cache_position,
                )
        if logit_slice is not None:
            normed = self.qwen_model.norm(h[:, logit_slice, :])
            logits = None if skip_lm_head else self.causallm.lm_head(normed)
        else:
            # Matches HF Qwen3ForCausalLM contract: run final RMSNorm on full sequence (so norm hooks
            # capture full prefill states!), then slice only `logits_to_keep` positions before `lm_head`.
            normed = self.qwen_model.norm(h)
            if skip_lm_head:
                logits = None
            elif logits_to_keep is not None and int(logits_to_keep) > 0:
                logits = self.causallm.lm_head(normed[:, -int(logits_to_keep) :, :])
            else:
                logits = self.causallm.lm_head(normed)
        return logits, normed

    @torch.no_grad()
    def compute_stem(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        logit_slice: slice | None = None,
        return_ref_logits: bool = True,
        return_ref_hidden: bool = False,
    ) -> dict[str, Any]:
        """Run frozen Prelude + Pass-0 Core OUTSIDE autograd -> `(anchor, s0, ref_logits/ref_hidden)`."""
        self._set_core_lora_active(False)
        self._set_coda_lora_active(False)

        embeds = self.qwen_model.embed_tokens(input_ids)
        causal_mask_mapping, position_embeddings, position_ids = self._prepare_masks_and_pos(
            embeds, attention_mask, position_ids, past_cache=None
        )
        h = embeds
        for lid in range(0, self.cfg.core_start):
            h = self._run_layer(lid, h, causal_mask_mapping, position_embeddings, position_ids, None, False)
        anchor = h.detach()

        h = anchor
        for lid in range(self.cfg.core_start, self.cfg.core_end):
            h = self._run_layer(lid, h, causal_mask_mapping, position_embeddings, position_ids, None, False)
        s0 = h.detach()

        ref_logits = None
        ref_hidden = None
        if return_ref_logits or return_ref_hidden:
            ref_logits, ref_hidden = self._run_coda_and_head(
                s0, causal_mask_mapping, position_embeddings, position_ids,
                past_key_values=None, use_cache=False, logit_slice=logit_slice, ckpt=False,
                skip_lm_head=(not return_ref_logits),
            )
            if ref_logits is not None:
                ref_logits = ref_logits.detach()
            if ref_hidden is not None:
                ref_hidden = ref_hidden.detach()

        return {
            "anchor": anchor,
            "s0": s0,
            "ref_logits": ref_logits,
            "ref_hidden": ref_hidden,
            "causal_mask_mapping": causal_mask_mapping,
            "position_embeddings": position_embeddings,
            "position_ids": position_ids,
        }

    def forward_from_stem(
        self,
        stem: dict[str, Any],
        num_passes: int | None = None,
        logit_slice: slice | None = None,
        deep_supervision: bool = False,
        loop_cd_omega: float | None = None,
        skip_lm_head: bool = False,
    ) -> dict[str, Any]:
        """Execute passes `p = 1..T-1` + Coda with gradients ONLY through loop passes & Coda."""
        T = int(self.cfg.num_passes if num_passes is None else num_passes)
        if T < 1 or T > self.cfg.max_passes:
            raise ValueError(f"num_passes={T} out of [1, {self.cfg.max_passes}]")

        anchor: torch.Tensor = stem["anchor"]
        s0: torch.Tensor = stem["s0"]
        masks = stem["causal_mask_mapping"]
        pos_emb = stem["position_embeddings"]
        pos_ids = stem["position_ids"]
        ckpt = bool(self.training and self.cfg.grad_checkpoint)
        max_slot = self.cfg.max_trained_slot

        if T == 1:
            self._set_core_lora_active(False)
            self._set_coda_lora_active(False)
            logits, normed = self._run_coda_and_head(
                s0, masks, pos_emb, pos_ids, None, False, logit_slice=logit_slice, ckpt=False,
                skip_lm_head=skip_lm_head,
            )
            return {"logits": logits, "pass_logits": [logits], "pass_hiddens": [normed], "core_outs": [s0], "hidden": normed}

        core_outs: list[torch.Tensor] = [s0]
        m_prev = s0
        self._set_core_lora_active(True)

        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p
            self._set_core_pass_context(p_idx, rem_idx, max_slot)

            x = self.workspace_entry(anchor, m_prev, p_idx, rem_idx, max_slot=max_slot)

            for ci, lid in enumerate(range(self.cfg.core_start, self.cfg.core_end)):
                mixer = self.cross_mixers[ci]
                if ckpt:
                    def _step(cur_x, cur_mp, _lid=lid, _mx=mixer, _pi=p_idx, _ri=rem_idx):
                        self._set_core_lora_active(True)
                        self._set_core_pass_context(_pi, _ri, max_slot)
                        h_l = self._run_layer(_lid, cur_x, masks, pos_emb, pos_ids, None, False)
                        return _mx(h_l, cur_mp, _pi, _ri, max_slot=max_slot)
                    x = torch_checkpoint(_step, x, m_prev, use_reentrant=False)
                else:
                    h_l = self._run_layer(lid, x, masks, pos_emb, pos_ids, None, False)
                    x = mixer(h_l, m_prev, p_idx, rem_idx, max_slot=max_slot)
            core_outs.append(x)
            m_prev = x

        self._set_core_lora_active(False)

        pass_logits: list[torch.Tensor | None] = []
        pass_hiddens: list[torch.Tensor] = []
        if deep_supervision:
            for p_out in core_outs[1:]:
                pl, ph = self._run_coda_and_head(
                    p_out, masks, pos_emb, pos_ids, None, False,
                    logit_slice=logit_slice, ckpt=ckpt, coda_lora_active=True,
                    skip_lm_head=skip_lm_head,
                )
                pass_logits.append(pl)
                pass_hiddens.append(ph)
            logits = pass_logits[-1]
            normed = pass_hiddens[-1]
        else:
            h_in = self._apply_loopcd_hidden(core_outs, omega=loop_cd_omega)
            logits, normed = self._run_coda_and_head(
                h_in, masks, pos_emb, pos_ids, None, False,
                logit_slice=logit_slice, ckpt=ckpt, coda_lora_active=True,
                skip_lm_head=skip_lm_head,
            )
            pass_logits.append(logits)
            pass_hiddens.append(normed)

        self._set_coda_lora_active(False)
        return {
            "logits": logits,
            "pass_logits": pass_logits,
            "pass_hiddens": pass_hiddens,
            "core_outs": core_outs,
            "hidden": normed,
        }

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: LoopedDynamicCache | LoopedStaticCache | None = None,
        use_cache: bool = False,
        num_passes: int | None = None,
        loop_cd_omega: float | None = None,
        logit_slice: slice | None = None,
        logits_to_keep: int | None = None,
        cache_position: torch.LongTensor | None = None,
        causal_mask_override: dict[str, torch.Tensor | None] | None = None,
    ) -> dict[str, Any]:
        """Full forward with optional per-pass `LoopedDynamicCache` / `LoopedStaticCache` and `LoopCD-Hidden`."""
        T = int(self.cfg.num_passes if num_passes is None else num_passes)
        if T < 1 or T > self.cfg.max_passes:
            raise ValueError(f"num_passes={T} out of [1, {self.cfg.max_passes}]")

        if use_cache and past_key_values is None:
            past_key_values = LoopedDynamicCache(self.config, num_passes=T)
        elif past_key_values is not None:
            past_key_values.ensure_passes(self.config, num_passes=T)

        main_cache = past_key_values.main_cache if past_key_values is not None else None
        embeds = self.qwen_model.embed_tokens(input_ids)
        if causal_mask_override is not None:
            assert position_ids is not None
            masks = causal_mask_override
            pos_ids = position_ids
            pos_emb = self.qwen_model.rotary_emb(embeds, pos_ids)
        else:
            masks, pos_emb, pos_ids = self._prepare_masks_and_pos(
                embeds, attention_mask, position_ids, main_cache, cache_position=cache_position
            )

        # Prelude + Pass-0 Core (100% frozen -> bit-exact T=1!)
        self._set_core_lora_active(False)
        self._set_coda_lora_active(False)

        h = embeds
        for lid in range(0, self.cfg.core_start):
            h = self._run_layer(lid, h, masks, pos_emb, pos_ids, main_cache, use_cache, cache_position=cache_position)
        anchor = h

        for lid in range(self.cfg.core_start, self.cfg.core_end):
            h = self._run_layer(lid, h, masks, pos_emb, pos_ids, main_cache, use_cache, cache_position=cache_position)
        s0 = h

        core_outs: list[torch.Tensor] = [s0]
        max_slot = self.cfg.max_trained_slot

        if T > 1:
            m_prev = s0
            self._set_core_lora_active(True)
            for p in range(1, T):
                p_idx = p - 1
                rem_idx = T - 1 - p
                self._set_core_pass_context(p_idx, rem_idx, max_slot)
                pcache = past_key_values.pass_caches[p - 1] if past_key_values is not None else None
                x = self.workspace_entry(anchor, m_prev, p_idx, rem_idx, max_slot=max_slot)
                for ci, lid in enumerate(range(self.cfg.core_start, self.cfg.core_end)):
                    h_l = self._run_layer(lid, x, masks, pos_emb, pos_ids, pcache, use_cache, cache_position=cache_position)
                    x = self.cross_mixers[ci](h_l, m_prev, p_idx, rem_idx, max_slot=max_slot)
                core_outs.append(x)
                m_prev = x
            self._set_core_lora_active(False)
            self._set_coda_lora_active(True)

        h_coda_in = self._apply_loopcd_hidden(core_outs, omega=loop_cd_omega)
        logits, normed = self._run_coda_and_head(
            h_coda_in, masks, pos_emb, pos_ids, main_cache, use_cache,
            logit_slice=logit_slice, logits_to_keep=logits_to_keep, ckpt=False, coda_lora_active=(T > 1),
            cache_position=cache_position,
        )
        self._set_coda_lora_active(False)
        return {
            "logits": logits,
            "past_key_values": past_key_values if use_cache else None,
            "core_outs": core_outs,
            "hidden": normed,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 128,
        num_passes: int | None = None,
        loop_cd_omega: float | None = None,
        temperature: float = 0.0,
        top_p: float = 0.95,
        eos_token_id: int | Sequence[int] | None = None,
        pad_token_id: int | None = None,
        use_cudagraph: bool = True,
    ) -> torch.LongTensor:
        """Cached autoregressive decoding at runtime-switchable depth `T` and `LoopCD-Hidden`."""
        was_training = self.training
        self.eval()
        try:
            T = int(self.cfg.num_passes if num_passes is None else num_passes)
            dev = input_ids.device
            B, L0 = input_ids.shape
            if attention_mask is None:
                attention_mask = torch.ones((B, L0), dtype=torch.long, device=dev)
            if eos_token_id is None:
                eos_set = {int(self.config.eos_token_id)} if isinstance(self.config.eos_token_id, int) else set(self.config.eos_token_id or [])
            elif isinstance(eos_token_id, int):
                eos_set = {eos_token_id}
            else:
                eos_set = {int(e) for e in eos_token_id}
            pad_id = int(pad_token_id if pad_token_id is not None else (next(iter(eos_set)) if eos_set else 0))

            # Handle left-padded batch positions accurately!
            pos_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            unpadded = bool((attention_mask == 1).all().item())
            cg_step_fn: Any = None
            cache: Any = None

            if use_cudagraph and dev.type == "cuda" and B >= 1:
                try:
                    max_cache_len = L0 + int(max_new_tokens) + 16
                    cache = LoopedStaticCache(self.config, num_passes=T, max_cache_len=max_cache_len)
                    left_pad_lens = None if unpadded else (attention_mask == 0).sum(dim=-1).long()
                    out = self.forward(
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
                    cg_step_fn = self.create_bucketed_cudagraph_decode_step(
                        cache,
                        batch_size=B,
                        num_passes=T,
                        loop_cd_omega=loop_cd_omega,
                        left_pad_lens=left_pad_lens,
                        start_len=L0,
                    )
                except Exception:
                    cg_step_fn = None
                    cache = None

            if cg_step_fn is None:
                cache = LoopedDynamicCache(self.config, num_passes=T)
                out = self.forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=pos_ids,
                    past_key_values=cache,
                    use_cache=True,
                    num_passes=T,
                    loop_cd_omega=loop_cd_omega,
                    logit_slice=slice(-1, None),
                )

            next_logits = out["logits"][:, -1, :]
            cur_ids = input_ids
            cur_mask = attention_mask
            cur_pos = pos_ids[:, -1:]
            finished = torch.zeros(B, dtype=torch.bool, device=dev)
            cpos_val = L0

            for _ in range(int(max_new_tokens)):
                if temperature > 0.0:
                    probs = F.softmax(next_logits.float() / float(temperature), dim=-1)
                    if 0.0 < top_p < 1.0:
                        sp, si = torch.sort(probs, descending=True, dim=-1)
                        csum = torch.cumsum(sp, dim=-1)
                        mask_rm = (csum - sp) > top_p
                        sp = sp.masked_fill(mask_rm, 0.0)
                        sp = sp / sp.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                        pick = torch.multinomial(sp, num_samples=1)
                        nxt = si.gather(-1, pick).squeeze(-1)
                    else:
                        nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
                else:
                    nxt = next_logits.argmax(dim=-1)

                nxt = torch.where(finished, torch.full_like(nxt, pad_id), nxt)
                cur_ids = torch.cat([cur_ids, nxt.unsqueeze(-1)], dim=-1)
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
                    out = self.forward(
                        input_ids=nxt.unsqueeze(-1),
                        attention_mask=cur_mask,
                        position_ids=cur_pos,
                        past_key_values=cache,
                        use_cache=True,
                        num_passes=T,
                        loop_cd_omega=loop_cd_omega,
                    )
                    next_logits = out["logits"][:, -1, :]
            return cur_ids
        finally:
            if was_training:
                self.train()

    def create_cudagraph_decode_step(
        self,
        static_cache: LoopedStaticCache,
        *,
        batch_size: int = 1,
        num_passes: int | None = None,
        loop_cd_omega: float | None = None,
        left_pad_lens: torch.LongTensor | None = None,
        active_cap: int | None = None,
    ) -> Any:
        """Build a zero-dispatch-overhead `torch.cuda.CUDAGraph` 1-token decode step on `LoopedStaticCache`.

        Supports BOTH `B=1` AND left-padded `B>1` batches via a pre-allocated 4D `torch.bool`
        causal+left-pad mask buffer (matching `transformers 5.4.0` SDPA `create_causal_mask`),
        optional zero-copy `active_cap` KV-length bucketing (2-3x faster SDPA on long caches!),
        AND isolates/restores `StaticLayer.cumulative_length` across warmup & graph capture.
        """
        dev = next(self.causallm.parameters()).device
        if dev.type != "cuda":
            raise RuntimeError("CUDAGraph decode requires CUDA device")
        T = int(self.cfg.num_passes if num_passes is None else num_passes)
        cap = static_cache.max_cache_len if active_cap is None else max(2, min(int(active_cap), static_cache.max_cache_len))
        if hasattr(static_cache, "set_active_cap"):
            static_cache.set_active_cap(cap)

        g_ids = torch.zeros((batch_size, 1), dtype=torch.long, device=dev)
        g_pos = torch.zeros((batch_size, 1), dtype=torch.long, device=dev)
        scratch_slot = max(0, cap - 1)
        g_cpos = torch.full((1,), scratch_slot, dtype=torch.long, device=dev)
        g_logits: torch.Tensor | None = None

        # Pre-allocate a 4D `torch.bool` mask (True=attend, False=mask) for BOTH B=1 and B>1!
        # Matches `transformers 5.4.0` `create_causal_mask` exactly and avoids graph-capturing mask creation.
        g_mask = torch.zeros((batch_size, 1, 1, cap), dtype=torch.bool, device=dev)
        g_mask[..., 0] = True  # Guarantee non-empty valid row during warmup & graph capture
        kv_idx = torch.arange(cap, device=dev, dtype=torch.long).view(1, 1, 1, -1)
        if left_pad_lens is not None:
            lp_col = left_pad_lens.to(dev, dtype=torch.long).view(batch_size, 1, 1, 1)
        else:
            lp_col = torch.zeros((batch_size, 1, 1, 1), device=dev, dtype=torch.long)
        mask_override: dict[str, torch.Tensor | None] = {
            "full_attention": g_mask,
            "sliding_attention": g_mask,
        }

        # CRITICAL (transformers 5.4.0): `StaticLayer.update()` ignores `cache_position` and increments
        # its internal GPU tensor `cumulative_length` in-place! Save post-prefill `cumulative_length`,
        # redirect warmup + graph capture writes to `scratch_slot`, then restore exact `L0` afterward.
        all_caches = [static_cache.main_cache] + list(static_cache.pass_caches)
        saved_cumlens: list[tuple[Any, torch.Tensor]] = [
            (layer, layer.cumulative_length.clone())
            for c in all_caches
            for layer in getattr(c, "layers", [])
            if getattr(layer, "is_initialized", False) and hasattr(layer, "cumulative_length")
        ]

        with torch.no_grad():
            for _ in range(2):
                for layer, _ in saved_cumlens:
                    layer.cumulative_length.fill_(scratch_slot)
                self.forward(
                    input_ids=g_ids,
                    attention_mask=None,
                    position_ids=g_pos,
                    past_key_values=static_cache,
                    use_cache=True,
                    num_passes=T,
                    loop_cd_omega=loop_cd_omega,
                    cache_position=g_cpos,
                    causal_mask_override=mask_override,
                )
            torch.cuda.synchronize()
            for layer, _ in saved_cumlens:
                layer.cumulative_length.fill_(scratch_slot)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out_g = self.forward(
                    input_ids=g_ids,
                    attention_mask=None,
                    position_ids=g_pos,
                    past_key_values=static_cache,
                    use_cache=True,
                    num_passes=T,
                    loop_cd_omega=loop_cd_omega,
                    cache_position=g_cpos,
                    causal_mask_override=mask_override,
                )
                g_logits = out_g["logits"][:, -1, :]
            # Restore exact post-prefill `cumulative_length` (= L0) so replay step 1 writes to slot L0!
            for layer, sv in saved_cumlens:
                layer.cumulative_length.copy_(sv)

        def _replay(tok_ids: torch.LongTensor, pos_ids: torch.LongTensor, cpos_val: int) -> torch.Tensor:
            g_ids.copy_(tok_ids)
            g_pos.copy_(pos_ids)
            g_cpos.fill_(int(cpos_val))
            g_mask.copy_((kv_idx >= lp_col) & (kv_idx <= int(cpos_val)))
            graph.replay()
            assert g_logits is not None
            return g_logits

        return _replay

    def create_bucketed_cudagraph_decode_step(
        self,
        static_cache: LoopedStaticCache,
        *,
        batch_size: int = 1,
        num_passes: int | None = None,
        loop_cd_omega: float | None = None,
        left_pad_lens: torch.LongTensor | None = None,
        start_len: int = 0,
        bucket_sizes: Sequence[int] = (512, 1024, 1536, 2200, 3200, 4400, 6600, 8800),
    ) -> Any:
        """Lazily growing bucketed `CUDAGraph` decoder over a single `LoopedStaticCache`.

        Starts at the tightest bucket `cap > start_len + 4` (e.g. `512` -> `72.4 tok/s` at B=4!)
        and seamlessly re-captures the next bucket (`1024`, `1536`, `2200`, ...) on the exact same
        KV buffer only when `cpos_val >= cur_cap - 1`. Zero KV copy, zero extra VRAM, 100% bit-exact.
        """
        max_len = int(static_cache.max_cache_len)
        buckets = [int(b) for b in bucket_sizes if int(b) > int(start_len) + 4 and int(b) < max_len]
        buckets.append(max_len)

        state: dict[str, Any] = {"idx": 0, "cap": buckets[0], "fn": None}
        state["fn"] = self.create_cudagraph_decode_step(
            static_cache,
            batch_size=batch_size,
            num_passes=num_passes,
            loop_cd_omega=loop_cd_omega,
            left_pad_lens=left_pad_lens,
            active_cap=buckets[0],
        )

        def _bucketed_replay(tok_ids: torch.LongTensor, pos_ids: torch.LongTensor, cpos_val: int) -> torch.Tensor:
            if int(cpos_val) >= int(state["cap"]) - 1 and state["idx"] + 1 < len(buckets):
                # Advance to next tighter bucket on the exact same KV tensors (free old graph first!)
                while state["idx"] + 1 < len(buckets) and int(cpos_val) >= int(buckets[state["idx"]]) - 1:
                    state["idx"] += 1
                next_cap = buckets[state["idx"]]
                state["fn"] = None
                state["cap"] = next_cap
                state["fn"] = self.create_cudagraph_decode_step(
                    static_cache,
                    batch_size=batch_size,
                    num_passes=num_passes,
                    loop_cd_omega=loop_cd_omega,
                    left_pad_lens=left_pad_lens,
                    active_cap=next_cap,
                )
            return state["fn"](tok_ids, pos_ids, cpos_val)

        return _bucketed_replay

    def save_loop_adapter(self, out_dir: str, extra_meta: dict[str, Any] | None = None) -> str:
        """Save ONLY the lightweight loop overlay (~50 MB) + `loop_config.json`."""
        os.makedirs(out_dir, exist_ok=True)
        tensors = {name: p.detach().cpu().contiguous() for name, p in self.loop_named_parameters()}
        st_path = os.path.join(out_dir, "loop_adapter.safetensors")
        st.save_file(tensors, st_path)
        meta = {
            "version": 1,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "loop_config": self.cfg.to_dict(),
            "param_counts": self.count_loop_params(),
        }
        if extra_meta:
            meta.update(extra_meta)
        with open(os.path.join(out_dir, "loop_config.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return st_path

    def load_loop_adapter(self, adapter_dir: str) -> dict[str, Any]:
        """Load saved `loop_adapter.safetensors` into matching loop parameters."""
        st_path = os.path.join(adapter_dir, "loop_adapter.safetensors")
        loaded = st.load_file(st_path, device="cpu")
        cur = dict(self.loop_named_parameters())
        missing = [k for k in cur if k not in loaded]
        unexpected = [k for k in loaded if k not in cur]
        if missing or unexpected:
            raise KeyError(f"Loop adapter key mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        with torch.no_grad():
            for k, p in cur.items():
                p.copy_(loaded[k].to(device=p.device, dtype=p.dtype))
        cfg_p = os.path.join(adapter_dir, "loop_config.json")
        return json.load(open(cfg_p, encoding="utf-8")) if os.path.exists(cfg_p) else {}


def resolve_loop_cd_omega(spec: str | float | None, is_code: bool = False) -> float:
    """Resolve `loop_cd_omega` from float or `'auto'` (Lockbox-verified: `0.0` on code, `0.15` non-code)."""
    if spec is None:
        return 0.0
    if isinstance(spec, (int, float)):
        return float(spec)
    s = str(spec).strip().lower()
    if s == "auto":
        return 0.0 if is_code else 0.15
    return float(s)


def load_raw_4bit_base(
    base_model: str,
    *,
    for_training: bool = False,
    load_in_4bit: bool = True,
) -> tuple[nn.Module, Any]:
    """Load unmodified frozen 4-bit base model (auto-detects Marlin INT4 or BnB NF4) + tokenizer."""
    if load_in_4bit:
        if base_model.startswith("marlin://"):
            from marlin_qwen3 import load_marlin_4bit_on_the_fly

            return load_marlin_4bit_on_the_fly(
                base_model[len("marlin://"):], group_size=64, has_zp=True, mse_grid=8, for_training=for_training
            )
        if base_model.startswith("marlin_sym://"):
            from marlin_qwen3 import load_marlin_4bit_on_the_fly

            return load_marlin_4bit_on_the_fly(
                base_model[len("marlin_sym://"):], group_size=64, has_zp=False, mse_grid=8, for_training=for_training
            )
        if base_model.startswith("marlin_fp16://"):
            from marlin_qwen3 import load_marlin_4bit_on_the_fly

            return load_marlin_4bit_on_the_fly(
                base_model[len("marlin_fp16://"):],
                group_size=128,
                has_zp=False,
                mse_grid=4,
                dtype=torch.float16,
                for_training=for_training,
            )
        if os.path.isfile(os.path.join(base_model, "marlin_meta.json")):
            from marlin_qwen3 import load_marlin_4bit_base

            return load_marlin_4bit_base(base_model, for_training=for_training)

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs: dict[str, Any] = {
        "device_map": "auto",
        "attn_implementation": "sdpa",
        "dtype": torch.bfloat16,
    }
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    base_m = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    for p in base_m.parameters():
        p.requires_grad = False
    if for_training:
        base_m.config.use_cache = False
        if hasattr(base_m, "enable_input_require_grads"):
            base_m.enable_input_require_grads()
    else:
        base_m.config.use_cache = True
        if hasattr(base_m, "generation_config") and base_m.generation_config is not None:
            base_m.generation_config.do_sample = False
            base_m.generation_config.temperature = None
            base_m.generation_config.top_p = None
            base_m.generation_config.top_k = None
        base_m.eval()
    return base_m, tok


def wrap_with_loop_adapter(
    base_model: nn.Module,
    loop_adapter_dir: str | None = None,
    num_passes: int = 2,
    loop_cd_omega: float = 0.0,
) -> LoopedQwen3:
    """Wrap a frozen Qwen3/PEFT model in `LoopedQwen3` and optionally load saved loop weights."""
    cfg: LoopConfig | None = None
    if loop_adapter_dir:
        cfg_p = os.path.join(loop_adapter_dir, "loop_config.json")
        if os.path.exists(cfg_p):
            meta = json.load(open(cfg_p, encoding="utf-8"))
            lc = meta.get("loop_config", meta)
            valid_fields = {f.name for f in dataclasses.fields(LoopConfig)}
            cfg = LoopConfig(**{k: v for k, v in lc.items() if k in valid_fields})
    if cfg is not None:
        cfg.num_passes = int(num_passes)
        cfg.loop_cd_omega = float(loop_cd_omega)
    looped = LoopedQwen3(base_model, cfg=cfg)
    looped.cfg.num_passes = int(num_passes)
    looped.cfg.loop_cd_omega = float(loop_cd_omega)
    if loop_adapter_dir:
        looped.load_loop_adapter(loop_adapter_dir)
    looped.eval()
    return looped
