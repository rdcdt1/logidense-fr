"""Qwen3.5-4B Hybrid Gated-DeltaNet Compatibility Helpers for LogiDense-FR (8 GB RTX 4070).

Pre-built & CPU-verified ahead of Monday's `Qwen/Qwen3.5-4B` step-up (`transformers 5.4.0`):
  - `Qwen/Qwen3.5-4B` has `32` text layers (`d_lm=2560`, `vocab_size=248320`):
      24 `linear_attention` (Gated DeltaNet constant-size `conv_states`/`recurrent_states`)
      + 8 `full_attention` (`L3, L7, L11, L15, L19, L23, L27, L31`).
  - `AutoModelForCausalLM` maps `qwen3_5` -> `Qwen3_5ForCausalLM` (text-only, saving vision VRAM!).
  - Native `Qwen3_5DynamicCache` uses `torch.cat` on its 8 full-attention layers and lacks
    `batch_select_indices` (needed by `train_halting._compact_kv_batch`).

This standalone module provides zero-intrusion drop-in helpers (DO NOT touch running v3 files!):
  1. `get_text_config(model)` & `get_text_backbone(model)` -> handles Qwen3, Qwen3.5 CausalLM, & VLM wrappers.
  2. `is_hybrid_gdn_model(model)` -> detects `linear_attention` layers cleanly.
  3. `PreallocQwen3_5DynamicCache` -> subclasses `Qwen3_5DynamicCache`:
       * Preallocates the 8 `full_attention` KV buffers (zero `torch.cat` fragmentation on 8 GB VRAM!)
       * Preserves native `conv_states` / `recurrent_states` for all 24 GDN layers
       * Implements `.batch_select_indices(indices)` (via `reorder_cache` + buffer length tracking)
  4. `make_compat_cache(model, init_cap=1024)` -> returns `PreallocQwen3_5DynamicCache` for hybrid
     Qwen3.5 models and falls back to `train_halting._make_prealloc_cache` for dense Qwen3 models.
  5. `resolve_tap_layers_compat(model, ratios=(0.50, 0.67, 0.83, 1.00), prefer_full_attn=False)` ->
     works across both `base.model.layers` and `base.model.language_model.layers`, and optionally
     snaps tap indices to `full_attention` layers (`[15, 19, 23, 31]` on Qwen3.5-4B).
"""
from __future__ import annotations

import os
import sys
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache as _BaseQ35Cache
except Exception:  # pragma: no cover
    _BaseQ35Cache = object


def get_base_causal(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def get_text_config(model):
    base = get_base_causal(model)
    cfg = base.config
    return cfg.get_text_config(decoder=True) if hasattr(cfg, "get_text_config") else cfg


def get_text_backbone(model):
    """Return the transformer decoder module owning `.layers` and `.norm`."""
    base = get_base_causal(model)
    m = getattr(base, "model", base)
    if hasattr(m, "language_model"):
        return m.language_model
    return m


def is_hybrid_gdn_model(model) -> bool:
    tcfg = get_text_config(model)
    lt = getattr(tcfg, "layer_types", None)
    return isinstance(lt, list) and ("linear_attention" in lt)


def resolve_tap_layers_compat(
    model,
    ratios: tuple[float, ...] = (0.50, 0.67, 0.83, 1.00),
    prefer_full_attn: bool = False,
) -> list[int]:
    """Model-agnostic 4-layer tap resolver (Qwen3, Qwen3.5 CausalLM, and VLM wrappers)."""
    lm = get_text_backbone(model)
    n = len(lm.layers)
    raw = [min(n - 1, max(0, int(round(n * r)) - 1)) for r in ratios]
    if not prefer_full_attn:
        return raw
    tcfg = get_text_config(model)
    lt = getattr(tcfg, "layer_types", None)
    if not isinstance(lt, list) or "full_attention" not in lt:
        return raw
    full_idxs = [i for i, kind in enumerate(lt) if kind == "full_attention"]
    if len(full_idxs) >= len(ratios):
        # Pick the nearest distinct full_attention layer to each target ratio
        snapped: list[int] = []
        used: set[int] = set()
        for target in raw:
            cand = min(full_idxs, key=lambda idx: (abs(idx - target), idx in used))
            if cand in used:
                rem = [i for i in full_idxs if i not in used]
                if rem:
                    cand = min(rem, key=lambda idx: abs(idx - target))
            used.add(cand)
            snapped.append(cand)
        return sorted(snapped)
    return raw


class PreallocQwen3_5DynamicCache(_BaseQ35Cache):
    """Preallocated drop-in replacement for `Qwen3_5DynamicCache` (zero `torch.cat` fragmentation).

    Stores preallocated `(B, H_kv, cap, D)` backing tensors for the 8 `full_attention` layers
    while exposing exact sliced views `self.key_cache[i]` / `self.value_cache[i]` of length
    `seq_len`, and preserving native `conv_states` & `recurrent_states` for the 24 GDN layers.
    """

    def __init__(self, config, init_cap: int = 1024, grow_step: int = 256):
        super().__init__(config)
        self._init_cap = max(64, int(init_cap))
        self._grow_step = max(64, int(grow_step))
        n = len(self.layer_types)
        self._k_buf: list[torch.Tensor | None] = [None] * n
        self._v_buf: list[torch.Tensor | None] = [None] * n
        self._seq_lens: list[int] = [0] * n

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, H, T_new, D = key_states.shape
        cur = self._seq_lens[layer_idx]
        need = cur + T_new

        if self._k_buf[layer_idx] is None:
            cap = max(self._init_cap, need)
            self._k_buf[layer_idx] = torch.empty(
                (B, H, cap, D), dtype=key_states.dtype, device=key_states.device
            )
            self._v_buf[layer_idx] = torch.empty(
                (B, H, cap, D), dtype=value_states.dtype, device=value_states.device
            )
        elif need > self._k_buf[layer_idx].shape[2]:  # type: ignore[union-attr]
            old_k = self._k_buf[layer_idx]
            old_v = self._v_buf[layer_idx]
            assert old_k is not None and old_v is not None
            new_cap = max(need, old_k.shape[2] + self._grow_step)
            nk = torch.empty((B, H, new_cap, D), dtype=old_k.dtype, device=old_k.device)
            nv = torch.empty((B, H, new_cap, D), dtype=old_v.dtype, device=old_v.device)
            nk[:, :, :cur, :].copy_(old_k[:, :, :cur, :])
            nv[:, :, :cur, :].copy_(old_v[:, :, :cur, :])
            self._k_buf[layer_idx] = nk
            self._v_buf[layer_idx] = nv

        k_buf = self._k_buf[layer_idx]
        v_buf = self._v_buf[layer_idx]
        assert k_buf is not None and v_buf is not None
        k_buf[:, :, cur:need, :].copy_(key_states)
        v_buf[:, :, cur:need, :].copy_(value_states)
        self._seq_lens[layer_idx] = need
        self.key_cache[layer_idx] = k_buf[:, :, :need, :]
        self.value_cache[layer_idx] = v_buf[:, :, :need, :]
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def reorder_cache(self, beam_idx: torch.LongTensor):
        for layer_idx in range(len(self.key_cache)):
            if self._k_buf[layer_idx] is not None:
                k_buf = self._k_buf[layer_idx]
                v_buf = self._v_buf[layer_idx]
                assert k_buf is not None and v_buf is not None
                bi = beam_idx.to(k_buf.device)
                cur = self._seq_lens[layer_idx]
                self._k_buf[layer_idx] = k_buf.index_select(0, bi)
                self._v_buf[layer_idx] = v_buf.index_select(0, bi)
                self.key_cache[layer_idx] = self._k_buf[layer_idx][:, :, :cur, :]
                self.value_cache[layer_idx] = self._v_buf[layer_idx][:, :, :cur, :]
            if self.conv_states[layer_idx] is not None:
                bi = beam_idx.to(self.conv_states[layer_idx].device)
                self.conv_states[layer_idx] = self.conv_states[layer_idx].index_select(0, bi)
                self.recurrent_states[layer_idx] = self.recurrent_states[layer_idx].index_select(0, bi)

    def batch_select_indices(self, indices: torch.LongTensor):
        """Compatibility method matching HF `DynamicCache.batch_select_indices` for `_compact_kv_batch`."""
        self.reorder_cache(indices)


def make_compat_cache(model, init_cap: int = 1024):
    """Return optimal preallocated cache for BOTH dense Qwen3 and hybrid Qwen3.5 GDN models."""
    if is_hybrid_gdn_model(model):
        return PreallocQwen3_5DynamicCache(get_text_config(model), init_cap=init_cap)
    from train_halting import _make_prealloc_cache
    return _make_prealloc_cache(model, init_cap=init_cap)


def _self_test() -> None:
    import types
    # Construct mock Qwen3.5 config (8 full_attention + 24 linear_attention, exact pattern!)
    lt = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 8
    cfg = types.SimpleNamespace(num_hidden_layers=32, layer_types=lt, hidden_size=2560)
    cache = PreallocQwen3_5DynamicCache(cfg, init_cap=16, grow_step=16)

    # Simulate prefill (T=10) + 10 incremental steps (crossing initial cap 16 -> grows cleanly to 32!)
    k0 = torch.randn(4, 4, 10, 8)
    v0 = torch.randn(4, 4, 10, 8)
    k_out, v_out = cache.update(k0, v0, layer_idx=3)
    assert k_out.shape == (4, 4, 10, 8) and cache.get_seq_length(3) == 10
    assert cache.get_mask_sizes(1, 3) == (11, 0)

    # Populate a GDN linear_attention layer state too
    cache.conv_states[0] = torch.randn(4, 16, 4)
    cache.recurrent_states[0] = torch.randn(4, 16, 8)
    cache.conv_states[30] = torch.randn(4, 16, 4)
    cache.recurrent_states[30] = torch.randn(4, 16, 8)
    assert cache.has_previous_state

    for s in range(10):
        ks = torch.randn(4, 4, 1, 8)
        vs = torch.randn(4, 4, 1, 8)
        k_out, v_out = cache.update(ks, vs, layer_idx=3)
        assert k_out.shape == (4, 4, 11 + s, 8)
    assert cache.get_seq_length(3) == 20
    # Verify data integrity of original prefill slice
    assert torch.allclose(cache.key_cache[3][:, :, :10, :], k0)

    # Verify batch_select_indices compacts BOTH full_attention KV AND linear_attention GDN states!
    keep = torch.tensor([0, 2], dtype=torch.long)
    cache.batch_select_indices(keep)
    assert cache.key_cache[3].shape == (2, 4, 20, 8)
    assert cache.conv_states[0].shape == (2, 16, 4)
    assert cache.recurrent_states[0].shape == (2, 16, 8)
    assert torch.allclose(cache.key_cache[3][:, :, :10, :], k0[keep])

    # Verify tap layer resolution (default vs prefer_full_attn)
    mock_lm = types.SimpleNamespace(layers=[None] * 32, norm=None)
    mock_model = types.SimpleNamespace(config=cfg, model=types.SimpleNamespace(language_model=mock_lm))
    t_def = resolve_tap_layers_compat(mock_model, prefer_full_attn=False)
    t_full = resolve_tap_layers_compat(mock_model, prefer_full_attn=True)
    assert t_def == [15, 20, 26, 31], t_def
    assert t_full == [15, 19, 27, 31], t_full
    assert all(lt[i] == "full_attention" for i in t_full)
    print(f"[PASS] qwen35_compat_helpers self-test! taps_default={t_def} taps_full_attn={t_full}")


if __name__ == "__main__":
    _self_test()
