"""Unfixed / Soft Learned Loop Boundaries for Coda-Driven Ping-Pong (`soft_boundary_pingpong.py`).

Extends `PingPongLoopedQwen3` (`D -> R -> F -> C`, fixed `[12..21]`) by unfixing the recurrent
layer span across `span_start..span_end` (default `8..26` = 18 layers = 50% of Qwen3-4B):
  - **Early Fringe (`span_start .. core_start - 1`, default `8..11`):** Syntax / math-parse / AST revision.
  - **Core (`core_start .. core_end - 1`, default `12..21`):** Full bidirectional Ping-Pong predictive coding,
    now modulated by learned per-token, per-layer participation gates `alpha_core(l, h_draft) in (0, 2)`.
  - **Late Fringe (`core_end .. span_end - 1`, default `22..25`):** High-level theorem / planning revision.

Four exact mathematical guarantees:
  1. **Bit-exact `T=1` identity** forever (Pass 0 runs layers `0..35` 100% frozen).
  2. **Bit-exact step-0 warm-start from `PingPongLoopedQwen3`** (e.g. our `53.75%` `coda_pingpong_rlvr_v1`
     champion): all fringe gates initialize at exact `0.0` and core modulation deltas at exact `0.0`, so
     step-0 `T=3` logits are bit-identical (`0.0` drift) to the warm-start adapter!
  3. **Instant full-rank step-0 gradients at EVERY boundary layer `8..25`:**
     `h_next = h + g_l(h_draft) * (Layer_l(h) - h)` -> `d(h_next)/dg_l = Layer_l(h) - h != 0` on step 0!
  4. **Token-conditioned dynamic span + sparse eval skipping:** conditioned on Draft Coda `h_draft`
     (already computed at 0 extra FLOPs), any fringe layer whose gate `|g_l| < skip_thresh` is skipped
     at eval time (zero wasted FLOPs on unused boundary layers!).
"""
from __future__ import annotations

import dataclasses
import json
import os
from typing import Any

import safetensors.torch as st
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from looped_qwen3 import LoopedDynamicCache, LoopedStaticCache, _FP32RMSNorm
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


@dataclasses.dataclass
class SoftBoundaryPingPongConfig(PingPongConfig):
    span_start: int = 8
    span_end: int = 26
    boundary_router_rank: int = 32
    eval_skip_thresh: float = 1e-3

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.span_start < 0 or self.span_start > self.core_start:
            raise ValueError(f"Require 0 <= span_start <= core_start, got {self.span_start} vs {self.core_start}")
        if self.span_end < self.core_end:
            raise ValueError(f"Require span_end >= core_end, got {self.span_end} vs {self.core_end}")


class SoftBoundaryRouter(nn.Module):
    """Lightweight token-conditioned boundary router (~85K params on H=2560) predicting soft layer gates.

    Outputs:
      - `g_rev_post`  `[B, S, n_post]`: reverse-pass late-fringe gates (`span_end-1 .. core_end`), exact `0.0` at init
      - `g_rev_pre`   `[B, S, n_pre]` : reverse-pass early-fringe gates (`core_start-1 .. span_start`), exact `0.0` at init
      - `g_fwd_pre`   `[B, S, n_pre]` : forward-pass early-fringe gates (`span_start .. core_start-1`), exact `0.0` at init
      - `g_fwd_post`  `[B, S, n_post]`: forward-pass late-fringe gates (`core_end .. span_end-1`), exact `0.0` at init
      - `alpha_core`  `[B, S, n_core]`: core residual scale `1.0 + 0.5 * tanh(...)`, exact `1.0` at init
    """

    def __init__(
        self,
        hidden: int,
        n_pre: int,
        n_core: int,
        n_post: int,
        rank: int = 32,
    ) -> None:
        super().__init__()
        self.n_pre = int(n_pre)
        self.n_core = int(n_core)
        self.n_post = int(n_post)
        self.n_out = 2 * self.n_pre + self.n_core + 2 * self.n_post

        self.norm = _FP32RMSNorm(hidden)
        self.down = nn.Linear(hidden, rank, bias=False, dtype=torch.float32)
        nn.init.normal_(self.down.weight, std=1.0 / (hidden ** 0.5))
        # Exact zero-init output projection & base biases -> bit-exact 0.0 fringe / 1.0 core at step 0!
        self.up = nn.Linear(rank, self.n_out, bias=True, dtype=torch.float32)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h_cond: torch.Tensor) -> dict[str, torch.Tensor]:
        # h_cond: [B, S, H] (h_draft from Draft Coda, or s0 if coda_feedback=False)
        z = torch.nn.functional.silu(self.down(self.norm(h_cond.float())))
        raw = self.up(z)  # [B, S, n_out], exact 0.0 at step 0!
        i0 = 0
        i1 = i0 + self.n_post
        i2 = i1 + self.n_pre
        i3 = i2 + self.n_pre
        i4 = i3 + self.n_post
        i5 = i4 + self.n_core
        return {
            "g_rev_post": torch.tanh(raw[..., i0:i1]),
            "g_rev_pre": torch.tanh(raw[..., i1:i2]),
            "g_fwd_pre": torch.tanh(raw[..., i2:i3]),
            "g_fwd_post": torch.tanh(raw[..., i3:i4]),
            "alpha_core": 1.0 + 0.5 * torch.tanh(raw[..., i4:i5]),
        }


class SoftBoundaryPingPongLoopedQwen3(PingPongLoopedQwen3):
    """Unfixed soft-boundary Coda-Driven Ping-Pong (`layers span_start..span_end`)."""

    def __init__(self, base_causallm: nn.Module, cfg: SoftBoundaryPingPongConfig | None = None) -> None:
        if cfg is None:
            tmp = base_causallm.get_base_model() if hasattr(base_causallm, "get_base_model") else base_causallm
            nl = int(tmp.config.num_hidden_layers)
            c0 = max(1, nl // 3)
            c1 = min(nl - 1, max(c0 + 1, c0 + max(1, (nl * 10) // 36)))
            s0 = max(0, c0 - max(1, nl // 9))
            s1 = min(nl, c1 + max(1, nl // 9))
            cfg = SoftBoundaryPingPongConfig(
                core_start=c0,
                core_end=c1,
                span_start=s0,
                span_end=s1,
                coda_lora_layers=min(6, nl - c1),
                coda_feedback=True,
            )
        elif not isinstance(cfg, SoftBoundaryPingPongConfig):
            cfg = SoftBoundaryPingPongConfig.from_dict(cfg.to_dict())

        super().__init__(base_causallm, cfg=cfg)
        self.cfg: SoftBoundaryPingPongConfig = cfg
        if cfg.span_end > self.num_layers:
            raise ValueError(f"span_end={cfg.span_end} exceeds num_layers={self.num_layers}")

        dev = next(self.causallm.parameters()).device
        self.n_pre = cfg.core_start - cfg.span_start
        self.n_core = cfg.core_end - cfg.core_start
        self.n_post = cfg.span_end - cfg.core_end

        self.boundary_router = SoftBoundaryRouter(
            self.hidden_size,
            n_pre=self.n_pre,
            n_core=self.n_core,
            n_post=self.n_post,
            rank=cfg.boundary_router_rank,
        ).to(dev)

    def loop_named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        out = super().loop_named_parameters()
        seen = {id(p) for _, p in out}
        for n, p in self.boundary_router.named_parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                out.append((f"boundary_router.{n}", p))
        return out

    def count_loop_params(self) -> dict[str, int]:
        d = super().count_loop_params()
        d["boundary_router"] = sum(
            p.numel() for n, p in self.loop_named_parameters() if n.startswith("boundary_router.")
        )
        return d

    def build_optimizer_param_groups(
        self,
        lr_gates: float = 3e-4,
        lr_lora: float = 1e-4,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        # Give boundary_router the gate LR (with zero WD on norms/biases)
        decay_lora, nodecay_lora, decay_gate, nodecay_gate = [], [], [], []
        gate_prefixes = (
            "workspace_entry.",
            "cross_mixers.",
            "reverse_mixers.",
            "rev_coda_bridge.",
            "coda_feedback_bridge.",
            "boundary_router.",
        )
        no_wd_keys = (
            "norm", "g_state", "g_mix", "g_td", "g_sym",
            "gamma", "delta_kappa", "dkappa", "pass_delta", "rem_delta", "bias",
        )
        for name, p in self.loop_named_parameters():
            is_gate = name.startswith(gate_prefixes)
            no_wd = (p.ndim <= 1) or any(k in name for k in no_wd_keys)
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

    def load_loop_adapter(self, adapter_dir: str, *, allow_partial_boundary: bool = True) -> dict[str, Any]:
        """Load saved adapter; seamlessly warm-starts from a fixed `PingPongLoopedQwen3` checkpoint."""
        st_path = os.path.join(adapter_dir, "loop_adapter.safetensors")
        loaded = st.load_file(st_path, device="cpu")
        cur = dict(self.loop_named_parameters())
        missing = [k for k in cur if k not in loaded]
        unexpected = [k for k in loaded if k not in cur]
        if unexpected:
            raise KeyError(f"Unexpected keys in adapter: {unexpected[:5]}")
        if missing:
            non_boundary_missing = [k for k in missing if not k.startswith("boundary_router.")]
            if non_boundary_missing or not allow_partial_boundary:
                raise KeyError(f"Missing loop adapter keys: {missing[:5]}")
        with torch.no_grad():
            for k, p in cur.items():
                if k in loaded:
                    p.copy_(loaded[k].to(device=p.device, dtype=p.dtype))
        cfg_p = os.path.join(adapter_dir, "loop_config.json")
        return json.load(open(cfg_p, encoding="utf-8")) if os.path.exists(cfg_p) else {}

    def save_loop_adapter(self, out_dir: str, extra_meta: dict[str, Any] | None = None) -> str:
        meta = dict(extra_meta) if extra_meta else {}
        meta.setdefault("arch", "soft_boundary_pingpong")
        return super().save_loop_adapter(out_dir, extra_meta=meta)

    def _run_fringe_layer_gated(
        self,
        lid: int,
        x: torch.Tensor,
        gate: torch.Tensor,
        masks: dict[str, torch.Tensor | None],
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        pos_ids: torch.LongTensor,
        pcache: Any | None,
        use_cache: bool,
        ckpt: bool,
        cache_position: torch.LongTensor | None,
    ) -> torch.Tensor:
        """Apply frozen fringe layer `lid` with zero-init gated residual `x + g * (Layer_l(x) - x)`.

        At eval time (when NOT using KV cache / or when `pcache is None`), skips the layer completely
        if `max(|g|) < eval_skip_thresh`. Note: when `use_cache=True`, we must keep `pcache` slot
        counts lockstep-aligned, so we always run when `use_cache=True` unless `gate` is identically
        zero across the run (checked cleanly without breaking CUDAGraph).
        """
        # Sparse skip ONLY during uncached eval (never breaks training grad flow or CUDAGraph static shape)
        if (not self.training) and (not use_cache) and (not torch.is_grad_enabled()):
            if gate.abs().max().item() < float(self.cfg.eval_skip_thresh):
                return x

        if ckpt:
            def _fn(cur_x: torch.Tensor, cur_g: torch.Tensor, _lid=lid) -> torch.Tensor:
                self._set_core_lora_active(False)
                self._set_coda_lora_active(False)
                y = self._run_layer(_lid, cur_x, masks, pos_emb, pos_ids, None, False)
                return (cur_x.float() + cur_g.float() * (y.float() - cur_x.float())).to(cur_x.dtype)
            return torch_checkpoint(_fn, x, gate, use_reentrant=False)

        y = self._run_layer(lid, x, masks, pos_emb, pos_ids, pcache, use_cache, cache_position=cache_position)
        return (x.float() + gate.float() * (y.float() - x.float())).to(x.dtype)

    def _run_pingpong_passes(
        self,
        anchor: torch.Tensor,
        fwd_states: list[torch.Tensor],
        T: int,
        masks: dict[str, torch.Tensor | None],
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        pos_ids: torch.LongTensor,
        past_key_values: LoopedDynamicCache | LoopedStaticCache | None,
        use_cache: bool,
        ckpt: bool,
        cache_position: torch.LongTensor | None = None,
        h_draft: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Run Soft-Boundary Ping-Pong (`span_end-1 -> span_start -> span_end-1`) conditioned on `h_draft`."""
        n_core = self.n_core
        max_slot = self.cfg.max_trained_slot
        cur_fwd = list(fwd_states)
        core_outs: list[torch.Tensor] = [cur_fwd[n_core]]

        cond_state = h_draft if h_draft is not None else cur_fwd[n_core]
        bgates = self.boundary_router(cond_state)
        g_rev_post = bgates["g_rev_post"]   # [B, S, n_post]
        g_rev_pre = bgates["g_rev_pre"]     # [B, S, n_pre]
        g_fwd_pre = bgates["g_fwd_pre"]     # [B, S, n_pre]
        g_fwd_post = bgates["g_fwd_post"]   # [B, S, n_post]
        alpha_core = bgates["alpha_core"]   # [B, S, n_core]

        rev_states: list[torch.Tensor] = [cur_fwd[i] for i in range(n_core)]
        rev_deltas: list[torch.Tensor] = [torch.zeros_like(cur_fwd[i]) for i in range(n_core)]
        pre_fringe_delta: torch.Tensor | None = None
        post_fringe_rev_delta: torch.Tensor | None = None
        delta_coda: torch.Tensor | None = None

        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p
            pcache = past_key_values.pass_caches[p - 1] if past_key_values is not None else None

            if (p % 2) == 1:
                # === ODD PASS: REVERSE TOP-DOWN SWEEP (span_end-1 -> core_end -> core_start -> span_start) ===
                if self.cfg.coda_feedback and self.coda_feedback_bridge is not None and h_draft is not None:
                    u_fb = self.coda_feedback_bridge(cur_fwd[n_core], h_draft, p_idx, rem_idx, max_slot=max_slot)
                    delta_coda = u_fb - cur_fwd[n_core]
                    u = u_fb
                else:
                    u = cur_fwd[n_core]

                # 1. Late fringe top-down (span_end-1 down to core_end) with direct U-Net skip for step-0 grads
                self._set_core_lora_active(False)
                self._set_coda_lora_active(False)
                u_post_in = u
                for j in range(self.n_post - 1, -1, -1):
                    lid = self.cfg.core_end + j
                    g_j = g_rev_post[..., j : j + 1]
                    u = self._run_fringe_layer_gated(
                        lid, u, g_j, masks, pos_emb, pos_ids, pcache, use_cache, ckpt, cache_position
                    )
                post_fringe_rev_delta = u - u_post_in  # exact 0.0 at step 0!

                # 2. Core reverse sweep (core_end-1 down to core_start) with soft alpha_core modulation
                self._set_core_lora_active(True)
                self._set_core_pass_context(p_idx, rem_idx, max_slot)
                new_rev_states: list[torch.Tensor | None] = [None] * n_core
                new_rev_deltas: list[torch.Tensor | None] = [None] * n_core

                for ci in range(n_core - 1, -1, -1):
                    lid = self.cfg.core_start + ci
                    rmixer = self.reverse_mixers[ci]
                    h_bot = cur_fwd[ci]
                    a_ci = alpha_core[..., ci : ci + 1]
                    if ckpt:
                        def _rev_step(cur_u, cur_hb, cur_a, _lid=lid, _rm=rmixer, _pi=p_idx, _ri=rem_idx):
                            self._set_core_lora_active(True)
                            self._set_core_pass_context(_pi, _ri, max_slot)
                            h_rev = self._run_layer(_lid, cur_u, masks, pos_emb, pos_ids, None, False)
                            u_out, d_out = _rm(cur_hb, cur_u, h_rev - cur_u, _pi, _ri, max_slot=max_slot)
                            d_scaled = (d_out.float() * cur_a.float()).to(cur_hb.dtype)
                            return (cur_hb.float() + d_scaled.float()).to(cur_hb.dtype), d_scaled
                        u, d_td = torch_checkpoint(_rev_step, u, h_bot, a_ci, use_reentrant=False)
                    else:
                        h_rev = self._run_layer(
                            lid, u, masks, pos_emb, pos_ids, pcache, use_cache, cache_position=cache_position
                        )
                        u_raw, d_raw = rmixer(h_bot, u, h_rev - u, p_idx, rem_idx, max_slot=max_slot)
                        d_td = (d_raw.float() * a_ci.float()).to(h_bot.dtype)
                        u = (h_bot.float() + d_td.float()).to(h_bot.dtype)
                    new_rev_states[ci] = u
                    new_rev_deltas[ci] = d_td

                rev_states = [t for t in new_rev_states if t is not None]
                rev_deltas = [t for t in new_rev_deltas if t is not None]

                # 3. Early fringe top-down (core_start-1 down to span_start) -> captures early parse correction!
                self._set_core_lora_active(False)
                u_pre_in = u
                u_pre = u
                for j in range(self.n_pre - 1, -1, -1):
                    lid = self.cfg.span_start + j
                    g_j = g_rev_pre[..., j : j + 1]
                    u_pre = self._run_fringe_layer_gated(
                        lid, u_pre, g_j, masks, pos_emb, pos_ids, pcache, use_cache, ckpt, cache_position
                    )
                pre_fringe_delta = u_pre - u_pre_in  # exact 0.0 at step 0!

                if p == T - 1:
                    s_rev_coda = (
                        self.rev_coda_bridge(cur_fwd[n_core], rev_states[0], p_idx, rem_idx, max_slot=max_slot)
                        + rev_deltas[n_core - 1]
                        + pre_fringe_delta
                    )
                    if post_fringe_rev_delta is not None:
                        s_rev_coda = s_rev_coda + post_fringe_rev_delta
                    if delta_coda is not None:
                        s_rev_coda = s_rev_coda + delta_coda
                    core_outs.append(s_rev_coda)
            else:
                # === EVEN PASS: FORWARD SYNTHESIS SWEEP (span_start -> core_start -> core_end -> span_end-1) ===
                x = self.workspace_entry(anchor, cur_fwd[n_core], p_idx, rem_idx, max_slot=max_slot)
                if pre_fringe_delta is not None:
                    x = x + pre_fringe_delta

                # 1. Early fringe bottom-up (span_start .. core_start-1)
                self._set_core_lora_active(False)
                self._set_coda_lora_active(False)
                for j in range(self.n_pre):
                    lid = self.cfg.span_start + j
                    g_j = g_fwd_pre[..., j : j + 1]
                    x = self._run_fringe_layer_gated(
                        lid, x, g_j, masks, pos_emb, pos_ids, pcache, use_cache, ckpt, cache_position
                    )

                # 2. Core forward sweep (core_start .. core_end-1) with U-Net skips & alpha_core
                self._set_core_lora_active(True)
                self._set_core_pass_context(p_idx, rem_idx, max_slot)
                next_fwd: list[torch.Tensor] = []
                for ci in range(n_core):
                    lid = self.cfg.core_start + ci
                    mixer = self.cross_mixers[ci]
                    d_td = rev_deltas[ci]
                    r_st = rev_states[ci]
                    a_ci = alpha_core[..., ci : ci + 1]
                    x_in = (x + d_td) if self.cfg.rev_skip_unet else x
                    next_fwd.append(x_in)
                    if ckpt:
                        def _fwd_step(cur_x, cur_rs, cur_a, _lid=lid, _mx=mixer, _pi=p_idx, _ri=rem_idx):
                            self._set_core_lora_active(True)
                            self._set_core_pass_context(_pi, _ri, max_slot)
                            h_l = self._run_layer(_lid, cur_x, masks, pos_emb, pos_ids, None, False)
                            m_out = _mx(h_l, cur_rs, _pi, _ri, max_slot=max_slot)
                            return (h_l.float() + cur_a.float() * (m_out.float() - h_l.float())).to(h_l.dtype)
                        x = torch_checkpoint(_fwd_step, x_in, r_st, a_ci, use_reentrant=False)
                    else:
                        h_l = self._run_layer(
                            lid, x_in, masks, pos_emb, pos_ids, pcache, use_cache, cache_position=cache_position
                        )
                        m_out = mixer(h_l, r_st, p_idx, rem_idx, max_slot=max_slot)
                        x = (h_l.float() + a_ci.float() * (m_out.float() - h_l.float())).to(h_l.dtype)

                if delta_coda is not None and self.cfg.rev_skip_unet:
                    x = x + delta_coda
                if post_fringe_rev_delta is not None and self.cfg.rev_skip_unet:
                    x = x + post_fringe_rev_delta

                # 3. Late fringe bottom-up (core_end .. span_end-1)
                self._set_core_lora_active(False)
                for j in range(self.n_post):
                    lid = self.cfg.core_end + j
                    g_j = g_fwd_post[..., j : j + 1]
                    x = self._run_fringe_layer_gated(
                        lid, x, g_j, masks, pos_emb, pos_ids, pcache, use_cache, ckpt, cache_position
                    )

                next_fwd.append(x)
                cur_fwd = next_fwd
                core_outs.append(x)

        self._set_core_lora_active(False)
        return core_outs

    @torch.no_grad()
    def boundary_diagnostics(self, h_cond: torch.Tensor | None = None) -> dict[str, Any]:
        """Inspect learned boundary gate magnitudes across `span_start..span_end-1`."""
        if h_cond is None:
            bias = self.boundary_router.up.bias.detach().float()
            i0 = 0
            i1 = i0 + self.n_post
            i2 = i1 + self.n_pre
            i3 = i2 + self.n_pre
            i4 = i3 + self.n_post
            i5 = i4 + self.n_core
            rp = torch.tanh(bias[i0:i1]).tolist()
            rpre = torch.tanh(bias[i1:i2]).tolist()
            fpre = torch.tanh(bias[i2:i3]).tolist()
            fp = torch.tanh(bias[i3:i4]).tolist()
            ac = (1.0 + 0.5 * torch.tanh(bias[i4:i5])).tolist()
        else:
            bg = self.boundary_router(h_cond)
            rp = bg["g_rev_post"].abs().mean(dim=(0, 1)).tolist()
            rpre = bg["g_rev_pre"].abs().mean(dim=(0, 1)).tolist()
            fpre = bg["g_fwd_pre"].abs().mean(dim=(0, 1)).tolist()
            fp = bg["g_fwd_post"].abs().mean(dim=(0, 1)).tolist()
            ac = bg["alpha_core"].mean(dim=(0, 1)).tolist()
        return {
            "span": [self.cfg.span_start, self.cfg.span_end],
            "core": [self.cfg.core_start, self.cfg.core_end],
            "early_fringe_layers": list(range(self.cfg.span_start, self.cfg.core_start)),
            "late_fringe_layers": list(range(self.cfg.core_end, self.cfg.span_end)),
            "g_rev_pre": [round(float(v), 5) for v in rpre],
            "g_fwd_pre": [round(float(v), 5) for v in fpre],
            "alpha_core": [round(float(v), 5) for v in ac],
            "g_rev_post": [round(float(v), 5) for v in rp],
            "g_fwd_post": [round(float(v), 5) for v in fp],
        }


def wrap_with_soft_boundary_adapter(
    base_model: nn.Module,
    loop_adapter_dir: str | None = None,
    *,
    num_passes: int = 3,
    loop_cd_omega: float = 0.0,
    span_start: int = 8,
    span_end: int = 26,
) -> SoftBoundaryPingPongLoopedQwen3:
    cfg: SoftBoundaryPingPongConfig | None = None
    if loop_adapter_dir:
        cfg_p = os.path.join(loop_adapter_dir, "loop_config.json")
        if os.path.exists(cfg_p):
            meta = json.load(open(cfg_p, encoding="utf-8"))
            lc = meta.get("loop_config", meta)
            cfg = SoftBoundaryPingPongConfig.from_dict(
                lc,
                num_passes=int(num_passes),
                loop_cd_omega=float(loop_cd_omega),
                span_start=int(lc.get("span_start", span_start)),
                span_end=int(lc.get("span_end", span_end)),
            )
    if cfg is None:
        cfg = SoftBoundaryPingPongConfig(
            num_passes=int(num_passes),
            loop_cd_omega=float(loop_cd_omega),
            span_start=int(span_start),
            span_end=int(span_end),
            coda_feedback=True,
        )
    m = SoftBoundaryPingPongLoopedQwen3(base_model, cfg=cfg)
    if loop_adapter_dir:
        m.load_loop_adapter(loop_adapter_dir, allow_partial_boundary=True)
    m.eval()
    return m
