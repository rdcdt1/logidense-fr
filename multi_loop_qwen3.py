"""Track I-7: Multi-Loop & Cross-Loop Recurrent Transformer Architectures (`multi_loop_qwen3.py`).

Drop-in compatible with `looped_qwen3.py`, `train_looped_rlvr.py`, and `eval_lockbox_v2.py`
without modifying `looped_qwen3.py` (100% safe alongside live GPU runs).

Implements `MultiLoopConfig` + `MultiLoopPingPongQwen3(LoopedQwen3)` supporting two
strictly zero-init, bit-exact-`T=1` multi-loop topologies over frozen `Qwen3ForCausalLM`:

1. `topology = "nested_cross"` (Nested Multi-Scale Cross-Loop, default on 36L Qwen3-4B:
   Outer `[12..23]` + Inner `[15..20]`):
   - Pass 0 (`T=1`, 100% frozen in `main_cache`): Prelude `0..11` -> Outer `12..23` -> Draft Coda `24..35` (`h_draft`).
   - Recurrent `T=3` Multi-Scale Cycle (3 specialized sweeps + Final Coda):
     * Sweep 1 (`R_outer: 23 -> 12`, `pass_caches[0]`): Top-down macro predictive-coding sweep seeded by
       `coda_feedback_bridge(s_outer_0, h_draft)` using `outer_rev_mixers` + `outer_loras`.
     * Sweep 2 (`F_inner: 15 -> 20`, `pass_caches[1]`): Local micro-refinement loop inside the middle
       workspace via zero-init `inner_entry`, `inner_loras`, and `inner_mixers`, yielding `inner_states`
       and zero-init unit-Jacobian `inner_deltas`.
     * Sweep 3 (`F_outer: 12 -> 23`, `pass_caches[2]`): Macro forward synthesis sweep seeded by
       `workspace_entry(anchor, s_outer_0)` reading cross-loop U-Net skips from BOTH `outer_rev_deltas`
       AND (inside `15..20`) zero-init `cross_loop_bridge(x, inner_states)` + `inner_deltas`.
     * Final Coda (`24..35`, `pass_caches[3]` if `coda_feedback` else `main_cache`) with `coda_loras`
       and optional training-free `LoopCD-Hidden(s_0, s_final, omega)`.

2. `topology = "disjoint_dual"` (Disjoint Tandem Dual-Loop, default on 36L Qwen3-4B:
   Early `[8..13]` + Frozen Bridge `[14..17]` + Late `[18..23]`):
   - Zero layer overlap between Early (`8..13`) and Late (`18..23`) loops (`24` extra core layer calls
     at `T=3`, matching single-core `Coda-PP-v1`'s `20`).
   - Pass 0 (`T=1`, 100% frozen in `main_cache`): `0..35`, caching `early_fwd_states` (`8..14`),
     `late_fwd_states` (`18..24`), and `h_draft`.
   - Recurrent `T=3` Tandem + Cross-Loop Cycle:
     * Loop A — Early Ping-Pong: `R_early (13 -> 8)` (`pass_caches[0]`) -> `F_early (8 -> 13)` (`pass_caches[1]`),
       producing `s_early_refined` and `delta_early = s_early_refined - s_early_0` (`== 0` at init).
     * Cross-Loop Bridge (`Early -> Late`): Zero-init `cross_loop_bridge(late_anchor, s_early_refined)`
       fused with unit-Jacobian `delta_early` into Loop B's top-down & forward entry!
     * Loop B — Late Ping-Pong: `R_late (23 -> 18)` (`pass_caches[2]`) seeded by `h_draft` + Early->Late bridge
       -> `F_late (18 -> 23)` (`pass_caches[3]`) with U-Net skips -> Final Coda (`24..35`, `pass_caches[4]`).

Key mathematical guarantees (both topologies):
  - Bit-exact `T=1` parity with unwrapped frozen base (`max_abs_diff == 0.0`, even after training).
  - Zero-init identity at step 0 (`T=3 == T=1`, `KL < 1e-4`, zero catastrophic start).
  - Non-zero step-0 gradients to ALL modules (outer/inner/early/late mixers, `cross_loop_bridge`,
    `coda_feedback_bridge`, `workspace_entry`, `inner_entry`/`early_entry`, `core_loras`, `coda_loras`).
  - Exact `LoopedDynamicCache` + `LoopedStaticCache` + `CUDAGraph` (`B>=1`) compatibility via
    exact upfront `_needed_cache_passes(T)` allocation in `generate()` and `forward()`.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from looped_qwen3 import (
    CrossPassMixer,
    LoopConfig,
    LoopedDynamicCache,
    LoopedQwen3,
    LoopedStaticCache,
    PassGatedLoRALinear,
    WorkspaceEntry,
    _FP32RMSNorm,
    _unwrap_qwen3_causallm,
    rms_match,
)
from pingpong_looped_qwen3 import ReverseStepMixer


@dataclasses.dataclass
class MultiLoopConfig(LoopConfig):
    """Configuration for `MultiLoopPingPongQwen3` (`nested_cross` and `disjoint_dual`)."""

    topology: str = "nested_cross"  # "nested_cross" | "disjoint_dual"

    # Base LoopConfig defaults tuned for Qwen3-4B (~13.2-13.4M param parity with Coda-PP-v1 13.26M)
    core_start: int = 12
    core_end: int = 24
    num_passes: int = 3
    max_passes: int = 5
    t_max: int = 5
    entry_rank: int = 24
    mixer_rank: int = 12
    rev_mixer_rank: int = 12
    lora_rank: int = 8
    coda_lora_rank: int = 16
    coda_lora_layers: int = 6
    coda_feedback: bool = True
    coda_fb_rank: int = 24
    rev_skip_unet: bool = True

    # Nested Cross-Loop (`topology == "nested_cross"`): Outer [12..23] + Inner [15..20]
    outer_start: int = 12
    outer_end: int = 24
    inner_start: int = 15
    inner_end: int = 21
    inner_lora_rank: int = 8
    inner_mixer_rank: int = 12
    inner_entry_rank: int = 24

    # Disjoint Tandem Dual-Loop (`topology == "disjoint_dual"`): Early [8..13] + Late [18..23]
    early_start: int = 8
    early_end: int = 14
    late_start: int = 18
    late_end: int = 24
    early_lora_rank: int = 12
    late_lora_rank: int = 12
    early_mixer_rank: int = 16
    early_rev_mixer_rank: int = 16
    late_mixer_rank: int = 16
    late_rev_mixer_rank: int = 16
    early_entry_rank: int = 24

    # Cross-loop bridge (shared name across both topologies)
    cross_bridge_rank: int = 24

    def __post_init__(self) -> None:
        if self.topology not in ("nested_cross", "disjoint_dual"):
            raise ValueError(f"Unknown topology={self.topology!r}; expected 'nested_cross' or 'disjoint_dual'")
        if self.topology == "nested_cross":
            if not (0 < self.outer_start <= self.inner_start < self.inner_end <= self.outer_end):
                raise ValueError(
                    f"nested_cross requires 0 < outer_start <= inner_start < inner_end <= outer_end, "
                    f"got outer=[{self.outer_start}, {self.outer_end}), inner=[{self.inner_start}, {self.inner_end})"
                )
            self.core_start = int(self.outer_start)
            self.core_end = int(self.outer_end)
        else:
            if not (0 < self.early_start < self.early_end <= self.late_start < self.late_end):
                raise ValueError(
                    f"disjoint_dual requires 0 < early_start < early_end <= late_start < late_end, "
                    f"got early=[{self.early_start}, {self.early_end}), late=[{self.late_start}, {self.late_end})"
                )
            self.core_start = int(self.early_start)
            self.core_end = int(self.late_end)

        super().__post_init__()

        for rname in (
            "rev_mixer_rank",
            "coda_fb_rank",
            "cross_bridge_rank",
            "inner_mixer_rank",
            "inner_entry_rank",
            "early_mixer_rank",
            "early_rev_mixer_rank",
            "late_mixer_rank",
            "late_rev_mixer_rank",
            "early_entry_rank",
        ):
            if int(getattr(self, rname)) < 1:
                raise ValueError(f"{rname} must be >= 1, got {getattr(self, rname)}")


class CrossLoopBridge(nn.Module):
    """Zero-init FP32 low-rank gated residual bridge fusing representations across two loops.

    Computes:
        delta = g_state(p, r) * (rms_match(norm_s(source), target) - target)
              + g_mix(p, r)   * B(A([norm_t(target), norm_s(source)]))
        out   = target + delta

    Mathematical guarantees:
      - At init (`g_state = g_mix = 0`): `out == target` bit-exactly (zero perturbation).
      - On step 0 backward: `g_mix_base` ALWAYS receives non-zero gradient (even if `source == target`),
        and `g_state_base` receives full-rank non-zero gradient whenever `source != target`.
    """

    def __init__(self, hidden: int, rank: int, max_extra_passes: int = 0) -> None:
        super().__init__()
        self.norm_t = _FP32RMSNorm(hidden)
        self.norm_s = _FP32RMSNorm(hidden)
        eff_rank = min(rank, hidden)
        self.bridge_a = nn.Parameter(
            torch.randn(eff_rank, hidden * 2, dtype=torch.float32) * (1.0 / math.sqrt(hidden * 2))
        )
        self.bridge_b = nn.Parameter(torch.randn(hidden, eff_rank, dtype=torch.float32) * 1e-3)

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
        target: torch.Tensor,
        source: torch.Tensor,
        p_idx: int | None = None,
        rem_idx: int | None = None,
        max_slot: int | None = None,
    ) -> torch.Tensor:
        tf = target.float()
        sf = source.float()
        nt = self.norm_t(tf)
        ns = self.norm_s(sf)
        s_hat = rms_match(ns, tf)

        cat = torch.cat([nt, ns], dim=-1)
        lr_delta = F.linear(F.linear(cat, self.bridge_a), self.bridge_b)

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

        out = tf + gs * (s_hat - tf) + gm * lr_delta
        return out.to(target.dtype)


def _default_multiloop_config_for_layers(num_layers: int, topology: str = "nested_cross") -> MultiLoopConfig:
    """Build sensible default `MultiLoopConfig` for 36-layer Qwen3-4B or smaller test models."""
    if num_layers >= 36:
        if topology == "nested_cross":
            return MultiLoopConfig(
                topology="nested_cross",
                outer_start=12, outer_end=24,
                inner_start=15, inner_end=21,
                coda_lora_layers=min(6, num_layers - 24),
            )
        return MultiLoopConfig(
            topology="disjoint_dual",
            early_start=8, early_end=14,
            late_start=18, late_end=24,
            coda_lora_layers=min(6, num_layers - 24),
        )

    # Proportional defaults for smaller models (e.g. 8-layer CPU test models)
    if topology == "nested_cross":
        o0 = max(1, num_layers // 4)
        o1 = min(num_layers - 1, max(o0 + 2, (num_layers * 3) // 4))
        i0 = o0 + max(0, (o1 - o0) // 4)
        i1 = min(o1, max(i0 + 1, o1 - max(0, (o1 - o0) // 4)))
        return MultiLoopConfig(
            topology="nested_cross",
            outer_start=o0, outer_end=o1,
            inner_start=i0, inner_end=i1,
            coda_lora_layers=min(2, num_layers - o1),
        )
    e0 = max(1, num_layers // 8)
    e1 = max(e0 + 1, (num_layers * 3) // 8)
    l0 = max(e1, num_layers // 2)
    l1 = min(num_layers - 1, max(l0 + 1, (num_layers * 3) // 4))
    return MultiLoopConfig(
        topology="disjoint_dual",
        early_start=e0, early_end=e1,
        late_start=l0, late_end=l1,
        coda_lora_layers=min(2, num_layers - l1),
    )


class MultiLoopPingPongQwen3(LoopedQwen3):
    """Multi-Loop & Cross-Loop Recurrent Wrapper (`nested_cross` | `disjoint_dual`) over frozen Qwen3."""

    def __init__(self, base_causallm: nn.Module, cfg: MultiLoopConfig | None = None) -> None:
        # Initialize nn.Module directly so we never wrap unwanted transition layers in `disjoint_dual`.
        nn.Module.__init__(self)
        self.base_root = base_causallm
        self.causallm = _unwrap_qwen3_causallm(base_causallm)
        self.qwen_model = self.causallm.model
        self.config = self.causallm.config
        self.num_layers = int(self.config.num_hidden_layers)
        self.hidden_size = int(self.config.hidden_size)

        if cfg is None:
            cfg = _default_multiloop_config_for_layers(self.num_layers, topology="nested_cross")
        elif not isinstance(cfg, MultiLoopConfig):
            cfg = MultiLoopConfig.from_dict(cfg.to_dict())

        if cfg.core_end >= self.num_layers:
            raise ValueError(f"core_end={cfg.core_end} must be < num_layers={self.num_layers}")
        self.cfg: MultiLoopConfig = cfg

        # Freeze 100% of underlying model parameters (including any frozen PEFT adapter)
        for p in self.base_root.parameters():
            p.requires_grad = False

        dev = next(self.causallm.parameters()).device
        max_ep = cfg.max_extra_passes if cfg.per_pass_conditioning else 0
        attn_targets = ("q_proj", "k_proj", "v_proj", "o_proj") if cfg.lora_targets == "routing_and_out" else ("o_proj",)
        mlp_targets = ("up_proj", "down_proj") if cfg.lora_targets == "routing_and_out" else ("down_proj",)

        def _wrap_span_loras(start_lid: int, end_lid: int, rank: int) -> list[PassGatedLoRALinear]:
            loras: list[PassGatedLoRALinear] = []
            if rank <= 0:
                return loras
            for lid in range(start_lid, end_lid):
                layer = self.qwen_model.layers[lid]
                for nm in attn_targets:
                    wrapped = PassGatedLoRALinear(
                        getattr(layer.self_attn, nm), rank, cfg.lora_alpha, max_ep
                    ).to(dev)
                    setattr(layer.self_attn, nm, wrapped)
                    loras.append(wrapped)
                for nm in mlp_targets:
                    wrapped = PassGatedLoRALinear(
                        getattr(layer.mlp, nm), rank, cfg.lora_alpha, max_ep
                    ).to(dev)
                    setattr(layer.mlp, nm, wrapped)
                    loras.append(wrapped)
            return loras

        # Shared primary workspace entry (also probed for `.device` by train_looped_rlvr.py / eval_lockbox_v2.py)
        self.workspace_entry = WorkspaceEntry(self.hidden_size, cfg.entry_rank, max_ep).to(dev)
        self.cross_loop_bridge = CrossLoopBridge(self.hidden_size, cfg.cross_bridge_rank, max_ep).to(dev)
        self.coda_feedback_bridge: WorkspaceEntry | None = (
            WorkspaceEntry(self.hidden_size, cfg.coda_fb_rank, max_ep).to(dev) if cfg.coda_feedback else None
        )

        # Initialize topology-specific modules
        self.outer_rev_mixers: nn.ModuleList | None = None
        self.outer_fwd_mixers: nn.ModuleList | None = None
        self.inner_mixers: nn.ModuleList | None = None
        self.inner_entry: WorkspaceEntry | None = None
        self.rev_coda_bridge: WorkspaceEntry | None = None
        self.outer_loras: list[PassGatedLoRALinear] = []
        self.inner_loras: list[PassGatedLoRALinear] = []

        self.early_entry: WorkspaceEntry | None = None
        self.early_rev_mixers: nn.ModuleList | None = None
        self.early_fwd_mixers: nn.ModuleList | None = None
        self.late_rev_mixers: nn.ModuleList | None = None
        self.late_fwd_mixers: nn.ModuleList | None = None
        self.early_loras: list[PassGatedLoRALinear] = []
        self.late_loras: list[PassGatedLoRALinear] = []

        if cfg.topology == "nested_cross":
            n_outer = cfg.outer_end - cfg.outer_start
            n_inner = cfg.inner_end - cfg.inner_start

            self.outer_rev_mixers = nn.ModuleList(
                [ReverseStepMixer(self.hidden_size, cfg.rev_mixer_rank, max_ep).to(dev) for _ in range(n_outer)]
            )
            self.outer_fwd_mixers = nn.ModuleList(
                [CrossPassMixer(self.hidden_size, cfg.mixer_rank, max_ep).to(dev) for _ in range(n_outer)]
            )
            # Keep `cross_mixers` alias pointing to `outer_fwd_mixers` for compatibility
            self.cross_mixers = self.outer_fwd_mixers

            self.inner_entry = WorkspaceEntry(self.hidden_size, cfg.inner_entry_rank, max_ep).to(dev)
            self.inner_mixers = nn.ModuleList(
                [CrossPassMixer(self.hidden_size, cfg.inner_mixer_rank, max_ep).to(dev) for _ in range(n_inner)]
            )
            self.rev_coda_bridge = WorkspaceEntry(self.hidden_size, cfg.rev_mixer_rank, max_ep).to(dev)

            # Wrap outer span first, then stack dedicated inner LoRAs cleanly on shared inner layers!
            # When both are inactive (T=1), calls fall straight through to the frozen base linear bit-exactly.
            self.outer_loras = _wrap_span_loras(cfg.outer_start, cfg.outer_end, cfg.lora_rank)
            self.inner_loras = _wrap_span_loras(cfg.inner_start, cfg.inner_end, cfg.inner_lora_rank)
            self.core_loras: list[PassGatedLoRALinear] = list(self.outer_loras) + list(self.inner_loras)
        else:
            n_early = cfg.early_end - cfg.early_start
            n_late = cfg.late_end - cfg.late_start

            self.early_entry = WorkspaceEntry(self.hidden_size, cfg.early_entry_rank, max_ep).to(dev)
            self.early_rev_mixers = nn.ModuleList(
                [ReverseStepMixer(self.hidden_size, cfg.early_rev_mixer_rank, max_ep).to(dev) for _ in range(n_early)]
            )
            self.early_fwd_mixers = nn.ModuleList(
                [CrossPassMixer(self.hidden_size, cfg.early_mixer_rank, max_ep).to(dev) for _ in range(n_early)]
            )
            self.late_rev_mixers = nn.ModuleList(
                [ReverseStepMixer(self.hidden_size, cfg.late_rev_mixer_rank, max_ep).to(dev) for _ in range(n_late)]
            )
            self.late_fwd_mixers = nn.ModuleList(
                [CrossPassMixer(self.hidden_size, cfg.late_mixer_rank, max_ep).to(dev) for _ in range(n_late)]
            )
            self.cross_mixers = self.late_fwd_mixers

            self.early_loras = _wrap_span_loras(cfg.early_start, cfg.early_end, cfg.early_lora_rank)
            self.late_loras = _wrap_span_loras(cfg.late_start, cfg.late_end, cfg.late_lora_rank)
            self.core_loras = list(self.early_loras) + list(self.late_loras)

        # Coda tail LoRAs (active ONLY when T > 1!)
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

        self._deactivate_all_loras()

    # ------------------------------------------------------------------
    # LoRA activation & pass-context helpers
    # ------------------------------------------------------------------
    def _set_lora_group_active(self, group: list[PassGatedLoRALinear], active: bool) -> None:
        for m in group:
            m.set_active(active)

    def _set_lora_group_context(
        self,
        group: list[PassGatedLoRALinear],
        p_idx: int | None,
        rem_idx: int | None,
        max_slot: int | None,
    ) -> None:
        for m in group:
            m.set_pass_context(p_idx, rem_idx, max_slot)

    def _deactivate_all_loras(self) -> None:
        self._set_core_lora_active(False)
        self._set_coda_lora_active(False)

    # ------------------------------------------------------------------
    # Parameter listing, counting, optimizer grouping, diagnostics
    # ------------------------------------------------------------------
    def loop_named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        """Return ONLY the trainable multi-loop adapter parameters (zero frozen base params, zero duplicates)."""
        out: list[tuple[str, nn.Parameter]] = []
        seen: set[int] = set()

        def _add_mod(prefix: str, mod: nn.Module | None) -> None:
            if mod is None:
                return
            for n, p in mod.named_parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    out.append((f"{prefix}.{n}", p))

        def _add_loras(prefix: str, loras: list[PassGatedLoRALinear]) -> None:
            for i, m in enumerate(loras):
                for n, p in m.named_parameters():
                    if (not n.startswith("base.")) and p.requires_grad and id(p) not in seen:
                        seen.add(id(p))
                        out.append((f"{prefix}.{i}.{n}", p))

        _add_mod("workspace_entry", self.workspace_entry)
        _add_mod("cross_loop_bridge", self.cross_loop_bridge)
        _add_mod("coda_feedback_bridge", self.coda_feedback_bridge)

        if self.cfg.topology == "nested_cross":
            _add_mod("inner_entry", self.inner_entry)
            _add_mod("rev_coda_bridge", self.rev_coda_bridge)
            _add_mod("outer_rev_mixers", self.outer_rev_mixers)
            _add_mod("outer_fwd_mixers", self.outer_fwd_mixers)
            _add_mod("inner_mixers", self.inner_mixers)
            _add_loras("outer_loras", self.outer_loras)
            _add_loras("inner_loras", self.inner_loras)
        else:
            _add_mod("early_entry", self.early_entry)
            _add_mod("early_rev_mixers", self.early_rev_mixers)
            _add_mod("early_fwd_mixers", self.early_fwd_mixers)
            _add_mod("late_rev_mixers", self.late_rev_mixers)
            _add_mod("late_fwd_mixers", self.late_fwd_mixers)
            _add_loras("early_loras", self.early_loras)
            _add_loras("late_loras", self.late_loras)

        _add_loras("coda_loras", self.coda_loras)
        return out

    def count_loop_params(self) -> dict[str, int]:
        named = self.loop_named_parameters()
        tot = sum(p.numel() for _, p in named)
        d: dict[str, int] = {
            "workspace_entry": sum(p.numel() for n, p in named if n.startswith("workspace_entry.")),
            "cross_loop_bridge": sum(p.numel() for n, p in named if n.startswith("cross_loop_bridge.")),
        }
        if self.coda_feedback_bridge is not None:
            d["coda_feedback_bridge"] = sum(p.numel() for n, p in named if n.startswith("coda_feedback_bridge."))

        if self.cfg.topology == "nested_cross":
            d["inner_entry"] = sum(p.numel() for n, p in named if n.startswith("inner_entry."))
            d["rev_coda_bridge"] = sum(p.numel() for n, p in named if n.startswith("rev_coda_bridge."))
            d["outer_rev_mixers"] = sum(p.numel() for n, p in named if n.startswith("outer_rev_mixers."))
            d["outer_fwd_mixers"] = sum(p.numel() for n, p in named if n.startswith("outer_fwd_mixers."))
            d["inner_mixers"] = sum(p.numel() for n, p in named if n.startswith("inner_mixers."))
            d["outer_loras"] = sum(p.numel() for n, p in named if n.startswith("outer_loras."))
            d["inner_loras"] = sum(p.numel() for n, p in named if n.startswith("inner_loras."))
            d["core_loras"] = d["outer_loras"] + d["inner_loras"]
        else:
            d["early_entry"] = sum(p.numel() for n, p in named if n.startswith("early_entry."))
            d["early_rev_mixers"] = sum(p.numel() for n, p in named if n.startswith("early_rev_mixers."))
            d["early_fwd_mixers"] = sum(p.numel() for n, p in named if n.startswith("early_fwd_mixers."))
            d["late_rev_mixers"] = sum(p.numel() for n, p in named if n.startswith("late_rev_mixers."))
            d["late_fwd_mixers"] = sum(p.numel() for n, p in named if n.startswith("late_fwd_mixers."))
            d["early_loras"] = sum(p.numel() for n, p in named if n.startswith("early_loras."))
            d["late_loras"] = sum(p.numel() for n, p in named if n.startswith("late_loras."))
            d["core_loras"] = d["early_loras"] + d["late_loras"]

        d["coda_loras"] = sum(p.numel() for n, p in named if n.startswith("coda_loras."))
        d["total"] = tot
        return d

    def build_optimizer_param_groups(
        self,
        lr_gates: float = 3e-4,
        lr_lora: float = 1e-4,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        decay_lora, nodecay_lora, decay_gate, nodecay_gate = [], [], [], []
        gate_prefixes = (
            "workspace_entry.",
            "inner_entry.",
            "early_entry.",
            "cross_loop_bridge.",
            "coda_feedback_bridge.",
            "rev_coda_bridge.",
            "outer_rev_mixers.",
            "outer_fwd_mixers.",
            "inner_mixers.",
            "early_rev_mixers.",
            "early_fwd_mixers.",
            "late_rev_mixers.",
            "late_fwd_mixers.",
        )
        no_wd_keys = (
            "norm", "g_state", "g_mix", "g_td", "g_sym",
            "gamma", "delta_kappa", "dkappa", "pass_delta", "rem_delta",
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

    @torch.no_grad()
    def multi_loop_diagnostics(self) -> dict[str, Any]:
        """Inspect learned gate magnitudes across loops, cross-loop bridge, and coda feedback."""
        out: dict[str, Any] = {
            "topology": self.cfg.topology,
            "coda_feedback": bool(self.cfg.coda_feedback),
            "cross_bridge_g_state_abs": float(self.cross_loop_bridge.g_state_base.detach().float().abs().mean().item()),
            "cross_bridge_g_mix_abs": float(self.cross_loop_bridge.g_mix_base.detach().float().abs().mean().item()),
        }
        if self.coda_feedback_bridge is not None:
            out["coda_fb_g_state_abs"] = float(self.coda_feedback_bridge.g_state_base.detach().float().abs().mean().item())
            out["coda_fb_g_mix_abs"] = float(self.coda_feedback_bridge.g_mix_base.detach().float().abs().mean().item())
        if self.cfg.topology == "nested_cross":
            assert self.outer_rev_mixers is not None and self.inner_mixers is not None
            out["outer_span"] = [self.cfg.outer_start, self.cfg.outer_end]
            out["inner_span"] = [self.cfg.inner_start, self.cfg.inner_end]
            out["outer_rev_g_sym_abs"] = float(
                sum(m.g_sym_base.detach().float().abs().mean().item() for m in self.outer_rev_mixers) / len(self.outer_rev_mixers)
            )
            out["inner_mixer_gamma_abs"] = float(
                sum(m.gamma.detach().float().abs().mean().item() for m in self.inner_mixers) / len(self.inner_mixers)
            )
        else:
            assert self.early_rev_mixers is not None and self.late_rev_mixers is not None
            out["early_span"] = [self.cfg.early_start, self.cfg.early_end]
            out["late_span"] = [self.cfg.late_start, self.cfg.late_end]
            out["early_rev_g_sym_abs"] = float(
                sum(m.g_sym_base.detach().float().abs().mean().item() for m in self.early_rev_mixers) / len(self.early_rev_mixers)
            )
            out["late_rev_g_sym_abs"] = float(
                sum(m.g_sym_base.detach().float().abs().mean().item() for m in self.late_rev_mixers) / len(self.late_rev_mixers)
            )
        return out

    # ------------------------------------------------------------------
    # Exact KV-cache slot calculation (main_cache + pass_caches)
    # ------------------------------------------------------------------
    def _num_extra_sweeps(self, T: int) -> int:
        if T <= 1:
            return 0
        if self.cfg.topology == "nested_cross":
            # T=2 -> 1 (R_outer); T=3 -> 3 (R_outer, F_inner, F_outer);
            # T=4 -> 4 (+ R_outer); T=5 -> 6 (+ R_outer, F_inner, F_outer)
            n_full = (T - 1) // 2
            rem = (T - 1) % 2
            return 3 * n_full + rem
        # disjoint_dual:
        # T=2 -> 2 (R_late, F_late); T=3 -> 4 (R_early, F_early, R_late, F_late);
        # T>=3 -> 4 * (T - 2)
        if T == 2:
            return 2
        return 4 * (T - 2)

    def _needed_cache_passes(self, T: int) -> int:
        """Total `num_passes` to pass to `LoopedDynamicCache` / `LoopedStaticCache` (`1 + len(pass_caches)`)."""
        if T <= 1:
            return 1
        n_sweeps = self._num_extra_sweeps(T)
        coda_extra = 1 if self.cfg.coda_feedback else 0
        return 1 + n_sweeps + coda_extra

    # ------------------------------------------------------------------
    # Frozen Stem Computation (`compute_stem` + `forward_frozen_stem` alias)
    # ------------------------------------------------------------------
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
        """Run frozen Pass-0 (`0..num_layers-1`) OUTSIDE autograd for VRAM-lean RLVR updates."""
        self._deactivate_all_loras()

        embeds = self.qwen_model.embed_tokens(input_ids)
        causal_mask_mapping, position_embeddings, position_ids = self._prepare_masks_and_pos(
            embeds, attention_mask, position_ids, past_cache=None
        )

        h = embeds
        stem: dict[str, Any] = {
            "topology": self.cfg.topology,
            "causal_mask_mapping": causal_mask_mapping,
            "position_embeddings": position_embeddings,
            "position_ids": position_ids,
        }

        if self.cfg.topology == "nested_cross":
            for lid in range(0, self.cfg.outer_start):
                h = self._run_layer(lid, h, causal_mask_mapping, position_embeddings, position_ids, None, False)
            anchor = h.detach()
            fwd_states: list[torch.Tensor] = [anchor]
            for lid in range(self.cfg.outer_start, self.cfg.outer_end):
                h = self._run_layer(lid, h, causal_mask_mapping, position_embeddings, position_ids, None, False)
                fwd_states.append(h.detach())
            s0 = fwd_states[-1]
            stem["anchor"] = anchor
            stem["s0"] = s0
            stem["fwd_states"] = fwd_states
        else:
            for lid in range(0, self.cfg.early_start):
                h = self._run_layer(lid, h, causal_mask_mapping, position_embeddings, position_ids, None, False)
            early_anchor = h.detach()
            early_fwd_states: list[torch.Tensor] = [early_anchor]
            for lid in range(self.cfg.early_start, self.cfg.early_end):
                h = self._run_layer(lid, h, causal_mask_mapping, position_embeddings, position_ids, None, False)
                early_fwd_states.append(h.detach())
            for lid in range(self.cfg.early_end, self.cfg.late_start):
                h = self._run_layer(lid, h, causal_mask_mapping, position_embeddings, position_ids, None, False)
            late_anchor = h.detach()
            late_fwd_states: list[torch.Tensor] = [late_anchor]
            for lid in range(self.cfg.late_start, self.cfg.late_end):
                h = self._run_layer(lid, h, causal_mask_mapping, position_embeddings, position_ids, None, False)
                late_fwd_states.append(h.detach())
            s0 = late_fwd_states[-1]
            stem["anchor"] = late_anchor
            stem["early_anchor"] = early_anchor
            stem["late_anchor"] = late_anchor
            stem["s0"] = s0
            stem["early_fwd_states"] = early_fwd_states
            stem["late_fwd_states"] = late_fwd_states

        ref_logits = None
        ref_hidden = None
        h_draft = None
        if self.cfg.coda_feedback or return_ref_logits or return_ref_hidden:
            hc = s0
            for lid in range(self.cfg.core_end, self.num_layers):
                hc = self._run_layer(lid, hc, causal_mask_mapping, position_embeddings, position_ids, None, False)
            full_normed = self.qwen_model.norm(hc).detach()
            if self.cfg.coda_feedback:
                h_draft = full_normed
            sliced_normed = full_normed[:, logit_slice, :] if logit_slice is not None else full_normed
            if return_ref_hidden:
                ref_hidden = sliced_normed
            if return_ref_logits:
                ref_logits = self.causallm.lm_head(sliced_normed).detach()

        stem["h_draft"] = h_draft
        stem["ref_logits"] = ref_logits
        stem["ref_hidden"] = ref_hidden
        return stem

    # Alias matching Track I-7 interface spec while keeping 100% `train_looped_rlvr.py` compatibility
    forward_frozen_stem = compute_stem

    # ------------------------------------------------------------------
    # Topology 1 Execution: Nested Cross-Loop (Outer + Inner)
    # ------------------------------------------------------------------
    def _run_nested_cross_passes(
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
        assert self.outer_rev_mixers is not None
        assert self.outer_fwd_mixers is not None
        assert self.inner_mixers is not None
        assert self.inner_entry is not None
        assert self.rev_coda_bridge is not None

        n_outer = self.cfg.outer_end - self.cfg.outer_start
        n_inner = self.cfg.inner_end - self.cfg.inner_start
        inner_offset = self.cfg.inner_start - self.cfg.outer_start
        max_slot = self.cfg.max_trained_slot

        cur_fwd = list(fwd_states)
        core_outs: list[torch.Tensor] = [cur_fwd[n_outer]]

        n_full_cycles = (T - 1) // 2
        has_tail_rev = ((T - 1) % 2) == 1
        total_sweeps = 3 * n_full_cycles + (1 if has_tail_rev else 0)
        sweep_slot = 0

        for cyc in range(n_full_cycles + (1 if has_tail_rev else 0)):
            is_tail_only = (cyc == n_full_cycles)

            # ---- Sweep 1: R_outer (outer_end-1 -> outer_start) ----
            p_r = sweep_slot
            rem_r = max(0, total_sweeps - 1 - sweep_slot)
            pcache_r = past_key_values.pass_caches[sweep_slot] if past_key_values is not None else None
            sweep_slot += 1

            self._set_lora_group_active(self.inner_loras, False)
            self._set_lora_group_active(self.outer_loras, True)
            self._set_lora_group_context(self.outer_loras, p_r, rem_r, max_slot)

            delta_coda: torch.Tensor | None = None
            if self.cfg.coda_feedback and self.coda_feedback_bridge is not None and h_draft is not None:
                u_fb = self.coda_feedback_bridge(cur_fwd[n_outer], h_draft, p_r, rem_r, max_slot=max_slot)
                delta_coda = u_fb - cur_fwd[n_outer]
                u = u_fb
            else:
                u = cur_fwd[n_outer]

            outer_rev_states: list[torch.Tensor | None] = [None] * n_outer
            outer_rev_deltas: list[torch.Tensor | None] = [None] * n_outer

            for ci in range(n_outer - 1, -1, -1):
                lid = self.cfg.outer_start + ci
                rmixer = self.outer_rev_mixers[ci]
                h_bot = cur_fwd[ci]
                if ckpt:
                    def _rev_outer_step(cur_u, cur_hb, _lid=lid, _rm=rmixer, _pi=p_r, _ri=rem_r):
                        self._set_lora_group_active(self.inner_loras, False)
                        self._set_lora_group_active(self.outer_loras, True)
                        self._set_lora_group_context(self.outer_loras, _pi, _ri, max_slot)
                        h_rev = self._run_layer(_lid, cur_u, masks, pos_emb, pos_ids, None, False)
                        return _rm(cur_hb, cur_u, h_rev - cur_u, _pi, _ri, max_slot=max_slot)
                    u, d_td = torch_checkpoint(_rev_outer_step, u, h_bot, use_reentrant=False)
                else:
                    h_rev = self._run_layer(
                        lid, u, masks, pos_emb, pos_ids, pcache_r, use_cache, cache_position=cache_position
                    )
                    u, d_td = rmixer(h_bot, u, h_rev - u, p_r, rem_r, max_slot=max_slot)
                outer_rev_states[ci] = u
                outer_rev_deltas[ci] = d_td

            rev_states = [t for t in outer_rev_states if t is not None]
            rev_deltas = [t for t in outer_rev_deltas if t is not None]

            if is_tail_only:
                # Even T (e.g., T=2 auxiliary depth): project cleanly to Coda space
                s_rev_coda = (
                    self.rev_coda_bridge(cur_fwd[n_outer], rev_states[0], p_r, rem_r, max_slot=max_slot)
                    + rev_deltas[n_outer - 1]
                )
                if delta_coda is not None:
                    s_rev_coda = s_rev_coda + delta_coda
                core_outs.append(s_rev_coda)
                break

            # ---- Sweep 2: F_inner (inner_start -> inner_end-1) ----
            p_in = sweep_slot
            rem_in = max(0, total_sweeps - 1 - sweep_slot)
            pcache_in = past_key_values.pass_caches[sweep_slot] if past_key_values is not None else None
            sweep_slot += 1

            self._set_lora_group_active(self.outer_loras, False)
            self._set_lora_group_active(self.inner_loras, True)
            self._set_lora_group_context(self.inner_loras, p_in, rem_in, max_slot)

            # Entry fuses Pass-0 inner anchor, Pass-0 inner top, and R_outer top-down correction at inner_start.
            # At step 0: d_rev_entry == 0 and inner_entry gates == 0 -> x_in == cur_fwd[inner_offset] bit-exactly!
            anchor_inner = cur_fwd[inner_offset]
            s_inner_top = cur_fwd[inner_offset + n_inner]
            d_rev_entry = rev_deltas[inner_offset]
            x_in = self.inner_entry(
                anchor_inner, s_inner_top + d_rev_entry, p_in, rem_in, max_slot=max_slot
            ) + d_rev_entry

            inner_states: list[torch.Tensor] = []
            inner_deltas: list[torch.Tensor] = []

            for ii in range(n_inner):
                ci = inner_offset + ii
                lid = self.cfg.inner_start + ii
                imixer = self.inner_mixers[ii]
                r_st = rev_states[ci]
                x_in_l = (x_in + rev_deltas[ci]) if (ii > 0 and self.cfg.rev_skip_unet) else x_in
                if ckpt:
                    def _fwd_inner_step(cur_x, cur_rs, _lid=lid, _mx=imixer, _pi=p_in, _ri=rem_in):
                        self._set_lora_group_active(self.outer_loras, False)
                        self._set_lora_group_active(self.inner_loras, True)
                        self._set_lora_group_context(self.inner_loras, _pi, _ri, max_slot)
                        h_l = self._run_layer(_lid, cur_x, masks, pos_emb, pos_ids, None, False)
                        return _mx(h_l, cur_rs, _pi, _ri, max_slot=max_slot)
                    x_in = torch_checkpoint(_fwd_inner_step, x_in_l, r_st, use_reentrant=False)
                else:
                    h_l = self._run_layer(
                        lid, x_in_l, masks, pos_emb, pos_ids, pcache_in, use_cache, cache_position=cache_position
                    )
                    x_in = imixer(h_l, r_st, p_in, rem_in, max_slot=max_slot)
                inner_states.append(x_in)
                # Zero-init unit-Jacobian skip: == 0.0 bit-exactly at step 0, unit grad into inner loop!
                inner_deltas.append(x_in - cur_fwd[ci + 1])

            # ---- Sweep 3: F_outer (outer_start -> outer_end-1) with R_outer + F_inner Cross-Loop Bridges ----
            p_f = sweep_slot
            rem_f = max(0, total_sweeps - 1 - sweep_slot)
            pcache_f = past_key_values.pass_caches[sweep_slot] if past_key_values is not None else None
            sweep_slot += 1

            self._set_lora_group_active(self.inner_loras, False)
            self._set_lora_group_active(self.outer_loras, True)
            self._set_lora_group_context(self.outer_loras, p_f, rem_f, max_slot)

            x = self.workspace_entry(anchor, cur_fwd[n_outer], p_f, rem_f, max_slot=max_slot)
            next_fwd: list[torch.Tensor] = []

            for ci in range(n_outer):
                lid = self.cfg.outer_start + ci
                omixer = self.outer_fwd_mixers[ci]
                d_td = rev_deltas[ci]
                r_st = rev_states[ci]
                x_l_in = (x + d_td) if self.cfg.rev_skip_unet else x
                next_fwd.append(x_l_in)

                if ckpt:
                    def _fwd_outer_step(cur_x, cur_rs, _lid=lid, _mx=omixer, _pi=p_f, _ri=rem_f):
                        self._set_lora_group_active(self.inner_loras, False)
                        self._set_lora_group_active(self.outer_loras, True)
                        self._set_lora_group_context(self.outer_loras, _pi, _ri, max_slot)
                        h_l = self._run_layer(_lid, cur_x, masks, pos_emb, pos_ids, None, False)
                        return _mx(h_l, cur_rs, _pi, _ri, max_slot=max_slot)
                    x = torch_checkpoint(_fwd_outer_step, x_l_in, r_st, use_reentrant=False)
                else:
                    h_l = self._run_layer(
                        lid, x_l_in, masks, pos_emb, pos_ids, pcache_f, use_cache, cache_position=cache_position
                    )
                    x = omixer(h_l, r_st, p_f, rem_f, max_slot=max_slot)

                # Inside inner span [inner_start, inner_end): fuse refined micro-workspace via cross_loop_bridge!
                if self.cfg.inner_start <= lid < self.cfg.inner_end:
                    ii = lid - self.cfg.inner_start
                    x = self.cross_loop_bridge(x, inner_states[ii], p_f, rem_f, max_slot=max_slot) + inner_deltas[ii]

            if delta_coda is not None and self.cfg.rev_skip_unet:
                x = x + delta_coda
            next_fwd.append(x)
            cur_fwd = next_fwd
            core_outs.append(x)

        self._deactivate_all_loras()
        return core_outs

    # ------------------------------------------------------------------
    # Topology 2 Execution: Disjoint Tandem Dual-Loop (Early + Late)
    # ------------------------------------------------------------------
    def _run_disjoint_dual_passes(
        self,
        early_anchor: torch.Tensor,
        early_fwd_states: list[torch.Tensor],
        late_anchor: torch.Tensor,
        late_fwd_states: list[torch.Tensor],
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
        assert self.early_entry is not None
        assert self.early_rev_mixers is not None
        assert self.early_fwd_mixers is not None
        assert self.late_rev_mixers is not None
        assert self.late_fwd_mixers is not None

        n_early = self.cfg.early_end - self.cfg.early_start
        n_late = self.cfg.late_end - self.cfg.late_start
        max_slot = self.cfg.max_trained_slot

        cur_early_fwd = list(early_fwd_states)
        cur_late_fwd = list(late_fwd_states)
        s_early_0 = early_fwd_states[n_early]
        core_outs: list[torch.Tensor] = [cur_late_fwd[n_late]]

        # T=2: fast Late-only Ping-Pong (2 sweeps) with Cross-Loop Bridge reading Pass-0 Early state
        # T>=3: (T - 2) full Tandem cycles of Early Ping-Pong (2 sweeps) + Bridge + Late Ping-Pong (2 sweeps)
        run_early = T >= 3
        n_cycles = 1 if T == 2 else (T - 2)
        total_sweeps = (4 if run_early else 2) * n_cycles
        sweep_slot = 0

        for _ in range(n_cycles):
            if run_early:
                # ---- Loop A, Sweep 1: R_early (early_end-1 -> early_start) ----
                p_er = sweep_slot
                rem_er = max(0, total_sweeps - 1 - sweep_slot)
                pcache_er = past_key_values.pass_caches[sweep_slot] if past_key_values is not None else None
                sweep_slot += 1

                self._set_lora_group_active(self.late_loras, False)
                self._set_lora_group_active(self.early_loras, True)
                self._set_lora_group_context(self.early_loras, p_er, rem_er, max_slot)

                u_e = cur_early_fwd[n_early]
                e_rev_states: list[torch.Tensor | None] = [None] * n_early
                e_rev_deltas: list[torch.Tensor | None] = [None] * n_early

                for ci in range(n_early - 1, -1, -1):
                    lid = self.cfg.early_start + ci
                    rmixer = self.early_rev_mixers[ci]
                    h_bot = cur_early_fwd[ci]
                    if ckpt:
                        def _rev_early_step(cur_u, cur_hb, _lid=lid, _rm=rmixer, _pi=p_er, _ri=rem_er):
                            self._set_lora_group_active(self.late_loras, False)
                            self._set_lora_group_active(self.early_loras, True)
                            self._set_lora_group_context(self.early_loras, _pi, _ri, max_slot)
                            h_rev = self._run_layer(_lid, cur_u, masks, pos_emb, pos_ids, None, False)
                            return _rm(cur_hb, cur_u, h_rev - cur_u, _pi, _ri, max_slot=max_slot)
                        u_e, d_td = torch_checkpoint(_rev_early_step, u_e, h_bot, use_reentrant=False)
                    else:
                        h_rev = self._run_layer(
                            lid, u_e, masks, pos_emb, pos_ids, pcache_er, use_cache, cache_position=cache_position
                        )
                        u_e, d_td = rmixer(h_bot, u_e, h_rev - u_e, p_er, rem_er, max_slot=max_slot)
                    e_rev_states[ci] = u_e
                    e_rev_deltas[ci] = d_td

                early_rev_st = [t for t in e_rev_states if t is not None]
                early_rev_dl = [t for t in e_rev_deltas if t is not None]

                # ---- Loop A, Sweep 2: F_early (early_start -> early_end-1) ----
                p_ef = sweep_slot
                rem_ef = max(0, total_sweeps - 1 - sweep_slot)
                pcache_ef = past_key_values.pass_caches[sweep_slot] if past_key_values is not None else None
                sweep_slot += 1

                self._set_lora_group_active(self.late_loras, False)
                self._set_lora_group_active(self.early_loras, True)
                self._set_lora_group_context(self.early_loras, p_ef, rem_ef, max_slot)

                x_e = self.early_entry(early_anchor, cur_early_fwd[n_early], p_ef, rem_ef, max_slot=max_slot)
                next_early_fwd: list[torch.Tensor] = []

                for ci in range(n_early):
                    lid = self.cfg.early_start + ci
                    emixer = self.early_fwd_mixers[ci]
                    x_e_in = (x_e + early_rev_dl[ci]) if self.cfg.rev_skip_unet else x_e
                    next_early_fwd.append(x_e_in)
                    r_st = early_rev_st[ci]
                    if ckpt:
                        def _fwd_early_step(cur_x, cur_rs, _lid=lid, _mx=emixer, _pi=p_ef, _ri=rem_ef):
                            self._set_lora_group_active(self.late_loras, False)
                            self._set_lora_group_active(self.early_loras, True)
                            self._set_lora_group_context(self.early_loras, _pi, _ri, max_slot)
                            h_l = self._run_layer(_lid, cur_x, masks, pos_emb, pos_ids, None, False)
                            return _mx(h_l, cur_rs, _pi, _ri, max_slot=max_slot)
                        x_e = torch_checkpoint(_fwd_early_step, x_e_in, r_st, use_reentrant=False)
                    else:
                        h_l = self._run_layer(
                            lid, x_e_in, masks, pos_emb, pos_ids, pcache_ef, use_cache, cache_position=cache_position
                        )
                        x_e = emixer(h_l, r_st, p_ef, rem_ef, max_slot=max_slot)

                next_early_fwd.append(x_e)
                cur_early_fwd = next_early_fwd
                s_early_refined = x_e
                delta_early = s_early_refined - s_early_0  # == 0.0 bit-exactly at step 0!
            else:
                s_early_refined = s_early_0
                delta_early = torch.zeros_like(s_early_0)

            # ---- Cross-Loop Bridge (Early -> Late) ----
            # Zero-init low-rank gated projection + unit-Jacobian `delta_early`:
            # At step 0: `delta_bridge == 0`, `delta_early == 0` -> `early_to_late_delta == 0` bit-exactly,
            # while BOTH `cross_loop_bridge` (full-rank `s_early != late_anchor`) AND all Early loop modules
            # receive non-zero gradients on step 0!
            p_lr = sweep_slot
            rem_lr = max(0, total_sweeps - 1 - sweep_slot)
            pcache_lr = past_key_values.pass_caches[sweep_slot] if past_key_values is not None else None
            sweep_slot += 1

            late_from_early = self.cross_loop_bridge(late_anchor, s_early_refined, p_lr, rem_lr, max_slot=max_slot)
            delta_bridge = late_from_early - late_anchor
            early_to_late_delta = delta_early + delta_bridge

            # ---- Loop B, Sweep 1: R_late (late_end-1 -> late_start) ----
            self._set_lora_group_active(self.early_loras, False)
            self._set_lora_group_active(self.late_loras, True)
            self._set_lora_group_context(self.late_loras, p_lr, rem_lr, max_slot)

            delta_coda: torch.Tensor | None = None
            if self.cfg.coda_feedback and self.coda_feedback_bridge is not None and h_draft is not None:
                u_fb = self.coda_feedback_bridge(cur_late_fwd[n_late], h_draft, p_lr, rem_lr, max_slot=max_slot)
                delta_coda = u_fb - cur_late_fwd[n_late]
                u_l = u_fb + early_to_late_delta
            else:
                u_l = cur_late_fwd[n_late] + early_to_late_delta

            l_rev_states: list[torch.Tensor | None] = [None] * n_late
            l_rev_deltas: list[torch.Tensor | None] = [None] * n_late

            for ci in range(n_late - 1, -1, -1):
                lid = self.cfg.late_start + ci
                rmixer = self.late_rev_mixers[ci]
                h_bot = cur_late_fwd[ci]
                if ckpt:
                    def _rev_late_step(cur_u, cur_hb, _lid=lid, _rm=rmixer, _pi=p_lr, _ri=rem_lr):
                        self._set_lora_group_active(self.early_loras, False)
                        self._set_lora_group_active(self.late_loras, True)
                        self._set_lora_group_context(self.late_loras, _pi, _ri, max_slot)
                        h_rev = self._run_layer(_lid, cur_u, masks, pos_emb, pos_ids, None, False)
                        return _rm(cur_hb, cur_u, h_rev - cur_u, _pi, _ri, max_slot=max_slot)
                    u_l, d_td = torch_checkpoint(_rev_late_step, u_l, h_bot, use_reentrant=False)
                else:
                    h_rev = self._run_layer(
                        lid, u_l, masks, pos_emb, pos_ids, pcache_lr, use_cache, cache_position=cache_position
                    )
                    u_l, d_td = rmixer(h_bot, u_l, h_rev - u_l, p_lr, rem_lr, max_slot=max_slot)
                l_rev_states[ci] = u_l
                l_rev_deltas[ci] = d_td

            late_rev_st = [t for t in l_rev_states if t is not None]
            late_rev_dl = [t for t in l_rev_deltas if t is not None]

            # ---- Loop B, Sweep 2: F_late (late_start -> late_end-1) ----
            p_lf = sweep_slot
            rem_lf = max(0, total_sweeps - 1 - sweep_slot)
            pcache_lf = past_key_values.pass_caches[sweep_slot] if past_key_values is not None else None
            sweep_slot += 1

            self._set_lora_group_active(self.early_loras, False)
            self._set_lora_group_active(self.late_loras, True)
            self._set_lora_group_context(self.late_loras, p_lf, rem_lf, max_slot)

            x_l = (
                self.workspace_entry(late_anchor, cur_late_fwd[n_late], p_lf, rem_lf, max_slot=max_slot)
                + early_to_late_delta
            )
            next_late_fwd: list[torch.Tensor] = []

            for ci in range(n_late):
                lid = self.cfg.late_start + ci
                lmixer = self.late_fwd_mixers[ci]
                x_l_in = (x_l + late_rev_dl[ci]) if self.cfg.rev_skip_unet else x_l
                next_late_fwd.append(x_l_in)
                r_st = late_rev_st[ci]
                if ckpt:
                    def _fwd_late_step(cur_x, cur_rs, _lid=lid, _mx=lmixer, _pi=p_lf, _ri=rem_lf):
                        self._set_lora_group_active(self.early_loras, False)
                        self._set_lora_group_active(self.late_loras, True)
                        self._set_lora_group_context(self.late_loras, _pi, _ri, max_slot)
                        h_l = self._run_layer(_lid, cur_x, masks, pos_emb, pos_ids, None, False)
                        return _mx(h_l, cur_rs, _pi, _ri, max_slot=max_slot)
                    x_l = torch_checkpoint(_fwd_late_step, x_l_in, r_st, use_reentrant=False)
                else:
                    h_l = self._run_layer(
                        lid, x_l_in, masks, pos_emb, pos_ids, pcache_lf, use_cache, cache_position=cache_position
                    )
                    x_l = lmixer(h_l, r_st, p_lf, rem_lf, max_slot=max_slot)

            if delta_coda is not None and self.cfg.rev_skip_unet:
                x_l = x_l + delta_coda
            next_late_fwd.append(x_l)
            cur_late_fwd = next_late_fwd
            core_outs.append(x_l)

        self._deactivate_all_loras()
        return core_outs

    # ------------------------------------------------------------------
    # Detached-Stem Training Forward (`forward_from_stem`)
    # ------------------------------------------------------------------
    def forward_from_stem(
        self,
        stem: dict[str, Any],
        num_passes: int | None = None,
        logit_slice: slice | None = None,
        deep_supervision: bool = False,
        loop_cd_omega: float | None = None,
        skip_lm_head: bool = False,
    ) -> dict[str, Any]:
        """Execute recurrent multi-loop sweeps + Final Coda with gradients ONLY through loop adapters & Coda."""
        T = int(self.cfg.num_passes if num_passes is None else num_passes)
        if T < 1 or T > self.cfg.max_passes:
            raise ValueError(f"num_passes={T} out of [1, {self.cfg.max_passes}]")

        s0: torch.Tensor = stem["s0"]
        h_draft: torch.Tensor | None = stem.get("h_draft")
        masks = stem["causal_mask_mapping"]
        pos_emb = stem["position_embeddings"]
        pos_ids = stem["position_ids"]
        ckpt = bool(self.training and self.cfg.grad_checkpoint)

        if T == 1:
            self._deactivate_all_loras()
            logits, normed = self._run_coda_and_head(
                s0, masks, pos_emb, pos_ids, None, False,
                logit_slice=logit_slice, ckpt=False, skip_lm_head=skip_lm_head,
            )
            return {
                "logits": logits,
                "pass_logits": [logits],
                "pass_hiddens": [normed],
                "core_outs": [s0],
                "hidden": normed,
            }

        if self.cfg.topology == "nested_cross":
            core_outs = self._run_nested_cross_passes(
                anchor=stem["anchor"],
                fwd_states=stem["fwd_states"],
                T=T,
                masks=masks,
                pos_emb=pos_emb,
                pos_ids=pos_ids,
                past_key_values=None,
                use_cache=False,
                ckpt=ckpt,
                h_draft=h_draft,
            )
        else:
            core_outs = self._run_disjoint_dual_passes(
                early_anchor=stem["early_anchor"],
                early_fwd_states=stem["early_fwd_states"],
                late_anchor=stem["late_anchor"],
                late_fwd_states=stem["late_fwd_states"],
                T=T,
                masks=masks,
                pos_emb=pos_emb,
                pos_ids=pos_ids,
                past_key_values=None,
                use_cache=False,
                ckpt=ckpt,
                h_draft=h_draft,
            )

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

    # ------------------------------------------------------------------
    # Full Inference / Cached Decode Forward (`forward`)
    # ------------------------------------------------------------------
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
        """Full forward with `LoopedDynamicCache` / `LoopedStaticCache`, `CUDAGraph`, and `LoopCD-Hidden`."""
        T = int(self.cfg.num_passes if num_passes is None else num_passes)
        if T < 1 or T > self.cfg.max_passes:
            raise ValueError(f"num_passes={T} out of [1, {self.cfg.max_passes}]")

        need_cache_passes = self._needed_cache_passes(T)
        if use_cache and past_key_values is None:
            past_key_values = LoopedDynamicCache(self.config, num_passes=need_cache_passes)
        elif past_key_values is not None:
            past_key_values.ensure_passes(self.config, num_passes=need_cache_passes)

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

        # Pass 0: 100% frozen -> bit-exact T=1 parity with unwrapped Base!
        self._deactivate_all_loras()
        h = embeds

        if self.cfg.topology == "nested_cross":
            for lid in range(0, self.cfg.outer_start):
                h = self._run_layer(lid, h, masks, pos_emb, pos_ids, main_cache, use_cache, cache_position=cache_position)
            anchor = h
            fwd_states: list[torch.Tensor] = [anchor]
            for lid in range(self.cfg.outer_start, self.cfg.outer_end):
                h = self._run_layer(lid, h, masks, pos_emb, pos_ids, main_cache, use_cache, cache_position=cache_position)
                fwd_states.append(h)
            s0 = fwd_states[-1]
        else:
            for lid in range(0, self.cfg.early_start):
                h = self._run_layer(lid, h, masks, pos_emb, pos_ids, main_cache, use_cache, cache_position=cache_position)
            early_anchor = h
            early_fwd_states: list[torch.Tensor] = [early_anchor]
            for lid in range(self.cfg.early_start, self.cfg.early_end):
                h = self._run_layer(lid, h, masks, pos_emb, pos_ids, main_cache, use_cache, cache_position=cache_position)
                early_fwd_states.append(h)
            for lid in range(self.cfg.early_end, self.cfg.late_start):
                h = self._run_layer(lid, h, masks, pos_emb, pos_ids, main_cache, use_cache, cache_position=cache_position)
            late_anchor = h
            late_fwd_states: list[torch.Tensor] = [late_anchor]
            for lid in range(self.cfg.late_start, self.cfg.late_end):
                h = self._run_layer(lid, h, masks, pos_emb, pos_ids, main_cache, use_cache, cache_position=cache_position)
                late_fwd_states.append(h)
            s0 = late_fwd_states[-1]

        h_draft: torch.Tensor | None = None
        if self.cfg.coda_feedback:
            hc = s0
            for lid in range(self.cfg.core_end, self.num_layers):
                hc = self._run_layer(lid, hc, masks, pos_emb, pos_ids, main_cache, use_cache, cache_position=cache_position)
            h_draft = self.qwen_model.norm(hc)

            if T == 1:
                if logit_slice is not None:
                    normed = h_draft[:, logit_slice, :]
                    logits = self.causallm.lm_head(normed)
                else:
                    normed = h_draft
                    if logits_to_keep is not None and int(logits_to_keep) > 0:
                        logits = self.causallm.lm_head(normed[:, -int(logits_to_keep) :, :])
                    else:
                        logits = self.causallm.lm_head(normed)
                return {
                    "logits": logits,
                    "past_key_values": past_key_values if use_cache else None,
                    "core_outs": [s0],
                    "hidden": normed,
                }

        if T == 1:
            core_outs = [s0]
        elif self.cfg.topology == "nested_cross":
            core_outs = self._run_nested_cross_passes(
                anchor=anchor,
                fwd_states=fwd_states,
                T=T,
                masks=masks,
                pos_emb=pos_emb,
                pos_ids=pos_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                ckpt=False,
                cache_position=cache_position,
                h_draft=h_draft,
            )
        else:
            core_outs = self._run_disjoint_dual_passes(
                early_anchor=early_anchor,
                early_fwd_states=early_fwd_states,
                late_anchor=late_anchor,
                late_fwd_states=late_fwd_states,
                T=T,
                masks=masks,
                pos_emb=pos_emb,
                pos_ids=pos_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                ckpt=False,
                cache_position=cache_position,
                h_draft=h_draft,
            )

        h_coda_in = self._apply_loopcd_hidden(core_outs, omega=loop_cd_omega)
        # Dedicated Final Coda KV cache slot (`pass_caches[n_sweeps]`) when Draft Coda already wrote `main_cache`.
        coda_slot = self._num_extra_sweeps(T)
        coda_cache = (
            past_key_values.pass_caches[coda_slot]
            if (past_key_values is not None and self.cfg.coda_feedback and T > 1)
            else main_cache
        )
        logits, normed = self._run_coda_and_head(
            h_coda_in, masks, pos_emb, pos_ids, coda_cache, use_cache,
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

    # ------------------------------------------------------------------
    # Cached Autoregressive Decode (`generate`) with Exact Upfront Cache Allocation
    # ------------------------------------------------------------------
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
        """Cached decode with exact upfront `_needed_cache_passes(T)` allocation before `CUDAGraph` capture."""
        was_training = self.training
        self.eval()
        try:
            T = int(self.cfg.num_passes if num_passes is None else num_passes)
            need_passes = self._needed_cache_passes(T)
            dev = input_ids.device
            B, L0 = input_ids.shape
            if attention_mask is None:
                attention_mask = torch.ones((B, L0), dtype=torch.long, device=dev)
            if eos_token_id is None:
                eos_set = (
                    {int(self.config.eos_token_id)}
                    if isinstance(self.config.eos_token_id, int)
                    else set(self.config.eos_token_id or [])
                )
            elif isinstance(eos_token_id, int):
                eos_set = {eos_token_id}
            else:
                eos_set = {int(e) for e in eos_token_id}
            pad_id = int(pad_token_id if pad_token_id is not None else (next(iter(eos_set)) if eos_set else 0))

            pos_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            unpadded = bool((attention_mask == 1).all().item())
            cg_step_fn: Any = None
            cache: Any = None

            if use_cudagraph and dev.type == "cuda" and B >= 1:
                try:
                    max_cache_len = L0 + int(max_new_tokens) + 16
                    cache = LoopedStaticCache(self.config, num_passes=need_passes, max_cache_len=max_cache_len)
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
                cache = LoopedDynamicCache(self.config, num_passes=need_passes)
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

    def save_loop_adapter(self, out_dir: str, extra_meta: dict[str, Any] | None = None) -> str:
        meta = {
            "arch": "multi_loop_qwen3",
            "topology": self.cfg.topology,
        }
        if extra_meta:
            meta.update(extra_meta)
        return super().save_loop_adapter(out_dir, extra_meta=meta)


def wrap_with_multiloop_adapter(
    base_model: nn.Module,
    loop_adapter_dir: str | None = None,
    num_passes: int = 3,
    loop_cd_omega: float = 0.0,
    topology: str = "nested_cross",
) -> MultiLoopPingPongQwen3:
    """Wrap a frozen Qwen3/PEFT model in `MultiLoopPingPongQwen3` and optionally load saved weights."""
    cfg: MultiLoopConfig | None = None
    if loop_adapter_dir:
        cfg_p = os.path.join(loop_adapter_dir, "loop_config.json")
        if os.path.exists(cfg_p):
            meta = json.load(open(cfg_p, encoding="utf-8"))
            lc = meta.get("loop_config", meta)
            valid_fields = {f.name for f in dataclasses.fields(MultiLoopConfig)}
            cfg = MultiLoopConfig(**{k: v for k, v in lc.items() if k in valid_fields})
    if cfg is None:
        inner = _unwrap_qwen3_causallm(base_model)
        cfg = _default_multiloop_config_for_layers(int(inner.config.num_hidden_layers), topology=topology)
    cfg.num_passes = int(num_passes)
    cfg.loop_cd_omega = float(loop_cd_omega)
    model = MultiLoopPingPongQwen3(base_model, cfg=cfg)
    model.cfg.num_passes = int(num_passes)
    model.cfg.loop_cd_omega = float(loop_cd_omega)
    if loop_adapter_dir:
        model.load_loop_adapter(loop_adapter_dir)
    model.eval()
    return model
