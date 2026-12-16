"""Track D-1: Dynamic UP / DOWN / EXIT Learned Layer-Walker (`layer_walker_qwen3.py`).

Standalone dynamic-routing recurrent architecture built cleanly on top of `looped_qwen3.py`
and `pingpong_looped_qwen3.py` primitives without modifying either file.

Instead of a fixed hardcoded depth schedule (`12 -> 21 -> 12 -> 21`), `LayerWalkerQwen3`
divides the recurrent core `[core_start, core_end)` (default `[12..24)` = 12 layers on
36-layer `Qwen3-4B`) into `M` contiguous micro-blocks (default `M = 3`:
`Block 0 = [12..15]`, `Block 1 = [16..19]`, `Block 2 = [20..23]`) and attaches a
lightweight learned side-controller (`LayerWalkController`):

  1. **Pass 0 (`T = 1`, 100% frozen, bit-exact `Base`):**
     Runs frozen Prelude (`0..core_start-1`), Core (`core_start..core_end-1`), and
     (when `coda_feedback=True`) Draft Coda (`core_end..num_layers-1`) in `main_cache`,
     caching `fwd_states` and `h_draft = norm(h_final)`. When `num_passes == 1`, returns
     bit-exact frozen `Base` logits (`0.0` drift, even after training!).

  2. **Dynamic Per-Token UP / DOWN / EXIT Side-Router (`LayerWalkController`):**
     At every macro walk step `s = 0 .. S - 1` (`S = num_passes - 1`), inspects
     `(h_cur, h_draft, step_emb[s], cursor_dist @ cursor_emb)` and outputs per-token
     action probabilities `(p_UP, p_DOWN, p_EXIT) = softmax(logits / tau)`:
       - **EXIT (`action = 2`):** Commits `w_alive * p_EXIT * h_cur` into `h_exit_accum`
         and decays `w_alive *= (1 - p_EXIT)` so easy tokens exit early without distortion.
         During uncached eval with `hard_exit_threshold`, skips remaining walk steps
         completely when all tokens exceed threshold!
       - **DOWN (`action = 1`):** Runs a top-down predictive-coding reverse sweep across
         blocks `M-1 -> ... -> 0` (`ReverseStepMixer` + reverse-conditioned `PassGatedLoRALinear`),
         modulated by per-token block cursor weights and shifting cursor DOWN (`b -> max(0, b-1)`).
       - **UP (`action = 0`):** Runs a bottom-up forward refinement sweep across blocks
         `0 -> ... -> M-1` (`CrossPassMixer` + forward-conditioned `PassGatedLoRALinear` +
         `w_down`-weighted U-Net top-down skips), modulated by block cursor weights and
         shifting cursor UP (`b -> min(M-1, b+1)`).

  3. **Zero-Catastrophic-Start + Step-1 Full Gradient Flow:**
     - `T = 1` is always bit-exact (`0.0` diff vs frozen Base).
     - `KL(T=1 || walker) < 1e-4` at initialization via safe positive EXIT bias + tiny
       directional seed (`init_gate_eps`), while EVERY module — `walk_controller` (all
       projections & embeddings), `reverse_mixers`, `cross_mixers`, `workspace_entry`,
       `rev_coda_bridge`, `coda_feedback_bridge`, `core_loras`, and `coda_loras` —
       receives non-zero gradients immediately on step 1!
     - Exposes differentiable `walker_stats["ponder_loss"]` (`expected_steps / S`) for
       optional compute-efficiency regularization (`--ponder-w 0.01`) in `train_looped_rlvr.py`.

  4. **100% Exact KV-Cache & CUDAGraph Parity:**
     Aligned per-step directional `pass_caches` (`DOWN_s`, `UP_s`, + `FinalCoda` when
     `coda_feedback=True`) give exact `< 1e-4` parity across `LoopedDynamicCache`,
     left-padded `LoopedStaticCache`, and `CUDAGraph` `generate()`.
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
    LoopConfig,
    LoopedDynamicCache,
    LoopedQwen3,
    LoopedStaticCache,
    WorkspaceEntry,
    _FP32RMSNorm,
    _unwrap_qwen3_causallm,
)
from pingpong_looped_qwen3 import ReverseStepMixer


def _partition_core_blocks(n_core: int, num_blocks: int) -> list[tuple[int, int]]:
    """Partition `n_core` layers into `M = min(num_blocks, n_core)` contiguous non-empty blocks."""
    m = max(1, min(int(num_blocks), int(n_core)))
    base = n_core // m
    rem = n_core % m
    blocks: list[tuple[int, int]] = []
    cur = 0
    for b in range(m):
        sz = base + (1 if b < rem else 0)
        blocks.append((cur, cur + sz))
        cur += sz
    return blocks


@dataclasses.dataclass
class LayerWalkerConfig(LoopConfig):
    """Configuration for `LayerWalkerQwen3` (Dynamic UP / DOWN / EXIT Learned Layer-Walker)."""

    # Default Qwen3-4B (36L, H=2560) settings tuned to ~13.25M params (parity with Coda-PP-v1 13.26M)
    core_start: int = 12
    core_end: int = 24
    num_blocks: int = 3
    num_passes: int = 3
    max_passes: int = 5
    t_max: int = 5
    entry_rank: int = 32
    mixer_rank: int = 20
    rev_mixer_rank: int = 20
    lora_rank: int = 10
    coda_lora_rank: int = 16
    coda_lora_layers: int = 6
    coda_feedback: bool = True
    coda_fb_rank: int = 32
    rev_skip_unet: bool = True

    # Dynamic UP / DOWN / EXIT Side-Router hyperparameters
    router_hidden: int = 128
    router_temp: float = 1.0
    router_exit_bias_init: float = 0.5
    router_head_init_std: float = 1e-2
    max_walk_steps: int = 4
    cursor_mod_scale: float = 0.5
    init_cursor_prior_eps: float = 0.05
    init_gate_eps: float = 2e-4
    straight_through: bool = False
    hard_exit_threshold: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {self.num_blocks}")
        if self.rev_mixer_rank < 1:
            raise ValueError(f"rev_mixer_rank must be >= 1, got {self.rev_mixer_rank}")
        if self.coda_fb_rank < 1:
            raise ValueError(f"coda_fb_rank must be >= 1, got {self.coda_fb_rank}")
        if self.router_hidden < 4:
            raise ValueError(f"router_hidden must be >= 4, got {self.router_hidden}")
        if self.router_temp <= 0.0:
            raise ValueError(f"router_temp must be > 0, got {self.router_temp}")
        if self.max_walk_steps < max(1, self.max_passes - 1):
            self.max_walk_steps = max(1, self.max_passes - 1)


def _default_layer_walker_config_for_layers(num_layers: int) -> LayerWalkerConfig:
    """Build sensible default `LayerWalkerConfig` for 36-layer Qwen3-4B or smaller CPU test models."""
    if num_layers >= 36:
        return LayerWalkerConfig(
            core_start=12,
            core_end=24,
            num_blocks=3,
            coda_lora_layers=min(6, num_layers - 24),
        )
    c0 = max(1, num_layers // 4)
    c1 = min(num_layers - 1, max(c0 + 3, (num_layers * 3) // 4))
    if c1 >= num_layers:
        c1 = num_layers - 1
    n_core = max(1, c1 - c0)
    return LayerWalkerConfig(
        core_start=c0,
        core_end=c1,
        num_blocks=min(3, n_core),
        coda_lora_layers=min(2, num_layers - c1),
    )


class LayerWalkController(nn.Module):
    """Lightweight FP32 per-token side-router outputting `(p_UP, p_DOWN, p_EXIT)`.

    Inputs:
      - `h_cur`: current workspace hidden state `[B, L, H]`
      - `h_draft`: frozen Pass-0 Draft Coda state (or `s0`) `[B, L, H]`
      - `step_idx`: macro walk step index `s in [0, max_walk_steps - 1]`
      - `cursor_dist`: per-token soft block-cursor distribution `[B, L, M]`

    Architecture (~678K params on H=2560, router_hidden=128):
      `z0 = SiLU(h_proj(norm_h(h_cur)) + draft_proj(norm_d(h_draft)) + step_emb[s] + cursor_dist @ cursor_emb)`
      `z  = z0 + SiLU(mid_proj(z0))`
      `logits = action_head(z)` -> `[B, L, 3]` ordered `(UP=0, DOWN=1, EXIT=2)`
    """

    ACTION_UP = 0
    ACTION_DOWN = 1
    ACTION_EXIT = 2

    def __init__(
        self,
        hidden: int,
        router_hidden: int = 128,
        num_blocks: int = 3,
        max_walk_steps: int = 4,
        temp: float = 1.0,
        exit_bias_init: float = 0.5,
        head_init_std: float = 1e-2,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.router_hidden = int(router_hidden)
        self.num_blocks = int(num_blocks)
        self.max_walk_steps = max(1, int(max_walk_steps))
        self.temp = float(temp)

        self.norm_h = _FP32RMSNorm(self.hidden)
        self.norm_d = _FP32RMSNorm(self.hidden)

        self.h_proj = nn.Linear(self.hidden, self.router_hidden, bias=True, dtype=torch.float32)
        self.draft_proj = nn.Linear(self.hidden, self.router_hidden, bias=False, dtype=torch.float32)
        nn.init.normal_(self.h_proj.weight, std=1.0 / math.sqrt(self.hidden))
        nn.init.zeros_(self.h_proj.bias)
        nn.init.normal_(self.draft_proj.weight, std=1.0 / math.sqrt(self.hidden))

        self.step_emb = nn.Parameter(torch.randn(self.max_walk_steps, self.router_hidden, dtype=torch.float32) * 0.02)
        self.cursor_emb = nn.Parameter(torch.randn(self.num_blocks, self.router_hidden, dtype=torch.float32) * 0.02)

        self.mid_proj = nn.Linear(self.router_hidden, self.router_hidden, bias=True, dtype=torch.float32)
        nn.init.normal_(self.mid_proj.weight, std=1.0 / math.sqrt(self.router_hidden))
        nn.init.zeros_(self.mid_proj.bias)

        self.action_head = nn.Linear(self.router_hidden, 3, bias=True, dtype=torch.float32)
        nn.init.normal_(self.action_head.weight, std=float(head_init_std))
        with torch.no_grad():
            self.action_head.bias.zero_()
            self.action_head.bias[self.ACTION_EXIT] = float(exit_bias_init)

    def forward(
        self,
        h_cur: torch.Tensor,
        h_draft: torch.Tensor,
        step_idx: int,
        cursor_dist: torch.Tensor,
        *,
        temp: float | None = None,
        straight_through: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(probs, logits)` of shape `[B, L, 3]` in FP32 for `(UP, DOWN, EXIT)`."""
        nh = self.norm_h(h_cur.float())
        nd = self.norm_d(h_draft.float())

        s_clamped = max(0, min(int(step_idx), self.max_walk_steps - 1))
        s_vec = self.step_emb[s_clamped].view(1, 1, self.router_hidden)
        c_vec = torch.matmul(cursor_dist.float(), self.cursor_emb)  # [B, L, router_hidden]

        z0 = F.silu(self.h_proj(nh) + self.draft_proj(nd) + s_vec + c_vec)
        z = z0 + F.silu(self.mid_proj(z0))
        logits = self.action_head(z)  # [B, L, 3]

        tau = float(self.temp if temp is None else temp)
        probs = F.softmax(logits / max(tau, 1e-4), dim=-1)
        if straight_through:
            hard_idx = logits.argmax(dim=-1)
            hard_oh = F.one_hot(hard_idx, num_classes=3).to(probs.dtype)
            probs = hard_oh - probs.detach() + probs
        return probs, logits


class LayerWalkerQwen3(LoopedQwen3):
    """Learned Dynamic UP / DOWN / EXIT Layer-Walker over frozen `Qwen3ForCausalLM`."""

    def __init__(self, base_causallm: nn.Module, cfg: LayerWalkerConfig | None = None) -> None:
        if cfg is None:
            inner = _unwrap_qwen3_causallm(base_causallm)
            cfg = _default_layer_walker_config_for_layers(int(inner.config.num_hidden_layers))
        elif not isinstance(cfg, LayerWalkerConfig):
            cfg = LayerWalkerConfig.from_dict(cfg.to_dict())

        super().__init__(base_causallm, cfg=cfg)
        self.cfg: LayerWalkerConfig = cfg

        dev = next(self.causallm.parameters()).device
        max_ep = cfg.max_extra_passes if cfg.per_pass_conditioning else 0
        self.n_core = cfg.core_end - cfg.core_start
        self.blocks: list[tuple[int, int]] = _partition_core_blocks(self.n_core, cfg.num_blocks)
        self.num_blocks = len(self.blocks)

        self.reverse_mixers = nn.ModuleList(
            [ReverseStepMixer(self.hidden_size, cfg.rev_mixer_rank, max_ep).to(dev) for _ in range(self.n_core)]
        )
        self.rev_coda_bridge = WorkspaceEntry(self.hidden_size, cfg.rev_mixer_rank, max_ep).to(dev)
        self.coda_feedback_bridge: WorkspaceEntry | None = (
            WorkspaceEntry(self.hidden_size, cfg.coda_fb_rank, max_ep).to(dev) if cfg.coda_feedback else None
        )
        self.walk_controller = LayerWalkController(
            hidden=self.hidden_size,
            router_hidden=cfg.router_hidden,
            num_blocks=self.num_blocks,
            max_walk_steps=cfg.max_walk_steps,
            temp=cfg.router_temp,
            exit_bias_init=cfg.router_exit_bias_init,
            head_init_std=cfg.router_head_init_std,
        ).to(dev)

        # Tiny directional seed (`init_gate_eps`, default 2e-4) keeps init KL(T=1 || T=3) << 1e-4
        # while ensuring `h_up != h_down != h_cur` on step 0 so ALL router weights get immediate gradients!
        if cfg.init_gate_eps != 0.0 and dev.type != "meta":
            eps = float(cfg.init_gate_eps)
            with torch.no_grad():
                for rm in self.reverse_mixers:
                    rm.g_sym_base.fill_(-eps)
                for xm in self.cross_mixers:
                    xm.delta_kappa.fill_(+eps)

        self._last_walker_summary: dict[str, Any] = {}

        # Pre-allocated cursor prior buffer (avoids CPU->CUDA scalar copy during CUDAGraph capture!)
        M_init = self.num_blocks
        if M_init == 1:
            init_vec = torch.ones((1, 1, 1), dtype=torch.float32)
        else:
            eps_c = max(0.0, min(float(cfg.init_cursor_prior_eps), 0.99 / float(M_init)))
            vals = [eps_c] * (M_init - 1) + [1.0 - eps_c * float(M_init - 1)]
            init_vec = torch.tensor(vals, dtype=torch.float32).view(1, 1, M_init)
        self.register_buffer("_init_cursor_vec", init_vec.to(dev), persistent=False)

    # ------------------------------------------------------------------
    # Parameter Introspection & Optimizer Param Groups
    # ------------------------------------------------------------------
    def loop_named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        out = super().loop_named_parameters()
        seen = {id(p) for _, p in out}
        extras: list[tuple[str, nn.Module]] = [
            ("reverse_mixers", self.reverse_mixers),
            ("rev_coda_bridge", self.rev_coda_bridge),
            ("walk_controller", self.walk_controller),
        ]
        if self.coda_feedback_bridge is not None:
            extras.append(("coda_feedback_bridge", self.coda_feedback_bridge))
        for prefix, mod in extras:
            for n, p in mod.named_parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    out.append((f"{prefix}.{n}", p))
        return out

    def count_loop_params(self) -> dict[str, int]:
        named = self.loop_named_parameters()
        tot = sum(p.numel() for _, p in named)
        d = {
            "workspace_entry": sum(p.numel() for n, p in named if n.startswith("workspace_entry.")),
            "cross_mixers": sum(p.numel() for n, p in named if n.startswith("cross_mixers.")),
            "reverse_mixers": sum(p.numel() for n, p in named if n.startswith("reverse_mixers.")),
            "rev_coda_bridge": sum(p.numel() for n, p in named if n.startswith("rev_coda_bridge.")),
            "walk_controller": sum(p.numel() for n, p in named if n.startswith("walk_controller.")),
            "core_loras": sum(p.numel() for n, p in named if n.startswith("core_loras.")),
            "coda_loras": sum(p.numel() for n, p in named if n.startswith("coda_loras.")),
            "total": tot,
        }
        if self.coda_feedback_bridge is not None:
            d["coda_feedback_bridge"] = sum(p.numel() for n, p in named if n.startswith("coda_feedback_bridge."))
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
            "cross_mixers.",
            "reverse_mixers.",
            "rev_coda_bridge.",
            "coda_feedback_bridge.",
            "walk_controller.",
        )
        no_wd_keys = (
            "norm",
            "g_state",
            "g_mix",
            "g_td",
            "g_sym",
            "gamma",
            "delta_kappa",
            "dkappa",
            "pass_delta",
            "rem_delta",
            "bias",
            "step_emb",
            "cursor_emb",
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

    # ------------------------------------------------------------------
    # Cache Slot Accounting & Diagnostics
    # ------------------------------------------------------------------
    def _num_walk_steps(self, T: int) -> int:
        return max(0, int(T) - 1)

    def _needed_cache_passes(self, T: int) -> int:
        """Total cache slots needed (`main_cache` + `pass_caches`) for depth `T`."""
        S = self._num_walk_steps(T)
        if S == 0:
            return 1
        # Each walk step s uses 2 core caches (DOWN_s, UP_s) + 1 Final Coda cache if coda_feedback=True
        return 1 + 2 * S + (1 if self.cfg.coda_feedback else 0)

    @staticmethod
    def walker_ponder_loss(out: dict[str, Any]) -> torch.Tensor:
        """Extract differentiable compute-efficiency regularizer (`expected_steps / S`) from forward output."""
        ws = out.get("walker_stats")
        if ws is None or "ponder_loss" not in ws:
            raise KeyError("Output dictionary does not contain walker_stats['ponder_loss']")
        return ws["ponder_loss"]

    @torch.no_grad()
    def router_diagnostics(self) -> dict[str, Any]:
        """Inspect UP / DOWN / EXIT router probabilities, biases, block partition, and reverse gates."""
        bias = self.walk_controller.action_head.bias.detach().float().cpu().tolist()
        head_w_norm = float(self.walk_controller.action_head.weight.detach().float().norm().item())
        gsym_means = [float(rm.g_sym_base.detach().float().mean().item()) for rm in self.reverse_mixers]
        gtd_abs = [float(rm.g_td_base.detach().float().abs().mean().item()) for rm in self.reverse_mixers]
        block_layers = [
            [self.cfg.core_start + b0, self.cfg.core_start + b1] for b0, b1 in self.blocks
        ]
        out: dict[str, Any] = {
            "core_span": [self.cfg.core_start, self.cfg.core_end],
            "blocks": block_layers,
            "num_blocks": self.num_blocks,
            "action_bias_up_down_exit": bias,
            "action_head_weight_norm": head_w_norm,
            "overall_g_sym_mean": sum(gsym_means) / max(1, len(gsym_means)),
            "overall_g_td_abs": sum(gtd_abs) / max(1, len(gtd_abs)),
        }
        out.update(self._last_walker_summary)
        return out

    # ------------------------------------------------------------------
    # Soft Block-Cursor Helpers
    # ------------------------------------------------------------------
    def _init_cursor(self, B: int, L: int, device: torch.device) -> torch.Tensor:
        """Initialize top-focused soft block-cursor distribution `[B, L, M]` (CUDAGraph-safe)."""
        vec = self._init_cursor_vec
        if vec.device != device:
            vec = vec.to(device)
        return vec.expand(B, L, self.num_blocks)

    @staticmethod
    def _shift_cursor_down(cursor: torch.Tensor) -> torch.Tensor:
        """Shift cursor probability mass 1 block DOWN (`b -> max(0, b - 1)`)."""
        M = cursor.shape[-1]
        if M == 1:
            return cursor
        parts = [cursor[..., 0:1] + cursor[..., 1:2]]
        for b in range(2, M):
            parts.append(cursor[..., b : b + 1])
        parts.append(torch.zeros_like(cursor[..., 0:1]))
        return torch.cat(parts, dim=-1)

    @staticmethod
    def _shift_cursor_up(cursor: torch.Tensor) -> torch.Tensor:
        """Shift cursor probability mass 1 block UP (`b -> min(M - 1, b + 1)`)."""
        M = cursor.shape[-1]
        if M == 1:
            return cursor
        parts = [torch.zeros_like(cursor[..., 0:1])]
        for b in range(0, M - 2):
            parts.append(cursor[..., b : b + 1])
        parts.append(cursor[..., M - 2 : M - 1] + cursor[..., M - 1 : M])
        return torch.cat(parts, dim=-1)

    @staticmethod
    def _empty_walker_stats(B: int, L: int, device: torch.device) -> dict[str, Any]:
        z0 = torch.zeros((B, L, 0), device=device, dtype=torch.float32)
        exp0 = torch.zeros((B, L), device=device, dtype=torch.float32)
        return {
            "p_up": z0,
            "p_down": z0,
            "p_exit": z0,
            "cursor_probs": torch.zeros((B, L, 0, 1), device=device, dtype=torch.float32),
            "mean_p_up": 0.0,
            "mean_p_down": 0.0,
            "mean_p_exit": 1.0,
            "expected_steps": exp0,
            "mean_expected_steps": 0.0,
            "ponder_loss": torch.zeros((), device=device, dtype=torch.float32),
            "entropy": 0.0,
            "num_walk_steps": 0,
            "executed_steps": 0,
            "hard_actions": torch.zeros((B, L, 0), device=device, dtype=torch.long),
            "hard_frac_up": 0.0,
            "hard_frac_down": 0.0,
            "hard_frac_exit": 1.0,
        }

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
        """Run frozen Prelude + Pass-0 Core (+ Draft Coda if `coda_feedback`) OUTSIDE autograd."""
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

        fwd_states: list[torch.Tensor] = [anchor]
        h = anchor
        for lid in range(self.cfg.core_start, self.cfg.core_end):
            h = self._run_layer(lid, h, causal_mask_mapping, position_embeddings, position_ids, None, False)
            fwd_states.append(h.detach())
        s0 = fwd_states[-1]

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

        return {
            "anchor": anchor,
            "s0": s0,
            "fwd_states": fwd_states,
            "h_draft": h_draft,
            "ref_logits": ref_logits,
            "ref_hidden": ref_hidden,
            "causal_mask_mapping": causal_mask_mapping,
            "position_embeddings": position_embeddings,
            "position_ids": position_ids,
        }

    forward_frozen_stem = compute_stem

    # ------------------------------------------------------------------
    # Core Dynamic UP / DOWN / EXIT Layer-Walk Engine
    # ------------------------------------------------------------------
    def _run_walker_passes(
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
        hard_exit_threshold: float | None = None,
        skip_host_sync: bool = False,
    ) -> tuple[list[torch.Tensor], dict[str, Any]]:
        """Execute `S = T - 1` dynamic UP / DOWN / EXIT layer-walk steps across `M` micro-blocks."""
        S = self._num_walk_steps(T)
        n_core = self.n_core
        M = self.num_blocks
        max_slot = self.cfg.max_trained_slot
        cur_fwd = list(fwd_states)
        s0 = cur_fwd[n_core]
        B, L, _ = s0.shape
        dev = s0.device

        if S == 0:
            stats = self._empty_walker_stats(B, L, dev)
            return [s0], stats

        h_cond = h_draft if h_draft is not None else s0
        eff_exit_thresh = self.cfg.hard_exit_threshold if hard_exit_threshold is None else hard_exit_threshold

        # Seed top-of-core walker state with Draft Coda feedback (when enabled)
        delta_coda: torch.Tensor | None = None
        if self.cfg.coda_feedback and self.coda_feedback_bridge is not None and h_draft is not None:
            h_fb = self.coda_feedback_bridge(s0, h_draft, 0, max(0, S - 1), max_slot=max_slot)
            delta_coda = h_fb - s0
            h_cur = h_fb
        else:
            h_cur = s0

        cursor = self._init_cursor(B, L, dev)  # [B, L, M] FP32
        w_alive = torch.ones((B, L, 1), device=dev, dtype=torch.float32)
        h_exit_accum = torch.zeros_like(s0, dtype=torch.float32)
        expected_steps = torch.zeros((B, L, 1), device=dev, dtype=torch.float32)

        p_up_list: list[torch.Tensor] = []
        p_down_list: list[torch.Tensor] = []
        p_exit_list: list[torch.Tensor] = []
        cursor_list: list[torch.Tensor] = []
        hard_act_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor] = []

        core_outs: list[torch.Tensor] = [s0]
        executed_steps = 0

        self._set_core_lora_active(True)
        for s in range(S):
            probs, router_logits = self.walk_controller(
                h_cur=h_cur,
                h_draft=h_cond,
                step_idx=s,
                cursor_dist=cursor,
                straight_through=self.cfg.straight_through,
            )  # [B, L, 3] FP32 -> (UP=0, DOWN=1, EXIT=2)
            p_up = probs[..., 0:1]
            p_down = probs[..., 1:2]
            p_exit = probs[..., 2:3]

            # Record step routing probabilities & entropy
            ent_s = -(probs * probs.clamp(min=1e-8).log()).sum(dim=-1, keepdim=True)
            hard_act_s = router_logits.argmax(dim=-1)  # [B, L]
            p_up_list.append(p_up.squeeze(-1))
            p_down_list.append(p_down.squeeze(-1))
            p_exit_list.append(p_exit.squeeze(-1))
            cursor_list.append(cursor)
            hard_act_list.append(hard_act_s)
            ent_list.append(ent_s.squeeze(-1))

            # True zero-FLOP early-exit shortcut during uncached eval when ALL tokens exceed threshold
            if (
                (not self.training)
                and (not use_cache)
                and (not torch.is_grad_enabled())
                and (eff_exit_thresh is not None)
                and bool((p_exit >= float(eff_exit_thresh)).all().item())
            ):
                break

            # Optional per-token hard EXIT thresholding (preserves KV cache alignment when use_cache=True!)
            if (not self.training) and (not torch.is_grad_enabled()) and (eff_exit_thresh is not None):
                hard_ex = (p_exit >= float(eff_exit_thresh)).to(p_exit.dtype)
                p_exit_eff = torch.where(hard_ex > 0.5, torch.ones_like(p_exit), p_exit)
            else:
                p_exit_eff = p_exit

            # EXIT accumulation + expected-step compute counter
            expected_steps = expected_steps + w_alive * (1.0 - p_exit_eff)
            h_exit_accum = h_exit_accum + (w_alive * p_exit_eff) * h_cur.float()
            w_alive = w_alive * (1.0 - p_exit_eff)

            # Conditional UP / DOWN move weights among continuing probability mass
            p_move = (p_up + p_down).clamp(min=1e-6)
            w_up = p_up / p_move
            w_down = p_down / p_move

            # Cursor-conditioned per-block emphasis (strictly positive around 1.0 -> healthy grads to all blocks!)
            block_scales = 1.0 + float(self.cfg.cursor_mod_scale) * (cursor - (1.0 / float(M)))  # [B, L, M]

            # --- 1. DOWN BRANCH: Top-Down Predictive-Coding Reverse Sweep (Blocks M-1 -> 0) ---
            down_p_idx = 2 * s
            down_rem_idx = max(0, 2 * (S - 1 - s) + 1)
            self._set_core_pass_context(down_p_idx, down_rem_idx, max_slot)
            pcache_down = past_key_values.pass_caches[2 * s] if past_key_values is not None else None

            u = h_cur
            rev_states: list[torch.Tensor | None] = [None] * n_core
            rev_deltas: list[torch.Tensor | None] = [None] * n_core

            for b in range(M - 1, -1, -1):
                b_start, b_end = self.blocks[b]
                b_scale = block_scales[..., b : b + 1]  # [B, L, 1]
                for ci in range(b_end - 1, b_start - 1, -1):
                    lid = self.cfg.core_start + ci
                    rmixer = self.reverse_mixers[ci]
                    h_bot = cur_fwd[ci]
                    if ckpt:
                        def _rev_step(
                            cur_u, cur_hb, cur_bs, _lid=lid, _rm=rmixer, _pi=down_p_idx, _ri=down_rem_idx
                        ):
                            self._set_core_lora_active(True)
                            self._set_core_pass_context(_pi, _ri, max_slot)
                            h_rev = self._run_layer(_lid, cur_u, masks, pos_emb, pos_ids, None, False)
                            _u_raw, d_raw = _rm(cur_hb, cur_u, h_rev - cur_u, _pi, _ri, max_slot=max_slot)
                            d_sc = (d_raw.float() * cur_bs).to(cur_hb.dtype)
                            return (cur_hb.float() + d_sc.float()).to(cur_hb.dtype), d_sc

                        u, d_td = torch_checkpoint(_rev_step, u, h_bot, b_scale, use_reentrant=False)
                    else:
                        h_rev = self._run_layer(
                            lid, u, masks, pos_emb, pos_ids, pcache_down, use_cache, cache_position=cache_position
                        )
                        _u_raw, d_raw = rmixer(h_bot, u, h_rev - u, down_p_idx, down_rem_idx, max_slot=max_slot)
                        d_td = (d_raw.float() * b_scale).to(h_bot.dtype)
                        u = (h_bot.float() + d_td.float()).to(h_bot.dtype)
                    rev_states[ci] = u
                    rev_deltas[ci] = d_td

            rev_states_t = [t for t in rev_states if t is not None]
            rev_deltas_t = [t for t in rev_deltas if t is not None]
            h_down = (
                self.rev_coda_bridge(h_cur, rev_states_t[0], down_p_idx, down_rem_idx, max_slot=max_slot)
                + rev_deltas_t[n_core - 1]
            )

            # --- 2. UP BRANCH: Bottom-Up Forward Synthesis Sweep (Blocks 0 -> M-1) ---
            up_p_idx = 2 * s + 1
            up_rem_idx = max(0, 2 * (S - 1 - s))
            self._set_core_pass_context(up_p_idx, up_rem_idx, max_slot)
            pcache_up = past_key_values.pass_caches[2 * s + 1] if past_key_values is not None else None

            x = self.workspace_entry(anchor, h_cur, up_p_idx, up_rem_idx, max_slot=max_slot)
            next_fwd: list[torch.Tensor] = []

            for b in range(M):
                b_start, b_end = self.blocks[b]
                b_scale = block_scales[..., b : b + 1]  # [B, L, 1]
                for ci in range(b_start, b_end):
                    lid = self.cfg.core_start + ci
                    mixer = self.cross_mixers[ci]
                    d_td = rev_deltas_t[ci]
                    r_st = rev_states_t[ci]
                    if self.cfg.rev_skip_unet:
                        x_in = (x.float() + w_down * d_td.float()).to(x.dtype)
                    else:
                        x_in = x
                    next_fwd.append(x_in)
                    if ckpt:
                        def _fwd_step(
                            cur_x, cur_rs, cur_bs, _lid=lid, _mx=mixer, _pi=up_p_idx, _ri=up_rem_idx
                        ):
                            self._set_core_lora_active(True)
                            self._set_core_pass_context(_pi, _ri, max_slot)
                            h_l = self._run_layer(_lid, cur_x, masks, pos_emb, pos_ids, None, False)
                            x_raw = _mx(h_l, cur_rs, _pi, _ri, max_slot=max_slot)
                            return (h_l.float() + cur_bs * (x_raw.float() - h_l.float())).to(h_l.dtype)

                        x = torch_checkpoint(_fwd_step, x_in, r_st, b_scale, use_reentrant=False)
                    else:
                        h_l = self._run_layer(
                            lid, x_in, masks, pos_emb, pos_ids, pcache_up, use_cache, cache_position=cache_position
                        )
                        x_raw = mixer(h_l, r_st, up_p_idx, up_rem_idx, max_slot=max_slot)
                        x = (h_l.float() + b_scale * (x_raw.float() - h_l.float())).to(h_l.dtype)

            h_up = (x + delta_coda) if (delta_coda is not None and self.cfg.rev_skip_unet and s == 0) else x

            # --- 3. Per-Token Soft-Routed UP / DOWN Merge & Soft Cursor Transition ---
            h_next = (w_up * h_up.float() + w_down * h_down.float()).to(s0.dtype)
            next_fwd.append(h_next)
            cur_fwd = next_fwd
            h_cur = h_next

            cursor_down = self._shift_cursor_down(cursor)
            cursor_up = self._shift_cursor_up(cursor)
            cursor = w_down * cursor_down + w_up * cursor_up

            executed_steps += 1
            if s < S - 1:
                core_outs.append(h_cur)

        self._set_core_lora_active(False)

        # Finalize accumulated early-exit states + remaining alive state
        h_final = (h_exit_accum + w_alive * h_cur.float()).to(s0.dtype)
        core_outs.append(h_final)

        p_up_t = torch.stack(p_up_list, dim=-1)          # [B, L, n_rec]
        p_down_t = torch.stack(p_down_list, dim=-1)      # [B, L, n_rec]
        p_exit_t = torch.stack(p_exit_list, dim=-1)      # [B, L, n_rec]
        cursor_t = torch.stack(cursor_list, dim=-2)      # [B, L, n_rec, M]
        hard_act_t = torch.stack(hard_act_list, dim=-1)  # [B, L, n_rec]
        ent_t = torch.stack(ent_list, dim=-1)            # [B, L, n_rec]
        exp_steps_2d = expected_steps.squeeze(-1)        # [B, L]
        ponder_loss = exp_steps_2d.mean() / float(max(1, S))

        eff_skip_sync = bool(
            skip_host_sync or (s0.is_cuda and torch.cuda.is_current_stream_capturing())
        )
        if eff_skip_sync:
            walker_stats: dict[str, Any] = {
                "p_up": p_up_t,
                "p_down": p_down_t,
                "p_exit": p_exit_t,
                "cursor_probs": cursor_t,
                "expected_steps": exp_steps_2d,
                "ponder_loss": ponder_loss,
                "num_walk_steps": int(S),
                "executed_steps": int(executed_steps),
                "hard_actions": hard_act_t,
            }
            return core_outs, walker_stats

        walker_stats = {
            "p_up": p_up_t,
            "p_down": p_down_t,
            "p_exit": p_exit_t,
            "cursor_probs": cursor_t,
            "mean_p_up": float(p_up_t.detach().mean().item()),
            "mean_p_down": float(p_down_t.detach().mean().item()),
            "mean_p_exit": float(p_exit_t.detach().mean().item()),
            "expected_steps": exp_steps_2d,
            "mean_expected_steps": float(exp_steps_2d.detach().mean().item()),
            "ponder_loss": ponder_loss,
            "entropy": float(ent_t.detach().mean().item()),
            "num_walk_steps": int(S),
            "executed_steps": int(executed_steps),
            "hard_actions": hard_act_t,
            "hard_frac_up": float((hard_act_t == LayerWalkController.ACTION_UP).float().mean().item()),
            "hard_frac_down": float((hard_act_t == LayerWalkController.ACTION_DOWN).float().mean().item()),
            "hard_frac_exit": float((hard_act_t == LayerWalkController.ACTION_EXIT).float().mean().item()),
        }
        self._last_walker_summary = {
            "mean_p_up": walker_stats["mean_p_up"],
            "mean_p_down": walker_stats["mean_p_down"],
            "mean_p_exit": walker_stats["mean_p_exit"],
            "mean_expected_steps": walker_stats["mean_expected_steps"],
            "entropy": walker_stats["entropy"],
            "hard_frac_up": walker_stats["hard_frac_up"],
            "hard_frac_down": walker_stats["hard_frac_down"],
            "hard_frac_exit": walker_stats["hard_frac_exit"],
            "executed_steps": walker_stats["executed_steps"],
        }
        return core_outs, walker_stats

    # ------------------------------------------------------------------
    # Training Forward from Detached Frozen Stem (`forward_from_stem`)
    # ------------------------------------------------------------------
    def forward_from_stem(
        self,
        stem: dict[str, Any],
        num_passes: int | None = None,
        logit_slice: slice | None = None,
        deep_supervision: bool = False,
        loop_cd_omega: float | None = None,
        skip_lm_head: bool = False,
        hard_exit_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Execute dynamic UP/DOWN/EXIT walk + Coda with gradients ONLY through walker & Coda."""
        T = int(self.cfg.num_passes if num_passes is None else num_passes)
        if T < 1 or T > self.cfg.max_passes:
            raise ValueError(f"num_passes={T} out of [1, {self.cfg.max_passes}]")

        anchor: torch.Tensor = stem["anchor"]
        s0: torch.Tensor = stem["s0"]
        fwd_states: list[torch.Tensor] = stem["fwd_states"]
        h_draft: torch.Tensor | None = stem.get("h_draft")
        masks = stem["causal_mask_mapping"]
        pos_emb = stem["position_embeddings"]
        pos_ids = stem["position_ids"]
        ckpt = bool(self.training and self.cfg.grad_checkpoint)

        if T == 1:
            self._set_core_lora_active(False)
            self._set_coda_lora_active(False)
            logits, normed = self._run_coda_and_head(
                s0, masks, pos_emb, pos_ids, None, False, logit_slice=logit_slice, ckpt=False,
                skip_lm_head=skip_lm_head,
            )
            return {
                "logits": logits,
                "pass_logits": [logits],
                "pass_hiddens": [normed],
                "core_outs": [s0],
                "hidden": normed,
                "walker_stats": self._empty_walker_stats(s0.shape[0], s0.shape[1], s0.device),
            }

        core_outs, walker_stats = self._run_walker_passes(
            anchor=anchor,
            fwd_states=fwd_states,
            T=T,
            masks=masks,
            pos_emb=pos_emb,
            pos_ids=pos_ids,
            past_key_values=None,
            use_cache=False,
            ckpt=ckpt,
            h_draft=h_draft,
            hard_exit_threshold=hard_exit_threshold,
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
            "walker_stats": walker_stats,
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
        hard_exit_threshold: float | None = None,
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
        self._set_core_lora_active(False)
        self._set_coda_lora_active(False)

        h = embeds
        for lid in range(0, self.cfg.core_start):
            h = self._run_layer(lid, h, masks, pos_emb, pos_ids, main_cache, use_cache, cache_position=cache_position)
        anchor = h

        fwd_states: list[torch.Tensor] = [anchor]
        for lid in range(self.cfg.core_start, self.cfg.core_end):
            h = self._run_layer(lid, h, masks, pos_emb, pos_ids, main_cache, use_cache, cache_position=cache_position)
            fwd_states.append(h)
        s0 = fwd_states[-1]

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
                    "walker_stats": self._empty_walker_stats(s0.shape[0], s0.shape[1], s0.device),
                }

        if T == 1:
            core_outs = [s0]
            walker_stats = self._empty_walker_stats(s0.shape[0], s0.shape[1], s0.device)
        else:
            core_outs, walker_stats = self._run_walker_passes(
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
                hard_exit_threshold=hard_exit_threshold,
                skip_host_sync=(causal_mask_override is not None),
            )

        h_coda_in = self._apply_loopcd_hidden(core_outs, omega=loop_cd_omega)
        S = self._num_walk_steps(T)
        coda_slot = 2 * S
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
            "walker_stats": walker_stats,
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
        """Cached autoregressive decode with exact upfront `_needed_cache_passes(T)` allocation."""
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
                except Exception as _cg_err:
                    print(f"[LayerWalkerQwen3] CUDAGraph fallback to dynamic cache: {_cg_err}", flush=True)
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
            "arch": "layer_walker_qwen3",
            "num_blocks": self.num_blocks,
        }
        if extra_meta:
            meta.update(extra_meta)
        return super().save_loop_adapter(out_dir, extra_meta=meta)


def wrap_with_layer_walker_adapter(
    base_model: nn.Module,
    loop_adapter_dir: str | None = None,
    num_passes: int = 3,
    loop_cd_omega: float = 0.0,
) -> LayerWalkerQwen3:
    """Wrap a frozen Qwen3/PEFT model in `LayerWalkerQwen3` and optionally load saved weights."""
    cfg: LayerWalkerConfig | None = None
    if loop_adapter_dir:
        cfg_p = os.path.join(loop_adapter_dir, "loop_config.json")
        if os.path.exists(cfg_p):
            meta = json.load(open(cfg_p, encoding="utf-8"))
            lc = meta.get("loop_config", meta)
            valid_fields = {f.name for f in dataclasses.fields(LayerWalkerConfig)}
            cfg = LayerWalkerConfig(**{k: v for k, v in lc.items() if k in valid_fields})
    if cfg is None:
        inner = _unwrap_qwen3_causallm(base_model)
        cfg = _default_layer_walker_config_for_layers(int(inner.config.num_hidden_layers))
    cfg.num_passes = int(num_passes)
    cfg.loop_cd_omega = float(loop_cd_omega)
    model = LayerWalkerQwen3(base_model, cfg=cfg)
    model.cfg.num_passes = int(num_passes)
    model.cfg.loop_cd_omega = float(loop_cd_omega)
    if loop_adapter_dir:
        model.load_loop_adapter(loop_adapter_dir)
    model.eval()
    return model
