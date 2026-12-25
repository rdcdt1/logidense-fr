"""Ping-Pong Predictive-Coding Reverse-Flow Looped Qwen3 (`F -> R -> F`).

Standalone radical architecture built cleanly on top of `looped_qwen3.py` primitives
without modifying `looped_qwen3.py` (100% safe alongside live `BL-Unified` runs).

Standard `LoopedQwen3` loops strictly forward with a sharp depth teleport:
    Prelude(0..11) -> [12 -> ... -> 21] --jump--> [12 -> ... -> 21] --jump--> [12 -> ... -> 21] -> Coda(22..35)

`PingPongLoopedQwen3` reverses the direction of computation on every odd pass
(top-down predictive coding / symplectic depth ping-pong):
    Prelude(0..11) -> F_0[12 -> ... -> 21] -> R_1[21 -> 20 -> ... -> 12] -> F_2[12 -> ... -> 21] -> Coda(22..35)

Key mathematical invariants:
  1. Bit-exact `T=1` identity to frozen stock `Qwen3-4B` (at step 0 AND after training).
  2. Bit-exact step-0 identity at ALL depths (`T=1, 2, 3, 4, 5`) via zero-init `ReverseStepMixer`,
     `WorkspaceEntry`, `CrossPassMixer`, and `PassGatedLoRALinear`.
  3. Immediate full-rank step-0 gradient flow into EVERY reverse layer (`21..12`) via layer-aligned
     U-Net top-down skip connections (`delta_td[ci] = u_next - h_bot`), which are identically `0`
     at step 0 but carry unit Jacobian (`I`) into all `ReverseStepMixer` parameters on step 0.
  4. Signed per-channel symplectic gate `g_sym` on `delta_rev = Layer_lid(u) - u`:
     - `g_sym < 0`: backward-Euler / symplectic inverse residual step (`- |g| * f_l(u)`)
     - `g_sym > 0`: top-down additive refinement (`+ |g| * f_l(u)`)
     The optimizer / RLVR learns the exact sign per channel and per layer!
  5. Exact same 3-pass FLOPs and 3-slot KV-cache budget (`LoopedDynamicCache` / `LoopedStaticCache`
     + left-padded batched `CUDAGraph`) as standard `T=3` `LoopedQwen3`.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from typing import Any

import safetensors.torch as st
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
    rms_match,
)


@dataclasses.dataclass
class PingPongConfig(LoopConfig):
    """Configuration for `PingPongLoopedQwen3` (`F -> R -> F` predictive-coding depth)."""

    num_passes: int = 3
    t_max: int = 5
    rev_mixer_rank: int = 48
    rev_skip_unet: bool = True
    coda_feedback: bool = False  # Stage 2: Draft Coda (22..35) -> feed h_35 into top of Reverse Sweep R_1!
    coda_fb_rank: int = 32

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.rev_mixer_rank < 1:
            raise ValueError(f"rev_mixer_rank must be >= 1, got {self.rev_mixer_rank}")
        if self.coda_fb_rank < 1:
            raise ValueError(f"coda_fb_rank must be >= 1, got {self.coda_fb_rank}")


class ReverseStepMixer(nn.Module):
    """Zero-init FP32 top-down predictive-coding & signed symplectic reverse step mixer.

    At reverse layer `lid` (`core_end - 1` down to `core_start`):
        delta_td = g_td  * (rms_match(norm_top(u_top), h_bot) - h_bot)
                 + g_sym * delta_rev
                 + g_mix * low_rank([norm_bot(h_bot), norm_top(u_top)])
        u_next   = h_bot + delta_td

    At step 0 (`g_td = g_sym = g_mix = 0`):
        `delta_td == 0` bit-exactly and `u_next == h_bot` bit-exactly, while every
        parameter (`g_td`, `g_sym`, `g_mix`) receives full-rank non-zero gradient on step 0.
    """

    def __init__(self, hidden: int, rank: int, max_extra_passes: int = 0) -> None:
        super().__init__()
        self.norm_bot = _FP32RMSNorm(hidden)
        self.norm_top = _FP32RMSNorm(hidden)
        eff_rank = min(rank, hidden)
        self.rev_a = nn.Parameter(
            torch.randn(eff_rank, hidden * 2, dtype=torch.float32) * (1.0 / math.sqrt(hidden * 2))
        )
        self.rev_b = nn.Parameter(torch.randn(hidden, eff_rank, dtype=torch.float32) * 1e-3)

        self.g_td_base = nn.Parameter(torch.zeros(hidden, dtype=torch.float32))
        self.g_sym_base = nn.Parameter(torch.zeros(hidden, dtype=torch.float32))
        self.g_mix_base = nn.Parameter(torch.zeros(hidden, dtype=torch.float32))

        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.g_td_pass = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))
            self.g_td_rem = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))
            self.g_sym_pass = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))
            self.g_sym_rem = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))
            self.g_mix_pass = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))
            self.g_mix_rem = nn.Parameter(torch.zeros(max_extra_passes, hidden, dtype=torch.float32))

    def forward(
        self,
        h_bot: torch.Tensor,
        u_top: torch.Tensor,
        delta_rev: torch.Tensor,
        p_idx: int | None = None,
        rem_idx: int | None = None,
        max_slot: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hb = h_bot.float()
        ut = u_top.float()
        nb = self.norm_bot(hb)
        nt = self.norm_top(ut)
        u_hat = rms_match(nt, hb)

        cat = torch.cat([nb, nt], dim=-1)
        lr_delta = F.linear(F.linear(cat, self.rev_a), self.rev_b)

        g_td = self.g_td_base
        g_sym = self.g_sym_base
        g_mix = self.g_mix_base
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            cap = self.g_td_pass.shape[0] - 1
            if max_slot is not None:
                cap = min(cap, max(0, int(max_slot)))
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            g_td = g_td + self.g_td_pass[pi] + self.g_td_rem[ri]
            g_sym = g_sym + self.g_sym_pass[pi] + self.g_sym_rem[ri]
            g_mix = g_mix + self.g_mix_pass[pi] + self.g_mix_rem[ri]

        delta_td = g_td * (u_hat - hb) + g_sym * delta_rev.float() + g_mix * lr_delta
        u_next = (hb + delta_td).to(h_bot.dtype)
        return u_next, delta_td.to(h_bot.dtype)


class PingPongLoopedQwen3(LoopedQwen3):
    """Bidirectional Ping-Pong Predictive-Coding Depth wrapper (`F -> R -> F`) over frozen Qwen3."""

    def __init__(self, base_causallm: nn.Module, cfg: PingPongConfig | None = None) -> None:
        if cfg is None:
            tmp_causallm = base_causallm.get_base_model() if hasattr(base_causallm, "get_base_model") else base_causallm
            nl = int(tmp_causallm.config.num_hidden_layers)
            c0 = max(1, nl // 3)
            c1 = min(nl - 1, max(c0 + 1, c0 + max(1, (nl * 10) // 36)))
            cfg = PingPongConfig(
                core_start=c0,
                core_end=c1,
                coda_lora_layers=min(6, nl - c1),
            )
        elif not isinstance(cfg, PingPongConfig):
            d = cfg.to_dict()
            cfg = PingPongConfig.from_dict(d)

        super().__init__(base_causallm, cfg=cfg)
        self.cfg: PingPongConfig = cfg

        dev = next(self.causallm.parameters()).device
        max_ep = cfg.max_extra_passes if cfg.per_pass_conditioning else 0
        n_core = cfg.core_end - cfg.core_start

        self.reverse_mixers = nn.ModuleList(
            [ReverseStepMixer(self.hidden_size, cfg.rev_mixer_rank, max_ep).to(dev) for _ in range(n_core)]
        )
        # Bridge used ONLY when T is even (e.g., T=2 or T=4, ending on a reverse pass R)
        # to project bottom-of-core top-down state back to layer-`core_end` Coda space cleanly.
        self.rev_coda_bridge = WorkspaceEntry(self.hidden_size, cfg.rev_mixer_rank, max_ep).to(dev)
        # Stage 2: Coda-to-Core Draft Answer Feedback bridge (feeds layer-35 draft h_draft into top of R_1)
        self.coda_feedback_bridge: WorkspaceEntry | None = (
            WorkspaceEntry(self.hidden_size, cfg.coda_fb_rank, max_ep).to(dev) if cfg.coda_feedback else None
        )

    def loop_named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        out = super().loop_named_parameters()
        seen = {id(p) for _, p in out}
        extras: list[tuple[str, nn.Module]] = [
            ("reverse_mixers", self.reverse_mixers),
            ("rev_coda_bridge", self.rev_coda_bridge),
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
    def reverse_flow_diagnostics(self) -> dict[str, Any]:
        """Inspect learned signed symplectic (`g_sym`), top-down (`g_td`), and coda-feedback gates."""
        layers_diag: list[dict[str, float | int]] = []
        for ci, rm in enumerate(self.reverse_mixers):
            lid = self.cfg.core_start + ci
            gsym = rm.g_sym_base.detach().float()
            gtd = rm.g_td_base.detach().float()
            gmix = rm.g_mix_base.detach().float()
            layers_diag.append({
                "layer": lid,
                "g_sym_mean": float(gsym.mean().item()),
                "g_sym_abs_mean": float(gsym.abs().mean().item()),
                "g_sym_frac_neg": float((gsym < 0).float().mean().item()),
                "g_td_abs_mean": float(gtd.abs().mean().item()),
                "g_mix_abs_mean": float(gmix.abs().mean().item()),
            })
        out: dict[str, Any] = {
            "core_span": [self.cfg.core_start, self.cfg.core_end],
            "coda_feedback": bool(self.cfg.coda_feedback),
            "layers": layers_diag,
            "overall_g_sym_mean": float(sum(d["g_sym_mean"] for d in layers_diag) / max(1, len(layers_diag))),
            "overall_g_sym_frac_neg": float(sum(d["g_sym_frac_neg"] for d in layers_diag) / max(1, len(layers_diag))),
            "overall_g_td_abs": float(sum(d["g_td_abs_mean"] for d in layers_diag) / max(1, len(layers_diag))),
        }
        if self.coda_feedback_bridge is not None:
            gs = self.coda_feedback_bridge.g_state_base.detach().float()
            gm = self.coda_feedback_bridge.g_mix_base.detach().float()
            out["coda_fb_g_state_mean"] = float(gs.mean().item())
            out["coda_fb_g_state_abs_mean"] = float(gs.abs().mean().item())
            out["coda_fb_g_mix_abs_mean"] = float(gm.abs().mean().item())
        return out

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
            # Run frozen Coda (layers core_end..num_layers-1) ONCE to get full-seq draft h_35 + ref_logits!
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
        """Run alternating `R_1 (21->12), F_2 (12->21), ...` passes (optionally seeded by Draft Coda `h_draft`)."""
        n_core = self.cfg.core_end - self.cfg.core_start
        max_slot = self.cfg.max_trained_slot
        cur_fwd = list(fwd_states)  # len = n_core + 1; cur_fwd[0] = entry, cur_fwd[n_core] = top
        core_outs: list[torch.Tensor] = [cur_fwd[n_core]]

        rev_states: list[torch.Tensor] = [cur_fwd[i] for i in range(n_core)]
        rev_deltas: list[torch.Tensor] = [torch.zeros_like(cur_fwd[i]) for i in range(n_core)]
        delta_coda: torch.Tensor | None = None

        self._set_core_lora_active(True)
        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p
            self._set_core_pass_context(p_idx, rem_idx, max_slot)
            pcache = past_key_values.pass_caches[p - 1] if past_key_values is not None else None

            if (p % 2) == 1:
                # --- ODD PASS: REVERSE TOP-DOWN PREDICTIVE-CODING SWEEP (core_end - 1 -> core_start) ---
                if self.cfg.coda_feedback and self.coda_feedback_bridge is not None and h_draft is not None:
                    u_fb = self.coda_feedback_bridge(cur_fwd[n_core], h_draft, p_idx, rem_idx, max_slot=max_slot)
                    delta_coda = u_fb - cur_fwd[n_core]
                    u = u_fb
                else:
                    u = cur_fwd[n_core]
                new_rev_states: list[torch.Tensor | None] = [None] * n_core
                new_rev_deltas: list[torch.Tensor | None] = [None] * n_core

                for ci in range(n_core - 1, -1, -1):
                    lid = self.cfg.core_start + ci
                    rmixer = self.reverse_mixers[ci]
                    h_bot = cur_fwd[ci]
                    if ckpt:
                        def _rev_step(cur_u, cur_hb, _lid=lid, _rm=rmixer, _pi=p_idx, _ri=rem_idx):
                            self._set_core_lora_active(True)
                            self._set_core_pass_context(_pi, _ri, max_slot)
                            h_rev = self._run_layer(_lid, cur_u, masks, pos_emb, pos_ids, None, False)
                            return _rm(cur_hb, cur_u, h_rev - cur_u, _pi, _ri, max_slot=max_slot)
                        u, d_td = torch_checkpoint(_rev_step, u, h_bot, use_reentrant=False)
                    else:
                        h_rev = self._run_layer(
                            lid, u, masks, pos_emb, pos_ids, pcache, use_cache, cache_position=cache_position
                        )
                        u, d_td = rmixer(h_bot, u, h_rev - u, p_idx, rem_idx, max_slot=max_slot)
                    new_rev_states[ci] = u
                    new_rev_deltas[ci] = d_td

                rev_states = [t for t in new_rev_states if t is not None]
                rev_deltas = [t for t in new_rev_deltas if t is not None]

                # If T is even and ends on this reverse sweep, project cleanly to layer-`core_end` Coda space.
                if p == T - 1:
                    s_rev_coda = (
                        self.rev_coda_bridge(cur_fwd[n_core], rev_states[0], p_idx, rem_idx, max_slot=max_slot)
                        + rev_deltas[n_core - 1]
                    )
                    if delta_coda is not None:
                        s_rev_coda = s_rev_coda + delta_coda
                    core_outs.append(s_rev_coda)
            else:
                # --- EVEN PASS: FORWARD SYNTHESIS SWEEP (core_start -> core_end - 1) WITH U-NET TOP-DOWN SKIPS ---
                x = self.workspace_entry(anchor, cur_fwd[n_core], p_idx, rem_idx, max_slot=max_slot)
                next_fwd: list[torch.Tensor] = []

                for ci in range(n_core):
                    lid = self.cfg.core_start + ci
                    mixer = self.cross_mixers[ci]
                    d_td = rev_deltas[ci]
                    r_st = rev_states[ci]
                    x_in = (x + d_td) if self.cfg.rev_skip_unet else x
                    next_fwd.append(x_in)
                    if ckpt:
                        def _fwd_step(cur_x, cur_rs, _lid=lid, _mx=mixer, _pi=p_idx, _ri=rem_idx):
                            self._set_core_lora_active(True)
                            self._set_core_pass_context(_pi, _ri, max_slot)
                            h_l = self._run_layer(_lid, cur_x, masks, pos_emb, pos_ids, None, False)
                            return _mx(h_l, cur_rs, _pi, _ri, max_slot=max_slot)
                        x = torch_checkpoint(_fwd_step, x_in, r_st, use_reentrant=False)
                    else:
                        h_l = self._run_layer(
                            lid, x_in, masks, pos_emb, pos_ids, pcache, use_cache, cache_position=cache_position
                        )
                        x = mixer(h_l, r_st, p_idx, rem_idx, max_slot=max_slot)

                if delta_coda is not None and self.cfg.rev_skip_unet:
                    x = x + delta_coda
                next_fwd.append(x)
                cur_fwd = next_fwd
                core_outs.append(x)

        self._set_core_lora_active(False)
        return core_outs

    def forward_from_stem(
        self,
        stem: dict[str, Any],
        num_passes: int | None = None,
        logit_slice: slice | None = None,
        deep_supervision: bool = False,
        loop_cd_omega: float | None = None,
        skip_lm_head: bool = False,
    ) -> dict[str, Any]:
        """Execute ping-pong passes `p = 1..T-1` + Coda with gradients ONLY through loop passes & Coda."""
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
            }

        core_outs = self._run_pingpong_passes(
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

        need_cache_passes = (T + 1) if (self.cfg.coda_feedback and T > 1) else T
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

        # Prelude + Pass-0 Core (100% frozen -> bit-exact T=1!)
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
            # Draft Coda (22..35, frozen, in `main_cache`) -> produces draft answer state `h_draft`!
            hc = s0
            for lid in range(self.cfg.core_end, self.num_layers):
                hc = self._run_layer(lid, hc, masks, pos_emb, pos_ids, main_cache, use_cache, cache_position=cache_position)
            h_draft = self.qwen_model.norm(hc)

            if T == 1:
                # Zero wasted compute at T=1: Draft Coda IS the exact bit-exact T=1 output!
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
        else:
            core_outs = self._run_pingpong_passes(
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

        h_coda_in = self._apply_loopcd_hidden(core_outs, omega=loop_cd_omega)
        # When `coda_feedback=True` and `T>1`, Draft Coda already wrote `main_cache` layers 22..35,
        # so Final Coda uses dedicated `pass_caches[T - 1]` -> zero double-write to StaticLayer/DynamicCache!
        coda_cache = (
            past_key_values.pass_caches[T - 1]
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

    def save_loop_adapter(self, out_dir: str, extra_meta: dict[str, Any] | None = None) -> str:
        meta = {"arch": "pingpong_looped_qwen3"}
        if extra_meta:
            meta.update(extra_meta)
        return super().save_loop_adapter(out_dir, extra_meta=meta)


def wrap_with_pingpong_adapter(
    base_model: nn.Module,
    loop_adapter_dir: str | None = None,
    num_passes: int = 3,
    loop_cd_omega: float = 0.0,
) -> PingPongLoopedQwen3:
    """Wrap a frozen Qwen3/PEFT model in `PingPongLoopedQwen3` and optionally load saved weights."""
    cfg: PingPongConfig | None = None
    if loop_adapter_dir:
        cfg_p = os.path.join(loop_adapter_dir, "loop_config.json")
        if os.path.exists(cfg_p):
            meta = json.load(open(cfg_p, encoding="utf-8"))
            lc = meta.get("loop_config", meta)
            valid_fields = {f.name for f in dataclasses.fields(PingPongConfig)}
            cfg = PingPongConfig(**{k: v for k, v in lc.items() if k in valid_fields})
    if cfg is not None:
        cfg.num_passes = int(num_passes)
        cfg.loop_cd_omega = float(loop_cd_omega)
    model = PingPongLoopedQwen3(base_model, cfg=cfg)
    model.cfg.num_passes = int(num_passes)
    model.cfg.loop_cd_omega = float(loop_cd_omega)
    if loop_adapter_dir:
        model.load_loop_adapter(loop_adapter_dir)
    return model
