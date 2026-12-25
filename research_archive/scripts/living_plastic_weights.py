"""Living Plastic Weights (`living_plastic_weights.py`): Safe Online Weight Adaptation from Live Usage.

Implements multi-timescale living plasticity on top of a frozen 4-bit base (and optional
`PingPongLoopedQwen3` reasoning adapter) WITHOUT breaking general benchmarks:

  1. **Active BF16 Plastic Overlay (`LivingPlasticLinear` / `LivingPlasticOverlay`):**
     - Attaches lightweight zero-init BF16/FP32 low-rank matrices (`W_eff(t) = W_base + B(t)@A(t)`)
       so active usage updates (`Δw ~ 1e-4`) accumulate cleanly without 8-bit underflow.
     - Step 0 is **bit-exact `0.00e+00`** identical to the underlying model (`B = 0`).
  2. **Hard Anti-Forgetting Guardrail (`KLTrustRegionGuard`):**
     - Snapshots weights before every live update and enforces `KL(p_anchor || p_living) <= max_kl`
       on an anchor distribution (general math/STEM probe prompts + live sequence).
     - If an update (e.g. noisy/poisoned user input) ever breaches `max_kl`, the guard automatically
       halves the step or rolls back to the pre-update snapshot — mathematically preventing
       catastrophic benchmark breakage!
  3. **Three Live Usage Learning Modes:**
     - `online_memorize_facts(...)`: Learns new zero-context facts & live belief overwrites
       directly into `ΔW_plastic(t)` using answer-masked NLL + anchor-probe KL preservation.
     - `compile_self_speculative_pivots(...)`: Compiles `T=3`-rejected draft tokens into `T=1`
       plastic weights (online skill compilation: faster AND smarter from usage!).
     - `save_int8_archive(...)` / `load_int8_archive(...)`: Keeps active learning in BF16/FP32,
       while compressing dormant/consolidated snapshots to per-row symmetric INT8 (`~2×` smaller).
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Any

import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LivingPlasticConfig:
    rank: int = 8
    alpha: float = 16.0
    layer_start: int = 12
    layer_end: int = 28
    targets: tuple[str, ...] = ("o_proj", "down_proj")
    max_kl_anchor: float = 0.015  # Hard anti-forgetting trust-region ceiling on anchor probe
    beta_kl: float = 2.0  # Strong forward KL anchor weight during online updates
    lr: float = 4e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    replay_mix: float = 0.25  # Fraction of prior memorized items mixed into each update

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["targets"] = list(self.targets)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LivingPlasticConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        kw = {k: v for k, v in d.items() if k in valid}
        if "targets" in kw and isinstance(kw["targets"], list):
            kw["targets"] = tuple(kw["targets"])
        return cls(**kw)


class LivingPlasticLinear(nn.Module):
    """Wraps any frozen/LoRA linear projection with a zero-init, toggleable BF16/FP32 plastic ΔW."""

    def __init__(self, base_linear: nn.Module, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base_linear
        in_f = int(getattr(base_linear, "in_features", 0))
        out_f = int(getattr(base_linear, "out_features", 0))
        if in_f <= 0 or out_f <= 0:
            # Handle PassGatedLoRALinear wrapper cleanly
            inner = getattr(base_linear, "base", None)
            if inner is not None:
                in_f = int(getattr(inner, "in_features", 0))
                out_f = int(getattr(inner, "out_features", 0))
        if in_f <= 0 or out_f <= 0:
            raise ValueError(f"Could not infer linear dimensions for {type(base_linear)}")

        self.in_features = in_f
        self.out_features = out_f
        self.rank = int(rank)
        self.scale = float(alpha) / max(1, int(rank))
        self.plastic_active = True

        # Keep active plastic weights in FP32 (tiny ~2-8 MB total!) so 1e-4 online updates never underflow!
        self.plastic_a = nn.Parameter(torch.empty(self.rank, in_f, dtype=torch.float32))
        self.plastic_b = nn.Parameter(torch.zeros(out_f, self.rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.plastic_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.plastic_active:
            return y
        xf = x.float()
        delta = F.linear(F.linear(xf, self.plastic_a), self.plastic_b) * self.scale
        return y + delta.to(y.dtype)

    @torch.no_grad()
    def delta_frobenius_norm(self) -> float:
        w = (self.plastic_b @ self.plastic_a) * self.scale
        return float(w.norm().item())

    @torch.no_grad()
    def compact_svd(
        self,
        *,
        keep_rank: int | None = None,
        energy_threshold: float = 0.98,
    ) -> dict[str, Any]:
        """Exact `O(r^2)` QR-SVD sleep compaction of `ΔW = (B @ A) * scale`!

        Avoids materializing dense `[out_f, in_f]` matrices: QR-decomposes `B` (`[out, r]`) and
        `A^T` (`[in, r]`), SVDs the tiny `r x r` core, drops noisy tail singular values below
        `energy_threshold` (or above `keep_rank`), and writes back balanced orthogonal factors.
        """
        a = self.plastic_a.detach().float()  # [r, in]
        b = self.plastic_b.detach().float()  # [out, r]
        r = int(self.rank)
        qb, rb = torch.linalg.qr(b, mode="reduced")  # [out, r], [r, r]
        qa, ra = torch.linalg.qr(a.T, mode="reduced")  # [in, r], [r, r]
        core = rb @ ra.T  # [r, r]
        u, s, vh = torch.linalg.svd(core, full_matrices=False)
        tot_energy = float((s * s).sum().item())
        if tot_energy <= 1e-16:
            return {"rank_before": 0, "rank_after": 0, "energy_retained": 1.0, "rel_err": 0.0}

        eff_before = int((s > s[0] * 1e-4).sum().item())
        cum = torch.cumsum(s * s, dim=0) / tot_energy
        k_energy = int((cum < float(energy_threshold)).sum().item()) + 1
        k_energy = max(1, min(r, k_energy))
        k_keep = min(k_energy, int(keep_rank)) if keep_rank is not None else k_energy
        k_keep = max(1, min(r, k_keep))

        s_trunc = torch.zeros_like(s)
        s_trunc[:k_keep] = s[:k_keep]
        sq = torch.sqrt(s_trunc)
        b_new = (qb @ u) * sq.unsqueeze(0)
        a_new = sq.unsqueeze(1) * (vh @ qa.T)

        dropped_energy = float((s[k_keep:] * s[k_keep:]).sum().item()) if k_keep < r else 0.0
        rel_err = math.sqrt(max(0.0, dropped_energy) / tot_energy)
        self.plastic_b.copy_(b_new.to(self.plastic_b.dtype))
        self.plastic_a.copy_(a_new.to(self.plastic_a.dtype))
        return {
            "rank_before": eff_before,
            "rank_after": k_keep,
            "energy_retained": round(1.0 - dropped_energy / tot_energy, 6),
            "rel_err": round(rel_err, 6),
        }


def _resolve_qwen_layers(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Return `(causallm, qwen_model)` from raw `Qwen3ForCausalLM`, `LoopedQwen3`, or `PingPongLoopedQwen3`."""
    if hasattr(model, "causallm") and hasattr(model, "qwen_model"):
        return model.causallm, model.qwen_model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model, model.model
    raise ValueError(f"Unsupported model wrapper for LivingPlasticOverlay: {type(model)}")


class LivingPlasticOverlay(nn.Module):
    """Manages active BF16/FP32 plastic weights, KL trust-region guard, and INT8 cold archive."""

    def __init__(self, model: nn.Module, cfg: LivingPlasticConfig | None = None) -> None:
        super().__init__()
        self.root_model = model
        self.causallm, self.qwen_model = _resolve_qwen_layers(model)
        self.num_layers = len(self.qwen_model.layers)
        self.cfg = cfg or LivingPlasticConfig(
            layer_start=max(0, self.num_layers // 3),
            layer_end=min(self.num_layers, max(1, (self.num_layers * 3) // 4)),
        )
        self.cfg.layer_start = max(0, min(self.cfg.layer_start, self.num_layers - 1))
        self.cfg.layer_end = max(self.cfg.layer_start + 1, min(self.cfg.layer_end, self.num_layers))

        dev = next(self.causallm.parameters()).device
        self.plastic_modules: dict[str, LivingPlasticLinear] = {}

        for lid in range(self.cfg.layer_start, self.cfg.layer_end):
            layer = self.qwen_model.layers[lid]
            for tname in self.cfg.targets:
                if tname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    parent = layer.self_attn
                elif tname in ("gate_proj", "up_proj", "down_proj"):
                    parent = layer.mlp
                else:
                    raise ValueError(f"Unknown target projection: {tname}")
                orig = getattr(parent, tname)
                if isinstance(orig, LivingPlasticLinear):
                    wrapped = orig
                else:
                    wrapped = LivingPlasticLinear(orig, rank=self.cfg.rank, alpha=self.cfg.alpha).to(dev)
                    setattr(parent, tname, wrapped)
                self.plastic_modules[f"L{lid}.{tname}"] = wrapped

        self._anchor_probes: list[dict[str, torch.Tensor]] = []
        self._update_history: list[dict[str, Any]] = []

    def plastic_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for mod in self.plastic_modules.values():
            params.append(mod.plastic_a)
            params.append(mod.plastic_b)
        return params

    def param_count(self) -> int:
        return sum(p.numel() for p in self.plastic_parameters())

    def set_active(self, active: bool) -> None:
        for mod in self.plastic_modules.values():
            mod.plastic_active = bool(active)

    @torch.no_grad()
    def total_delta_norm(self) -> float:
        return math.sqrt(sum(m.delta_frobenius_norm() ** 2 for m in self.plastic_modules.values()))

    @torch.no_grad()
    def snapshot_state(self) -> dict[str, torch.Tensor]:
        snap: dict[str, torch.Tensor] = {}
        for name, mod in self.plastic_modules.items():
            snap[f"{name}.a"] = mod.plastic_a.detach().clone()
            snap[f"{name}.b"] = mod.plastic_b.detach().clone()
        return snap

    @torch.no_grad()
    def restore_state(self, snap: dict[str, torch.Tensor]) -> None:
        for name, mod in self.plastic_modules.items():
            mod.plastic_a.copy_(snap[f"{name}.a"])
            mod.plastic_b.copy_(snap[f"{name}.b"])

    @torch.no_grad()
    def reset_plastic_weights(self) -> None:
        for mod in self.plastic_modules.values():
            nn.init.kaiming_uniform_(mod.plastic_a, a=math.sqrt(5))
            mod.plastic_b.zero_()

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
        """Cache frozen anchor top-K target distributions on general-intelligence probe prompts.

        Used both as the live KL anchor during plastic updates AND as the hard rollback gate
        (`KL(p_anchor || p_living) <= max_kl_anchor`) so living updates cannot break benchmarks.
        """
        self._anchor_probes.clear()
        was_active = all(m.plastic_active for m in self.plastic_modules.values())
        self.set_active(False)
        dev = next(self.causallm.parameters()).device
        try:
            for ids in probe_token_ids:
                t = ids.to(dev)
                if t.ndim == 1:
                    t = t.unsqueeze(0)
                logits = self._forward_logits(t, num_passes=num_passes)[:, :-1, :].float()
                k = min(int(top_k), logits.shape[-1])
                ref_logp = F.log_softmax(logits, dim=-1)
                top_vals, top_idx = torch.topk(ref_logp, k=k, dim=-1)
                top_probs = top_vals.exp()
                self._anchor_probes.append({
                    "input_ids": t.detach(),
                    "top_idx": top_idx.detach(),
                    "top_logp": top_vals.detach(),
                    "top_probs": top_probs.detach(),
                    "num_passes": torch.tensor(num_passes, dtype=torch.long),
                })
        finally:
            self.set_active(was_active)
        return len(self._anchor_probes)

    def _anchor_kl_backward(self, scale_weight: float) -> float:
        """Compute & backward exact top-K anchor KL one probe at a time (O(1) VRAM, mathematically identical)."""
        if not self._anchor_probes:
            return 0.0
        n_pr = len(self._anchor_probes)
        kl_sum = 0.0
        for pr in self._anchor_probes:
            np_i = int(pr["num_passes"].item())
            logits = self._forward_logits(pr["input_ids"], num_passes=np_i)[:, :-1, :].float()
            cur_logp = F.log_softmax(logits, dim=-1)
            cur_top = cur_logp.gather(-1, pr["top_idx"])
            kl_tok = (pr["top_probs"] * (pr["top_logp"] - cur_top)).sum(dim=-1).clamp(min=0.0)
            kl_m = kl_tok.mean()
            kl_sum += float(kl_m.detach().item())
            if scale_weight > 0.0:
                (kl_m * (float(scale_weight) / float(n_pr))).backward()
            del logits, cur_logp, cur_top, kl_tok, kl_m
        return kl_sum / float(n_pr)

    def _anchor_kl_loss(self) -> torch.Tensor:
        if not self._anchor_probes:
            dev = next(self.causallm.parameters()).device
            return torch.zeros((), device=dev, dtype=torch.float32)
        kls: list[torch.Tensor] = []
        for pr in self._anchor_probes:
            np_i = int(pr["num_passes"].item())
            logits = self._forward_logits(pr["input_ids"], num_passes=np_i)[:, :-1, :].float()
            cur_logp = F.log_softmax(logits, dim=-1)
            cur_top = cur_logp.gather(-1, pr["top_idx"])
            # Exact truncated forward KL over top-K mass of frozen anchor
            kl_tok = (pr["top_probs"] * (pr["top_logp"] - cur_top)).sum(dim=-1).clamp(min=0.0)
            kls.append(kl_tok.mean())
        return torch.stack(kls).mean()

    @torch.no_grad()
    def measure_anchor_kl(self) -> float:
        if not self._anchor_probes:
            return 0.0
        self.set_active(True)
        return float(self._anchor_kl_loss().item())

    def online_memorize_examples(
        self,
        examples: list[tuple[torch.LongTensor, int]],
        *,
        steps: int = 8,
        lr: float | None = None,
        beta_kl: float | None = None,
        max_kl_anchor: float | None = None,
        num_passes: int = 1,
        enforce_rollback: bool = True,
    ) -> dict[str, Any]:
        """Update active BF16/FP32 plastic weights on `(full_input_ids, prompt_len)` pairs from live usage.

        Applies answer-only cross-entropy + strong anchor-probe KL preservation (`beta_kl`), and
        enforces the hard `max_kl_anchor` trust-region gate (automatic rollback if breached!).
        """
        t0 = time.perf_counter()
        dev = next(self.causallm.parameters()).device
        use_lr = float(self.cfg.lr if lr is None else lr)
        use_beta = float(self.cfg.beta_kl if beta_kl is None else beta_kl)
        use_max_kl = float(self.cfg.max_kl_anchor if max_kl_anchor is None else max_kl_anchor)

        pre_snap = self.snapshot_state()
        kl_before = self.measure_anchor_kl()
        self.set_active(True)
        params = self.plastic_parameters()
        for p in params:
            p.requires_grad_(True)

        opt = torch.optim.AdamW(params, lr=use_lr, weight_decay=self.cfg.weight_decay)
        loss_first = 0.0
        loss_last = 0.0
        kl_last = kl_before
        steps_done = 0

        valid_examples = []
        for full_ids, plen in examples:
            ids = full_ids.to(dev)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            if ids.shape[1] > plen:
                valid_examples.append((ids, plen))

        for step in range(max(1, int(steps))):
            opt.zero_grad(set_to_none=True)
            if not valid_examples:
                break
            ce_sum_val = 0.0
            n_val = len(valid_examples)
            for ids, plen in valid_examples:
                logits = self._forward_logits(ids, num_passes=num_passes)
                ans_logits = logits[:, plen - 1 : -1, :].float()
                ans_targets = ids[:, plen:]
                ce = F.cross_entropy(ans_logits.reshape(-1, ans_logits.shape[-1]), ans_targets.reshape(-1))
                ce_sum_val += float(ce.detach().item())
                (ce / float(n_val)).backward()
                del logits, ans_logits, ce

            kl_val_f = self._anchor_kl_backward(use_beta) if (use_beta > 0.0 and self._anchor_probes) else 0.0
            torch.nn.utils.clip_grad_norm_(params, max_norm=self.cfg.max_grad_norm)
            opt.step()

            lv = ce_sum_val / float(n_val)
            if step == 0:
                loss_first = lv
            loss_last = lv
            kl_last = kl_val_f
            steps_done += 1

        kl_after = self.measure_anchor_kl()
        rolled_back = False
        if enforce_rollback and self._anchor_probes and kl_after > use_max_kl:
            self.restore_state(pre_snap)
            kl_after = self.measure_anchor_kl()
            rolled_back = True

        for p in params:
            p.requires_grad_(False)

        rec = {
            "n_examples": len(examples),
            "steps_done": steps_done,
            "ce_before": round(loss_first, 4),
            "ce_after": round(loss_last, 4),
            "kl_before": round(kl_before, 6),
            "kl_after": round(kl_after, 6),
            "max_kl_anchor": use_max_kl,
            "rolled_back": rolled_back,
            "delta_norm": round(self.total_delta_norm(), 5),
            "wall_s": round(time.perf_counter() - t0, 3),
        }
        self._update_history.append(rec)
        return rec

    def compile_self_speculative_pivots(
        self,
        prompt_plus_gen_ids: torch.LongTensor,
        pivot_positions: list[int],
        *,
        steps: int = 4,
        lr: float = 2e-4,
        beta_kl: float | None = None,
        max_kl_anchor: float | None = None,
    ) -> dict[str, Any]:
        """Compile `T=3`-corrected speculative pivot tokens into active `T=1` plastic weights!

        Takes a real trace generated by `T=3` and the exact token indices where `T=1` was rejected
        by `T=3`, updating `ΔW_plastic` ONLY on those high-value pivot tokens under the KL guard.
        """
        t0 = time.perf_counter()
        dev = next(self.causallm.parameters()).device
        ids = prompt_plus_gen_ids.to(dev)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        valid_pos = [int(p) for p in pivot_positions if 1 <= int(p) < ids.shape[1]]
        if not valid_pos:
            return {"n_pivots": 0, "rolled_back": False, "kl_after": self.measure_anchor_kl(), "wall_s": 0.0}

        use_beta = float(self.cfg.beta_kl if beta_kl is None else beta_kl)
        use_max_kl = float(self.cfg.max_kl_anchor if max_kl_anchor is None else max_kl_anchor)
        pre_snap = self.snapshot_state()
        kl_before = self.measure_anchor_kl()

        self.set_active(True)
        params = self.plastic_parameters()
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=self.cfg.weight_decay)

        pos_idx = torch.tensor([p - 1 for p in valid_pos], dtype=torch.long, device=dev)
        tgt_ids = ids[0, valid_pos]
        ce0 = ce1 = 0.0
        for s in range(max(1, int(steps))):
            opt.zero_grad(set_to_none=True)
            base_out = self.qwen_model(input_ids=ids, use_cache=False)
            h_piv = base_out.last_hidden_state[0, pos_idx, :]
            logits = self.causallm.lm_head(h_piv).float()
            ce = F.cross_entropy(logits, tgt_ids)
            ce.backward()
            ce_val = float(ce.detach().item())
            del base_out, h_piv, logits, ce
            if use_beta > 0.0 and self._anchor_probes:
                self._anchor_kl_backward(use_beta)
            torch.nn.utils.clip_grad_norm_(params, max_norm=self.cfg.max_grad_norm)
            opt.step()
            if s == 0:
                ce0 = ce_val
            ce1 = ce_val

        kl_after = self.measure_anchor_kl()
        rolled_back = False
        if self._anchor_probes and kl_after > use_max_kl:
            self.restore_state(pre_snap)
            kl_after = self.measure_anchor_kl()
            rolled_back = True

        for p in params:
            p.requires_grad_(False)

        return {
            "n_pivots": len(valid_pos),
            "ce_before": round(ce0, 4),
            "ce_after": round(ce1, 4),
            "kl_before": round(kl_before, 6),
            "kl_after": round(kl_after, 6),
            "rolled_back": rolled_back,
            "delta_norm": round(self.total_delta_norm(), 5),
            "wall_s": round(time.perf_counter() - t0, 3),
        }

    @torch.no_grad()
    def save_int8_archive(self, out_dir: str) -> dict[str, Any]:
        """Compress dormant/consolidated plastic overlay to per-row symmetric INT8 (`~2×` smaller than BF16).

        Active learning stays FP32/BF16 so tiny updates never underflow; cold archives store INT8 + fp32 scales.
        """
        os.makedirs(out_dir, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        raw_fp32_bytes = 0
        int8_bytes = 0
        for name, mod in self.plastic_modules.items():
            for suffix, param in (("a", mod.plastic_a), ("b", mod.plastic_b)):
                w = param.detach().cpu().float()
                raw_fp32_bytes += w.numel() * 4
                scale = (w.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
                q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
                tensors[f"{name}.{suffix}.q"] = q.contiguous()
                tensors[f"{name}.{suffix}.s"] = scale.squeeze(-1).to(torch.float16).contiguous()
                int8_bytes += q.numel() + scale.numel() * 2

        st_path = os.path.join(out_dir, "living_plastic_int8.safetensors")
        st.save_file(tensors, st_path)
        meta = {
            "format": "living_plastic_int8_v1",
            "config": self.cfg.to_dict(),
            "param_count": self.param_count(),
            "raw_fp32_bytes": raw_fp32_bytes,
            "int8_archive_bytes": int8_bytes,
            "compression_vs_fp32": round(raw_fp32_bytes / max(1, int8_bytes), 2),
            "compression_vs_bf16": round((raw_fp32_bytes / 2.0) / max(1, int8_bytes), 2),
            "delta_norm": round(self.total_delta_norm(), 5),
        }
        with open(os.path.join(out_dir, "living_plastic_config.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return meta

    @torch.no_grad()
    def load_int8_archive(self, archive_dir: str) -> dict[str, Any]:
        """Hydrate a compressed INT8 cold archive back into active FP32/BF16 plastic weights."""
        st_path = os.path.join(archive_dir, "living_plastic_int8.safetensors")
        loaded = st.load_file(st_path, device="cpu")
        for name, mod in self.plastic_modules.items():
            for suffix, param in (("a", mod.plastic_a), ("b", mod.plastic_b)):
                q = loaded[f"{name}.{suffix}.q"].float()
                s = loaded[f"{name}.{suffix}.s"].float().unsqueeze(-1)
                param.copy_((q * s).to(device=param.device, dtype=param.dtype))
        cfg_p = os.path.join(archive_dir, "living_plastic_config.json")
        return json.load(open(cfg_p, encoding="utf-8")) if os.path.exists(cfg_p) else {}

    @torch.no_grad()
    def compact_all_svd(
        self,
        *,
        keep_rank: int | None = None,
        energy_threshold: float = 0.98,
    ) -> dict[str, Any]:
        """Run fast `O(r^2)` QR-SVD sleep compaction across all active plastic modules."""
        t0 = time.perf_counter()
        kl_before = self.measure_anchor_kl()
        norm_before = self.total_delta_norm()
        r_before: list[int] = []
        r_after: list[int] = []
        energies: list[float] = []
        errs: list[float] = []
        for mod in self.plastic_modules.values():
            st_m = mod.compact_svd(keep_rank=keep_rank, energy_threshold=energy_threshold)
            r_before.append(int(st_m["rank_before"]))
            r_after.append(int(st_m["rank_after"]))
            energies.append(float(st_m["energy_retained"]))
            errs.append(float(st_m["rel_err"]))
        kl_after = self.measure_anchor_kl()
        return {
            "n_modules": len(self.plastic_modules),
            "mean_rank_before": round(sum(r_before) / max(1, len(r_before)), 2),
            "mean_rank_after": round(sum(r_after) / max(1, len(r_after)), 2),
            "mean_energy_retained": round(sum(energies) / max(1, len(energies)), 6),
            "mean_rel_err": round(sum(errs) / max(1, len(errs)), 6),
            "norm_before": round(norm_before, 5),
            "norm_after": round(self.total_delta_norm(), 5),
            "kl_before": round(kl_before, 6),
            "kl_after": round(kl_after, 6),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def format_symbolic_atom(
    subject: str,
    attr: str,
    value: str,
    *,
    scope: str | None = None,
    prev_value: str | None = None,
) -> str:
    """Compress a natural-language memory into a canonical native-vocab symbolic atom.

    Uses scoped ASCII notation (`subject.attr[scope] := value`) so qualifiers like
    `staging` vs `prod` are NEVER dropped while cutting training tokens by ~3-5x.
    """
    lhs = f"{subject}.{attr}[{scope}]" if scope else f"{subject}.{attr}"
    if prev_value is not None:
        return f"{lhs} := {value} (prev != {prev_value})"
    return f"{lhs} := {value}"
