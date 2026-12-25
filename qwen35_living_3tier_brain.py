"""Track B-3 (Frontier #2 — Paper C Core Prototype): Living "Grow-While-Thinking" 3-Tier Brain
for Hybrid Gated-DeltaNet `Qwen3.5-4B` (`qwen35_living_3tier_brain.py`).

Unified 3-Tier Living Brain (`Qwen35LivingBrain`), strictly respecting Law #25 Manifold Alignment
(`KL <= 0.003` on general reasoning anchors, automatic rollback if `KL > 0.005`):

  - **Tier 1 (Short-Term Working Memory, ms — `Tier1WorkingMemoryKV`):**
    Wraps Paper B's `2.11 MB` `O(1)` Learned Salience KV (`Qwen35LearnedKVBank`, `m_sal=64..128`,
    `0.00 MB` spill, optional NoPE Cosine-Dedup NMS) across the 8 Full-Attention layers while all
    24 Gated-DeltaNet layers run natively in `O(1)` recurrent memory.

  - **Tier 2 (Medium-Term Episodic Memory, hours/days — `Tier2EpisodicDeltaNetBank`):**
    Wraps Paper A's `DeltaNet-SVD` (`r=4` INT8) compressed episodic state snapshots
    (`paper_a/code/qwen35_deltanet_svd.py`) for fast cosine-indexed episodic recall & analytic
    superposition without bloating the working KV cache.

  - **Tier 3 (Long-Term Self-Triggered Dynamic Neuron Growth — `DynamicGatedNeuronBank`):**
    Attached to upper MLP layers of `Qwen3.5-4B` (default `[24, 26, 28, 30]`):
      * **Self-Triggered Growth Policy (`SelfTriggeredGrowthPolicy`):** Autonomously triggers
        neuron allocation when predictive/fork entropy spikes (`mean_fork_entropy > tau_grow`) OR
        a Python/symbolic verifier catches an error and a verified solution is subsequently found.
      * **Gated Orthogonal Neuron Clusters (`GatedNeuronCluster`):** Dynamically allocates
        `(u_new [D, k_new], v_new [k_new, D], gate_key [D], alpha_new=0.0)` per target layer.
        Activates ONLY when centered cosine similarity `cos(h - mu_bg, gate_key) > tau_gate` via
        a sharp temperature-scaled ReLU-sigmoid gate (`2*sigmoid(T*relu(cos - tau)) - 1`), giving
        **EXACT `0.000` perturbation** on orthogonal/unrelated Lockbox V2 prompts!
      * **Exact 64-tok Chunked `lm_head` Backward + Anchor KL Guard (`< 4.0 GB` VRAM):**
        Frozen stem caching up to `min(target_layers)` + exact 64-token chunked `lm_head`
        backward (`~64 MB` peak logit memory) + anchor KL regularization (`KL <= 0.003`) +
        automatic snapshot rollback whenever post-update `KL > 0.005`!
"""
from __future__ import annotations

import copy
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from qwen35_deltanet_svd import (
    CompressedHybridSlot,
    compress_qwen35_cache_svd,
    decompress_slot_to_qwen35_cache,
    delta_compress_qwen35_fact,
    delta_superpose_qwen35_slots,
    superpose_qwen35_slots,
)
from qwen35_kv_v2_dedup_pyramid import dedup_nms_topk_salience
from qwen35_learned_kv_compressor import KVConsolidatorConfig, Qwen35LearnedKVBank


FULL_ATTN_LAYERS_QWEN35: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31)
DEFAULT_TIER3_LAYERS_QWEN35: tuple[int, ...] = (24, 26, 28, 30)


def _model_device(model: nn.Module) -> torch.device:
    """Resolve active compute device cleanly even when `embed_tokens` is CPU-offloaded."""
    base = getattr(model, "model", model)
    norm = getattr(base, "norm", None)
    if norm is not None:
        for p in norm.parameters():
            return p.device
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def _model_eos_ids(tok: Any) -> set[int]:
    eos_raw = getattr(tok, "eos_token_id", None)
    if isinstance(eos_raw, int):
        eos_ids = {int(eos_raw)}
    elif isinstance(eos_raw, (list, tuple, set)):
        eos_ids = {int(x) for x in eos_raw}
    else:
        eos_ids = set()
    if hasattr(tok, "convert_tokens_to_ids"):
        try:
            im_end = tok.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end, int) and im_end >= 0:
                eos_ids.add(int(im_end))
        except Exception:
            pass
    return eos_ids


def _token_entropy_from_logits(logits_1d: torch.Tensor) -> float:
    """Exact Shannon entropy (nats) of a next-token logit vector `[V]`."""
    lf = logits_1d.detach().float()
    log_p = F.log_softmax(lf, dim=-1)
    p = log_p.exp()
    return float(-(p * log_p).sum(dim=-1).item())


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DynamicNeuronConfig:
    hidden_size: int = 2560
    target_layers: tuple[int, ...] = DEFAULT_TIER3_LAYERS_QWEN35
    default_k_new: int = 6  # 6 skills * 4 layers * (2*2560*6 + 2561) * 2B = 1.54 MB BF16 (< 2 MB!)
    tau_gate: float = 0.55
    gate_temp: float = 20.0
    kl_target: float = 0.003  # Law #25 Manifold Alignment
    kl_rollback_threshold: float = 0.005  # Automatic rollback ceiling
    beta_kl: float = 2.0
    lm_head_chunk_size: int = 64
    orthogonalize_keys: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_layers"] = list(self.target_layers)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DynamicNeuronConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        kw = {k: v for k, v in d.items() if k in valid}
        if "target_layers" in kw:
            kw["target_layers"] = tuple(int(x) for x in kw["target_layers"])
        return cls(**kw)


@dataclass
class GrowthTriggerConfig:
    tau_grow_entropy: float = 1.25
    trigger_on_verifier_failure: bool = True


@dataclass
class LivingBrainConfig:
    target_layers: tuple[int, ...] = DEFAULT_TIER3_LAYERS_QWEN35
    full_attn_layers: tuple[int, ...] = FULL_ATTN_LAYERS_QWEN35
    tier1_m_sal: int = 64
    tier1_window: int = 512
    tier1_sink: int = 64
    tier1_fold_trigger: int = 128
    tier1_use_dedup_nms: bool = True
    tier1_tau_cos: float = 0.88
    tier1_dedup_penalty: float = 50.0
    tier2_svd_rank: int = 4
    tier2_svd_quant: str = "int8"
    neuron_cfg: DynamicNeuronConfig = field(default_factory=DynamicNeuronConfig)
    trigger_cfg: GrowthTriggerConfig = field(default_factory=GrowthTriggerConfig)


# ---------------------------------------------------------------------------
# Self-Triggered Growth Policy (Autonomous Failure / Novelty Detection)
# ---------------------------------------------------------------------------


@dataclass
class GrowthTriggerDecision:
    should_grow: bool
    reason: str
    mean_fork_entropy: float
    tau_grow_entropy: float
    verifier_passed: bool | None
    verified_solution_available: bool


class SelfTriggeredGrowthPolicy:
    """Autonomous novelty/failure detector triggering Tier 3 neuron cluster growth."""

    def __init__(self, cfg: GrowthTriggerConfig | None = None) -> None:
        self.cfg = cfg or GrowthTriggerConfig()
        self.history: list[dict[str, Any]] = []

    def evaluate(
        self,
        *,
        mean_fork_entropy: float,
        verifier_passed: bool | None = None,
        verified_solution_available: bool = True,
        skill_id: str = "",
    ) -> GrowthTriggerDecision:
        ent_spike = float(mean_fork_entropy) > float(self.cfg.tau_grow_entropy)
        ver_fail = bool(self.cfg.trigger_on_verifier_failure and (verifier_passed is False))

        reasons: list[str] = []
        if ent_spike:
            reasons.append(f"entropy_spike({mean_fork_entropy:.3f}>{self.cfg.tau_grow_entropy:.3f})")
        if ver_fail:
            reasons.append("verifier_caught_error")

        triggered = bool(reasons) and bool(verified_solution_available)
        if not reasons:
            reason = "no_trigger_confident_and_verified"
        elif not verified_solution_available:
            reason = "deferred_no_verified_solution:" + "+".join(reasons)
        else:
            reason = "+".join(reasons)

        dec = GrowthTriggerDecision(
            should_grow=triggered,
            reason=reason,
            mean_fork_entropy=round(float(mean_fork_entropy), 4),
            tau_grow_entropy=float(self.cfg.tau_grow_entropy),
            verifier_passed=verifier_passed,
            verified_solution_available=bool(verified_solution_available),
        )
        self.history.append({"skill_id": skill_id, **asdict(dec)})
        return dec


# ---------------------------------------------------------------------------
# Tier 3: Dynamically Allocated Gated Orthogonal Neuron Bank
# ---------------------------------------------------------------------------


class GatedNeuronCluster(nn.Module):
    """Single dynamically allocated gated orthogonal neuron cluster:
    `(u_new [D, k_new], v_new [k_new, D], gate_key [D], alpha_new = 0.0)`.

    Gate formula (exact 0.000 perturbation whenever `cos(h - mu_bg, gate_key) <= tau_gate`):
        margin = ReLU(cos(h - mu_bg, gate_key) - tau_gate)
        gate   = where(cos > tau_gate, 2 * sigmoid(gate_temp * margin) - 1, 0)
        delta  = gate * alpha_new * (SiLU(h @ u_new) @ v_new)
    """

    def __init__(
        self,
        cluster_id: str,
        hidden_size: int,
        k_new: int,
        gate_key: torch.Tensor,
        *,
        tau_gate: float = 0.55,
        gate_temp: float = 20.0,
        meta: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.cluster_id = str(cluster_id)
        self.hidden_size = int(hidden_size)
        self.k_new = int(k_new)
        self.tau_gate = float(tau_gate)
        self.gate_temp = float(gate_temp)
        self.meta: dict[str, Any] = dict(meta or {})

        # Active training parameters in FP32 so small updates never underflow; BF16 footprint tracked separately
        self.u_new = nn.Parameter(torch.empty(self.hidden_size, self.k_new, dtype=torch.float32))
        self.v_new = nn.Parameter(torch.empty(self.k_new, self.hidden_size, dtype=torch.float32))
        self.alpha_new = nn.Parameter(torch.zeros((), dtype=torch.float32))

        nn.init.normal_(self.u_new, mean=0.0, std=1.0 / math.sqrt(max(1, self.hidden_size)))
        # Non-zero small init for v_new while alpha_new == 0.0 guarantees:
        #   1) Exact 0.000000 forward output at step 0
        #   2) Non-zero dL/d(alpha_new) immediately at step 0, unlocking u_new & v_new on step 1+!
        nn.init.normal_(self.v_new, mean=0.0, std=0.10 / math.sqrt(max(1, self.k_new)))

        gk = F.normalize(gate_key.detach().float().view(-1), dim=-1, eps=1e-8)
        assert gk.numel() == self.hidden_size, f"gate_key dim {gk.numel()} != hidden_size {self.hidden_size}"
        self.register_buffer("gate_key", gk.clone())

    def compute_gate(self, h_centered: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(gate, cos_sim)` of shape `[..., 1]`. Strictly `0.0` whenever `cos_sim <= tau_gate`."""
        hf = F.normalize(h_centered.float(), dim=-1, eps=1e-6)
        cos_sim = torch.matmul(hf, self.gate_key.float()).unsqueeze(-1)
        margin = F.relu(cos_sim - self.tau_gate)
        gate_raw = 2.0 * torch.sigmoid(self.gate_temp * margin) - 1.0
        active = cos_sim > self.tau_gate
        gate = torch.where(active, gate_raw, torch.zeros_like(gate_raw))
        return gate, cos_sim

    def forward(
        self,
        h: torch.Tensor,
        bg_mean: torch.Tensor,
        *,
        gate_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute gated neuron residual delta `(delta, gate, cos_sim)`."""
        if gate_override is not None:
            gate = gate_override.to(device=h.device, dtype=torch.float32)
            cos_sim = gate  # placeholder when overridden
        else:
            gate, cos_sim = self.compute_gate(h.float() - bg_mean.float())

        # Exact zero-cost short-circuit in eval mode when no token/sequence crosses tau_gate!
        if (not torch.is_grad_enabled()) and (not bool((gate > 0.0).any().item())):
            return torch.zeros_like(h), gate, cos_sim

        hf = h.float()
        # RMS-normalize input to cluster for scale stability across depths
        rms = hf.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        h_in = hf * rms
        hidden = F.silu(torch.matmul(h_in, self.u_new.float()))
        proj = torch.matmul(hidden, self.v_new.float()) * self.alpha_new.float()
        delta = (gate.float() * proj).to(h.dtype)
        return delta, gate, cos_sim

    def param_count(self) -> int:
        # Includes u_new, v_new, alpha_new + gate_key buffer
        return int(self.u_new.numel() + self.v_new.numel() + self.alpha_new.numel() + self.gate_key.numel())

    def bf16_bytes(self) -> int:
        return self.param_count() * 2

    def to_state_dict_record(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "hidden_size": self.hidden_size,
            "k_new": self.k_new,
            "tau_gate": self.tau_gate,
            "gate_temp": self.gate_temp,
            "meta": self.meta,
            "u_new": self.u_new.detach().cpu(),
            "v_new": self.v_new.detach().cpu(),
            "alpha_new": self.alpha_new.detach().cpu(),
            "gate_key": self.gate_key.detach().cpu(),
        }

    @classmethod
    def from_state_dict_record(cls, rec: dict[str, Any], device: torch.device | str = "cpu") -> "GatedNeuronCluster":
        c = cls(
            cluster_id=str(rec["cluster_id"]),
            hidden_size=int(rec["hidden_size"]),
            k_new=int(rec["k_new"]),
            gate_key=rec["gate_key"],
            tau_gate=float(rec["tau_gate"]),
            gate_temp=float(rec["gate_temp"]),
            meta=rec.get("meta", {}),
        ).to(device)
        with torch.no_grad():
            c.u_new.copy_(rec["u_new"].to(device=device, dtype=torch.float32))
            c.v_new.copy_(rec["v_new"].to(device=device, dtype=torch.float32))
            c.alpha_new.copy_(rec["alpha_new"].to(device=device, dtype=torch.float32))
            c.gate_key.copy_(rec["gate_key"].to(device=device, dtype=torch.float32))
        return c


class LayerDynamicGatedNeurons(nn.Module):
    """Per-layer container holding `0..N` dynamically grown `GatedNeuronCluster`s."""

    def __init__(
        self,
        layer_idx: int,
        hidden_size: int,
        *,
        default_k_new: int = 6,
        tau_gate: float = 0.55,
        gate_temp: float = 20.0,
        orthogonalize_keys: bool = True,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(hidden_size)
        self.default_k_new = int(default_k_new)
        self.tau_gate = float(tau_gate)
        self.gate_temp = float(gate_temp)
        self.orthogonalize_keys = bool(orthogonalize_keys)

        self.clusters = nn.ModuleList()
        self.register_buffer("bg_mean", torch.zeros(self.hidden_size, dtype=torch.float32))
        self.active: bool = True

        # Optional per-prompt latched sequence gates for KV-cached autoregressive decode
        self._latched_gates: dict[str, tuple[torch.Tensor, float]] | None = None
        self._last_stats: dict[str, dict[str, float]] = {}

    @property
    def num_clusters(self) -> int:
        return len(self.clusters)

    def cluster_ids(self) -> list[str]:
        return [c.cluster_id for c in self.clusters]

    def set_bg_mean(self, mean_vec: torch.Tensor) -> None:
        v = mean_vec.detach().float().view(self.hidden_size).to(self.bg_mean.device)
        self.bg_mean.copy_(v)

    @torch.no_grad()
    def _orthogonalize_key(self, raw_key: torch.Tensor) -> torch.Tensor:
        """Gram-Schmidt orthogonalize `raw_key` against existing cluster keys to prevent cross-skill bleed."""
        k = F.normalize(raw_key.detach().float().view(-1), dim=-1, eps=1e-8)
        if (not self.orthogonalize_keys) or len(self.clusters) == 0:
            return k
        k_proj = k.clone()
        for c in self.clusters:
            ek = c.gate_key.detach().float().to(k_proj.device)
            k_proj = k_proj - torch.dot(k_proj, ek) * ek
        norm = float(k_proj.norm().item())
        if norm < 1e-4:
            # Degenerate duplicate direction -> keep original normalized key
            return k
        return k_proj / norm

    def grow_cluster(
        self,
        cluster_id: str,
        gate_key: torch.Tensor,
        *,
        k_new: int | None = None,
        tau_gate: float | None = None,
        gate_temp: float | None = None,
        orthogonalize: bool | None = None,
        meta: dict[str, Any] | None = None,
    ) -> GatedNeuronCluster:
        dev = self.bg_mean.device
        do_orth = self.orthogonalize_keys if orthogonalize is None else bool(orthogonalize)
        gk = self._orthogonalize_key(gate_key.to(dev)) if do_orth else F.normalize(gate_key.detach().float().view(-1).to(dev), dim=-1, eps=1e-8)
        cluster = GatedNeuronCluster(
            cluster_id=cluster_id,
            hidden_size=self.hidden_size,
            k_new=int(self.default_k_new if k_new is None else k_new),
            gate_key=gk,
            tau_gate=float(self.tau_gate if tau_gate is None else tau_gate),
            gate_temp=float(self.gate_temp if gate_temp is None else gate_temp),
            meta=meta,
        ).to(dev)
        self.clusters.append(cluster)
        return cluster

    def latch_prompt_state(self, h_prompt_mean: torch.Tensor) -> dict[str, tuple[float, float]]:
        """Latch sequence-level cosine gates from a prompt's mean hidden state `[D]` (used across decode steps)."""
        hc = h_prompt_mean.detach().float().to(self.bg_mean.device).view(1, 1, self.hidden_size) - self.bg_mean.view(1, 1, -1)
        latched: dict[str, tuple[torch.Tensor, float]] = {}
        summary: dict[str, tuple[float, float]] = {}
        for c in self.clusters:
            gate, cos_sim = c.compute_gate(hc)  # [1, 1, 1]
            g_val = float(gate.item())
            c_val = float(cos_sim.item())
            latched[c.cluster_id] = (gate.detach(), c_val)
            summary[c.cluster_id] = (g_val, c_val)
        self._latched_gates = latched
        return summary

    def clear_prompt_latch(self) -> None:
        self._latched_gates = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Compute total residual MLP delta `[B, T, D]`. Returns exact zeros if inactive or no cluster matches."""
        if (not self.active) or len(self.clusters) == 0:
            return torch.zeros_like(h)

        total_delta: torch.Tensor | None = None
        stats: dict[str, dict[str, float]] = {}

        for c in self.clusters:
            if self._latched_gates is not None and c.cluster_id in self._latched_gates:
                g_override, c_val = self._latched_gates[c.cluster_id]
                delta, gate, _ = c(h, self.bg_mean, gate_override=g_override)
                g_max = float(gate.detach().max().item())
                stats[c.cluster_id] = {"max_gate": g_max, "max_cos": float(c_val)}
            else:
                delta, gate, cos_sim = c(h, self.bg_mean)
                stats[c.cluster_id] = {
                    "max_gate": float(gate.detach().max().item()),
                    "max_cos": float(cos_sim.detach().max().item()),
                }
            if total_delta is None:
                total_delta = delta
            else:
                total_delta = total_delta + delta

        self._last_stats = stats
        return total_delta if total_delta is not None else torch.zeros_like(h)


class DynamicGatedNeuronBank(nn.Module):
    """Multi-layer Tier 3 Dynamic Gated Orthogonal Neuron Bank attached to upper MLP layers."""

    def __init__(self, cfg: DynamicNeuronConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or DynamicNeuronConfig()
        self.layers = nn.ModuleDict({
            str(l_idx): LayerDynamicGatedNeurons(
                layer_idx=l_idx,
                hidden_size=self.cfg.hidden_size,
                default_k_new=self.cfg.default_k_new,
                tau_gate=self.cfg.tau_gate,
                gate_temp=self.cfg.gate_temp,
                orthogonalize_keys=self.cfg.orthogonalize_keys,
            )
            for l_idx in self.cfg.target_layers
        })
        self._handles: list[Any] = []
        self._attached_model: nn.Module | None = None

    @property
    def target_layers(self) -> tuple[int, ...]:
        return self.cfg.target_layers

    @property
    def num_clusters(self) -> int:
        if not self.cfg.target_layers:
            return 0
        return self.layers[str(self.cfg.target_layers[0])].num_clusters

    def cluster_ids(self) -> list[str]:
        if not self.cfg.target_layers:
            return []
        return self.layers[str(self.cfg.target_layers[0])].cluster_ids()

    def set_active(self, active: bool) -> None:
        for lmod in self.layers.values():
            lmod.active = bool(active)

    def clear_prompt_latches(self) -> None:
        for lmod in self.layers.values():
            lmod.clear_prompt_latch()

    def grow_cluster(
        self,
        cluster_id: str,
        gate_keys: dict[int, torch.Tensor] | torch.Tensor,
        *,
        k_new: int | None = None,
        tau_gate: float | None = None,
        gate_temp: float | None = None,
        orthogonalize: bool | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[int, GatedNeuronCluster]:
        """Dynamically grow one new gated orthogonal cluster across all attached upper MLP layers."""
        created: dict[int, GatedNeuronCluster] = {}
        for l_idx in self.cfg.target_layers:
            gk = gate_keys[l_idx] if isinstance(gate_keys, dict) else gate_keys
            created[l_idx] = self.layers[str(l_idx)].grow_cluster(
                cluster_id=cluster_id,
                gate_key=gk,
                k_new=k_new,
                tau_gate=tau_gate,
                gate_temp=gate_temp,
                orthogonalize=orthogonalize,
                meta=meta,
            )
        return created

    def set_trainable_cluster(self, cluster_id: str | None) -> list[nn.Parameter]:
        """Freeze all parameters EXCEPT the specified `cluster_id` (prevents forgetting prior skills!)."""
        trainable: list[nn.Parameter] = []
        for lmod in self.layers.values():
            for c in lmod.clusters:
                req = (cluster_id is not None) and (c.cluster_id == cluster_id)
                for p in c.parameters():
                    p.requires_grad_(req)
                    if req:
                        trainable.append(p)
        return trainable

    def attach_to_model(self, model: nn.Module) -> None:
        """Install lightweight forward hooks on `model.model.layers[l].mlp` (exact 0.0 drift when gated off)."""
        self.detach_from_model()
        base = getattr(model, "model", model)
        layers = getattr(base, "layers", None)
        if layers is None:
            raise ValueError(f"Model {type(model)} has no `.model.layers` attribute")

        for l_idx in self.cfg.target_layers:
            lmod = self.layers[str(l_idx)]

            def _make_hook(layer_bank: LayerDynamicGatedNeurons):
                def _hook(_mlp: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
                    if (not layer_bank.active) or layer_bank.num_clusters == 0:
                        return output
                    x_in = inputs[0]
                    delta = layer_bank(x_in)
                    if (not torch.is_grad_enabled()) and (not bool(delta.any().item())):
                        return output
                    return output + delta.to(output.dtype)
                return _hook

            self._handles.append(layers[l_idx].mlp.register_forward_hook(_make_hook(lmod)))
        self._attached_model = model

    def detach_from_model(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._attached_model = None

    @torch.no_grad()
    def extract_layer_hidden_means(
        self,
        model: nn.Module,
        input_ids: torch.LongTensor,
        *,
        content_start: int = 0,
        content_end: int | None = None,
    ) -> dict[int, torch.Tensor]:
        """Run a frozen pass (Tier 3 disabled) and capture mean MLP-input hidden state at each target layer."""
        dev = _model_device(model)
        base = getattr(model, "model", model)
        layers = base.layers

        prev_active = [self.layers[str(l)].active for l in self.cfg.target_layers]
        self.set_active(False)
        captured: dict[int, torch.Tensor] = {}
        handles: list[Any] = []
        try:
            for l_idx in self.cfg.target_layers:
                def _mk_cap(li: int):
                    def _pre(_mlp: nn.Module, inputs: tuple[torch.Tensor, ...]):
                        h = inputs[0].detach().float()  # [B, T, D]
                        T = int(h.shape[1])
                        s0 = max(0, min(int(content_start), max(0, T - 1)))
                        s1 = T if content_end is None else max(s0 + 1, min(int(content_end), T))
                        captured[li] = h[0, s0:s1, :].mean(dim=0).cpu()
                    return _pre
                handles.append(layers[l_idx].mlp.register_forward_pre_hook(_mk_cap(l_idx)))

            base(input_ids=input_ids.to(dev), use_cache=False)
        finally:
            for h in handles:
                h.remove()
            for l_idx, a in zip(self.cfg.target_layers, prev_active):
                self.layers[str(l_idx)].active = a

        return captured

    @torch.no_grad()
    def calibrate_background_mean(
        self,
        model: nn.Module,
        prompt_slices: Sequence[tuple[torch.LongTensor, int, int | None]],
    ) -> None:
        """Calibrate per-layer background mean `bg_mean` on general prompts (eliminates Law #11 anisotropy!)."""
        accum: dict[int, list[torch.Tensor]] = {l: [] for l in self.cfg.target_layers}
        for ids, s0, s1 in prompt_slices:
            means = self.extract_layer_hidden_means(model, ids, content_start=s0, content_end=s1)
            for l_idx, v in means.items():
                accum[l_idx].append(v)
        for l_idx, vecs in accum.items():
            if vecs:
                mu = torch.stack(vecs, dim=0).mean(dim=0)
                self.layers[str(l_idx)].set_bg_mean(mu)

    @torch.no_grad()
    def latch_from_prompt(
        self,
        model: nn.Module,
        input_ids: torch.LongTensor,
        *,
        content_start: int = 0,
        content_end: int | None = None,
    ) -> dict[str, dict[str, float]]:
        """Compute prompt mean hidden states at target layers and latch sequence gates for generation."""
        means = self.extract_layer_hidden_means(model, input_ids, content_start=content_start, content_end=content_end)
        per_cluster_max_gate: dict[str, float] = {}
        per_cluster_max_cos: dict[str, float] = {}
        for l_idx, h_mean in means.items():
            summary = self.layers[str(l_idx)].latch_prompt_state(h_mean)
            for cid, (g_val, c_val) in summary.items():
                per_cluster_max_gate[cid] = max(per_cluster_max_gate.get(cid, 0.0), g_val)
                per_cluster_max_cos[cid] = max(per_cluster_max_cos.get(cid, -1.0), c_val)
        return {
            cid: {
                "max_gate": round(per_cluster_max_gate[cid], 4),
                "max_cos": round(per_cluster_max_cos[cid], 4),
                "active": bool(per_cluster_max_gate[cid] > 0.0),
            }
            for cid in per_cluster_max_gate
        }

    def last_activation_summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for lmod in self.layers.values():
            for cid, st in lmod._last_stats.items():
                cur = out.setdefault(cid, {"max_gate": 0.0, "max_cos": -1.0})
                cur["max_gate"] = max(cur["max_gate"], st["max_gate"])
                cur["max_cos"] = max(cur["max_cos"], st["max_cos"])
        return out

    def param_count(self) -> int:
        tot = 0
        for lmod in self.layers.values():
            tot += int(lmod.bg_mean.numel())
            for c in lmod.clusters:
                tot += c.param_count()
        return tot

    def cluster_param_count(self) -> int:
        return sum(c.param_count() for lmod in self.layers.values() for c in lmod.clusters)

    def bf16_mb(self) -> float:
        """Exact BF16 storage footprint (MB) of all grown clusters + keys + background means."""
        return round((self.param_count() * 2) / (1024 ** 2), 4)

    def snapshot_state(self) -> dict[str, Any]:
        """Full lossless CPU snapshot (including cluster topology) for exact KL rollback."""
        return {
            "config": self.cfg.to_dict(),
            "layers": {
                str(l_idx): {
                    "bg_mean": self.layers[str(l_idx)].bg_mean.detach().cpu().clone(),
                    "clusters": [c.to_state_dict_record() for c in self.layers[str(l_idx)].clusters],
                }
                for l_idx in self.cfg.target_layers
            },
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        """Restore exact cluster topology and weights from `snapshot_state()`."""
        for l_idx in self.cfg.target_layers:
            key = str(l_idx)
            lmod = self.layers[key]
            dev = lmod.bg_mean.device
            l_snap = snap["layers"][key]
            with torch.no_grad():
                lmod.bg_mean.copy_(l_snap["bg_mean"].to(device=dev, dtype=torch.float32))
            lmod.clusters = nn.ModuleList([
                GatedNeuronCluster.from_state_dict_record(rec, device=dev)
                for rec in l_snap["clusters"]
            ])
            lmod.clear_prompt_latch()

    def save(self, path: str) -> dict[str, Any]:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = self.snapshot_state()
        torch.save(payload, path)
        return {
            "path": path,
            "num_clusters": self.num_clusters,
            "param_count": self.param_count(),
            "bf16_mb": self.bf16_mb(),
            "file_mb": round(os.path.getsize(path) / (1024 ** 2), 4),
        }

    @classmethod
    def load(cls, path: str, device: str | torch.device = "cpu") -> "DynamicGatedNeuronBank":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        cfg = DynamicNeuronConfig.from_dict(payload["config"])
        bank = cls(cfg).to(device)
        bank.restore_state(payload)
        bank.eval()
        return bank


# ---------------------------------------------------------------------------
# Exact 64-tok Chunked `lm_head` Backward + Anchor KL Trust-Region Guard
# ---------------------------------------------------------------------------


def chunked_lm_head_ce_backward(
    h_pred: torch.Tensor,
    targets: torch.LongTensor,
    lm_head: nn.Module,
    *,
    chunk_size: int = 64,
    loss_scale: float = 1.0,
) -> tuple[float, torch.Tensor]:
    """Exact 64-token chunked `lm_head` cross-entropy forward + backward (`< 80 MB` logit VRAM!).

    Computes exact `∂L/∂h_pred` without ever materializing full `[L, V]` logits, then returns
    `(mean_ce_loss_float, grad_h_pred)` so the caller can backpropagate once through upper layers
    via `h_pred.backward(grad_h_pred)`!
    """
    assert h_pred.ndim == 2 and targets.ndim == 1
    L_pred = int(h_pred.shape[0])
    assert L_pred == int(targets.shape[0]) and L_pred > 0
    ch = max(1, int(chunk_size))

    h_leaf = h_pred.detach().requires_grad_(True)
    total_ce = 0.0

    for c0 in range(0, L_pred, ch):
        c1 = min(L_pred, c0 + ch)
        logits_c = lm_head(h_leaf[c0:c1])
        loss_c = F.cross_entropy(logits_c.float(), targets[c0:c1], reduction="sum")
        total_ce += float(loss_c.detach().item())
        scaled = loss_c * (float(loss_scale) / float(L_pred))
        scaled.backward()
        del logits_c, loss_c, scaled

    assert h_leaf.grad is not None
    return total_ce / float(L_pred), h_leaf.grad.detach()


def chunked_lm_head_topk_kl_backward(
    h_pred: torch.Tensor,
    ref_top_idx: torch.LongTensor,
    ref_probs: torch.Tensor,
    lm_head: nn.Module,
    *,
    chunk_size: int = 64,
    loss_scale: float = 1.0,
) -> tuple[float, torch.Tensor]:
    """Exact 64-tok chunked forward-KL `KL(p_ref || p_cur)` over top-k anchor support + exact `∂KL/∂h_pred`."""
    L_pred = int(h_pred.shape[0])
    ch = max(1, int(chunk_size))
    h_leaf = h_pred.detach().requires_grad_(True)
    total_kl = 0.0

    for c0 in range(0, L_pred, ch):
        c1 = min(L_pred, c0 + ch)
        logits_c = lm_head(h_leaf[c0:c1]).float()
        log_q_all = F.log_softmax(logits_c, dim=-1)
        idx_c = ref_top_idx[c0:c1].to(logits_c.device)
        p_c = ref_probs[c0:c1].to(logits_c.device, dtype=torch.float32)
        log_q_k = log_q_all.gather(-1, idx_c)
        # KL(p || q) = sum_k p_k * (log p_k - log q_k), exact non-negative over top-k renormalized support
        log_p_k = p_c.clamp(min=1e-12).log()
        kl_c = (p_c * (log_p_k - log_q_k)).sum(dim=-1).clamp(min=0.0).sum()
        total_kl += float(kl_c.detach().item())
        if float(loss_scale) != 0.0:
            (kl_c * (float(loss_scale) / float(L_pred))).backward()
        del logits_c, log_q_all, log_q_k, kl_c

    grad_h = h_leaf.grad.detach() if h_leaf.grad is not None else torch.zeros_like(h_pred)
    return total_kl / float(max(1, L_pred)), grad_h


class AnchorKLGuard:
    """Law #25 Anchor KL Trust-Region Monitor & Rollback Guard (`KL <= 0.003`, rollback if `> 0.005`)."""

    def __init__(
        self,
        *,
        kl_target: float = 0.003,
        kl_rollback_threshold: float = 0.005,
        chunk_size: int = 64,
        tail_tokens: int = 16,
    ) -> None:
        self.kl_target = float(kl_target)
        self.kl_rollback_threshold = float(kl_rollback_threshold)
        self.chunk_size = int(chunk_size)
        self.tail_tokens = int(tail_tokens)
        self.probes: list[dict[str, Any]] = []

    @torch.no_grad()
    def register_anchors(
        self,
        model: nn.Module,
        anchor_ids_list: Sequence[torch.LongTensor],
        *,
        top_k: int = 64,
    ) -> int:
        """Snapshot frozen model's exact top-k next-token distributions on general anchor prompts."""
        dev = _model_device(model)
        base = getattr(model, "model", model)
        lm_head = model.lm_head
        self.probes.clear()

        for ids in anchor_ids_list:
            ids_t = ids.to(dev)
            if ids_t.ndim == 1:
                ids_t = ids_t.unsqueeze(0)
            out = base(input_ids=ids_t, use_cache=False)
            h_full = out.last_hidden_state[0]  # [L, D]
            L = int(h_full.shape[0])
            t_n = min(self.tail_tokens, L)
            h_tail = h_full[L - t_n : L]

            top_idx_parts: list[torch.Tensor] = []
            top_p_parts: list[torch.Tensor] = []
            for c0 in range(0, t_n, self.chunk_size):
                c1 = min(t_n, c0 + self.chunk_size)
                logits_c = lm_head(h_tail[c0:c1]).float()
                k_eff = min(int(top_k), int(logits_c.shape[-1]))
                top_vals, top_idx = torch.topk(logits_c, k=k_eff, dim=-1)
                # Store exact probabilities over full vocab for top-k, renormalized on top-k support
                # (guarantees exact KL == 0.0 when logits are identical!)
                p_all = F.softmax(logits_c, dim=-1)
                p_k = p_all.gather(-1, top_idx)
                p_k = p_k / p_k.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                top_idx_parts.append(top_idx.cpu())
                top_p_parts.append(p_k.cpu())
                del logits_c, p_all

            self.probes.append({
                "input_ids": ids_t.cpu(),
                "tail_n": t_n,
                "ref_top_idx": torch.cat(top_idx_parts, dim=0),
                "ref_probs": torch.cat(top_p_parts, dim=0),
            })
        return len(self.probes)

    @torch.no_grad()
    def measure_kl(
        self,
        model: nn.Module,
        *,
        neuron_bank: DynamicGatedNeuronBank | None = None,
    ) -> float:
        """Measure exact mean `KL(p_ref || p_cur)` across all registered anchor probes."""
        if not self.probes:
            return 0.0
        dev = _model_device(model)
        base = getattr(model, "model", model)
        lm_head = model.lm_head

        kls: list[float] = []
        for pr in self.probes:
            ids_t = pr["input_ids"].to(dev)
            t_n = int(pr["tail_n"])
            if neuron_bank is not None and neuron_bank.num_clusters > 0:
                neuron_bank.latch_from_prompt(model, ids_t)
            try:
                out = base(input_ids=ids_t, use_cache=False)
                h_full = out.last_hidden_state[0]
                h_tail = h_full[-t_n:]
                ref_idx = pr["ref_top_idx"].to(dev)
                ref_p = pr["ref_probs"].to(dev, dtype=torch.float32)

                kl_sum = 0.0
                for c0 in range(0, t_n, self.chunk_size):
                    c1 = min(t_n, c0 + self.chunk_size)
                    logits_c = lm_head(h_tail[c0:c1]).float()
                    q_all = F.softmax(logits_c, dim=-1)
                    q_k = q_all.gather(-1, ref_idx[c0:c1])
                    q_k = q_k / q_k.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    p_k = ref_p[c0:c1]
                    kl_c = (p_k * (p_k.clamp(min=1e-12).log() - q_k.clamp(min=1e-12).log())).sum(dim=-1).clamp(min=0.0)
                    kl_sum += float(kl_c.sum().item())
                    del logits_c, q_all
                kls.append(kl_sum / float(max(1, t_n)))
            finally:
                if neuron_bank is not None:
                    neuron_bank.clear_prompt_latches()

        return float(sum(kls) / max(1, len(kls)))

    def should_rollback(self, kl_val: float) -> bool:
        return float(kl_val) > float(self.kl_rollback_threshold)

    def is_law25_aligned(self, kl_val: float) -> bool:
        return float(kl_val) <= float(self.kl_target)


# ---------------------------------------------------------------------------
# Tier 1: O(1) Learned Salience Working Memory KV (Paper B 2.11 MB)
# ---------------------------------------------------------------------------


class Tier1WorkingMemoryKV:
    """Tier 1 Short-Term Working Memory (`O(1)` Learned Salience KV, `m_sal=64..128`, `0.00 MB` spill)."""

    def __init__(
        self,
        kv_bank: Qwen35LearnedKVBank | None = None,
        *,
        full_attn_layers: tuple[int, ...] = FULL_ATTN_LAYERS_QWEN35,
        m_sal: int = 64,
        window: int = 512,
        sink: int = 64,
        fold_trigger: int = 128,
        use_dedup_nms: bool = True,
        tau_cos: float = 0.88,
        dedup_penalty: float = 50.0,
    ) -> None:
        self.kv_bank = kv_bank
        self.full_attn_layers = tuple(int(x) for x in full_attn_layers)
        self.m_sal = int(m_sal)
        self.window = int(window)
        self.sink = int(sink)
        self.fold_trigger = int(fold_trigger)
        self.use_dedup_nms = bool(use_dedup_nms)
        self.tau_cos = float(tau_cos)
        self.dedup_penalty = float(dedup_penalty)

    @staticmethod
    def cache_kv_bytes(pkv: Any) -> int:
        kv_b = 0
        for lyr in getattr(pkv, "layers", []):
            ks = getattr(lyr, "keys", None)
            vs = getattr(lyr, "values", None)
            if isinstance(ks, torch.Tensor) and ks.ndim == 4:
                kv_b += ks.numel() * ks.element_size() + vs.numel() * vs.element_size()
        return kv_b

    @torch.no_grad()
    def generate_o1_kv(
        self,
        model: nn.Module,
        tok: Any,
        input_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 64,
        prefill_chunk: int = 512,
        m_sal: int | None = None,
        window: int | None = None,
        sink: int | None = None,
        use_dedup_nms: bool | None = None,
    ) -> dict[str, Any]:
        """Run `O(1)` Learned Salience KV prefill + decode (works cleanly on both CUDA & CPU)."""
        if self.kv_bank is None:
            raise RuntimeError("Tier1WorkingMemoryKV requires a loaded `Qwen35LearnedKVBank` for O(1) KV eviction.")

        dev = _model_device(model)
        eos_ids = _model_eos_ids(tok)
        M = int(self.m_sal if m_sal is None else m_sal)
        W = int(self.window if window is None else window)
        S = int(self.sink if sink is None else sink)
        trig = max(1, self.fold_trigger)
        dedup = self.use_dedup_nms if use_dedup_nms is None else bool(use_dedup_nms)
        full_set = set(self.full_attn_layers)

        mem_state: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        folds = 0

        def _consolidate(pkv: Any) -> None:
            nonlocal folds
            did_fold = False
            for idx, lyr in enumerate(getattr(pkv, "layers", [])):
                if idx not in full_set:
                    continue
                ks, vs = getattr(lyr, "keys", None), getattr(lyr, "values", None)
                if not (isinstance(ks, torch.Tensor) and ks.ndim == 4):
                    continue
                cur_len = int(ks.shape[-2])
                k_sp, v_sp, s_sp = mem_state.get(idx, (None, None, None))
                mem_len = int(k_sp.shape[-2]) if k_sp is not None else 0
                local_len = cur_len - (S + mem_len)
                if local_len <= W + trig:
                    continue

                did_fold = True
                evict_n = local_len - W
                k_sink, v_sink = ks[:, :, :S, :], vs[:, :, :S, :]
                ev_s, ev_e = S + mem_len, S + mem_len + evict_n
                k_ev, v_ev = ks[:, :, ev_s:ev_e, :], vs[:, :, ev_s:ev_e, :]
                k_win, v_win = ks[:, :, ev_e:, :], vs[:, :, ev_e:, :]

                if M <= 0:
                    lyr.keys = torch.cat([k_sink, k_win], dim=-2).contiguous()
                    lyr.values = torch.cat([v_sink, v_win], dim=-2).contiguous()
                    continue

                s_new = self.kv_bank.layers[str(idx)].score_tokens(k_ev, v_ev)
                if k_sp is not None and v_sp is not None and s_sp is not None and k_sp.shape[-2] > 0:
                    k_pool = torch.cat([k_sp, k_ev], dim=-2)
                    v_pool = torch.cat([v_sp, v_ev], dim=-2)
                    s_pool = torch.cat([s_sp, s_new], dim=-1)
                else:
                    k_pool, v_pool, s_pool = k_ev, v_ev, s_new

                if dedup:
                    k_sal, v_sal, s_sal = dedup_nms_topk_salience(
                        k_pool, v_pool, s_pool, m_sal=M,
                        tau_cos=self.tau_cos, penalty=self.dedup_penalty, use_nope_only=True, rot_dim=64,
                    )
                else:
                    if int(k_pool.shape[-2]) > M:
                        top_s, top_idx = torch.topk(s_pool, k=M, dim=-1, sorted=False)
                        top_idx_s, perm = torch.sort(top_idx, dim=-1)
                        s_sal = top_s.gather(-1, perm)
                        g_idx = top_idx_s.unsqueeze(-1).expand(-1, -1, -1, int(k_pool.shape[-1]))
                        k_sal, v_sal = k_pool.gather(-2, g_idx), v_pool.gather(-2, g_idx)
                    else:
                        k_sal, v_sal, s_sal = k_pool, v_pool, s_pool

                mem_state[idx] = (k_sal, v_sal, s_sal)
                lyr.keys = torch.cat([k_sink, k_sal, k_win], dim=-2).contiguous()
                lyr.values = torch.cat([v_sink, v_sal, v_win], dim=-2).contiguous()
            if did_fold:
                folds += 1

        ids = input_ids.to(dev)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        L_in = int(ids.shape[1])
        c_sz = max(1, int(prefill_chunk))

        pkv: Any = None
        pos_seen = 0
        max_kv_bytes = 0
        logits_last: torch.Tensor | None = None

        t0 = time.perf_counter()
        for s0 in range(0, L_in, c_sz):
            chunk = ids[:, s0 : s0 + c_sz]
            clen = int(chunk.shape[1])
            is_last = (s0 + clen >= L_in)
            pos_ids = torch.arange(pos_seen, pos_seen + clen, device=dev, dtype=torch.long).unsqueeze(0)
            cache_len_now = pkv.get_seq_length() if pkv is not None else 0

            if clen > 1 and pos_seen > cache_len_now:
                kv_len = cache_len_now + clen
                q_idx = torch.arange(clen, device=dev).view(clen, 1)
                k_idx = torch.arange(kv_len, device=dev).view(1, kv_len)
                m4d = (k_idx <= (cache_len_now + q_idx)).view(1, 1, clen, kv_len)
                amask: Any = {"full_attention": m4d, "linear_attention": None}
            else:
                amask = None

            if not is_last:
                base_out = model.model(
                    input_ids=chunk, attention_mask=amask, position_ids=pos_ids,
                    past_key_values=pkv, use_cache=True,
                )
                pkv = base_out.past_key_values
            else:
                out = model(
                    input_ids=chunk, attention_mask=amask, position_ids=pos_ids,
                    past_key_values=pkv, use_cache=True, logits_to_keep=1,
                )
                pkv = out.past_key_values
                logits_last = out.logits[:, -1, :]

            pos_seen += clen
            _consolidate(pkv)
            max_kv_bytes = max(max_kv_bytes, self.cache_kv_bytes(pkv))

        assert logits_last is not None
        entropies: list[float] = [_token_entropy_from_logits(logits_last[0])]
        nxt = int(logits_last[0].argmax().item())
        gen: list[int] = []

        for step_i in range(int(max_new_tokens)):
            if nxt in eos_ids:
                break
            gen.append(nxt)
            if step_i == int(max_new_tokens) - 1:
                break
            step_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            pos_ids = torch.tensor([[pos_seen]], dtype=torch.long, device=dev)
            out = model(
                input_ids=step_t,
                attention_mask={"full_attention": None, "linear_attention": None},
                position_ids=pos_ids,
                past_key_values=pkv,
                use_cache=True,
                logits_to_keep=1,
            )
            pkv = out.past_key_values
            entropies.append(_token_entropy_from_logits(out.logits[0, -1, :]))
            nxt = int(out.logits[0, -1, :].argmax().item())
            pos_seen += 1
            _consolidate(pkv)
            max_kv_bytes = max(max_kv_bytes, self.cache_kv_bytes(pkv))

        txt = tok.decode(gen, skip_special_tokens=True).strip()
        return {
            "text": txt,
            "n_tokens": len(gen),
            "folds": folds,
            "fixed_kv_mb": round(max_kv_bytes / (1024 ** 2), 3),
            "mean_fork_entropy": round(sum(entropies) / max(1, len(entropies)), 4),
            "wall_s": round(time.perf_counter() - t0, 3),
        }


# ---------------------------------------------------------------------------
# Tier 2: DeltaNet-SVD Compressed Episodic Memory Bank (Paper A, r=4 INT8)
# ---------------------------------------------------------------------------


@dataclass
class EpisodicRecord:
    episode_id: str
    slot: CompressedHybridSlot
    key_vec: torch.Tensor  # [D] unit CPU vector for fast cosine retrieval
    created_ts: float
    meta: dict[str, Any] = field(default_factory=dict)


class Tier2EpisodicDeltaNetBank:
    """Tier 2 Medium-Term Episodic Memory using Paper A's `DeltaNet-SVD` (`r=4`, `INT8`) snapshots."""

    def __init__(self, *, rank: int = 4, quant: str = "int8") -> None:
        self.rank = int(rank)
        self.quant = str(quant)
        self.episodes: dict[str, EpisodicRecord] = {}

    def record_from_cache(
        self,
        episode_id: str,
        cache: Any,
        key_vec: torch.Tensor,
        *,
        sys_cache: Any | None = None,
        keep_kv: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> EpisodicRecord:
        """Compress a live `Qwen3.5` hybrid cache into an `r=4` INT8 DeltaNet-SVD episodic snapshot."""
        if sys_cache is not None:
            slot = delta_compress_qwen35_fact(
                cache, sys_cache, slot_id=episode_id, rank=self.rank, quant=self.quant,
            )
        else:
            slot = compress_qwen35_cache_svd(
                cache, slot_id=episode_id, rank=self.rank, quant=self.quant, keep_conv=False, keep_kv=keep_kv,
            )
        kv = F.normalize(key_vec.detach().float().cpu().view(-1), dim=-1, eps=1e-8)
        rec = EpisodicRecord(
            episode_id=str(episode_id),
            slot=slot,
            key_vec=kv,
            created_ts=time.time(),
            meta=dict(meta or {}),
        )
        self.episodes[rec.episode_id] = rec
        return rec

    def retrieve_top_k(self, query_vec: torch.Tensor, top_k: int = 1, min_cos: float = 0.0) -> list[tuple[str, float]]:
        if not self.episodes:
            return []
        q = F.normalize(query_vec.detach().float().cpu().view(-1), dim=-1, eps=1e-8)
        scored: list[tuple[str, float]] = []
        for eid, rec in self.episodes.items():
            c = float(torch.dot(q, rec.key_vec).item())
            if c >= float(min_cos):
                scored.append((eid, round(c, 4)))
        scored.sort(key=lambda x: -x[1])
        return scored[: max(1, int(top_k))]

    def recall_cache(
        self,
        episode_ids: Sequence[str],
        template_cache: Any,
        rotary_emb: Any | None = None,
        *,
        sys_cache: Any | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> Any:
        """Reconstruct a single episode or analytically superpose multiple episodes in `O(1)` DeltaNet memory!"""
        slots = [self.episodes[eid].slot for eid in episode_ids]
        if len(slots) == 1 and sys_cache is None:
            return decompress_slot_to_qwen35_cache(
                slots[0], template_cache, device=device, dtype=dtype, drop_kv=(len(slots[0].full_kv) == 0),
            )
        if sys_cache is not None:
            merged, _ = delta_superpose_qwen35_slots(
                sys_cache, slots, rotary_emb, mode="delta_gdn_only_zero_fact_kv", device=device, dtype=dtype,
            )
            return merged
        merged, _ = superpose_qwen35_slots(
            slots, template_cache, rotary_emb, mode="gdn_only_zero_kv", device=device, dtype=dtype,
        )
        return merged

    def total_bytes(self) -> int:
        return sum(rec.slot.total_bytes + rec.key_vec.numel() * rec.key_vec.element_size() for rec in self.episodes.values())

    def total_mb(self) -> float:
        return round(self.total_bytes() / (1024 ** 2), 4)


# ---------------------------------------------------------------------------
# Unified 3-Tier Living Brain (`Qwen35LivingBrain`)
# ---------------------------------------------------------------------------


class Qwen35LivingBrain:
    """Unified 3-Tier Living "Grow-While-Thinking" Brain for `Qwen3.5-4B` (Paper C Core Prototype).

    Coordinates:
      - Tier 1 (`tier1_kv`): `O(1)` Learned Salience Working Memory KV (`2.11 MB` scorer, `0.00 MB` spill)
      - Tier 2 (`tier2_episodic`): `DeltaNet-SVD` (`r=4` INT8) Compressed Episodic State Bank
      - Tier 3 (`tier3_neurons`): `DynamicGatedNeuronBank` with Self-Triggered Growth, Exact 64-tok
        Chunked `lm_head` Backward, and Law #25 Anchor KL Rollback Guard (`KL <= 0.003`, rollback `> 0.005`)!
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        cfg: LivingBrainConfig | None = None,
        kv_bank: Qwen35LearnedKVBank | None = None,
    ) -> None:
        self.model = model
        self.tok = tokenizer
        self.cfg = cfg or LivingBrainConfig()
        self.device = _model_device(model)

        # Ensure base model weights stay 100% frozen!
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Infer hidden_size from model config if available
        h_sz = int(getattr(getattr(model, "config", None), "hidden_size", self.cfg.neuron_cfg.hidden_size))
        self.cfg.neuron_cfg.hidden_size = h_sz
        self.cfg.neuron_cfg.target_layers = tuple(int(x) for x in self.cfg.target_layers)

        # Tier 1: O(1) Learned Salience Working Memory KV
        self.tier1_kv = Tier1WorkingMemoryKV(
            kv_bank=kv_bank,
            full_attn_layers=self.cfg.full_attn_layers,
            m_sal=self.cfg.tier1_m_sal,
            window=self.cfg.tier1_window,
            sink=self.cfg.tier1_sink,
            fold_trigger=self.cfg.tier1_fold_trigger,
            use_dedup_nms=self.cfg.tier1_use_dedup_nms,
            tau_cos=self.cfg.tier1_tau_cos,
            dedup_penalty=self.cfg.tier1_dedup_penalty,
        )

        # Tier 2: DeltaNet-SVD (r=4 INT8) Compressed Episodic State Bank
        self.tier2_episodic = Tier2EpisodicDeltaNetBank(
            rank=self.cfg.tier2_svd_rank,
            quant=self.cfg.tier2_svd_quant,
        )

        # Tier 3: Dynamically Allocated Gated Orthogonal Neuron Bank
        self.tier3_neurons = DynamicGatedNeuronBank(self.cfg.neuron_cfg).to(self.device)
        self.tier3_neurons.attach_to_model(self.model)

        # Law #25 Anchor KL Guard & Autonomous Growth Policy
        self.kl_guard = AnchorKLGuard(
            kl_target=self.cfg.neuron_cfg.kl_target,
            kl_rollback_threshold=self.cfg.neuron_cfg.kl_rollback_threshold,
            chunk_size=self.cfg.neuron_cfg.lm_head_chunk_size,
        )
        self.trigger_policy = SelfTriggeredGrowthPolicy(self.cfg.trigger_cfg)

    def calibrate_background(self, prompt_slices: Sequence[tuple[torch.LongTensor, int, int | None]]) -> None:
        self.tier3_neurons.calibrate_background_mean(self.model, prompt_slices)

    def register_kl_anchors(self, anchor_ids_list: Sequence[torch.LongTensor], top_k: int = 64) -> int:
        prev = [self.tier3_neurons.layers[str(l)].active for l in self.tier3_neurons.target_layers]
        self.tier3_neurons.set_active(False)
        try:
            return self.kl_guard.register_anchors(self.model, anchor_ids_list, top_k=top_k)
        finally:
            for l_idx, a in zip(self.tier3_neurons.target_layers, prev):
                self.tier3_neurons.layers[str(l_idx)].active = a

    @torch.no_grad()
    def greedy_generate(
        self,
        input_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 128,
        use_tier3: bool = True,
        content_start: int = 0,
        content_end: int | None = None,
        return_cache: bool = False,
    ) -> dict[str, Any]:
        """Greedy autoregressive generation with exact fork-entropy tracking & optional Tier 3 prompt latching."""
        dev = self.device
        eos_ids = _model_eos_ids(self.tok)
        ids = input_ids.to(dev)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)

        latch_info: dict[str, dict[str, float]] = {}
        self.tier3_neurons.clear_prompt_latches()
        self.tier3_neurons.set_active(bool(use_tier3))
        if use_tier3 and self.tier3_neurons.num_clusters > 0:
            latch_info = self.tier3_neurons.latch_from_prompt(
                self.model, ids, content_start=content_start, content_end=content_end,
            )

        t0 = time.perf_counter()
        try:
            out = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
            pkv = out.past_key_values
            logits_last = out.logits[0, -1, :]
            entropies: list[float] = [_token_entropy_from_logits(logits_last)]
            nxt = int(logits_last.argmax().item())
            gen: list[int] = []

            for step_i in range(int(max_new_tokens)):
                if nxt in eos_ids:
                    break
                gen.append(nxt)
                if step_i == int(max_new_tokens) - 1:
                    break
                step_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                out = self.model(input_ids=step_t, past_key_values=pkv, use_cache=True, logits_to_keep=1)
                pkv = out.past_key_values
                logits_last = out.logits[0, -1, :]
                entropies.append(_token_entropy_from_logits(logits_last))
                nxt = int(logits_last.argmax().item())
        finally:
            self.tier3_neurons.clear_prompt_latches()

        txt = self.tok.decode(gen, skip_special_tokens=True).strip()
        active_clusters = [cid for cid, st in latch_info.items() if st.get("active")]
        res: dict[str, Any] = {
            "text": txt,
            "n_tokens": len(gen),
            "mean_fork_entropy": round(sum(entropies) / max(1, len(entropies)), 4),
            "max_fork_entropy": round(max(entropies) if entropies else 0.0, 4),
            "activated_clusters": active_clusters,
            "latch_info": latch_info,
            "wall_s": round(time.perf_counter() - t0, 3),
        }
        if return_cache:
            res["past_key_values"] = pkv
        return res

    def think_and_check_growth(
        self,
        skill_id: str,
        probe_ids: torch.LongTensor,
        verifier_fn: Callable[[str], bool] | None = None,
        *,
        max_new_tokens: int = 96,
        content_start: int = 0,
        content_end: int | None = None,
    ) -> dict[str, Any]:
        """Run initial zero-context attempt, check entropy + verifier, and evaluate autonomous growth policy."""
        gen = self.greedy_generate(
            probe_ids,
            max_new_tokens=max_new_tokens,
            use_tier3=True,
            content_start=content_start,
            content_end=content_end,
        )
        ver_ok = bool(verifier_fn(gen["text"])) if verifier_fn is not None else None
        decision = self.trigger_policy.evaluate(
            mean_fork_entropy=gen["mean_fork_entropy"],
            verifier_passed=ver_ok,
            verified_solution_available=True,
            skill_id=skill_id,
        )
        return {
            "skill_id": skill_id,
            "initial_text": gen["text"],
            "mean_fork_entropy": gen["mean_fork_entropy"],
            "verifier_passed": ver_ok,
            "decision": asdict(decision),
        }

    def consolidate_skill_tier3(
        self,
        skill_id: str,
        train_examples: Sequence[tuple[list[int], list[int], int, int | None]],
        *,
        steps: int = 28,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 1.0,
        k_new: int | None = None,
        tau_gate: float | None = None,
        beta_kl: float | None = None,
        loss_stop: float = 0.04,
        enforce_kl_rollback: bool = True,
    ) -> dict[str, Any]:
        """Sleep Consolidation -> Live Tier 3 Neuron Growth with Exact 64-tok Chunked `lm_head` Backward
        & Law #25 Anchor KL Rollback Guard (`KL <= 0.003`, auto-rollback if `KL > 0.005`)!

        Each item in `train_examples` is `(prompt_ids, completion_ids, content_start, content_end)`.
        """
        t0 = time.perf_counter()
        dev = self.device
        base = getattr(self.model, "model", self.model)
        layers = base.layers
        lm_head = self.model.lm_head
        min_layer = min(self.tier3_neurons.target_layers)
        chunk_sz = int(self.cfg.neuron_cfg.lm_head_chunk_size)
        eff_beta_kl = float(self.cfg.neuron_cfg.beta_kl if beta_kl is None else beta_kl)

        # 1. Snapshot bank BEFORE growing so rollback is 100% lossless!
        snap_before = self.tier3_neurons.snapshot_state()
        kl_before = self.kl_guard.measure_kl(self.model, neuron_bank=self.tier3_neurons)

        # 2. Extract centered unit-normalized per-layer gate keys from training prompts!
        key_accum: dict[int, list[torch.Tensor]] = {l: [] for l in self.tier3_neurons.target_layers}
        for p_ids, _c_ids, c_s, c_e in train_examples:
            p_t = torch.tensor([list(p_ids)], dtype=torch.long, device=dev)
            means = self.tier3_neurons.extract_layer_hidden_means(
                self.model, p_t, content_start=c_s, content_end=c_e,
            )
            for l_idx, v in means.items():
                bg = self.tier3_neurons.layers[str(l_idx)].bg_mean.detach().cpu().float()
                key_accum[l_idx].append(v.float() - bg)

        gate_keys: dict[int, torch.Tensor] = {
            l_idx: F.normalize(torch.stack(vecs, dim=0).mean(dim=0), dim=-1, eps=1e-8)
            for l_idx, vecs in key_accum.items()
        }

        # 3. Dynamically allocate the new gated orthogonal neuron cluster across target MLP layers!
        self.tier3_neurons.grow_cluster(
            cluster_id=skill_id,
            gate_keys=gate_keys,
            k_new=k_new,
            tau_gate=tau_gate,
            meta={"n_train_examples": len(train_examples)},
        )
        trainable_params = self.tier3_neurons.set_trainable_cluster(skill_id)
        self.tier3_neurons.set_active(True)

        # 4. Pre-compute detached frozen stem states up to `min_layer` ONCE per training example
        #    AND for each KL anchor probe -> fast training & strictly `< 4.0 GB` VRAM!
        def _build_frozen_stem(full_ids: torch.LongTensor) -> dict[str, Any]:
            L = int(full_ids.shape[1])
            pos_ids = torch.arange(L, device=dev, dtype=torch.long).unsqueeze(0)
            embeds = base.embed_tokens(full_ids)
            pos_emb = base.rotary_emb(embeds, pos_ids)
            masks = {"full_attention": None, "sliding_attention": None, "linear_attention": None}
            h = embeds
            for lid in range(0, min_layer):
                lyr = layers[lid]
                attn_type = getattr(lyr, "block_type", getattr(lyr, "attention_type", "full_attention"))
                lmask = masks.get(attn_type) if isinstance(masks, dict) else None
                out_l = lyr(
                    h, attention_mask=lmask, position_ids=pos_ids,
                    past_key_values=None, use_cache=False, position_embeddings=pos_emb,
                )
                h = out_l[0] if isinstance(out_l, tuple) else out_l
            return {"h_in": h.detach(), "masks": masks, "pos_emb": pos_emb, "pos_ids": pos_ids}

        cached_train: list[dict[str, Any]] = []
        with torch.no_grad():
            self.tier3_neurons.set_active(False)
            for p_ids, c_ids, c_s, c_e in train_examples:
                full_list = list(p_ids) + list(c_ids)
                full_t = torch.tensor([full_list], dtype=torch.long, device=dev)
                stem = _build_frozen_stem(full_t)
                pl = len(p_ids)
                p_t = torch.tensor([list(p_ids)], dtype=torch.long, device=dev)
                prompt_means = self.tier3_neurons.extract_layer_hidden_means(
                    self.model, p_t, content_start=c_s, content_end=c_e,
                )
                stem["pl"] = pl
                stem["targets"] = full_t[0, pl:].detach()
                stem["prompt_means"] = prompt_means
                cached_train.append(stem)

            cached_anchors: list[dict[str, Any]] = []
            if eff_beta_kl > 0.0 and self.kl_guard.probes:
                for pr in self.kl_guard.probes:
                    a_ids = pr["input_ids"].to(dev)
                    astem = _build_frozen_stem(a_ids)
                    astem["tail_n"] = int(pr["tail_n"])
                    astem["ref_top_idx"] = pr["ref_top_idx"].to(dev)
                    astem["ref_probs"] = pr["ref_probs"].to(dev, dtype=torch.float32)
                    astem["prompt_means"] = self.tier3_neurons.extract_layer_hidden_means(self.model, a_ids)
                    cached_anchors.append(astem)
            self.tier3_neurons.set_active(True)

        # 5. Optimize ONLY the newly grown cluster via exact 64-tok chunked `lm_head` backward!
        opt = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=float(weight_decay))
        ce_hist: list[float] = []
        n_ex = max(1, len(cached_train))
        n_anc = max(1, len(cached_anchors))

        def _run_upper(stem_item: dict[str, Any]) -> torch.Tensor:
            h = stem_item["h_in"]
            masks = stem_item["masks"]
            pos_emb = stem_item["pos_emb"]
            pos_ids = stem_item["pos_ids"]
            for lid in range(min_layer, len(layers)):
                lyr = layers[lid]
                attn_type = getattr(lyr, "block_type", getattr(lyr, "attention_type", "full_attention"))
                lmask = masks.get(attn_type) if isinstance(masks, dict) else None
                out_l = lyr(
                    h, attention_mask=lmask, position_ids=pos_ids,
                    past_key_values=None, use_cache=False, position_embeddings=pos_emb,
                )
                h = out_l[0] if isinstance(out_l, tuple) else out_l
            return base.norm(h)

        for step_i in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            step_ce = 0.0

            # 5a. Skill CE loss via exact 64-tok chunked lm_head backward
            for st_item in cached_train:
                for l_idx, h_m in st_item["prompt_means"].items():
                    self.tier3_neurons.layers[str(l_idx)].latch_prompt_state(h_m)
                h_norm = _run_upper(st_item)
                pl = int(st_item["pl"])
                h_pred = h_norm[0, pl - 1 : -1, :]  # [L_comp, D]
                ce_val, grad_h = chunked_lm_head_ce_backward(
                    h_pred, st_item["targets"], lm_head, chunk_size=chunk_sz, loss_scale=1.0 / float(n_ex),
                )
                h_pred.backward(grad_h)
                step_ce += ce_val / float(n_ex)
                self.tier3_neurons.clear_prompt_latches()

            # 5b. Anchor KL regularization (exact 64-tok chunked lm_head backward)
            if eff_beta_kl > 0.0 and cached_anchors:
                for a_item in cached_anchors:
                    # Only pay backward cost if any cluster actually activates on this anchor!
                    any_act = False
                    for l_idx, h_m in a_item["prompt_means"].items():
                        summ = self.tier3_neurons.layers[str(l_idx)].latch_prompt_state(h_m)
                        if any(g_v > 0.0 for g_v, _ in summ.values()):
                            any_act = True
                    if any_act:
                        h_norm_a = _run_upper(a_item)
                        t_n = int(a_item["tail_n"])
                        h_tail = h_norm_a[0, -t_n:, :]
                        _kl_a, grad_ha = chunked_lm_head_topk_kl_backward(
                            h_tail,
                            a_item["ref_top_idx"],
                            a_item["ref_probs"],
                            lm_head,
                            chunk_size=chunk_sz,
                            loss_scale=eff_beta_kl / float(n_anc),
                        )
                        h_tail.backward(grad_ha)
                    self.tier3_neurons.clear_prompt_latches()

            torch.nn.utils.clip_grad_norm_(trainable_params, float(max_grad_norm))
            opt.step()
            ce_hist.append(step_ce)
            if loss_stop > 0.0 and step_ce <= float(loss_stop) and step_i >= 4:
                break

        # Freeze newly trained cluster & evaluate exact post-training Anchor KL!
        self.tier3_neurons.set_trainable_cluster(None)
        self.tier3_neurons.clear_prompt_latches()
        kl_after = self.kl_guard.measure_kl(self.model, neuron_bank=self.tier3_neurons)

        rolled_back = False
        if enforce_kl_rollback and self.kl_guard.should_rollback(kl_after):
            self.tier3_neurons.restore_state(snap_before)
            rolled_back = True

        kl_final = self.kl_guard.measure_kl(self.model, neuron_bank=self.tier3_neurons) if rolled_back else kl_after
        return {
            "skill_id": skill_id,
            "steps_run": len(ce_hist),
            "ce_before": round(ce_hist[0], 4) if ce_hist else 0.0,
            "ce_after": round(ce_hist[-1], 4) if ce_hist else 0.0,
            "kl_before": round(kl_before, 6),
            "kl_after_raw": round(kl_after, 6),
            "kl_final": round(kl_final, 6),
            "law25_aligned": bool(self.kl_guard.is_law25_aligned(kl_final)),
            "rolled_back": rolled_back,
            "num_clusters": self.tier3_neurons.num_clusters,
            "bank_bf16_mb": self.tier3_neurons.bf16_mb(),
            "wall_s": round(time.perf_counter() - t0, 2),
        }

    def footprint_summary(self) -> dict[str, Any]:
        return {
            "tier1_kv_scorer_mb": self.tier1_kv.kv_bank.param_mb() if self.tier1_kv.kv_bank is not None else 0.0,
            "tier2_episodic_count": len(self.tier2_episodic.episodes),
            "tier2_episodic_mb": self.tier2_episodic.total_mb(),
            "tier3_num_clusters": self.tier3_neurons.num_clusters,
            "tier3_param_count": self.tier3_neurons.param_count(),
            "tier3_bf16_mb": self.tier3_neurons.bf16_mb(),
            "tier3_target_layers": list(self.tier3_neurons.target_layers),
        }
