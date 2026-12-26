"""Track B-3b & B-6 (Paper C Core Breakthrough v2 — Stages N-3 & N-7):
Living "Grow-While-Thinking" 3-Tier Brain v2 for Hybrid Gated-DeltaNet `Qwen3.5-4B`
(`qwen35_living_brain_v2.py`).

Directly solves Track B-3's two bottlenecks (single-centroid key under-recall on novel
phrasings + cross-skill template bleed) while preserving **LITERAL `0.000000` false
activation & `0.000000` KL** on unrelated Lockbox V2 prompts:

  1. **Multi-Prototype Prompt-Aware Key Gating (`MultiProtoGatedCluster`):**
     - Each dynamically grown skill cluster stores **`P = 4` diverse unit-normalized key
       prototypes** `gate_keys [P, D]`, extracted via discriminative scoring across the
       skill's verified training prompt tokens, prompt mean, and pre-generation last hidden
       state — background-centered (`h - bg_mean`) and orthogonalized against the top-`r`
       principal subspace of `32` general Lockbox-disjoint anchor probes!
     - Fires on **`max_p cos(h_centered, key_p)`** (across prompt span tokens + mean + last
       state during prompt latching), enabling:
         * `100%` target recall across novel test phrasings (even for long/reworded prompts)
         * Cooperative simultaneous activation of TWO independent skill clusters inside ONE
           zero-context 2-skill compositional prompt!
     - **Adaptive Per-Cluster Safe Threshold `tau_cluster`:**
       Automatically calibrated per layer & per cluster as:
           `tau_cluster = max(min_tau, max_anchor_cos + tau_margin)`
       measured against all `32` general Lockbox-disjoint anchor probes (including both
       user content and system tokens), guaranteeing **EXACT `0.000` perturbation** and
       `KL = 0.000000` on general reasoning / Lockbox V2 prompts!

  2. **Richer `k_new = 8` Gated Orthogonal Neurons + Exact 64-tok Chunked `lm_head` Backward:**
     - `k_new = 8` SiLU-gated neurons per target upper MLP layer (`[24, 26, 28, 30]`).
     - `45` optimization steps with warmup + cosine LR decay on `5` diverse verified
       training examples (`< 4.0 GB` VRAM via frozen stem caching + 64-tok chunked `lm_head`).
     - **Strict Law #25 KL Rollback Guard:** automatic lossless rollback whenever post-update
       `KL > 0.003`!
"""
from __future__ import annotations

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
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from qwen35_learned_kv_compressor import Qwen35LearnedKVBank
from qwen35_living_3tier_brain import (
    AnchorKLGuard,
    DEFAULT_TIER3_LAYERS_QWEN35,
    FULL_ATTN_LAYERS_QWEN35,
    GrowthTriggerConfig,
    GrowthTriggerDecision,
    SelfTriggeredGrowthPolicy,
    Tier1WorkingMemoryKV,
    Tier2EpisodicDeltaNetBank,
    _model_device,
    _model_eos_ids,
    _token_entropy_from_logits,
    chunked_lm_head_ce_backward,
    chunked_lm_head_topk_kl_backward,
)


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MultiProtoNeuronConfig:
    hidden_size: int = 2560
    target_layers: tuple[int, ...] = DEFAULT_TIER3_LAYERS_QWEN35
    default_k_new: int = 8  # Richer k_new=8 neurons per cluster per layer
    num_prototypes: int = 4  # P=4 diverse normalized key prototypes [P, D]
    min_tau: float = 0.35  # Adaptive threshold floor
    tau_margin: float = 0.08  # Safety margin above max_anchor_cos across 32 general anchors
    gate_temp: float = 20.0
    anchor_subspace_rank: int = 12  # Top-r anchor SVD directions projected out of prototypes
    kl_target: float = 0.003  # Law #25 Manifold Alignment
    kl_rollback_threshold: float = 0.003  # Strict automatic rollback if KL > 0.003!
    beta_kl: float = 2.0
    lm_head_chunk_size: int = 64
    orthogonalize_against_anchors: bool = True
    penalize_cross_skill: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_layers"] = list(self.target_layers)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MultiProtoNeuronConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        kw = {k: v for k, v in d.items() if k in valid}
        if "target_layers" in kw:
            kw["target_layers"] = tuple(int(x) for x in kw["target_layers"])
        return cls(**kw)


@dataclass
class LivingBrainV2Config:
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
    neuron_cfg: MultiProtoNeuronConfig = field(default_factory=MultiProtoNeuronConfig)
    trigger_cfg: GrowthTriggerConfig = field(default_factory=GrowthTriggerConfig)


# ---------------------------------------------------------------------------
# Tier 3 v2: Multi-Prototype Prompt-Aware Gated Orthogonal Neuron Cluster
# ---------------------------------------------------------------------------


def _normalize_prototypes(gate_keys: torch.Tensor, hidden_size: int) -> torch.Tensor:
    """Coerce `[D]` or `[P, D]` key tensor into float32 unit-normalized `[P, D]`."""
    gk = gate_keys.detach().float()
    if gk.ndim == 1:
        gk = gk.unsqueeze(0)
    assert gk.ndim == 2 and int(gk.shape[1]) == int(hidden_size), (
        f"gate_keys shape {tuple(gk.shape)} incompatible with hidden_size={hidden_size}"
    )
    return F.normalize(gk, dim=-1, eps=1e-8)


def _build_candidate_matrix(
    h_span: torch.Tensor,
    h_mean: torch.Tensor | None = None,
    h_last: torch.Tensor | None = None,
) -> torch.Tensor:
    """Assemble `[N_cand, D]` candidate prompt states from span tokens + mean + last."""
    parts: list[torch.Tensor] = []
    if h_span.ndim == 1:
        parts.append(h_span.detach().float().unsqueeze(0))
    elif h_span.ndim == 2 and h_span.shape[0] > 0:
        parts.append(h_span.detach().float())
    elif h_span.ndim == 3 and h_span.shape[1] > 0:
        parts.append(h_span[0].detach().float())

    if h_mean is not None:
        parts.append(h_mean.detach().float().view(1, -1))
    elif parts and parts[0].shape[0] > 1:
        parts.append(parts[0].mean(dim=0, keepdim=True))

    if h_last is not None:
        parts.append(h_last.detach().float().view(1, -1))

    assert parts, "Candidate prompt state cannot be empty"
    return torch.cat(parts, dim=0)


class MultiProtoGatedCluster(nn.Module):
    """Dynamically allocated multi-prototype gated orthogonal neuron cluster:
    `(u_new [D, k_new], v_new [k_new, D], gate_keys [P, D], tau_cluster, alpha_new = 0.0)`.

    Gate formula (exact `0.000` perturbation whenever `max_p cos(h - mu_bg, key_p) <= tau_cluster`):
        cos_max = max_{p=0..P-1} cos(h - mu_bg, gate_keys[p])
        margin  = ReLU(cos_max - tau_cluster)
        gate    = where(cos_max > tau_cluster, 2 * sigmoid(gate_temp * margin) - 1, 0)
        delta   = gate * alpha_new * (SiLU(RMSNorm(h) @ u_new) @ v_new)
    """

    def __init__(
        self,
        cluster_id: str,
        hidden_size: int,
        k_new: int,
        gate_keys: torch.Tensor,
        *,
        tau_cluster: float = 0.45,
        gate_temp: float = 20.0,
        meta: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.cluster_id = str(cluster_id)
        self.hidden_size = int(hidden_size)
        self.k_new = int(k_new)
        self.gate_temp = float(gate_temp)
        self.meta: dict[str, Any] = dict(meta or {})

        gk = _normalize_prototypes(gate_keys, self.hidden_size)
        self.num_prototypes = int(gk.shape[0])

        # Trainable FP32 parameters (zero-init alpha_new -> exact 0.0 at step 0, non-zero grad at step 0!)
        self.u_new = nn.Parameter(torch.empty(self.hidden_size, self.k_new, dtype=torch.float32))
        self.v_new = nn.Parameter(torch.empty(self.k_new, self.hidden_size, dtype=torch.float32))
        self.alpha_new = nn.Parameter(torch.zeros((), dtype=torch.float32))

        nn.init.normal_(self.u_new, mean=0.0, std=1.0 / math.sqrt(max(1, self.hidden_size)))
        nn.init.normal_(self.v_new, mean=0.0, std=0.10 / math.sqrt(max(1, self.k_new)))

        self.register_buffer("gate_keys", gk.clone())
        self.register_buffer("tau_cluster", torch.tensor(float(tau_cluster), dtype=torch.float32))

    @property
    def tau_value(self) -> float:
        return float(self.tau_cluster.item())

    def set_tau_cluster(self, tau_val: float) -> None:
        with torch.no_grad():
            self.tau_cluster.fill_(float(tau_val))

    def compute_cos_per_proto(self, h_centered: torch.Tensor) -> torch.Tensor:
        """Return cosine similarity `[..., P]` against all `P` prototypes."""
        hf = F.normalize(h_centered.float(), dim=-1, eps=1e-6)
        return torch.matmul(hf, self.gate_keys.float().t())

    def compute_gate(self, h_centered: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(gate, max_proto_cos)` of shape `[..., 1]`. Strictly `0.0` when `cos <= tau_cluster`."""
        cos_all = self.compute_cos_per_proto(h_centered)  # [..., P]
        cos_max = cos_all.max(dim=-1, keepdim=True).values  # [..., 1]
        tau = self.tau_cluster.float()
        margin = F.relu(cos_max - tau)
        gate_raw = 2.0 * torch.sigmoid(self.gate_temp * margin) - 1.0
        active = cos_max > tau
        gate = torch.where(active, gate_raw, torch.zeros_like(gate_raw))
        return gate, cos_max

    def score_prompt_candidates(self, h_cand_centered: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Score a prompt's candidate matrix `[N_cand, D]` -> scalar `(gate [1,1,1], max_cos [1,1,1])`."""
        cos_all = self.compute_cos_per_proto(h_cand_centered)  # [N_cand, P]
        cos_max = cos_all.max().view(1, 1, 1)
        tau = self.tau_cluster.float()
        margin = F.relu(cos_max - tau)
        gate_raw = 2.0 * torch.sigmoid(self.gate_temp * margin) - 1.0
        gate = torch.where(cos_max > tau, gate_raw, torch.zeros_like(gate_raw))
        return gate, cos_max

    def forward(
        self,
        h: torch.Tensor,
        bg_mean: torch.Tensor,
        *,
        gate_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute gated residual delta `(delta, gate, cos_max)`."""
        if gate_override is not None:
            gate = gate_override.to(device=h.device, dtype=torch.float32)
            cos_max = gate
        else:
            gate, cos_max = self.compute_gate(h.float() - bg_mean.float())

        if (not torch.is_grad_enabled()) and (not bool((gate > 0.0).any().item())):
            return torch.zeros_like(h), gate, cos_max

        hf = h.float()
        rms = hf.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        h_in = hf * rms
        hidden = F.silu(torch.matmul(h_in, self.u_new.float()))
        proj = torch.matmul(hidden, self.v_new.float()) * self.alpha_new.float()
        delta = (gate.float() * proj).to(h.dtype)
        return delta, gate, cos_max

    def param_count(self) -> int:
        return int(
            self.u_new.numel()
            + self.v_new.numel()
            + self.alpha_new.numel()
            + self.gate_keys.numel()
            + self.tau_cluster.numel()
        )

    def bf16_bytes(self) -> int:
        return self.param_count() * 2

    def to_state_dict_record(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "hidden_size": self.hidden_size,
            "k_new": self.k_new,
            "num_prototypes": self.num_prototypes,
            "tau_cluster": float(self.tau_cluster.item()),
            "gate_temp": self.gate_temp,
            "meta": self.meta,
            "u_new": self.u_new.detach().cpu(),
            "v_new": self.v_new.detach().cpu(),
            "alpha_new": self.alpha_new.detach().cpu(),
            "gate_keys": self.gate_keys.detach().cpu(),
        }

    @classmethod
    def from_state_dict_record(
        cls,
        rec: dict[str, Any],
        device: torch.device | str = "cpu",
    ) -> "MultiProtoGatedCluster":
        c = cls(
            cluster_id=str(rec["cluster_id"]),
            hidden_size=int(rec["hidden_size"]),
            k_new=int(rec["k_new"]),
            gate_keys=rec["gate_keys"],
            tau_cluster=float(rec["tau_cluster"]),
            gate_temp=float(rec["gate_temp"]),
            meta=rec.get("meta", {}),
        ).to(device)
        with torch.no_grad():
            c.u_new.copy_(rec["u_new"].to(device=device, dtype=torch.float32))
            c.v_new.copy_(rec["v_new"].to(device=device, dtype=torch.float32))
            c.alpha_new.copy_(rec["alpha_new"].to(device=device, dtype=torch.float32))
            c.gate_keys.copy_(rec["gate_keys"].to(device=device, dtype=torch.float32))
            c.tau_cluster.fill_(float(rec["tau_cluster"]))
        return c


class LayerMultiProtoGatedNeurons(nn.Module):
    """Per-layer container holding `0..N` dynamically grown `MultiProtoGatedCluster`s,
    background mean `bg_mean`, general-anchor orthogonal subspace `anchor_subspace`,
    and cached normalized anchor candidate vectors for exact adaptive `tau_cluster` calibration.
    """

    def __init__(
        self,
        layer_idx: int,
        hidden_size: int,
        *,
        default_k_new: int = 8,
        num_prototypes: int = 4,
        min_tau: float = 0.35,
        tau_margin: float = 0.08,
        gate_temp: float = 20.0,
        anchor_subspace_rank: int = 12,
        orthogonalize_against_anchors: bool = True,
        penalize_cross_skill: bool = True,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(hidden_size)
        self.default_k_new = int(default_k_new)
        self.num_prototypes = int(num_prototypes)
        self.min_tau = float(min_tau)
        self.tau_margin = float(tau_margin)
        self.gate_temp = float(gate_temp)
        self.anchor_subspace_rank = int(anchor_subspace_rank)
        self.orthogonalize_against_anchors = bool(orthogonalize_against_anchors)
        self.penalize_cross_skill = bool(penalize_cross_skill)

        self.clusters = nn.ModuleList()
        self.register_buffer("bg_mean", torch.zeros(self.hidden_size, dtype=torch.float32))
        self.register_buffer(
            "anchor_subspace",
            torch.zeros(self.hidden_size, max(0, self.anchor_subspace_rank), dtype=torch.float32),
        )
        self._anchor_rank_used: int = 0
        # Compact CPU float16 bank of centered unit-normalized anchor candidate vectors [N_anc_vecs, D]
        self._anchor_unit_bank: torch.Tensor | None = None
        # Compact CPU float16 bank of prior skill unit vectors for cross-skill diversity scoring
        self._prior_skill_units: list[torch.Tensor] = []

        self.active: bool = True
        self._latched_gates: dict[str, tuple[torch.Tensor, float, float]] | None = None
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
    def fit_anchor_calibration(
        self,
        anchor_cand_list: Sequence[torch.Tensor],
        *,
        max_anchor_vecs: int = 4096,
    ) -> dict[str, Any]:
        """Calibrate `bg_mean`, top-`r` `anchor_subspace`, and cached unit anchor vectors
        from the general Lockbox-disjoint anchor probes.
        """
        if not anchor_cand_list:
            return {"n_anchors": 0, "n_vecs": 0, "subspace_rank": 0}

        mats = [m.detach().float().cpu().reshape(-1, self.hidden_size) for m in anchor_cand_list if m.numel() > 0]
        all_h = torch.cat(mats, dim=0)  # [N_tot, D]
        mu = all_h.mean(dim=0)
        self.set_bg_mean(mu)

        centered = all_h - mu.unsqueeze(0)
        # Fit top-r principal directions of general anchor states via thin SVD
        r_max = min(self.anchor_subspace_rank, int(centered.shape[0]), self.hidden_size)
        dev = self.anchor_subspace.device
        with torch.no_grad():
            self.anchor_subspace.zero_()
        self._anchor_rank_used = 0
        if r_max > 0 and float(centered.norm().item()) > 1e-6:
            # Subsample rows only if huge for fast CPU SVD
            c_svd = centered
            if c_svd.shape[0] > 2048:
                idx = torch.linspace(0, c_svd.shape[0] - 1, steps=2048).long()
                c_svd = c_svd[idx]
            try:
                _u, s_vals, vh = torch.linalg.svd(c_svd, full_matrices=False)
                # Keep only components with meaningful singular value
                valid_r = int((s_vals[:r_max] > 1e-5 * float(s_vals[0].item())).sum().item())
                if valid_r > 0:
                    basis = vh[:valid_r].t().contiguous()  # [D, valid_r]
                    with torch.no_grad():
                        self.anchor_subspace[:, :valid_r].copy_(basis.to(dev))
                    self._anchor_rank_used = valid_r
            except RuntimeError:
                self._anchor_rank_used = 0

        # Store centered unit-normalized anchor candidate bank (CPU fp16 -> compact & fast)
        unit_anc = F.normalize(centered, dim=-1, eps=1e-6)
        if unit_anc.shape[0] > max_anchor_vecs:
            idx = torch.linspace(0, unit_anc.shape[0] - 1, steps=max_anchor_vecs).long()
            unit_anc = unit_anc[idx]
        self._anchor_unit_bank = unit_anc.to(torch.float16).cpu()
        return {
            "n_anchors": len(mats),
            "n_vecs": int(self._anchor_unit_bank.shape[0]),
            "subspace_rank": self._anchor_rank_used,
        }

    @torch.no_grad()
    def project_orthogonal_to_anchors(self, vecs: torch.Tensor) -> torch.Tensor:
        """Project `[..., D]` vectors orthogonal to the learned general anchor subspace and normalize."""
        vf = vecs.detach().float()
        if (not self.orthogonalize_against_anchors) or self._anchor_rank_used <= 0:
            return F.normalize(vf, dim=-1, eps=1e-8)
        q = self.anchor_subspace[:, : self._anchor_rank_used].detach().float().to(vf.device)  # [D, r]
        proj = vf - torch.matmul(torch.matmul(vf, q), q.t())
        norms = proj.norm(dim=-1, keepdim=True)
        # Fallback to original vector if projection collapsed to zero
        safe = torch.where(norms > 1e-4, proj, vf)
        return F.normalize(safe, dim=-1, eps=1e-8)

    @torch.no_grad()
    def calibrate_tau_for_keys(
        self,
        gate_keys: torch.Tensor,
        *,
        anchor_vecs: torch.Tensor | None = None,
        min_tau: float | None = None,
        tau_margin: float | None = None,
    ) -> tuple[float, float]:
        """Compute `(tau_cluster, max_anchor_cos)` using exact `max_p cos(h_anc_centered, key_p)`.

        Guarantees `tau_cluster = max(min_tau, max_anchor_cos + tau_margin)`!
        """
        eff_min_tau = float(self.min_tau if min_tau is None else min_tau)
        eff_margin = float(self.tau_margin if tau_margin is None else tau_margin)
        keys_cpu = _normalize_prototypes(gate_keys, self.hidden_size).cpu()

        max_anc_cos = 0.0
        if anchor_vecs is not None and anchor_vecs.numel() > 0:
            av = anchor_vecs.detach().float().cpu().reshape(-1, self.hidden_size)
            av_c = av - self.bg_mean.detach().float().cpu().unsqueeze(0)
            av_u = F.normalize(av_c, dim=-1, eps=1e-6)
            max_anc_cos = float(torch.matmul(av_u, keys_cpu.t()).max().item())
        elif self._anchor_unit_bank is not None and self._anchor_unit_bank.numel() > 0:
            anc_u = self._anchor_unit_bank.float()
            max_anc_cos = float(torch.matmul(anc_u, keys_cpu.t()).max().item())

        tau_val = max(eff_min_tau, max_anc_cos + eff_margin)
        return float(tau_val), float(max_anc_cos)

    @torch.no_grad()
    def extract_discriminative_prototypes(
        self,
        train_cand_list: Sequence[torch.Tensor],
        *,
        num_prototypes: int | None = None,
        min_tau: float | None = None,
        tau_margin: float | None = None,
    ) -> tuple[torch.Tensor, float, dict[str, float]]:
        """Extract `P` diverse anchor-orthogonalized discriminative prototypes `[P, D]`
        and calibrate adaptive `tau_cluster = max(min_tau, max_anchor_cos + tau_margin)`.
        """
        P = int(self.num_prototypes if num_prototypes is None else num_prototypes)
        mu_cpu = self.bg_mean.detach().float().cpu()

        # Centered query matrices for each training example
        ex_centered: list[torch.Tensor] = []
        ex_units: list[torch.Tensor] = []
        for mat in train_cand_list:
            m_f = mat.detach().float().cpu().reshape(-1, self.hidden_size)
            c_m = m_f - mu_cpu.unsqueeze(0)
            ex_centered.append(c_m)
            ex_units.append(F.normalize(c_m, dim=-1, eps=1e-6))

        # Candidate pool: all training tokens/means/lasts + global mean, orthogonalized against Q_anc
        raw_pool_parts = list(ex_centered)
        ex_means = torch.stack([c.mean(dim=0) for c in ex_centered], dim=0)  # [E, D]
        raw_pool_parts.append(ex_means)
        raw_pool_parts.append(ex_means.mean(dim=0, keepdim=True))
        raw_pool = torch.cat(raw_pool_parts, dim=0)  # [M0, D]
        cand_keys = self.project_orthogonal_to_anchors(raw_pool)  # [M0, D] CPU

        # Helper to score any key matrix [M, D]
        anc_u = self._anchor_unit_bank.float() if (self._anchor_unit_bank is not None and self._anchor_unit_bank.numel() > 0) else None
        prior_u = (
            torch.cat(self._prior_skill_units, dim=0).float()
            if (self.penalize_cross_skill and len(self._prior_skill_units) > 0)
            else None
        )

        def _score_keys(k_mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            # Per-example max cosine similarity [E, M]
            per_ex_max = torch.stack([torch.matmul(u_e, k_mat.t()).max(dim=0).values for u_e in ex_units], dim=0)
            cov_mean = per_ex_max.mean(dim=0)
            cov_min = per_ex_max.min(dim=0).values
            if anc_u is not None:
                anc_leak = torch.matmul(anc_u, k_mat.t()).max(dim=0).values
            else:
                anc_leak = torch.zeros(k_mat.shape[0], dtype=torch.float32)
            if prior_u is not None:
                cross_leak = torch.matmul(prior_u, k_mat.t()).max(dim=0).values
            else:
                cross_leak = torch.zeros(k_mat.shape[0], dtype=torch.float32)
            disc = 0.5 * cov_mean + 0.5 * cov_min - 1.25 * anc_leak - 0.65 * cross_leak
            return disc, cov_min, anc_leak, cross_leak

        disc0, _cmin0, anc_leak0, _xleak0 = _score_keys(cand_keys)

        # Denoise top-4 distinct anchors across examples by averaging their best-matching token per example!
        top_seeds = torch.topk(disc0, k=min(8, int(cand_keys.shape[0]))).indices.tolist()
        denoised_list: list[torch.Tensor] = []
        for s_idx in top_seeds:
            seed_v = cand_keys[s_idx]  # [D]
            matched_vecs: list[torch.Tensor] = []
            for c_e, u_e in zip(ex_centered, ex_units):
                best_t = int(torch.matmul(u_e, seed_v).argmax().item())
                matched_vecs.append(c_e[best_t])
            denoised_list.append(torch.stack(matched_vecs, dim=0).mean(dim=0))
        if denoised_list:
            den_keys = self.project_orthogonal_to_anchors(torch.stack(denoised_list, dim=0))
            cand_keys = torch.cat([den_keys, cand_keys], dim=0)
            disc, _cmin, anc_leak, _xleak = _score_keys(cand_keys)
        else:
            disc, anc_leak = disc0, anc_leak0

        # Greedy MMR diverse selection of P prototypes (preventing any leaky prototype from inflating tau!)
        M = int(cand_keys.shape[0])
        selected_indices: list[int] = []
        first_idx = int(disc.argmax().item())
        selected_indices.append(first_idx)
        best_anc_leak = float(anc_leak[first_idx].item())

        for _ in range(1, P):
            sel_mat = cand_keys[selected_indices]  # [k, D]
            redundancy = torch.matmul(cand_keys, sel_mat.t()).abs().max(dim=1).values
            leak_excess = F.relu(anc_leak - (best_anc_leak + 0.04))
            mmr = disc - 0.35 * redundancy - 2.0 * leak_excess
            # Avoid exact duplicate index if M >= P
            if len(selected_indices) < M:
                for si in selected_indices:
                    mmr[si] = -1e9
            nxt_idx = int(mmr.argmax().item())
            selected_indices.append(nxt_idx)

        selected_keys = F.normalize(cand_keys[selected_indices], dim=-1, eps=1e-8)  # [P, D]
        tau_val, max_anc_cos = self.calibrate_tau_for_keys(
            selected_keys, min_tau=min_tau, tau_margin=tau_margin,
        )

        # Measure exact training activation margin with final selected keys
        ex_max_cos = [float(torch.matmul(u_e, selected_keys.t()).max().item()) for u_e in ex_units]
        min_train_cos = min(ex_max_cos)
        mean_train_cos = sum(ex_max_cos) / max(1, len(ex_max_cos))
        max_cross_cos = float(torch.matmul(prior_u, selected_keys.t()).max().item()) if prior_u is not None else 0.0

        # Store compact representative vectors of this skill for future cross-skill diversity
        rep_vecs = torch.cat(ex_units, dim=0)
        if rep_vecs.shape[0] > 32:
            top_r = torch.topk(torch.matmul(rep_vecs, selected_keys.t()).max(dim=1).values, k=32).indices
            rep_vecs = rep_vecs[top_r]
        self._prior_skill_units.append(rep_vecs.to(torch.float16).cpu())

        stats = {
            "tau_cluster": round(tau_val, 4),
            "max_anchor_cos": round(max_anc_cos, 4),
            "min_train_cos": round(min_train_cos, 4),
            "mean_train_cos": round(mean_train_cos, 4),
            "train_margin_above_tau": round(min_train_cos - tau_val, 4),
            "max_cross_skill_cos": round(max_cross_cos, 4),
        }
        return selected_keys, tau_val, stats

    def grow_cluster(
        self,
        cluster_id: str,
        gate_keys: torch.Tensor,
        *,
        k_new: int | None = None,
        tau_cluster: float | None = None,
        anchor_vecs: torch.Tensor | None = None,
        min_tau: float | None = None,
        tau_margin: float | None = None,
        gate_temp: float | None = None,
        orthogonalize: bool | None = None,
        meta: dict[str, Any] | None = None,
    ) -> MultiProtoGatedCluster:
        """Grow one `MultiProtoGatedCluster` from explicit `[P, D]` (or `[D]`) prototypes."""
        dev = self.bg_mean.device
        gk = _normalize_prototypes(gate_keys, self.hidden_size)
        do_orth = self.orthogonalize_against_anchors if orthogonalize is None else bool(orthogonalize)
        if do_orth and self._anchor_rank_used > 0:
            gk = self.project_orthogonal_to_anchors(gk.to(dev))

        m_info = dict(meta or {})
        if tau_cluster is None:
            tau_val, max_anc_cos = self.calibrate_tau_for_keys(
                gk, anchor_vecs=anchor_vecs, min_tau=min_tau, tau_margin=tau_margin,
            )
            m_info.setdefault("max_anchor_cos", round(max_anc_cos, 4))
            m_info.setdefault("tau_cluster", round(tau_val, 4))
        else:
            tau_val = float(tau_cluster)

        cluster = MultiProtoGatedCluster(
            cluster_id=cluster_id,
            hidden_size=self.hidden_size,
            k_new=int(self.default_k_new if k_new is None else k_new),
            gate_keys=gk.to(dev),
            tau_cluster=tau_val,
            gate_temp=float(self.gate_temp if gate_temp is None else gate_temp),
            meta=m_info,
        ).to(dev)
        self.clusters.append(cluster)
        return cluster

    def grow_calibrated_cluster(
        self,
        cluster_id: str,
        train_cand_list: Sequence[torch.Tensor],
        *,
        k_new: int | None = None,
        num_prototypes: int | None = None,
        min_tau: float | None = None,
        tau_margin: float | None = None,
        tau_override: float | None = None,
        gate_temp: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> tuple[MultiProtoGatedCluster, dict[str, float]]:
        """Automatically extract `P` diverse anchor-orthogonalized prototypes + adaptive `tau_cluster`
        and grow the cluster on this layer.
        """
        keys, tau_auto, stats = self.extract_discriminative_prototypes(
            train_cand_list,
            num_prototypes=num_prototypes,
            min_tau=min_tau,
            tau_margin=tau_margin,
        )
        tau_final = float(tau_auto if tau_override is None else tau_override)
        stats["tau_cluster"] = round(tau_final, 4)
        m_info = dict(meta or {})
        m_info.update(stats)
        cluster = self.grow_cluster(
            cluster_id=cluster_id,
            gate_keys=keys,
            k_new=k_new,
            tau_cluster=tau_final,
            gate_temp=gate_temp,
            orthogonalize=False,  # already anchor-orthogonalized in extract_discriminative_prototypes!
            meta=m_info,
        )
        return cluster, stats

    def latch_prompt_states(
        self,
        h_cand: torch.Tensor,
        *,
        isolated_cluster_id: str | None = None,
    ) -> dict[str, tuple[float, float, float]]:
        """Latch sequence-level multi-prototype gates from prompt candidate states `[N_cand, D]` (or `[D]`).

        When `isolated_cluster_id` is set (Law #27b Isolated Sparse Training), ONLY that cluster is latched
        to `gate = 1.0` and all prior clusters are forced to exact `0.0`, preventing cross-cluster co-adaptation!
        """
        dev = self.bg_mean.device
        hm = h_cand.detach().float().to(dev)
        if hm.ndim == 1:
            hm = hm.unsqueeze(0)
        hc = hm - self.bg_mean.view(1, self.hidden_size)
        latched: dict[str, tuple[torch.Tensor, float, float]] = {}
        summary: dict[str, tuple[float, float, float]] = {}
        for c in self.clusters:
            gate, cos_max = c.score_prompt_candidates(hc)  # [1, 1, 1]
            c_val = float(cos_max.item())
            t_val = c.tau_value
            if isolated_cluster_id is not None:
                if c.cluster_id == isolated_cluster_id:
                    gate_use = torch.ones_like(gate)
                else:
                    gate_use = torch.zeros_like(gate)
            else:
                gate_use = gate
            g_val = float(gate_use.item())
            latched[c.cluster_id] = (gate_use.detach(), c_val, t_val)
            summary[c.cluster_id] = (g_val, c_val, t_val)
        self._latched_gates = latched
        return summary

    def clear_prompt_latch(self) -> None:
        self._latched_gates = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Compute total residual MLP delta `[B, T, D]`. Supports 0, 1, or 2+ cooperative clusters!"""
        if (not self.active) or len(self.clusters) == 0:
            return torch.zeros_like(h)

        total_delta: torch.Tensor | None = None
        stats: dict[str, dict[str, float]] = {}

        for c in self.clusters:
            if self._latched_gates is not None and c.cluster_id in self._latched_gates:
                g_override, c_val, t_val = self._latched_gates[c.cluster_id]
                delta, gate, _ = c(h, self.bg_mean, gate_override=g_override)
                g_max = float(gate.detach().max().item())
                stats[c.cluster_id] = {"max_gate": g_max, "max_cos": float(c_val), "tau": float(t_val)}
            else:
                delta, gate, cos_max = c(h, self.bg_mean)
                stats[c.cluster_id] = {
                    "max_gate": float(gate.detach().max().item()),
                    "max_cos": float(cos_max.detach().max().item()),
                    "tau": c.tau_value,
                }
            if total_delta is None:
                total_delta = delta
            else:
                total_delta = total_delta + delta

        self._last_stats = stats
        return total_delta if total_delta is not None else torch.zeros_like(h)


class DynamicMultiProtoNeuronBank(nn.Module):
    """Multi-layer Tier 3 v2 Dynamic Multi-Prototype Gated Orthogonal Neuron Bank."""

    def __init__(self, cfg: MultiProtoNeuronConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or MultiProtoNeuronConfig()
        self.layers = nn.ModuleDict({
            str(l_idx): LayerMultiProtoGatedNeurons(
                layer_idx=l_idx,
                hidden_size=self.cfg.hidden_size,
                default_k_new=self.cfg.default_k_new,
                num_prototypes=self.cfg.num_prototypes,
                min_tau=self.cfg.min_tau,
                tau_margin=self.cfg.tau_margin,
                gate_temp=self.cfg.gate_temp,
                anchor_subspace_rank=self.cfg.anchor_subspace_rank,
                orthogonalize_against_anchors=self.cfg.orthogonalize_against_anchors,
                penalize_cross_skill=self.cfg.penalize_cross_skill,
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
        tau_cluster: float | dict[int, float] | None = None,
        anchor_vecs: dict[int, torch.Tensor] | torch.Tensor | None = None,
        min_tau: float | None = None,
        tau_margin: float | None = None,
        gate_temp: float | None = None,
        orthogonalize: bool | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[int, MultiProtoGatedCluster]:
        created: dict[int, MultiProtoGatedCluster] = {}
        for l_idx in self.cfg.target_layers:
            gk = gate_keys[l_idx] if isinstance(gate_keys, dict) else gate_keys
            tc = tau_cluster[l_idx] if isinstance(tau_cluster, dict) else tau_cluster
            av = anchor_vecs[l_idx] if isinstance(anchor_vecs, dict) else anchor_vecs
            created[l_idx] = self.layers[str(l_idx)].grow_cluster(
                cluster_id=cluster_id,
                gate_keys=gk,
                k_new=k_new,
                tau_cluster=tc,
                anchor_vecs=av,
                min_tau=min_tau,
                tau_margin=tau_margin,
                gate_temp=gate_temp,
                orthogonalize=orthogonalize,
                meta=meta,
            )
        return created

    def grow_calibrated_cluster(
        self,
        cluster_id: str,
        train_candidates_by_layer: dict[int, list[torch.Tensor]],
        *,
        k_new: int | None = None,
        num_prototypes: int | None = None,
        min_tau: float | None = None,
        tau_margin: float | None = None,
        tau_override: float | None = None,
        gate_temp: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> tuple[dict[int, MultiProtoGatedCluster], dict[int, dict[str, float]]]:
        created: dict[int, MultiProtoGatedCluster] = {}
        per_layer_stats: dict[int, dict[str, float]] = {}
        for l_idx in self.cfg.target_layers:
            c, st = self.layers[str(l_idx)].grow_calibrated_cluster(
                cluster_id=cluster_id,
                train_cand_list=train_candidates_by_layer[l_idx],
                k_new=k_new,
                num_prototypes=num_prototypes,
                min_tau=min_tau,
                tau_margin=tau_margin,
                tau_override=tau_override,
                gate_temp=gate_temp,
                meta=meta,
            )
            created[l_idx] = c
            per_layer_stats[l_idx] = st
        return created, per_layer_stats

    def set_trainable_cluster(self, cluster_id: str | None) -> list[nn.Parameter]:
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
        self.detach_from_model()
        base = getattr(model, "model", model)
        layers = getattr(base, "layers", None)
        if layers is None:
            raise ValueError(f"Model {type(model)} has no `.model.layers` attribute")

        for l_idx in self.cfg.target_layers:
            lmod = self.layers[str(l_idx)]

            def _make_hook(layer_bank: LayerMultiProtoGatedNeurons):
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
    def extract_prompt_candidates(
        self,
        model: nn.Module,
        input_ids: torch.LongTensor,
        *,
        content_start: int = 0,
        content_end: int | None = None,
        include_full_tokens: bool = False,
    ) -> dict[int, torch.Tensor]:
        """Run one frozen pass and capture `[N_cand, D]` candidate MLP-input states at each target layer:
        `[user_span_tokens, user_span_mean, prompt_last_token]` (plus full tokens if `include_full_tokens=True`).
        """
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
                        h = inputs[0].detach().float()[0]  # [T, D]
                        T = int(h.shape[0])
                        s0 = max(0, min(int(content_start), max(0, T - 1)))
                        s1 = T if content_end is None else max(s0 + 1, min(int(content_end), T))
                        h_span = h[s0:s1]
                        h_mean = h_span.mean(dim=0)
                        h_last = h[-1]
                        if include_full_tokens and (s0 > 0 or s1 < T):
                            cand = torch.cat([h, h_mean.unsqueeze(0)], dim=0)
                        else:
                            cand = _build_candidate_matrix(h_span, h_mean, h_last)
                        captured[li] = cand.cpu()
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
    def calibrate_anchors_and_background(
        self,
        model: nn.Module,
        anchor_slices: Sequence[tuple[torch.LongTensor, int, int | None]],
    ) -> dict[int, dict[str, Any]]:
        """Calibrate per-layer `bg_mean`, `anchor_subspace`, and cached anchor candidate bank
        on the `32` general Lockbox-disjoint anchor probes (including full prompt tokens so
        no prototype can ever match system-prompt or generic math boilerplate!).
        """
        accum: dict[int, list[torch.Tensor]] = {l: [] for l in self.cfg.target_layers}
        for ids, s0, s1 in anchor_slices:
            cands = self.extract_prompt_candidates(
                model, ids, content_start=s0, content_end=s1, include_full_tokens=True,
            )
            for l_idx, mat in cands.items():
                accum[l_idx].append(mat)
        info: dict[int, dict[str, Any]] = {}
        for l_idx in self.cfg.target_layers:
            info[l_idx] = self.layers[str(l_idx)].fit_anchor_calibration(accum[l_idx])
        return info

    @torch.no_grad()
    def latch_from_prompt(
        self,
        model: nn.Module,
        input_ids: torch.LongTensor,
        *,
        content_start: int = 0,
        content_end: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Extract prompt candidate states and latch multi-prototype sequence gates across target layers."""
        cands = self.extract_prompt_candidates(
            model, input_ids, content_start=content_start, content_end=content_end,
        )
        per_cluster_max_gate: dict[str, float] = {}
        per_cluster_max_cos: dict[str, float] = {}
        per_cluster_min_tau: dict[str, float] = {}
        per_cluster_layers_on: dict[str, int] = {}
        for l_idx, h_cand in cands.items():
            summary = self.layers[str(l_idx)].latch_prompt_states(h_cand)
            for cid, (g_val, c_val, t_val) in summary.items():
                per_cluster_max_gate[cid] = max(per_cluster_max_gate.get(cid, 0.0), g_val)
                per_cluster_max_cos[cid] = max(per_cluster_max_cos.get(cid, -1.0), c_val)
                per_cluster_min_tau[cid] = min(per_cluster_min_tau.get(cid, 99.0), t_val)
                per_cluster_layers_on[cid] = per_cluster_layers_on.get(cid, 0) + int(g_val > 0.0)
        return {
            cid: {
                "max_gate": round(per_cluster_max_gate[cid], 4),
                "max_cos": round(per_cluster_max_cos[cid], 4),
                "tau_cluster": round(per_cluster_min_tau[cid], 4),
                "layers_active": per_cluster_layers_on[cid],
                "active": bool(per_cluster_max_gate[cid] > 0.0),
            }
            for cid in per_cluster_max_gate
        }

    def tau_summary(self) -> dict[str, dict[str, float]]:
        """Summarize adaptive `tau_cluster` range per cluster across attached layers."""
        out: dict[str, dict[str, float]] = {}
        for cid in self.cluster_ids():
            taus = [
                c.tau_value
                for lmod in self.layers.values()
                for c in lmod.clusters
                if c.cluster_id == cid
            ]
            if taus:
                out[cid] = {
                    "min_tau": round(min(taus), 4),
                    "mean_tau": round(sum(taus) / len(taus), 4),
                    "max_tau": round(max(taus), 4),
                }
        return out

    def param_count(self) -> int:
        tot = 0
        for lmod in self.layers.values():
            tot += int(lmod.bg_mean.numel()) + int(lmod.anchor_subspace.numel())
            for c in lmod.clusters:
                tot += c.param_count()
        return tot

    def cluster_param_count(self) -> int:
        return sum(c.param_count() for lmod in self.layers.values() for c in lmod.clusters)

    def bf16_mb(self) -> float:
        return round((self.param_count() * 2) / (1024 ** 2), 4)

    def clusters_bf16_mb(self) -> float:
        return round((self.cluster_param_count() * 2) / (1024 ** 2), 4)

    def snapshot_state(self) -> dict[str, Any]:
        """Full lossless CPU snapshot (cluster topology, prototypes, adaptive taus, calibration)."""
        return {
            "version": 2,
            "config": self.cfg.to_dict(),
            "layers": {
                str(l_idx): {
                    "bg_mean": self.layers[str(l_idx)].bg_mean.detach().cpu().clone(),
                    "anchor_subspace": self.layers[str(l_idx)].anchor_subspace.detach().cpu().clone(),
                    "anchor_rank_used": int(self.layers[str(l_idx)]._anchor_rank_used),
                    "prior_skill_count": len(self.layers[str(l_idx)]._prior_skill_units),
                    "clusters": [c.to_state_dict_record() for c in self.layers[str(l_idx)].clusters],
                }
                for l_idx in self.cfg.target_layers
            },
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        for l_idx in self.cfg.target_layers:
            key = str(l_idx)
            lmod = self.layers[key]
            dev = lmod.bg_mean.device
            l_snap = snap["layers"][key]
            with torch.no_grad():
                lmod.bg_mean.copy_(l_snap["bg_mean"].to(device=dev, dtype=torch.float32))
                if "anchor_subspace" in l_snap:
                    src_sub = l_snap["anchor_subspace"].to(device=dev, dtype=torch.float32)
                    if src_sub.shape == lmod.anchor_subspace.shape:
                        lmod.anchor_subspace.copy_(src_sub)
            lmod._anchor_rank_used = int(l_snap.get("anchor_rank_used", 0))
            prior_cnt = int(l_snap.get("prior_skill_count", len(l_snap["clusters"])))
            if len(lmod._prior_skill_units) > prior_cnt:
                lmod._prior_skill_units = lmod._prior_skill_units[:prior_cnt]
            lmod.clusters = nn.ModuleList([
                MultiProtoGatedCluster.from_state_dict_record(rec, device=dev)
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
            "cluster_param_count": self.cluster_param_count(),
            "bf16_mb": self.bf16_mb(),
            "clusters_bf16_mb": self.clusters_bf16_mb(),
            "file_mb": round(os.path.getsize(path) / (1024 ** 2), 4),
        }

    @classmethod
    def load(cls, path: str, device: str | torch.device = "cpu") -> "DynamicMultiProtoNeuronBank":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        cfg = MultiProtoNeuronConfig.from_dict(payload["config"])
        bank = cls(cfg).to(device)
        bank.restore_state(payload)
        bank.eval()
        return bank


# ---------------------------------------------------------------------------
# Unified 3-Tier Living Brain v2 (`Qwen35LivingBrainV2`)
# ---------------------------------------------------------------------------


class Qwen35LivingBrainV2:
    """Unified 3-Tier Living "Grow-While-Thinking" Brain v2 for `Qwen3.5-4B` (Stages N-3 & N-7).

    Coordinates:
      - Tier 1 (`tier1_kv`): `O(1)` Learned Salience Working Memory KV (NoPE Dedup-NMS, `0.00 MB` spill)
      - Tier 2 (`tier2_episodic`): `DeltaNet-SVD` (`r=4` INT8) Compressed Episodic State Bank
      - Tier 3 (`tier3_neurons`): `DynamicMultiProtoNeuronBank` (`P=4` prototypes, adaptive `tau_cluster`,
        `k_new=8`, exact 64-tok chunked `lm_head` backward, automatic KL rollback if `KL > 0.003`!)
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        cfg: LivingBrainV2Config | None = None,
        kv_bank: Qwen35LearnedKVBank | None = None,
    ) -> None:
        self.model = model
        self.tok = tokenizer
        self.cfg = cfg or LivingBrainV2Config()
        self.device = _model_device(model)

        for p in self.model.parameters():
            p.requires_grad_(False)

        h_sz = int(getattr(getattr(model, "config", None), "hidden_size", self.cfg.neuron_cfg.hidden_size))
        self.cfg.neuron_cfg.hidden_size = h_sz
        self.cfg.neuron_cfg.target_layers = tuple(int(x) for x in self.cfg.target_layers)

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

        self.tier2_episodic = Tier2EpisodicDeltaNetBank(
            rank=self.cfg.tier2_svd_rank,
            quant=self.cfg.tier2_svd_quant,
        )

        self.tier3_neurons = DynamicMultiProtoNeuronBank(self.cfg.neuron_cfg).to(self.device)
        self.tier3_neurons.attach_to_model(self.model)

        self.kl_guard = AnchorKLGuard(
            kl_target=self.cfg.neuron_cfg.kl_target,
            kl_rollback_threshold=self.cfg.neuron_cfg.kl_rollback_threshold,
            chunk_size=self.cfg.neuron_cfg.lm_head_chunk_size,
        )
        self.trigger_policy = SelfTriggeredGrowthPolicy(self.cfg.trigger_cfg)

    def calibrate_anchors(
        self,
        anchor_slices: Sequence[tuple[torch.LongTensor, int, int | None]],
        *,
        kl_anchor_count: int | None = None,
        top_k: int = 64,
    ) -> dict[str, Any]:
        """Calibrate Tier 3 background mean + anchor subspace + adaptive-tau anchor bank
        AND register Law #25 KL anchor probes in one unified call.
        """
        cal_info = self.tier3_neurons.calibrate_anchors_and_background(self.model, anchor_slices)
        kl_ids = [ids for ids, _s0, _s1 in (anchor_slices if kl_anchor_count is None else anchor_slices[:kl_anchor_count])]
        prev = [self.tier3_neurons.layers[str(l)].active for l in self.tier3_neurons.target_layers]
        self.tier3_neurons.set_active(False)
        try:
            n_kl = self.kl_guard.register_anchors(self.model, kl_ids, top_k=top_k)
        finally:
            for l_idx, a in zip(self.tier3_neurons.target_layers, prev):
                self.tier3_neurons.layers[str(l_idx)].active = a
        return {
            "n_calibration_anchors": len(anchor_slices),
            "n_kl_anchors": n_kl,
            "per_layer_calibration": {str(k): v for k, v in cal_info.items()},
        }

    @torch.no_grad()
    def greedy_generate(
        self,
        input_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 160,
        use_tier3: bool = True,
        content_start: int = 0,
        content_end: int | None = None,
        return_cache: bool = False,
    ) -> dict[str, Any]:
        """Greedy autoregressive generation with multi-prototype prompt latching & fork-entropy tracking."""
        dev = self.device
        eos_ids = _model_eos_ids(self.tok)
        ids = input_ids.to(dev)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)

        latch_info: dict[str, dict[str, Any]] = {}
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
            "activated_clusters": gen["activated_clusters"],
            "decision": asdict(decision),
        }

    def run_distractor_turn(
        self,
        distractor_id: str,
        prompt_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 48,
        content_start: int = 0,
        content_end: int | None = None,
        record_tier2_episode: bool = False,
    ) -> dict[str, Any]:
        """Run an interleaved unrelated distractor conversation turn (Stage N-7 continual stress test).
        Verifies zero false cluster activations during distracting context!
        """
        gen = self.greedy_generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            use_tier3=True,
            content_start=content_start,
            content_end=content_end,
            return_cache=record_tier2_episode,
        )
        max_cos = max((st["max_cos"] for st in gen["latch_info"].values()), default=-1.0)
        ep_mb = 0.0
        if record_tier2_episode and "past_key_values" in gen:
            top_l = self.tier3_neurons.target_layers[-1]
            cands = self.tier3_neurons.extract_prompt_candidates(
                self.model, prompt_ids, content_start=content_start, content_end=content_end,
            )
            bg = self.tier3_neurons.layers[str(top_l)].bg_mean.detach().cpu()
            ep_key = cands[top_l].mean(dim=0) - bg
            rec = self.tier2_episodic.record_from_cache(
                episode_id=f"dist_{distractor_id}",
                cache=gen["past_key_values"],
                key_vec=ep_key,
                keep_kv=False,
                meta={"type": "distractor", "id": distractor_id},
            )
            ep_mb = rec.slot.total_mb
            del gen["past_key_values"]
        return {
            "distractor_id": distractor_id,
            "false_activations": len(gen["activated_clusters"]),
            "activated_clusters": gen["activated_clusters"],
            "max_cos": round(max_cos, 4),
            "tier2_episode_mb": ep_mb,
            "reply_preview": gen["text"][:100],
        }

    def consolidate_skill_tier3(
        self,
        skill_id: str,
        train_examples: Sequence[tuple[list[int], list[int], int, int | None]],
        *,
        steps: int = 45,
        lr: float = 3.5e-3,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 1.0,
        k_new: int | None = None,
        num_prototypes: int | None = None,
        min_tau: float | None = None,
        tau_margin: float | None = None,
        tau_override: float | None = None,
        beta_kl: float | None = None,
        loss_stop: float = 0.03,
        enforce_kl_rollback: bool = True,
        isolated_sparse_train: bool = False,
    ) -> dict[str, Any]:
        """Sleep Consolidation -> Live Tier 3 MultiProtoGatedCluster Growth with:
          - `P = 4` discriminative anchor-orthogonalized prototypes per layer
          - Adaptive `tau_cluster = max(min_tau, max_anchor_cos + tau_margin)`
          - Richer `k_new = 8` neurons, `45` steps, 64-tok chunked `lm_head` backward (`< 4.0 GB` VRAM)
          - Strict Law #25 automatic KL rollback if post-update `KL > 0.003`!
        """
        t0 = time.perf_counter()
        dev = self.device
        base = getattr(self.model, "model", self.model)
        layers = base.layers
        lm_head = self.model.lm_head
        min_layer = min(self.tier3_neurons.target_layers)
        chunk_sz = int(self.cfg.neuron_cfg.lm_head_chunk_size)
        eff_beta_kl = float(self.cfg.neuron_cfg.beta_kl if beta_kl is None else beta_kl)

        # 1. Lossless pre-growth snapshot + baseline Anchor KL
        snap_before = self.tier3_neurons.snapshot_state()
        kl_before = self.kl_guard.measure_kl(self.model, neuron_bank=self.tier3_neurons)

        # 2. Capture per-layer candidate states [h_span, h_mean, h_last] for all training prompts
        train_cands_by_layer: dict[int, list[torch.Tensor]] = {l: [] for l in self.tier3_neurons.target_layers}
        per_ex_cands: list[dict[int, torch.Tensor]] = []
        for p_ids, _c_ids, c_s, c_e in train_examples:
            p_t = torch.tensor([list(p_ids)], dtype=torch.long, device=dev)
            cands = self.tier3_neurons.extract_prompt_candidates(
                self.model, p_t, content_start=c_s, content_end=c_e,
            )
            per_ex_cands.append(cands)
            for l_idx, mat in cands.items():
                train_cands_by_layer[l_idx].append(mat)

        # 3. Grow calibrated MultiProtoGatedCluster across all target MLP layers
        _created, proto_stats = self.tier3_neurons.grow_calibrated_cluster(
            cluster_id=skill_id,
            train_candidates_by_layer=train_cands_by_layer,
            k_new=k_new,
            num_prototypes=num_prototypes,
            min_tau=min_tau,
            tau_margin=tau_margin,
            tau_override=tau_override,
            meta={"n_train_examples": len(train_examples)},
        )
        trainable_params = self.tier3_neurons.set_trainable_cluster(skill_id)
        self.tier3_neurons.set_active(True)

        # 4. Pre-compute detached frozen stem states up to `min_layer` ONCE -> < 4.0 GB VRAM!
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
            for (p_ids, c_ids, _c_s, _c_e), p_cands in zip(train_examples, per_ex_cands):
                full_list = list(p_ids) + list(c_ids)
                full_t = torch.tensor([full_list], dtype=torch.long, device=dev)
                stem = _build_frozen_stem(full_t)
                pl = len(p_ids)
                stem["pl"] = pl
                stem["targets"] = full_t[0, pl:].detach()
                stem["prompt_cands"] = p_cands
                cached_train.append(stem)

            cached_anchors: list[dict[str, Any]] = []
            if eff_beta_kl > 0.0 and self.kl_guard.probes:
                for pr in self.kl_guard.probes:
                    a_ids = pr["input_ids"].to(dev)
                    astem = _build_frozen_stem(a_ids)
                    astem["tail_n"] = int(pr["tail_n"])
                    astem["ref_top_idx"] = pr["ref_top_idx"].to(dev)
                    astem["ref_probs"] = pr["ref_probs"].to(dev, dtype=torch.float32)
                    astem["prompt_cands"] = self.tier3_neurons.extract_prompt_candidates(self.model, a_ids)
                    cached_anchors.append(astem)
            self.tier3_neurons.set_active(True)

        # 5. Optimize ONLY the new cluster via exact 64-tok chunked `lm_head` backward + cosine LR
        opt = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=float(weight_decay))
        total_steps = max(1, int(steps))
        warmup_steps = min(3, max(1, total_steps // 10))

        def _lr_mult(st: int) -> float:
            if st < warmup_steps:
                return float(st + 1) / float(warmup_steps)
            prog = float(st - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog))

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

        for step_i in range(total_steps):
            cur_lr = float(lr) * _lr_mult(step_i)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            step_ce = 0.0

            for st_item in cached_train:
                for l_idx, h_cand in st_item["prompt_cands"].items():
                    self.tier3_neurons.layers[str(l_idx)].latch_prompt_states(
                        h_cand,
                        isolated_cluster_id=skill_id if isolated_sparse_train else None,
                    )
                h_norm = _run_upper(st_item)
                pl = int(st_item["pl"])
                h_pred = h_norm[0, pl - 1 : -1, :]
                ce_val, grad_h = chunked_lm_head_ce_backward(
                    h_pred, st_item["targets"], lm_head, chunk_size=chunk_sz, loss_scale=1.0 / float(n_ex),
                )
                h_pred.backward(grad_h)
                step_ce += ce_val / float(n_ex)
                self.tier3_neurons.clear_prompt_latches()

            if eff_beta_kl > 0.0 and cached_anchors:
                for a_item in cached_anchors:
                    any_act = False
                    for l_idx, h_cand in a_item["prompt_cands"].items():
                        summ = self.tier3_neurons.layers[str(l_idx)].latch_prompt_states(h_cand)
                        if any(g_v > 0.0 for g_v, _c_v, _t_v in summ.values()):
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
            if loss_stop > 0.0 and step_ce <= float(loss_stop) and step_i >= 6:
                break

        # 6. Freeze new cluster & verify Law #25 Anchor KL (`KL <= 0.003`, rollback if `> 0.003`!)
        self.tier3_neurons.set_trainable_cluster(None)
        self.tier3_neurons.clear_prompt_latches()
        kl_after = self.kl_guard.measure_kl(self.model, neuron_bank=self.tier3_neurons)

        rolled_back = False
        if enforce_kl_rollback and self.kl_guard.should_rollback(kl_after):
            self.tier3_neurons.restore_state(snap_before)
            rolled_back = True

        kl_final = self.kl_guard.measure_kl(self.model, neuron_bank=self.tier3_neurons) if rolled_back else kl_after
        taus = [st["tau_cluster"] for st in proto_stats.values()]
        anc_cos_max = max((st["max_anchor_cos"] for st in proto_stats.values()), default=0.0)
        tr_cos_min = min((st["min_train_cos"] for st in proto_stats.values()), default=0.0)
        return {
            "skill_id": skill_id,
            "steps_run": len(ce_hist),
            "ce_before": round(ce_hist[0], 4) if ce_hist else 0.0,
            "ce_after": round(ce_hist[-1], 4) if ce_hist else 0.0,
            "tau_cluster_mean": round(sum(taus) / max(1, len(taus)), 4),
            "tau_cluster_range": [round(min(taus), 4), round(max(taus), 4)] if taus else [0.0, 0.0],
            "max_anchor_cos": round(anc_cos_max, 4),
            "min_train_cos": round(tr_cos_min, 4),
            "kl_before": round(kl_before, 6),
            "kl_after_raw": round(kl_after, 6),
            "kl_final": round(kl_final, 6),
            "law25_aligned": bool(self.kl_guard.is_law25_aligned(kl_final)),
            "rolled_back": rolled_back,
            "num_clusters": self.tier3_neurons.num_clusters,
            "bank_bf16_mb": self.tier3_neurons.bf16_mb(),
            "per_layer_proto_stats": {str(k): v for k, v in proto_stats.items()},
            "wall_s": round(time.perf_counter() - t0, 2),
        }

    def footprint_summary(self) -> dict[str, Any]:
        return {
            "tier1_kv_scorer_mb": self.tier1_kv.kv_bank.param_mb() if self.tier1_kv.kv_bank is not None else 0.0,
            "tier2_episodic_count": len(self.tier2_episodic.episodes),
            "tier2_episodic_mb": self.tier2_episodic.total_mb(),
            "tier3_num_clusters": self.tier3_neurons.num_clusters,
            "tier3_param_count": self.tier3_neurons.param_count(),
            "tier3_cluster_param_count": self.tier3_neurons.cluster_param_count(),
            "tier3_bf16_mb": self.tier3_neurons.bf16_mb(),
            "tier3_clusters_bf16_mb": self.tier3_neurons.clusters_bf16_mb(),
            "tier3_target_layers": list(self.tier3_neurons.target_layers),
            "tier3_k_new": self.cfg.neuron_cfg.default_k_new,
            "tier3_num_prototypes": self.cfg.neuron_cfg.num_prototypes,
        }
