"""Track G-1: Pre-Loop Neurogenesis (`Grow-Before-Loop`) — Live Sparse FFN Knowledge-Node
Spawning & Cross-Layer Skip-Connection Circuit Growth on Frozen `Qwen3-4B` + `Coda-PP-v1`.

Core idea (breaking the fixed-4B parameter ceiling observed in Track U-1):
  Looping (`T=3`, `26.6k` tokens) extracts 100% of what already exists inside the frozen 4B
  weights, but CANNOT invent missing knowledge or missing circuits. `Grow-Before-Loop` inserts
  a fast **Pre-Loop Capacity & Routing Gate** right after Pass-0 prompt encoding (BEFORE looping):

    1. **Strict Centered-Cosine + Symbolic Cone Routing (`0.0` Interference Guarantee)**:
       - Computes centered Pass-0 prompt embedding `q = normalize(h_prompt - mu_H)` (removing
         Qwen3-4B's known raw-cosine anisotropy `0.81 -> 0.17` from Track M-50B).
       - Every spawned `NeuroNodeBundle` stores unit anchor(s) `k_m`, optional entity/keyword
         tokens, and strict cone threshold `tau_cone`.
       - Outside the cone (`score <= tau_cone`), the bundle is **not even mounted/invoked**,
         guaranteeing **exact `0.000000` drift** on all unrelated problems — even with `N = 1,000+`
         grown bundles in the library!

    2. **True Topological Growth Inside Frozen `Qwen3-4B`**:
       - **New Sparse FFN Neurons (`SpawnedFFNBlock`):** Widens target MLP layers (e.g. `[24, 28, 32]`)
         by dynamically adding `n_neurons` SwiGLU neurons (`W_gate, W_up, W_down`, zero-init `W_down`).
       - **New Cross-Layer Skip Connections (`SpawnedSkipEdge`):** Dynamically creates new residual
         edges `(src_layer -> dst_layer)` (e.g. `14 -> 28`, `20 -> 34`) with bottleneck rank `r`
         and zero-init output projection.
       - All frozen `Qwen3-4B` weights, `Coda-PP-v1` loop weights, and all earlier bundles stay
         100% frozen; ONLY the newly spawned bundle (`~0.5-1.0M` FP32 params, `~2-4 MB`) is trained!

    3. **NVMe/RAM Offloadable Growing Brain (`GrowingNeuroLibrary`)**:
       - Stores `N` bundles in CPU RAM (or safetensors on disk); only the lightweight `[N, H]`
         anchor table stays resident for `< 1 ms` routing, and ONLY `top_k <= 2` active bundles
         are staged onto GPU VRAM (`< 15 MB` active VRAM at `N = 1,000+`!).
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where", "which",
    "who", "how", "why", "into", "onto", "over", "under", "about", "after", "before", "their",
    "there", "these", "those", "have", "has", "had", "were", "been", "being", "will", "would",
    "could", "should", "must", "shall", "find", "compute", "calculate", "determine", "solve",
    "value", "number", "given", "using", "suppose", "assume", "then", "than", "also", "only",
    "does", "each", "every", "some", "many", "much", "more", "most", "very", "just", "such",
    "system", "user", "assistant", "problem", "answer", "final", "step", "steps", "exact",
})


_GENERIC_MATH_WORDS = frozenset({
    "triangle", "triangles", "integer", "integers", "equation", "equations", "positive", "negative",
    "circle", "circles", "square", "squares", "polynomial", "polynomials", "angle", "angles",
    "real", "complex", "prime", "primes", "point", "points", "line", "lines", "area", "perimeter",
    "product", "ratio", "function", "functions", "matrix", "matrices", "series", "limit", "graph",
    "plane", "vertex", "vertices", "radius", "diameter", "volume", "surface", "length", "height",
    "width", "degree", "degrees", "factor", "factors", "divisor", "divisors", "remainder", "modulo",
    "sequence", "sequences", "probability", "distance", "coordinate", "coordinates", "formula",
    "constant", "evaluate", "physics", "standard", "output", "index", "base", "score", "time",
    "rate", "load", "flow", "frame", "trim", "bias", "shift", "weight", "pitch", "grade", "offset",
    "stride", "gain", "modulus", "salt", "alloy", "valve", "beacon", "diode", "hull", "coil",
    "lens", "fluid", "crystal", "oscillator", "chamber", "reactor", "catalyst", "tariff", "levy",
    "lattice", "harmonic", "energy", "thermal", "drift", "heat", "handshake", "packet", "slot",
    "spectral", "band", "orbital", "cadence", "cycle", "cipher", "viscosity", "shear", "pressure",
    "acoustic", "damping", "magnetic", "flux", "tensile", "yield", "optical", "refraction",
    "barometric", "quantum", "parity", "coolant", "core", "telemetry", "buoyancy", "ballast",
    "photonic", "catalytic", "reaction", "defined", "model", "rule", "using", "exact", "total",
    "theorem", "lemma", "corollary", "proposition", "vector", "vectors", "prism", "prisms",
    "cipher", "signal", "kernel", "nexus", "beacon", "composite", "multiplier", "slope",
})


def extract_rare_entity_keywords(text: str, max_kw: int = 8) -> list[str]:
    """Extract ONLY high-IDF rare/proper/alphanumeric entities (excludes generic math & English words!)."""
    raw = re.findall(r"[A-Za-z][A-Za-z0-9_\-]{3,}", text or "")
    seen: set[str] = set()
    scored: list[tuple[int, str]] = []
    for tok in raw:
        low = tok.lower()
        if low in _STOPWORDS or low in _GENERIC_MATH_WORDS or low in seen:
            continue
        seen.add(low)
        has_num_or_hyph = any(c.isdigit() for c in tok) or "-" in tok or "_" in tok
        is_cap = tok[0].isupper()
        if not (has_num_or_hyph or is_cap):
            continue
        bonus = (12 if has_num_or_hyph else 0) + (4 if is_cap else 0) + min(len(tok), 14)
        scored.append((bonus, low))
        # Also include alphabetic stem of hyphenated code (e.g. "zelphir-7" -> "zelphir")
        if "-" in low:
            stem = low.split("-", 1)[0]
            if len(stem) >= 4 and stem not in _STOPWORDS and stem not in _GENERIC_MATH_WORDS and stem not in seen:
                seen.add(stem)
                scored.append((bonus - 2, stem))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [w for _, w in scored[:max_kw]]


def extract_domain_keywords(text: str, max_kw: int = 16) -> list[str]:
    """Extract distinctive rare/technical tokens (proper nouns, codes, formulas, >4-char words)."""
    raw = re.findall(r"[A-Za-z][A-Za-z0-9_\-]{3,}", text or "")
    seen: set[str] = set()
    scored: list[tuple[int, str]] = []
    for tok in raw:
        low = tok.lower()
        if low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        # Prioritize hyphenated/alphanumeric/capitalized technical terms (e.g. "Zelphir-7", "Kravon")
        bonus = 0
        if any(c.isdigit() for c in tok) or "-" in tok or "_" in tok:
            bonus += 10
        if tok[0].isupper():
            bonus += 4
        bonus += min(len(tok), 14)
        scored.append((bonus, low))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [w for _, w in scored[:max_kw]]


def extract_structural_tokens(text: str, max_tokens: int = 96) -> list[str]:
    """Extract normalized content words, numbers, and adjacent bigrams for structural cone gating.

    Eliminates Law #11 (Hidden-State Domain Anisotropy: unrelated math problems sharing cos=0.82..0.99)
    while preserving strong overlap under rewordings/paraphrases of the same problem!
    """
    raw = re.findall(r"[A-Za-z]{3,}|\d+(?:\.\d+)?", (text or "").lower())
    unigrams = [t for t in raw if t not in _STOPWORDS]
    toks: list[str] = []
    seen: set[str] = set()
    for t in unigrams:
        if t not in seen:
            seen.add(t)
            toks.append(t)
    for i in range(len(unigrams) - 1):
        bg = f"{unigrams[i]}_{unigrams[i + 1]}"
        if bg not in seen:
            seen.add(bg)
            toks.append(bg)
    return toks[:max_tokens]


def structural_jaccard(query_tokens: Sequence[str], bundle_tokens: Sequence[str]) -> float:
    if not query_tokens or not bundle_tokens:
        return 0.0
    qs = set(query_tokens)
    bs = set(bundle_tokens)
    inter = len(qs & bs)
    union = len(qs | bs)
    return float(inter) / float(max(1, union))


def keyword_jaccard_overlap(query_text: str, bundle_keywords: Sequence[str]) -> float:
    if not bundle_keywords:
        return 0.0
    q_low = (query_text or "").lower()
    hits = sum(1 for kw in bundle_keywords if kw in q_low)
    return float(hits) / float(max(1, min(len(bundle_keywords), 4)))


# ---------------------------------------------------------------------------
# Spawned Topological Primitives: New SwiGLU FFN Neurons + Cross-Layer Skip Edge
# ---------------------------------------------------------------------------
class SpawnedFFNBlock(nn.Module):
    """Dynamically spawned SwiGLU FFN neurons (`+n_neurons` added directly to a Transformer MLP)."""

    def __init__(self, hidden_size: int, n_neurons: int = 64) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_neurons = int(n_neurons)
        self.norm = nn.RMSNorm(self.hidden_size, eps=1e-6, dtype=torch.float32)
        self.w_gate = nn.Linear(self.hidden_size, self.n_neurons, bias=False, dtype=torch.float32)
        self.w_up = nn.Linear(self.hidden_size, self.n_neurons, bias=False, dtype=torch.float32)
        self.w_down = nn.Linear(self.n_neurons, self.hidden_size, bias=False, dtype=torch.float32)
        nn.init.normal_(self.w_gate.weight, std=1.0 / math.sqrt(self.hidden_size))
        nn.init.normal_(self.w_up.weight, std=1.0 / math.sqrt(self.hidden_size))
        nn.init.zeros_(self.w_down.weight)  # Exact 0.0 step-0 drift!

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x.float())
        h = F.silu(self.w_gate(xn)) * self.w_up(xn)
        return self.w_down(h).to(x.dtype)


class SpawnedSkipEdge(nn.Module):
    """Dynamically spawned inter-layer skip connection (`h_src -> h_dst`, rank `r`, zero-init out)."""

    def __init__(self, hidden_size: int, rank: int = 32) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.norm = nn.RMSNorm(self.hidden_size, eps=1e-6, dtype=torch.float32)
        self.proj_a = nn.Linear(self.hidden_size, self.rank, bias=False, dtype=torch.float32)
        self.proj_b = nn.Linear(self.rank, self.hidden_size, bias=False, dtype=torch.float32)
        nn.init.normal_(self.proj_a.weight, std=1.0 / math.sqrt(self.hidden_size))
        nn.init.zeros_(self.proj_b.weight)  # Exact 0.0 step-0 drift!

    def forward(self, h_src: torch.Tensor) -> torch.Tensor:
        xn = self.norm(h_src.float())
        return self.proj_b(F.silu(self.proj_a(xn))).to(h_src.dtype)


@dataclass
class NeuroBundleConfig:
    bundle_id: str
    mode: str = "knowledge"  # "knowledge" or "circuit_ttt"
    hidden_size: int = 2560
    ffn_layers: list[int] = field(default_factory=lambda: [24, 28, 32])
    n_neurons_per_layer: int = 48
    skip_edges: list[list[int]] = field(default_factory=lambda: [[16, 30], [22, 34]])
    skip_rank: int = 24
    tau_cone: float = 0.52
    keyword_boost: float = 0.35
    keywords: list[str] = field(default_factory=list)
    signature_tokens: list[str] = field(default_factory=list)
    min_sig_jaccard: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NeuroNodeBundle(nn.Module):
    """One self-contained spawned growth unit: new FFN neurons + new cross-layer skip edges + cone anchor."""

    def __init__(self, cfg: NeuroBundleConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.ffn_nodes = nn.ModuleDict({
            str(lid): SpawnedFFNBlock(cfg.hidden_size, cfg.n_neurons_per_layer)
            for lid in cfg.ffn_layers
        })
        self.skip_edges = nn.ModuleDict({
            f"{src}_{dst}": SpawnedSkipEdge(cfg.hidden_size, cfg.skip_rank)
            for src, dst in cfg.skip_edges
        })
        # Unit-normalized centered prompt anchor(s): shape `[K, H]`
        self.register_buffer("anchors", torch.zeros((1, cfg.hidden_size), dtype=torch.float32))
        self.has_anchor = False

    def set_anchors(self, anchor_vecs: torch.Tensor) -> None:
        v = anchor_vecs.detach().float().cpu()
        if v.ndim == 1:
            v = v.unsqueeze(0)
        v = F.normalize(v, dim=-1, eps=1e-8)
        self.anchors = v.to(self.anchors.device)
        self.has_anchor = True

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def bytes_fp32(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())


# ---------------------------------------------------------------------------
# Growing Neuro Library (RAM/Disk Offloadable, < 1ms Cone Routing, 0.0 Drift)
# ---------------------------------------------------------------------------
class GrowingNeuroLibrary:
    """Persistent growing pool of `NeuroNodeBundle`s with centered-cosine + keyword cone routing.

    Supports scaling to `N = 1,000+` bundles in CPU RAM/disk while keeping ONLY `top_k` matched
    bundles mounted on GPU (`< 15 MB` active VRAM) and guaranteeing **exact `0.0` interference**
    on every prompt outside all cones!
    """

    def __init__(self, hidden_size: int, anchor_layer: int = 21) -> None:
        self.hidden_size = int(hidden_size)
        self.anchor_layer = int(anchor_layer)
        self.mean_vec = torch.zeros((self.hidden_size,), dtype=torch.float32)
        self.has_mean = False
        self.bundles: dict[str, NeuroNodeBundle] = {}
        self.bundle_order: list[str] = []
        # Fast contiguous CPU anchor matrix `[total_anchors, H]` + index map -> `< 0.5 ms` for N=1,000!
        self._anchor_mat: torch.Tensor | None = None
        self._anchor_owner: list[str] = []

    def set_global_mean(self, mean_vec: torch.Tensor) -> None:
        self.mean_vec = mean_vec.detach().float().cpu().view(self.hidden_size)
        self.has_mean = True

    def center_and_normalize(self, h: torch.Tensor) -> torch.Tensor:
        v = h.detach().float().cpu()
        if self.has_mean:
            v = v - self.mean_vec.view(*([1] * (v.ndim - 1)), self.hidden_size)
        return F.normalize(v, dim=-1, eps=1e-8)

    def add_bundle(self, bundle: NeuroNodeBundle) -> None:
        """Commit a verified `NeuroNodeBundle` to CPU RAM library & rebuild fast anchor index."""
        bid = bundle.cfg.bundle_id
        bundle.eval()
        bundle.to("cpu")
        self.bundles[bid] = bundle
        if bid not in self.bundle_order:
            self.bundle_order.append(bid)
        self._rebuild_anchor_index()

    def _rebuild_anchor_index(self) -> None:
        if not self.bundle_order:
            self._anchor_mat = None
            self._anchor_owner = []
            return
        mats: list[torch.Tensor] = []
        owners: list[str] = []
        for bid in self.bundle_order:
            b = self.bundles[bid]
            anc = b.anchors.detach().float().cpu()
            mats.append(anc)
            owners.extend([bid] * int(anc.shape[0]))
        self._anchor_mat = torch.cat(mats, dim=0).contiguous()  # [M, H]
        self._anchor_owner = owners

    def route(
        self,
        h_prompt: torch.Tensor,
        query_text: str = "",
        *,
        top_k: int = 2,
        tau_override: float | None = None,
        require_keyword_when_defined: bool = True,
    ) -> list[tuple[str, float, float, float]]:
        """Pre-loop hybrid cone router (centered cosine + symbolic entity/keyword guard).

        Returns `[]` (EMPTY!) if no bundle exceeds its cone threshold -> exact `0.0` drift!
        """
        if self._anchor_mat is None or not self.bundle_order:
            return []
        q = self.center_and_normalize(h_prompt).view(self.hidden_size)  # [H]
        sims = torch.mv(self._anchor_mat, q)  # [M]

        best_cos_by_id: dict[str, float] = {}
        sims_list = sims.tolist()
        for owner, s in zip(self._anchor_owner, sims_list):
            if owner not in best_cos_by_id or s > best_cos_by_id[owner]:
                best_cos_by_id[owner] = float(s)

        matched: list[tuple[str, float, float, float]] = []
        q_sig_cache: list[str] | None = None
        for bid, cos_val in best_cos_by_id.items():
            b = self.bundles[bid]
            tau = float(b.cfg.tau_cone if tau_override is None else tau_override)
            kw_ov = keyword_jaccard_overlap(query_text, b.cfg.keywords)
            # Hybrid symbolic-neural cone guard (Track M-50B law): if a bundle defines domain
            # keywords/entities AND query_text is provided, require at least one keyword/entity hit
            # to eliminate short-prompt template false triggers (FP 4/50 -> 0/50!).
            if require_keyword_when_defined and b.cfg.keywords and query_text and kw_ov <= 0.0:
                continue
            eff_score = cos_val + (float(b.cfg.keyword_boost) * kw_ov if cos_val > 0.15 else 0.0)
            if eff_score > tau:
                # Structural signature guard (Track G-4 Law #11 fix): eliminates same-domain
                # hidden-state anisotropy FPs (cos 0.82-0.99 across unrelated math problems!)
                if b.cfg.min_sig_jaccard > 0.0 and b.cfg.signature_tokens and query_text:
                    if q_sig_cache is None:
                        q_sig_cache = extract_structural_tokens(query_text)
                    sig_j = structural_jaccard(q_sig_cache, b.cfg.signature_tokens)
                    if sig_j < float(b.cfg.min_sig_jaccard):
                        continue
                gate = min(1.0, max(0.0, (eff_score - tau) / max(1e-4, 1.0 - tau)))
                gate_eff = 1.0 if eff_score >= tau + 0.12 else max(0.35, gate)
                matched.append((bid, round(gate_eff, 4), round(cos_val, 4), round(kw_ov, 4)))

        matched.sort(key=lambda x: -(x[2] + 0.35 * x[3]))
        return matched[: max(1, int(top_k))]

    def stats(self) -> dict[str, Any]:
        n = len(self.bundle_order)
        tot_params = sum(b.param_count() for b in self.bundles.values())
        tot_mb = sum(b.bytes_fp32() for b in self.bundles.values()) / (1024 ** 2)
        anc_mb = (
            (self._anchor_mat.numel() * self._anchor_mat.element_size()) / (1024 ** 2)
            if self._anchor_mat is not None
            else 0.0
        )
        return {
            "n_bundles": n,
            "total_grown_params": int(tot_params),
            "library_cpu_mb": round(tot_mb, 2),
            "anchor_index_mb": round(anc_mb, 3),
        }


# ---------------------------------------------------------------------------
# Live Mount / Unmount Hook Controller (Zero-Overhead When Active Set Is Empty!)
# ---------------------------------------------------------------------------
class GrowBeforeLoopController:
    """Attaches active `NeuroNodeBundle`(s) dynamically onto a frozen `Qwen3` / `PingPongLoopedQwen3`."""

    def __init__(self, model: Any, library: GrowingNeuroLibrary) -> None:
        self.model = model
        self.qwen_model = model.qwen_model if hasattr(model, "qwen_model") else model.model
        self.causallm = model.causallm if hasattr(model, "causallm") else model
        self.layers = self.qwen_model.layers
        self.library = library
        self._handles: list[Any] = []
        self._active_bundles: list[tuple[NeuroNodeBundle, float]] = []
        self._skip_cache: dict[int, torch.Tensor] = {}

    def _device(self) -> torch.device:
        return next(self.causallm.parameters()).device

    def unmount(self) -> None:
        """Remove all forward hooks & offload active bundles back to CPU (restoring exact 0.0 drift)."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._skip_cache.clear()
        for b, _ in self._active_bundles:
            b.to("cpu")
        self._active_bundles.clear()

    def mount_bundles(self, bundles_with_gates: Sequence[tuple[NeuroNodeBundle, float]], *, train_mode: bool = False) -> None:
        """Mount ONLY the selected `NeuroNodeBundle`(s) via PyTorch forward hooks (exact 0 hooks if empty!)."""
        self.unmount()
        if not bundles_with_gates:
            return
        dev = self._device()
        self._active_bundles = []
        for b, g in bundles_with_gates:
            b.to(dev)
            b.train(train_mode)
            self._active_bundles.append((b, float(g)))

        # Collect unique MLP layers, skip source layers, and skip destination layers
        mlp_by_layer: dict[int, list[tuple[SpawnedFFNBlock, float]]] = {}
        skip_srcs: set[int] = set()
        skip_by_dst: dict[int, list[tuple[int, SpawnedSkipEdge, float]]] = {}

        for b, g in self._active_bundles:
            for lid_s, ffn_mod in b.ffn_nodes.items():
                mlp_by_layer.setdefault(int(lid_s), []).append((ffn_mod, g))
            for edge_k, skip_mod in b.skip_edges.items():
                src_s, dst_s = edge_k.split("_")
                src_i, dst_i = int(src_s), int(dst_s)
                skip_srcs.add(src_i)
                skip_by_dst.setdefault(dst_i, []).append((src_i, skip_mod, g))

        # 1. Hook new SwiGLU FFN neurons onto target layers' MLPs
        for lid, mod_list in mlp_by_layer.items():
            def _make_mlp_hook(mlist):
                def _hook(_mod, inputs, output):
                    x_in = inputs[0]
                    out = output
                    for ffn_m, g in mlist:
                        out = out + g * ffn_m(x_in)
                    return out
                return _hook
            self._handles.append(self.layers[lid].mlp.register_forward_hook(_make_mlp_hook(mod_list)))

        # 2. Capture source states for cross-layer skip connections
        for src_i in sorted(skip_srcs):
            def _make_src_hook(s_idx):
                def _hook(_mod, _inputs, output):
                    h = output[0] if isinstance(output, tuple) else output
                    self._skip_cache[s_idx] = h
                return _hook
            self._handles.append(self.layers[src_i].register_forward_hook(_make_src_hook(src_i)))

        # 3. Inject cross-layer skip connections at destination layers
        for dst_i, edge_list in skip_by_dst.items():
            def _make_dst_hook(elist):
                def _hook(_mod, _inputs, output):
                    is_tup = isinstance(output, tuple)
                    h = output[0] if is_tup else output
                    for src_idx, skip_m, g in elist:
                        h_src = self._skip_cache.get(src_idx)
                        if h_src is not None and h_src.shape == h.shape:
                            h = h + g * skip_m(h_src)
                    return (h,) + output[1:] if is_tup else h
                return _hook
            self._handles.append(self.layers[dst_i].register_forward_hook(_make_dst_hook(edge_list)))

    @torch.no_grad()
    def extract_prompt_anchor(self, input_ids: torch.LongTensor) -> tuple[torch.Tensor, float]:
        """Fast frozen Pass-0 prompt encoding -> `(mean_hidden_at_anchor_layer [H], last_tok_entropy)`."""
        was_mounted = list(self._active_bundles)
        self.unmount()
        try:
            captured: dict[str, torch.Tensor] = {}
            anc_l = min(self.library.anchor_layer, len(self.layers) - 1)

            def _cap_hook(_mod, _inputs, output):
                h = output[0] if isinstance(output, tuple) else output
                captured["h"] = h.detach()

            hdl = self.layers[anc_l].register_forward_hook(_cap_hook)
            try:
                if hasattr(self.model, "forward") and hasattr(self.model, "cfg"):
                    out = self.model.forward(input_ids=input_ids, num_passes=1, use_cache=False, logit_slice=slice(-1, None))
                    logits = out["logits"][:, -1, :]
                else:
                    out = self.causallm(input_ids=input_ids, use_cache=False)
                    logits = out.logits[:, -1, :]
            finally:
                hdl.remove()

            h = captured["h"][0]  # [L, H]
            # Pool the last 64 prompt tokens (captures the actual question, diluting shared system prompt!)
            tail_n = min(64, int(h.shape[0]))
            h_mean = h[-tail_n:].float().mean(dim=0).cpu()
            probs = F.softmax(logits.float(), dim=-1)
            ent = float(-(probs * probs.clamp(min=1e-12).log()).sum(dim=-1).item())
            return h_mean, ent
        finally:
            if was_mounted:
                self.mount_bundles(was_mounted, train_mode=False)

    @torch.no_grad()
    def extract_content_anchor(self, raw_text: str, tok: Any, max_tokens: int = 256) -> torch.Tensor:
        """Encode ONLY raw question content (NO system prompt / chat template!) -> clean semantic anchor `[H]`.

        Eliminates short-template cosine collisions (`cos=0.99` on unrelated prompts -> `cos ~ 0.1-0.3`).
        """
        ids_list = tok.encode(str(raw_text or "").strip(), add_special_tokens=False)[: int(max_tokens)]
        if not ids_list:
            return torch.zeros((self.library.hidden_size,), dtype=torch.float32)
        dev = self._device()
        was_mounted = list(self._active_bundles)
        self.unmount()
        try:
            captured: dict[str, torch.Tensor] = {}
            anc_l = min(self.library.anchor_layer, len(self.layers) - 1)

            def _cap_hook(_mod, _inputs, output):
                h = output[0] if isinstance(output, tuple) else output
                captured["h"] = h.detach()

            hdl = self.layers[anc_l].register_forward_hook(_cap_hook)
            try:
                inp = torch.tensor([ids_list], dtype=torch.long, device=dev)
                if hasattr(self.model, "forward") and hasattr(self.model, "cfg"):
                    self.model.forward(input_ids=inp, num_passes=1, use_cache=False, logit_slice=slice(-1, None))
                else:
                    self.causallm(input_ids=inp, use_cache=False)
            finally:
                hdl.remove()
            return captured["h"][0].float().mean(dim=0).cpu()
        finally:
            if was_mounted:
                self.mount_bundles(was_mounted, train_mode=False)

    def compile_bundle_live(
        self,
        bundle: NeuroNodeBundle,
        train_pairs: Sequence[tuple[list[int], list[int]]],
        *,
        steps: int = 24,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        max_grad_norm: float = 1.0,
        loss_stop: float = 0.0,
        log_every: int = 0,
    ) -> dict[str, Any]:
        """Compile new knowledge / verified reasoning into ONLY the newly spawned `NeuroNodeBundle`.

        100% of `Qwen3-4B`, `Coda-PP-v1`, and all earlier library bundles remain FROZEN.
        Runs a detached frozen stem on layers `[0 .. min_hook_layer - 1]` under `torch.no_grad()`
        so gradients flow ONLY through `[min_hook_layer .. num_layers - 1]` -> ultra-fast (~4-8s)
        and low VRAM (`< 4.5 GB`) on RTX 4070!
        """
        dev = self._device()
        t0 = time.perf_counter()

        # Find earliest layer touched by this bundle (either FFN or skip source)
        touched = list(bundle.cfg.ffn_layers) + [int(s) for s, _ in bundle.cfg.skip_edges]
        min_layer = max(0, min(touched)) if touched else 0
        # Ensure base model + loop params stay frozen
        for p in self.causallm.parameters():
            p.requires_grad_(False)
        if hasattr(self.model, "loop_named_parameters"):
            for _, p in self.model.loop_named_parameters():
                p.requires_grad_(False)

        self.mount_bundles([(bundle, 1.0)], train_mode=True)
        for p in bundle.parameters():
            p.requires_grad_(True)

        # Pre-compute detached frozen prefix states up to `min_layer` ONCE per training example!
        cached_stems: list[dict[str, Any]] = []
        with torch.no_grad():
            for p_ids, c_ids in train_pairs:
                full = torch.tensor([list(p_ids) + list(c_ids)], dtype=torch.long, device=dev)
                pl = len(p_ids)
                L = int(full.shape[1])
                pos_ids = torch.arange(L, device=dev, dtype=torch.long).unsqueeze(0)
                embeds = self.qwen_model.embed_tokens(full)
                pos_emb = self.qwen_model.rotary_emb(embeds, pos_ids)
                if hasattr(self.model, "_prepare_masks_and_pos"):
                    masks, pos_emb, pos_ids = self.model._prepare_masks_and_pos(embeds, None, pos_ids, None)
                else:
                    masks = {"full_attention": None, "sliding_attention": None, "linear_attention": None}

                # Temporarily ensure hooks don't interfere while building frozen prefix `0 .. min_layer - 1`
                h = embeds
                for lid in range(0, min_layer):
                    layer = self.layers[lid]
                    attn_type = getattr(layer, "block_type", getattr(layer, "attention_type", "full_attention"))
                    lmask = masks.get(attn_type) if isinstance(masks, dict) else masks
                    out_l = layer(
                        h, attention_mask=lmask, position_ids=pos_ids,
                        past_key_values=None, use_cache=False, position_embeddings=pos_emb,
                    )
                    h = out_l[0] if isinstance(out_l, tuple) else out_l
                cached_stems.append({
                    "h_in": h.detach(),
                    "masks": masks,
                    "pos_emb": pos_emb,
                    "pos_ids": pos_ids,
                    "pl": pl,
                    "targets": full[:, pl:].detach(),
                })

        opt = torch.optim.AdamW(bundle.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        losses: list[float] = []
        n_pairs = max(1, len(cached_stems))

        for step in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for st_item in cached_stems:
                self._skip_cache.clear()
                h = st_item["h_in"]
                masks = st_item["masks"]
                pos_emb = st_item["pos_emb"]
                pos_ids = st_item["pos_ids"]
                pl = st_item["pl"]
                targets = st_item["targets"]

                for lid in range(min_layer, len(self.layers)):
                    layer = self.layers[lid]
                    attn_type = getattr(layer, "block_type", getattr(layer, "attention_type", "full_attention"))
                    lmask = masks.get(attn_type) if isinstance(masks, dict) else masks
                    out_l = layer(
                        h, attention_mask=lmask, position_ids=pos_ids,
                        past_key_values=None, use_cache=False, position_embeddings=pos_emb,
                    )
                    h = out_l[0] if isinstance(out_l, tuple) else out_l

                normed = self.qwen_model.norm(h[:, pl - 1 : -1, :])
                logits = self.causallm.lm_head(normed)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
                (loss / float(n_pairs)).backward()
                step_loss += float(loss.detach().item()) / float(n_pairs)

            torch.nn.utils.clip_grad_norm_(bundle.parameters(), float(max_grad_norm))
            opt.step()
            losses.append(step_loss)
            if log_every > 0 and ((step + 1) % log_every == 0 or step == 0):
                print(f"    [compile {bundle.cfg.bundle_id}] step {step+1:2d}/{steps} loss={step_loss:.4f}", flush=True)
            if loss_stop > 0.0 and step_loss <= float(loss_stop):
                break

        self.unmount()
        bundle.eval()
        for p in bundle.parameters():
            p.requires_grad_(False)
        wall_s = round(time.perf_counter() - t0, 2)
        return {
            "bundle_id": bundle.cfg.bundle_id,
            "steps": int(steps),
            "n_pairs": len(train_pairs),
            "loss_start": round(losses[0], 4) if losses else 0.0,
            "loss_end": round(losses[-1], 4) if losses else 0.0,
            "param_count": bundle.param_count(),
            "wall_s": wall_s,
        }

    @torch.no_grad()
    def generate_with_preloop_routing(
        self,
        input_ids: torch.LongTensor,
        query_text: str = "",
        *,
        max_new_tokens: int = 256,
        num_passes: int = 3,
        loop_cd_omega: float = 0.15,
        eos_token_id: Any = None,
        pad_token_id: int | None = None,
        use_cudagraph: bool = True,
        top_k: int = 2,
        tau_override: float | None = None,
        content_anchor: torch.Tensor | None = None,
    ) -> tuple[torch.LongTensor, dict[str, Any]]:
        """Full Grow-Before-Loop inference:
          1. Pass-0 probe -> centered prompt/content anchor `h_prompt`.
          2. Pre-loop cone router selects matching grown bundles (or `[]` -> exact 0.0 drift!).
          3. Mount active bundles (if any) and run `Coda-PP-v1` (`T=3`) decode cleanly!
        """
        t_route = time.perf_counter()
        if content_anchor is not None:
            h_prompt, ent = content_anchor, 0.0
        else:
            h_prompt, ent = self.extract_prompt_anchor(input_ids)
        matches = self.library.route(h_prompt, query_text=query_text, top_k=top_k, tau_override=tau_override)
        route_ms = round((time.perf_counter() - t_route) * 1000.0, 2)

        mounted = [(self.library.bundles[bid], g) for bid, g, _, _ in matches]
        self.mount_bundles(mounted, train_mode=False)
        # Note: if bundles are mounted with forward hooks mutating intermediate `_skip_cache`,
        # use_cudagraph stays safe when hooks have zero Python control flow; disable CG only when
        # dynamic hooks are active so we never capture stale hook pointers across prompts!
        eff_cg = bool(use_cudagraph and (len(mounted) == 0))
        try:
            if hasattr(self.model, "generate") and hasattr(self.model, "cfg"):
                out_ids = self.model.generate(
                    input_ids=input_ids,
                    max_new_tokens=int(max_new_tokens),
                    num_passes=int(num_passes),
                    loop_cd_omega=float(loop_cd_omega),
                    temperature=0.0,
                    eos_token_id=eos_token_id,
                    pad_token_id=pad_token_id,
                    use_cudagraph=eff_cg,
                )
            else:
                out_ids = self.causallm.generate(
                    input_ids=input_ids,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    eos_token_id=eos_token_id,
                    pad_token_id=pad_token_id,
                )
        finally:
            self.unmount()

        return out_ids, {
            "pass0_entropy": round(ent, 4),
            "route_ms": route_ms,
            "activated_bundles": [
                {"id": bid, "gate": g, "cos": c, "kw": kw} for bid, g, c, kw in matches
            ],
            "n_activated": len(matches),
            "used_cudagraph": eff_cg,
        }
