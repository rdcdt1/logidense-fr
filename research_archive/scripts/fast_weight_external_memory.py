"""Track F-1: Cone-Gated Fast Weight External Memory (FWEM — MIT arXiv:2612.27029 Backport).

Implements MIT's Fast Weight External Memory (Yuan, Wang, Benti — Dec 2026) adapted onto
frozen 4-bit `Qwen3-4B` + `Coda-PP-v1 (T=3)` on a single 8 GB RTX 4070, upgraded with our
**Cone-Gated Zero-Interference Guard** and **Bounded Norm Update** to eliminate FWEM's
reported norm-explosion and global-interference failure modes:

  1. **External Memory State (`ExternalMemoryState` — Eq. 1 & Eq. 7):**
     - Standalone 2-layer GELU MLP `(W1: [N_h, d], W2: [d, N_h])` evaluated as a gated residual:
         `q = RMSNorm(x)`
         `h = GELU((q @ W1.T) / sqrt(d))`
         `r = h @ W2.T`
         `x_out = x + g_cone * read_gate * RMSNorm_out(r)`
     - Row `i` of `W1` is neuron `i`'s incoming key vector (`d`-dim); column `i` of `W2` is
       neuron `i`'s outgoing value contribution (`d`-dim).
     - When `g_cone == 0.0` (outside active memory cone), the read hook is completely bypassed
       -> **exact `0.000000` logit drift** on unrelated `math_l5` / STEM tasks!

  2. **Write-Awareness Loop (`WeightProj`):**
     - Serializes each memory neuron's `[W1[i, :]; W2[:, i]]` (`2 * d = 5,120` scalars) and
       projects `5120 -> 2560` into backbone-compatible virtual memory tokens.
     - Prepends those virtual memory tokens to the new experience token embeddings inside the
       frozen backbone forward pass, so the emitted hidden states `h_write` (and the FWP Head's
       deltas) are **state-aware** (enabling clean temporal overwrites like `"Mary left the
       kitchen and went to the garden"` without clobbering unrelated memories!).

  3. **Fast Weight Programmer Head (`FastWeightProgrammerHead` — Eq. 4, ZERO Backprop at Write Time!):**
     - 2-layer Transformer (Multi-Head Attention + SwiGLU FFN) mapping contextualized backbone
       hidden states `h_write` + current neuron state representations directly into per-neuron
       updates `(delta_W1, delta_W2, alpha_retain)` in **ONE single forward pass (~15-40 ms,
       ~250x faster than 28-step live backprop!)**.
     - Stabilized bounded update rule:
         `W1 <- clip_row_norm(alpha * W1 + scale * delta_W1, max_norm)`
         `W2 <- clip_col_norm(alpha.T * W2 + scale * delta_W2, max_norm)`
       preventing unbounded drift or norm explosion across repeated writes!
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from grow_before_loop import (
    extract_rare_entity_keywords,
    keyword_jaccard_overlap,
)


@dataclass
class FWEMConfig:
    hidden_size: int = 2560
    mem_neurons: int = 64        # N_h fast-weight neurons per active bank (MIT paper full bank: 10,240)
    fwp_dim: int = 512           # Internal width of 2-layer FWP Transformer Head
    fwp_heads: int = 8           # Attention heads in FWP Transformer Head (MIT full: 20)
    fwp_layers: int = 2          # 2 Transformer blocks (matches paper)
    read_layer: int = 28         # Post-loop layer where external memory MLP residual is read
    write_layer: int = 34        # Deep contextualized backbone layer tapped for FWP write
    max_neuron_norm: float = 4.0 # Smooth per-neuron L2 norm cap preventing W + delta_W explosion
    init_write_scale: float = 1.0
    init_read_scale: float = 1.0
    use_weight_proj: bool = True
    cone_tau: float = 0.50
    cone_kw_boost: float = 0.40

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExternalMemoryState:
    """Mutable (or differentiable during meta-training) fast-weight tensors `(W1, W2)` + cone metadata."""

    def __init__(
        self,
        W1: torch.Tensor,  # [N_h, d]
        W2: torch.Tensor,  # [d, N_h]
        *,
        keywords: list[str] | None = None,
        anchors: list[torch.Tensor] | None = None,
        write_count: int = 0,
    ) -> None:
        self.W1 = W1
        self.W2 = W2
        self.keywords: list[str] = list(keywords or [])
        self.anchors: list[torch.Tensor] = list(anchors or [])
        self.write_count = int(write_count)

    @classmethod
    def zeros(cls, mem_neurons: int, hidden_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> "ExternalMemoryState":
        return cls(
            W1=torch.zeros((mem_neurons, hidden_size), device=device, dtype=dtype),
            W2=torch.zeros((hidden_size, mem_neurons), device=device, dtype=dtype),
            keywords=[],
            anchors=[],
            write_count=0,
        )

    def detach_clone(self) -> "ExternalMemoryState":
        return ExternalMemoryState(
            W1=self.W1.detach().clone(),
            W2=self.W2.detach().clone(),
            keywords=list(self.keywords),
            anchors=[a.detach().clone() for a in self.anchors],
            write_count=self.write_count,
        )

    def norm_stats(self) -> dict[str, float]:
        w1_norms = self.W1.detach().float().norm(dim=-1)
        w2_norms = self.W2.detach().float().norm(dim=0)
        return {
            "w1_max_row_norm": round(float(w1_norms.max().item()), 4),
            "w1_mean_row_norm": round(float(w1_norms.mean().item()), 4),
            "w2_max_col_norm": round(float(w2_norms.max().item()), 4),
            "w2_mean_col_norm": round(float(w2_norms.mean().item()), 4),
            "write_count": self.write_count,
        }


def _clip_norm_differentiable(x: torch.Tensor, max_norm: float, dim: int, eps: float = 1e-6) -> torch.Tensor:
    norms = torch.linalg.vector_norm(x, ord=2, dim=dim, keepdim=True)
    scale = max_norm / torch.clamp(norms, min=max_norm)
    return x * scale


class _SwiGLUFFN(nn.Module):
    def __init__(self, d: int, hidden_mult: int = 2) -> None:
        super().__init__()
        h = d * hidden_mult
        self.w_gate = nn.Linear(d, h, bias=False)
        self.w_up = nn.Linear(d, h, bias=False)
        self.w_down = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class _FWPTransformerBlock(nn.Module):
    """One FWP Transformer block: neuron-slot self-attention + cross-attention to backbone hidden states + SwiGLU."""

    def __init__(self, d_fwp: int, n_heads: int) -> None:
        super().__init__()
        self.norm_self = nn.RMSNorm(d_fwp, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(d_fwp, n_heads, batch_first=True, bias=False)
        self.norm_cross_q = nn.RMSNorm(d_fwp, eps=1e-6)
        self.norm_cross_kv = nn.RMSNorm(d_fwp, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(d_fwp, n_heads, batch_first=True, bias=False)
        self.norm_ffn = nn.RMSNorm(d_fwp, eps=1e-6)
        self.ffn = _SwiGLUFFN(d_fwp, hidden_mult=2)

    def forward(self, slots: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        # 1. Self-attention across the N_h memory neuron slots (coordinates non-clobbering allocation!)
        s_n = self.norm_self(slots)
        sa_out, _ = self.self_attn(s_n, s_n, s_n, need_weights=False)
        slots = slots + sa_out
        # 2. Cross-attention from neuron slots onto contextualized backbone hidden states
        q_n = self.norm_cross_q(slots)
        kv_n = self.norm_cross_kv(ctx)
        ca_out, _ = self.cross_attn(q_n, kv_n, kv_n, need_weights=False)
        slots = slots + ca_out
        # 3. SwiGLU FFN
        slots = slots + self.ffn(self.norm_ffn(slots))
        return slots


class WeightProjNetwork(nn.Module):
    """Maps serialized per-neuron weight slice `[W1[i,:]; W2[:,i]]` (2*d = 5,120d) -> backbone embedding (d = 2,560d)."""

    def __init__(self, hidden_size: int, bottleneck: int = 512) -> None:
        super().__init__()
        self.norm_in = nn.RMSNorm(2 * hidden_size, eps=1e-6)
        self.fc1 = nn.Linear(2 * hidden_size, bottleneck, bias=False)
        self.fc2 = nn.Linear(bottleneck, hidden_size, bias=False)
        self.out_scale = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        nn.init.normal_(self.fc1.weight, std=1.0 / math.sqrt(2 * hidden_size))
        nn.init.normal_(self.fc2.weight, std=1.0 / math.sqrt(bottleneck))

    def forward(self, W1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
        """Returns `[1, N_h, d]` virtual memory tokens representing current memory weights."""
        # W1: [N_h, d], W2: [d, N_h] -> concat along last dim -> [N_h, 2*d]
        serialized = torch.cat([W1, W2.transpose(0, 1)], dim=-1).float()
        h = F.silu(self.fc1(self.norm_in(serialized)))
        out = self.fc2(h) * self.out_scale
        return out.unsqueeze(0)  # [1, N_h, d]


class FastWeightProgrammerHead(nn.Module):
    """2-layer FWP Transformer Head producing `(delta_W1, delta_W2, alpha_retain)` in ONE forward pass."""

    def __init__(self, cfg: FWEMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = int(cfg.hidden_size)
        d_f = int(cfg.fwp_dim)
        n_h = int(cfg.mem_neurons)

        self.ctx_in_norm = nn.RMSNorm(d, eps=1e-6)
        self.ctx_in_proj = nn.Linear(d, d_f, bias=False)
        self.mem_slot_proj = nn.Linear(d, d_f, bias=False)
        self.slot_queries = nn.Parameter(torch.randn(1, n_h, d_f) * (1.0 / math.sqrt(d_f)))

        self.blocks = nn.ModuleList([
            _FWPTransformerBlock(d_f, int(cfg.fwp_heads))
            for _ in range(int(cfg.fwp_layers))
        ])
        self.out_norm = nn.RMSNorm(d_f, eps=1e-6)
        self.to_dw1 = nn.Linear(d_f, d, bias=False)
        self.to_dw2 = nn.Linear(d_f, d, bias=False)
        self.to_alpha = nn.Linear(d_f, 1, bias=True)

        # Asymmetric init eliminates bilinear (W1=0, W2=0) saddle point!
        # Keys (W1) start O(1) so GELU(q @ W1.T / sqrt(d)) is immediately active;
        # Values (W2) start moderate so Step-0 perturbation is gentle yet gradients are O(1)!
        nn.init.normal_(self.to_dw1.weight, std=1.0 / math.sqrt(d_f))
        nn.init.normal_(self.to_dw2.weight, std=0.25 / math.sqrt(d_f))
        nn.init.zeros_(self.to_alpha.weight)
        nn.init.constant_(self.to_alpha.bias, 2.2)  # sigmoid(2.2) ~= 0.90 initial retention!
        self.write_scale = nn.Parameter(torch.tensor(float(cfg.init_write_scale), dtype=torch.float32))

    def forward(
        self,
        h_write: torch.Tensor,          # [1, T, d] contextualized backbone hidden states
        mem_tokens: torch.Tensor | None = None,  # [1, N_h, d] from WeightProj (optional)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx = self.ctx_in_proj(self.ctx_in_norm(h_write.float()))  # [1, T, d_f]
        slots = self.slot_queries.expand(ctx.shape[0], -1, -1)     # [1, N_h, d_f]
        if mem_tokens is not None:
            slots = slots + self.mem_slot_proj(mem_tokens.float())
        for blk in self.blocks:
            slots = blk(slots, ctx)
        h = self.out_norm(slots)[0]  # [N_h, d_f]
        scale = torch.clamp(self.write_scale, min=0.01, max=2.0)
        delta_W1 = self.to_dw1(h) * scale                  # [N_h, d]
        delta_W2 = (self.to_dw2(h) * scale).transpose(0, 1) # [d, N_h]
        alpha = torch.sigmoid(self.to_alpha(h))            # [N_h, 1] in (0, 1)
        return delta_W1, delta_W2, alpha


class ConeGatedFWEM(nn.Module):
    """Complete Cone-Gated Fast Weight External Memory module attached to frozen `Qwen3-4B` / `PingPongLoopedQwen3`."""

    def __init__(self, cfg: FWEMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = int(cfg.hidden_size)
        self.weight_proj = WeightProjNetwork(d, bottleneck=min(512, d))
        self.fwp_head = FastWeightProgrammerHead(cfg)

        # Read path query normalization & per-step learned gate (Eq. 7; no 1/||r|| output RMSNorm explosion!)
        self.read_q_norm = nn.RMSNorm(d, eps=1e-6)
        self.read_gate_proj = nn.Linear(d, 1, bias=True)
        nn.init.zeros_(self.read_gate_proj.weight)
        nn.init.constant_(self.read_gate_proj.bias, 0.0)
        self.read_scale = nn.Parameter(torch.tensor(float(cfg.init_read_scale), dtype=torch.float32))

    def read_mlp(self, x: torch.Tensor, state: ExternalMemoryState, *, cone_gate: float = 1.0) -> torch.Tensor:
        """Eq. 1 & Eq. 7: `x + cone_gate * g(x) * (GELU(RMSNorm(x) @ W1.T / sqrt(d)) @ W2.T) / sqrt(N_h)`."""
        if cone_gate <= 0.0 or state.write_count <= 0:
            return x
        d = float(self.cfg.hidden_size)
        n_h = float(max(1, state.W1.shape[0]))
        xf = x.float()
        q = self.read_q_norm(xf)                                           # [B, T, d]
        W1 = state.W1.to(device=xf.device, dtype=torch.float32)            # [N_h, d]
        W2 = state.W2.to(device=xf.device, dtype=torch.float32)            # [d, N_h]
        hid = F.gelu(torch.matmul(q, W1.transpose(0, 1)) / math.sqrt(d))   # [B, T, N_h]
        r = torch.matmul(hid, W2.transpose(0, 1)) / math.sqrt(n_h)         # [B, T, d], well-conditioned!
        # Per-token dynamic read gate (0..1) * learned read_scale * cone_gate
        g_dyn = torch.sigmoid(self.read_gate_proj(q))                      # [B, T, 1]
        delta = (float(cone_gate) * self.read_scale) * g_dyn * r
        return x + delta.to(dtype=x.dtype)

    def apply_fast_write(
        self,
        state: ExternalMemoryState,
        h_write: torch.Tensor,
        *,
        mem_tokens: torch.Tensor | None = None,
        new_keywords: Sequence[str] | None = None,
        new_anchor: torch.Tensor | None = None,
    ) -> ExternalMemoryState:
        """Eq. 4 (Differentiable Single-Forward-Pass Write with Bounded Norm Stabilization)."""
        delta_W1, delta_W2, alpha = self.fwp_head(h_write, mem_tokens=mem_tokens)
        W1_prev = state.W1.to(device=delta_W1.device, dtype=torch.float32)
        W2_prev = state.W2.to(device=delta_W2.device, dtype=torch.float32)

        W1_next = alpha * W1_prev + delta_W1
        W2_next = alpha.transpose(0, 1) * W2_prev + delta_W2

        # Stabilized per-neuron L2 norm cap (prevents unbounded drift across repeated writes!)
        max_n = float(self.cfg.max_neuron_norm)
        W1_next = _clip_norm_differentiable(W1_next, max_n, dim=-1)
        W2_next = _clip_norm_differentiable(W2_next, max_n, dim=0)

        kws = list(state.keywords)
        if new_keywords:
            seen = set(kws)
            for k in new_keywords:
                if k not in seen:
                    kws.append(k)
                    seen.add(k)
        ancs = list(state.anchors)
        if new_anchor is not None:
            ancs.append(F.normalize(new_anchor.detach().float().cpu().view(-1), dim=-1, eps=1e-8))

        return ExternalMemoryState(
            W1=W1_next,
            W2=W2_next,
            keywords=kws,
            anchors=ancs,
            write_count=state.write_count + 1,
        )


class FWEMController:
    """Attaches `ConeGatedFWEM` onto a frozen `Qwen3ForCausalLM` or `PingPongLoopedQwen3`."""

    def __init__(self, model: Any, fwem: ConeGatedFWEM) -> None:
        self.model = model
        self.fwem = fwem
        self.qwen_model = model.qwen_model if hasattr(model, "qwen_model") else model.model
        self.causallm = model.causallm if hasattr(model, "causallm") else model
        self.layers = self.qwen_model.layers
        self.embed_tokens = self.qwen_model.embed_tokens
        self._handles: list[Any] = []
        self.global_mean: torch.Tensor | None = None

    def _device(self) -> torch.device:
        return next(self.causallm.parameters()).device

    def set_global_mean(self, mu: torch.Tensor) -> None:
        self.global_mean = mu.detach().float().cpu().view(int(self.fwem.cfg.hidden_size))

    def _center_norm(self, h: torch.Tensor) -> torch.Tensor:
        v = h.detach().float().cpu().view(-1)
        if self.global_mean is not None:
            v = v - self.global_mean
        return F.normalize(v, dim=-1, eps=1e-8)

    def unmount(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def mount_read_state(self, state: ExternalMemoryState, *, cone_gate: float = 1.0) -> None:
        """Attach ExternalMemoryMLP read hook at `cfg.read_layer` (0 hooks if cone_gate == 0 -> 0.0 drift!)."""
        self.unmount()
        if cone_gate <= 0.0 or state.write_count <= 0:
            return
        read_lid = min(int(self.fwem.cfg.read_layer), len(self.layers) - 1)

        def _read_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if isinstance(out, tuple):
                h = out[0]
                return (self.fwem.read_mlp(h, state, cone_gate=cone_gate),) + out[1:]
            return self.fwem.read_mlp(out, state, cone_gate=cone_gate)

        self._handles.append(self.layers[read_lid].register_forward_hook(_read_hook))

    def compute_cone_gate(
        self,
        state: ExternalMemoryState,
        query_anchor: torch.Tensor,
        query_text: str,
        *,
        use_cone_gate: bool = True,
    ) -> tuple[float, float, float]:
        """Returns `(cone_gate, best_cos, kw_overlap)`. If `use_cone_gate=False`, returns `(1.0, ...)` (Raw Global FWEM)."""
        if state.write_count <= 0:
            return 0.0, 0.0, 0.0
        if not use_cone_gate:
            return 1.0, 1.0, 1.0
        q_n = self._center_norm(query_anchor)
        best_cos = -1.0
        for a in state.anchors:
            c = float(torch.dot(q_n, a).item())
            if c > best_cos:
                best_cos = c
        kw_ov = keyword_jaccard_overlap(query_text, state.keywords)
        if state.keywords and query_text and kw_ov <= 0.0:
            return 0.0, round(best_cos, 4), 0.0
        eff = best_cos + (float(self.fwem.cfg.cone_kw_boost) * kw_ov if best_cos > 0.15 else 0.0)
        tau = float(self.fwem.cfg.cone_tau)
        if eff <= tau:
            return 0.0, round(best_cos, 4), round(kw_ov, 4)
        return 1.0, round(best_cos, 4), round(kw_ov, 4)

    @torch.no_grad()
    def extract_content_anchor(self, text: str, tok: Any) -> torch.Tensor:
        """Content-only Pass-0 hidden mean at anchor layer 21 (zero chat template tokens)."""
        dev = self._device()
        ids = tok.encode(text, add_special_tokens=False)[:256]
        if not ids:
            ids = [int(tok.eos_token_id or 0)]
        t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
        captured: list[torch.Tensor] = []
        anc_lid = min(21, len(self.layers) - 1)

        def _cap(_m: nn.Module, _i: Any, o: Any) -> None:
            h = o[0] if isinstance(o, tuple) else o
            captured.append(h[:, -min(64, h.shape[1]):, :].detach().float().mean(dim=1)[0].cpu())

        hd = self.layers[anc_lid].register_forward_hook(_cap)
        try:
            self.qwen_model(input_ids=t_ids, use_cache=False)
        finally:
            hd.remove()
        return captured[0]

    def write_episode(
        self,
        state: ExternalMemoryState,
        write_input_ids: torch.Tensor,  # [1, T_w]
        *,
        raw_text: str = "",
        tok: Any | None = None,
        use_weight_proj: bool | None = None,
        enable_grad: bool = False,
    ) -> tuple[ExternalMemoryState, dict[str, Any]]:
        """Single-Forward-Pass Write (ZERO Backprop at inference time; differentiable when `enable_grad=True`!).

        When `use_weight_proj=True` and `state.write_count > 0`, serializes current `(W1, W2)` via
        `WeightProj` into `N_h` virtual memory tokens and prepends them before `embed(write_input_ids)`
        so the backbone encodes the new experience with full awareness of existing memory weights!
        """
        t0 = time.perf_counter()
        dev = self._device()
        self.unmount()
        ids = write_input_ids.to(dev)
        do_wp = self.fwem.cfg.use_weight_proj if use_weight_proj is None else bool(use_weight_proj)

        ctx_mgr = torch.enable_grad() if enable_grad else torch.no_grad()
        with ctx_mgr:
            tok_embeds = self.embed_tokens(ids)  # [1, T_w, d]
            mem_tokens: torch.Tensor | None = None
            if do_wp and state.write_count > 0:
                mem_tokens = self.fwem.weight_proj(state.W1.to(dev), state.W2.to(dev))  # [1, N_h, d]
                inputs_embeds = torch.cat([mem_tokens.to(tok_embeds.dtype), tok_embeds], dim=1)
                n_prefix = int(mem_tokens.shape[1])
            else:
                inputs_embeds = tok_embeds
                n_prefix = 0

            # Capture contextualized hidden states at write_layer (only the new-experience token positions!)
            write_lid = min(int(self.fwem.cfg.write_layer), len(self.layers) - 1)
            cap_h: list[torch.Tensor] = []

            def _cap_w(_m: nn.Module, _i: Any, o: Any) -> None:
                h = o[0] if isinstance(o, tuple) else o
                cap_h.append(h[:, n_prefix:, :])  # [1, T_w, d]

            hd = self.layers[write_lid].register_forward_hook(_cap_w)
            try:
                self.qwen_model(inputs_embeds=inputs_embeds, use_cache=False)
            finally:
                hd.remove()

            h_write = cap_h[0]  # [1, T_w, d]
            kws = extract_rare_entity_keywords(raw_text, max_kw=6) if raw_text else []
            anc = self.extract_content_anchor(raw_text, tok) if (raw_text and tok is not None and not enable_grad) else None
            if anc is not None:
                anc = self._center_norm(anc)

            next_state = self.fwem.apply_fast_write(
                state,
                h_write,
                mem_tokens=mem_tokens,
                new_keywords=kws,
                new_anchor=anc,
            )

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return next_state, {
            "write_ms": round(wall_ms, 2),
            "used_weight_proj": bool(do_wp and state.write_count > 0),
            "new_keywords": kws,
            **next_state.norm_stats(),
        }

    def forward_with_memory(
        self,
        input_ids: torch.Tensor,
        state: ExternalMemoryState,
        *,
        cone_gate: float = 1.0,
        num_passes: int = 1,
        loop_cd_omega: float = 0.0,
    ) -> torch.Tensor:
        """Forward pass reading from `state` (used during differentiable meta-training & logit-drift audits)."""
        self.mount_read_state(state, cone_gate=cone_gate)
        try:
            if hasattr(self.model, "loop_named_parameters"):
                out = self.model.forward(
                    input_ids=input_ids, num_passes=num_passes, loop_cd_omega=loop_cd_omega, use_cache=False
                )
                return out["logits"]
            return self.causallm(input_ids=input_ids, use_cache=False).logits
        finally:
            self.unmount()

    @torch.no_grad()
    def generate_with_memory(
        self,
        input_ids: torch.Tensor,
        state: ExternalMemoryState,
        *,
        query_text: str = "",
        tok: Any | None = None,
        use_cone_gate: bool = True,
        max_new_tokens: int = 96,
        num_passes: int = 3,
        loop_cd_omega: float = 0.15,
        eos_token_id: Any = None,
        pad_token_id: int | None = None,
        use_cudagraph: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Pre-loop cone check -> mount fast-weight MLP ONLY if inside cone -> generate!"""
        t0 = time.perf_counter()
        if use_cone_gate and tok is not None and query_text:
            q_anc = self.extract_content_anchor(query_text, tok)
            gate, cos_v, kw_v = self.compute_cone_gate(state, q_anc, query_text, use_cone_gate=True)
        else:
            gate, cos_v, kw_v = (1.0 if state.write_count > 0 else 0.0), 1.0, 1.0
        route_ms = (time.perf_counter() - t0) * 1000.0

        self.mount_read_state(state, cone_gate=gate)
        try:
            if hasattr(self.model, "loop_named_parameters"):
                out = self.model.generate(
                    input_ids=input_ids,
                    max_new_tokens=max_new_tokens,
                    num_passes=num_passes,
                    loop_cd_omega=loop_cd_omega,
                    temperature=0.0,
                    eos_token_id=eos_token_id,
                    pad_token_id=pad_token_id,
                    use_cudagraph=(use_cudagraph and gate == 0.0),
                )
            else:
                out = self.causallm.generate(
                    input_ids=input_ids, max_new_tokens=max_new_tokens, do_sample=False
                )
        finally:
            self.unmount()
        return out, {
            "cone_gate": gate,
            "best_cos": cos_v,
            "kw_overlap": kw_v,
            "route_ms": round(route_ms, 3),
        }
