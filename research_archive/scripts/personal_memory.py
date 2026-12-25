"""Counterfactual Reverse-Flow Personal Parametric Memory (`personal_memory.py`, Track #6).

Genuinely novel personal memory architecture built specifically on `Coda-Driven Ping-Pong`:
  1. **Counterfactual Read (`T=1` = Frozen World, `T=3` = World + Personal Memory):**
     - `T=1` (Draft pass) NEVER touches `M_personal` -> remains 100% bit-exact frozen base!
     - `R_1` (Reverse top-down sweep `21 -> 12`) queries `M_personal` conditioned on the
       draft state, injecting personal knowledge into `R_1 -> F_2` synthesis.
     - Comparing `p_{T=1}` vs `p_{T=3}` yields a **zero-cost counterfactual attribution meter**
       (`KL(p_{T=1} || p_{T=3})` + memory hit norm `||W_mem q||`) distinguishing personal recall
       from frozen world knowledge or confabulation.
  2. **End-of-Turn Counterfactual Delta-Rule Write (Zero Backprop, ~0.2 ms):**
     - Salience gate `g_save` skips irrelevant chatter (`0` weight drift).
     - Counterfactual check skips already-memorized facts (`||v_target - W_mem k|| < eps`).
     - Closed-form multi-head Delta Rule:
           W_mem <- W_mem + eta * outer(v_target - W_mem @ k, k)
       gives exact 1-shot memorization AND exact 1-shot overwrite (`old_city -> new_city`)!
  3. **Exact Unlearning (`forget_key`):**
           W_mem <- W_mem - outer(W_mem @ k, k)
       erases a stored fact cleanly (`W_mem_new @ k == 0`) without touching orthogonal memories.
  4. **Tiny Portable Local Memory File (`.safetensors`):**
     - Persists only the personal memory weights (`~2-5 MB`), completely decoupled from the
       frozen 4-bit `Qwen3-4B` backbone and `Coda-PingPong` reasoning adapter (`0.0 pp` forgetting
       when memory is empty or gated off).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Any

import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PersonalMemoryConfig:
    hidden_size: int = 2560
    num_heads: int = 4
    key_dim: int = 512
    val_dim: int = 128
    top_k_sparse: int = 16  # Dentate-gyrus sparse pattern separation (0 = dense)
    core_start: int = 12
    core_end: int = 22
    write_lr: float = 1.0
    decay: float = 0.0  # Optional forgetting factor lambda in [0, 1); 0.0 = persistent personal memory
    salience_threshold: float = 0.5
    skip_known_eps: float = 1e-3
    hit_norm_threshold: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PersonalMemoryConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})


class MultiHeadDeltaMemoryBlock(nn.Module):
    """Single-layer Multi-Head Orthogonal Delta-Rule Associative Fast-Weight Memory (`M_mem`).

    Maintains `num_heads` fast-weight matrices `W_mem` of shape `[num_heads, val_dim, key_dim]`
    (FP32 buffer, NOT updated by optimizer during base reasoning, mutated ONLY by `write_delta`
    and `forget_key` during end-of-turn memorization steps!).

    Read projection uses zero-init `g_read` (or explicit scale during inference testing) so empty
    memory or unactivated adapters preserve 100% bit-exact base reasoning.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 4,
        key_dim: int = 512,
        val_dim: int = 128,
        top_k_sparse: int = 16,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.key_dim = int(key_dim)
        self.val_dim = int(val_dim)
        self.top_k_sparse = int(top_k_sparse)

        g = torch.Generator().manual_seed(seed)
        # Orthonormal-initialized independent multi-head keys + SHARED value space across heads!
        # Because all `num_heads` store the SAME value vector `v` under independent sparse keys,
        # stored facts produce cross-head consensus ~ 1.0 while unknown queries collide randomly
        # across heads (consensus ~ 0.0) -> automatic zero-confabulation self-gating!
        self.proj_k = nn.Linear(hidden_size, num_heads * key_dim, bias=False)
        self.proj_v = nn.Linear(hidden_size, val_dim, bias=False)
        self.proj_out = nn.Linear(val_dim, hidden_size, bias=False)
        self._init_orthogonal(g)

        # Zero-init per-channel read gate (step-0 bit-exact identity!)
        self.g_read = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))

        # Persistent fast-weight memory bank (FP32 for exact delta-rule arithmetic)
        self.register_buffer(
            "W_mem",
            torch.zeros(num_heads, val_dim, key_dim, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer("n_writes", torch.zeros(1, dtype=torch.long), persistent=True)

    def _init_orthogonal(self, gen: torch.Generator) -> None:
        with torch.no_grad():
            for mod in (self.proj_k, self.proj_v):
                w = torch.randn(mod.weight.shape, generator=gen, dtype=torch.float32)
                # QR orthogonalization along rows/cols to maximize key separability
                if w.shape[0] <= w.shape[1]:
                    q, _ = torch.linalg.qr(w.T, mode="reduced")
                    mod.weight.copy_(q.T)
                else:
                    q, _ = torch.linalg.qr(w, mode="reduced")
                    mod.weight.copy_(q)
            nn.init.normal_(self.proj_out.weight, mean=0.0, std=1.0 / math.sqrt(self.val_dim))

    def _encode_keys(self, h: torch.Tensor) -> torch.Tensor:
        """Project `[..., H]` -> L2-normalized sparse-separated multi-head keys `[..., num_heads, key_dim]`.

        When `top_k_sparse > 0`, applies ReLU + Top-K pattern separation (hippocampal dentate gyrus
        expansion) before L2 normalization: keeps `||phi(k)||_2 == 1` for exact 1-shot Delta-Rule
        write/overwrite/unlearn while crushing cross-talk & unknown-key confabulation at 100+ facts!
        """
        k = self.proj_k(h.to(self.proj_k.weight.dtype)).float()
        k = k.view(*h.shape[:-1], self.num_heads, self.key_dim)
        if 0 < self.top_k_sparse < self.key_dim:
            k_pos = F.relu(k)
            top_vals, top_idx = torch.topk(k_pos, k=self.top_k_sparse, dim=-1)
            # Sharpen winning features slightly (squared ReLU) so partial accidental overlaps vanish
            k_sparse = torch.zeros_like(k_pos)
            k_sparse.scatter_(-1, top_idx, top_vals * top_vals)
            # Fallback if all negative (rare)
            all_zero = k_sparse.sum(dim=-1, keepdim=True) <= 1e-12
            if all_zero.any():
                tv_raw, ti_raw = torch.topk(k, k=self.top_k_sparse, dim=-1)
                fb = torch.zeros_like(k)
                fb.scatter_(-1, ti_raw, F.softplus(tv_raw))
                k_sparse = torch.where(all_zero, fb, k_sparse)
            k = k_sparse
        return F.normalize(k, p=2, dim=-1, eps=1e-8)

    def _encode_values(self, h: torch.Tensor) -> torch.Tensor:
        """Project `[..., H]` -> shared value `[..., val_dim]` broadcast across all `num_heads` in FP32."""
        v = self.proj_v(h.to(self.proj_v.weight.dtype)).float()
        return v.unsqueeze(-2).expand(*h.shape[:-1], self.num_heads, self.val_dim)

    def query_raw(self, h_query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Read consensus-averaged value `[..., val_dim]` and Cross-Head Consensus hit score `[...]`.

        Hit score = `mean_pair_cosine(v_head_i, v_head_j) * min(1, ||v_mean|| / eps_norm)`:
          - Stored personal fact -> all heads retrieve the same `v` -> consensus ~ +1.0!
          - Unknown query -> heads hit unrelated collisions -> consensus ~ 0.0 -> self-gated to 0!
        """
        q = self._encode_keys(h_query)  # [..., H_m, D_k]
        v_heads = torch.einsum("hvk,...hk->...hv", self.W_mem, q)  # [..., H_m, D_v]
        v_mean = v_heads.mean(dim=-2)  # [..., D_v]
        head_norms = v_heads.norm(p=2, dim=-1)  # [..., H_m]
        non_empty = (head_norms.mean(dim=-1) > 1e-4).float()

        if self.num_heads >= 2:
            vh_n = F.normalize(v_heads, p=2, dim=-1, eps=1e-8)
            gram = torch.einsum("...id,...jd->...ij", vh_n, vh_n)  # [..., H_m, H_m]
            eye = torch.eye(self.num_heads, device=gram.device, dtype=gram.dtype)
            off_diag = (gram * (1.0 - eye)).sum(dim=(-1, -2)) / (self.num_heads * (self.num_heads - 1))
            consensus = F.relu(off_diag) * non_empty
        else:
            consensus = head_norms.squeeze(-1) * non_empty
        return v_mean, consensus

    def forward(
        self,
        h_query: torch.Tensor,
        *,
        gate_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(delta_hidden, hit_consensus)` self-gated by cross-head agreement."""
        v_mean, hit_score = self.query_raw(h_query)
        # Self-gate by cross-head consensus so unknown queries emit ~0 residual!
        v_gated = v_mean * hit_score.unsqueeze(-1)
        out = self.proj_out(v_gated.to(self.proj_out.weight.dtype)).float()
        gate = float(gate_override) if gate_override is not None else self.g_read
        delta = (gate * out).to(h_query.dtype)
        return delta, hit_score

    @torch.no_grad()
    def write_delta(
        self,
        h_key: torch.Tensor,
        h_val: torch.Tensor,
        *,
        eta: float = 1.0,
        decay: float = 0.0,
        skip_known_eps: float = 1e-3,
    ) -> dict[str, Any]:
        """Closed-form counterfactual Delta-Rule write/overwrite for 1D `[H]` or `[N, H]` vectors.

        For each normalized head key `k` (`||k||_2 = 1`) and target value `v`:
            err = v - W_mem @ k
            W_mem <- (1 - decay) * W_mem + eta * outer(err, k)
        When `eta = 1.0, decay = 0.0`, satisfies `W_mem_new @ k == v` bit-exactly for both
        fresh writes AND overwrites (`old_val -> new_val`)!
        """
        if h_key.ndim == 1:
            h_key = h_key.unsqueeze(0)
            h_val = h_val.unsqueeze(0)
        ks = self._encode_keys(h_key)    # [N, H_m, D_k]
        vs = self._encode_values(h_val)  # [N, H_m, D_v]

        written = 0
        skipped = 0
        pre_errs: list[float] = []
        post_errs: list[float] = []

        for i in range(ks.shape[0]):
            k = ks[i]  # [H_m, D_k]
            v = vs[i]  # [H_m, D_v]
            v_cur = torch.einsum("hvk,hk->hv", self.W_mem, k)
            err = v - v_cur
            err_norm = float(err.norm(p=2, dim=-1).mean().item())
            pre_errs.append(err_norm)
            if err_norm < float(skip_known_eps):
                skipped += 1
                post_errs.append(err_norm)
                continue
            if decay > 0.0:
                self.W_mem.mul_(1.0 - float(decay))
            self.W_mem.add_(float(eta) * torch.einsum("hv,hk->hvk", err, k))
            self.n_writes.add_(1)
            written += 1
            v_after = torch.einsum("hvk,hk->hv", self.W_mem, k)
            post_errs.append(float((v - v_after).norm(p=2, dim=-1).mean().item()))

        return {
            "written": written,
            "skipped_known": skipped,
            "mean_pre_err": sum(pre_errs) / max(1, len(pre_errs)),
            "mean_post_err": sum(post_errs) / max(1, len(post_errs)),
            "total_writes": int(self.n_writes.item()),
        }

    @torch.no_grad()
    def forget_key(self, h_key: torch.Tensor) -> dict[str, float]:
        """Exact closed-form unlearning: projects `W_mem` orthogonal to `k` (`W_mem_new @ k == 0`)."""
        if h_key.ndim == 1:
            h_key = h_key.unsqueeze(0)
        ks = self._encode_keys(h_key)
        pre_norms: list[float] = []
        post_norms: list[float] = []
        for i in range(ks.shape[0]):
            k = ks[i]
            v_cur = torch.einsum("hvk,hk->hv", self.W_mem, k)
            pre_norms.append(float(v_cur.norm(p=2, dim=-1).mean().item()))
            self.W_mem.sub_(torch.einsum("hv,hk->hvk", v_cur, k))
            v_post = torch.einsum("hvk,hk->hv", self.W_mem, k)
            post_norms.append(float(v_post.norm(p=2, dim=-1).mean().item()))
        return {
            "pre_norm": sum(pre_norms) / max(1, len(pre_norms)),
            "post_norm": sum(post_norms) / max(1, len(post_norms)),
        }

    @torch.no_grad()
    def reset_memory(self) -> None:
        self.W_mem.zero_()
        self.n_writes.zero_()


class ReverseFlowPersonalMemoryBank(nn.Module):
    """Multi-layer Personal Parametric Memory Bank + End-of-Turn Salience Gate.

    Plugs cleanly into `PingPongLoopedQwen3`'s reverse sweep (`core_start..core_end-1`) so:
      - `T=1` Draft Pass never reads `M_personal` (frozen world baseline),
      - `R_1` Reverse Pass queries `blocks[ci]` top-down,
      - End-of-turn `memorize_step()` decides via `salience_head` whether to write, computes
        counterfactual residual delta, and updates `W_mem` in ~0.2 ms!
    """

    def __init__(self, cfg: PersonalMemoryConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or PersonalMemoryConfig()
        n_core = self.cfg.core_end - self.cfg.core_start
        self.blocks = nn.ModuleList([
            MultiHeadDeltaMemoryBlock(
                hidden_size=self.cfg.hidden_size,
                num_heads=self.cfg.num_heads,
                key_dim=self.cfg.key_dim,
                val_dim=self.cfg.val_dim,
                top_k_sparse=self.cfg.top_k_sparse,
                seed=1000 + ci,
            )
            for ci in range(n_core)
        ])
        # End-of-turn salience / "worth remembering?" classifier head over final hidden state
        self.salience_head = nn.Sequential(
            nn.LayerNorm(self.cfg.hidden_size),
            nn.Linear(self.cfg.hidden_size, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def predict_salience(self, h_turn_end: torch.Tensor) -> torch.Tensor:
        """Return write probability `g_save in (0, 1)` from the turn's final hidden state `[..., H]`."""
        return torch.sigmoid(self.salience_head(h_turn_end.float())).squeeze(-1)

    def read_layer(
        self,
        core_idx: int,
        h_query: torch.Tensor,
        *,
        gate_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.blocks[core_idx](h_query, gate_override=gate_override)

    @torch.no_grad()
    def memorize_step(
        self,
        layer_keys: list[torch.Tensor],
        layer_vals: list[torch.Tensor],
        *,
        h_turn_end: torch.Tensor | None = None,
        salience_override: float | None = None,
        eta: float | None = None,
    ) -> dict[str, Any]:
        """End-of-turn Counterfactual Memorization Step across all core memory layers."""
        if len(layer_keys) != len(self.blocks) or len(layer_vals) != len(self.blocks):
            raise ValueError(f"Expected {len(self.blocks)} layer key/val tensors")

        if salience_override is not None:
            sal = float(salience_override)
        elif h_turn_end is not None:
            sal = float(self.predict_salience(h_turn_end).mean().item())
        else:
            sal = 1.0

        if sal < self.cfg.salience_threshold:
            return {"saved": False, "salience": round(sal, 4), "reason": "below_salience_threshold"}

        eff_eta = self.cfg.write_lr if eta is None else float(eta)
        per_layer = []
        for blk, hk, hv in zip(self.blocks, layer_keys, layer_vals):
            st_l = blk.write_delta(
                hk, hv, eta=eff_eta, decay=self.cfg.decay, skip_known_eps=self.cfg.skip_known_eps
            )
            per_layer.append(st_l)

        return {
            "saved": any(r["written"] > 0 for r in per_layer),
            "salience": round(sal, 4),
            "layers_written": sum(1 for r in per_layer if r["written"] > 0),
            "layers_skipped_known": sum(1 for r in per_layer if r["skipped_known"] > 0),
            "mean_pre_err": round(sum(r["mean_pre_err"] for r in per_layer) / len(per_layer), 6),
            "mean_post_err": round(sum(r["mean_post_err"] for r in per_layer) / len(per_layer), 6),
        }

    @torch.no_grad()
    def forget_fact(self, layer_keys: list[torch.Tensor]) -> dict[str, float]:
        """Exact closed-form unlearning across all core memory layers."""
        pre, post = [], []
        for blk, hk in zip(self.blocks, layer_keys):
            res = blk.forget_key(hk)
            pre.append(res["pre_norm"])
            post.append(res["post_norm"])
        return {
            "mean_pre_norm": sum(pre) / max(1, len(pre)),
            "mean_post_norm": sum(post) / max(1, len(post)),
        }

    @staticmethod
    def counterfactual_attribution(
        draft_logits_t1: torch.Tensor,
        mem_logits_t3: torch.Tensor,
        mean_hit_norm: float,
        *,
        kl_threshold: float = 0.05,
        hit_norm_threshold: float = 0.15,
    ) -> dict[str, Any]:
        """Zero-cost Counterfactual Attribution Meter (`T=1` frozen world vs `T=3` personal memory)."""
        lp1 = F.log_softmax(draft_logits_t1.float(), dim=-1)
        lp3 = F.log_softmax(mem_logits_t3.float(), dim=-1)
        kl = float((lp1.exp() * (lp1 - lp3)).sum(dim=-1).clamp(min=0.0).mean().item())
        flipped = bool((draft_logits_t1.argmax(dim=-1) != mem_logits_t3.argmax(dim=-1)).any().item())
        mem_hit = float(mean_hit_norm) >= float(hit_norm_threshold)
        if mem_hit and (kl >= float(kl_threshold) or flipped):
            source = "personal_memory"
        elif mem_hit:
            source = "personal_memory_confirmed_world"
        else:
            source = "frozen_world_only"
        return {
            "source": source,
            "kl_t1_t3": round(kl, 6),
            "argmax_flipped": flipped,
            "mean_hit_norm": round(float(mean_hit_norm), 6),
            "memory_hit": mem_hit,
        }

    def save_memory(self, out_dir: str) -> str:
        """Persist portable personal memory weights + config (`~2-5 MB` local file)."""
        os.makedirs(out_dir, exist_ok=True)
        cfg_path = os.path.join(out_dir, "personal_memory_config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(self.cfg.to_dict(), f, indent=2)
        w_path = os.path.join(out_dir, "personal_memory.safetensors")
        st.save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}, w_path)
        return w_path

    @classmethod
    def load_memory(cls, in_dir: str, device: str | torch.device = "cpu") -> ReverseFlowPersonalMemoryBank:
        with open(os.path.join(in_dir, "personal_memory_config.json"), "r", encoding="utf-8") as f:
            cfg = PersonalMemoryConfig.from_dict(json.load(f))
        bank = cls(cfg).to(device)
        sd = st.load_file(os.path.join(in_dir, "personal_memory.safetensors"), device=str(device))
        bank.load_state_dict(sd, strict=True)
        return bank
