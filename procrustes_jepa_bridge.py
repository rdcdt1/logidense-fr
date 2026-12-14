"""Plato's Key Isometric Procrustes <-> SIGReg JEPA World-Model Transposition Engine (`procrustes_jepa_bridge.py`).

Implements the complete zero-weight-change `LLM -> Procrustes -> JEPA World Model -> Inverse Procrustes -> LLM`
latent thought transposition pipeline for frozen `Qwen3-4B` + `LatentWorldModelCopilot`:

  1. **`ProcrustesJEPABridge`** (Stanford *Plato's Key* Isometric Closed-Form Alignment):
       - Fits strictly on paired `(H_llm [N, H_llm], Z_jepa [N, D_lat])` from disjoint training rollouts.
       - Step 1: Center `H_llm` (`mu_h`), compute thin SVD PCA basis `U_pca [H_llm, D_lat]` capturing the
         top-`D_lat` Platonic principal subspace (`h_proj = (H_llm - mu_h) @ U_pca`, logging exact
         `pca_explained_var_ratio`).
       - Step 2: Center `Z_jepa` (`mu_z`), solve exact Orthogonal Procrustes via SVD of
         `h_proj^T @ z_c = U S V^T -> R = U @ V^T` (`R in O(D_lat)`) and isotropic global scale
         `s = tr(S) / ||h_proj||_F^2`.
       - Forward `llm_to_jepa(h)`: `s * ((h - mu_h) @ U_pca) @ R + mu_z`
       - Inverse `jepa_to_llm(z)`: `mu_h + ((1 / s) * ((z - mu_z) @ R^T)) @ U_pca^T`
       - Residual-preserving thought delta `transpose_delta(h_cur, z_target)`:
         `jepa_to_llm(z_target) - jepa_to_llm(llm_to_jepa(h_cur))`
         Injects ONLY the evolved thought delta inside the `D_lat`-d Platonic subspace while preserving
         the orthogonal complement `h_perp` intact — guaranteeing **bit-exact `0.0` drift** whenever
         `z_target == llm_to_jepa(h_cur)`.
  2. **`RidgeJEPABridge` & `MLPJEPABridge`** (Matched Controls):
       - Direct geometric controls testing whether closed-form orthogonal Procrustes matches or beats
         L2-regularized linear Ridge (`lambda=10.0`) and a 2-layer MLP on held-out geometry and live KL.
  3. **`evolve_thought_in_jepa`**:
       - `jepa_lookahead`: Autonomous `k`-step JEPA rollout `z_hat = world_model.rollout_k(z_prefix, k)[:, -1, :]`.
       - `jepa_value_planned`: Starts from `z_hat` and performs fast proximal gradient ascent in JEPA
         latent space maximizing `V_head(z) - lambda_prox * ||z - z_hat||^2` (`< 2 ms`), producing a
         value-improved future latent thought `z*` guaranteed to satisfy `V_head(z*) >= V_head(z_hat)`.
       - Transposes `z* -> delta_h` back into `Qwen3-4B` hidden space with relative norm clamping
         (`||delta_h|| <= max_rel_norm * ||h_cur||`).
  4. **`LLMJEPALLMHook`** (Zero-Weight-Change PyTorch Forward Hook):
       - Attaches cleanly to `qwen_model.layers[inject_layer]` (default layer `17`, matching `fwd_states[6]`).
       - When `alpha == 0.0`, returns `None` immediately for **100% bit-exact identity** to frozen `Qwen3-4B`.
       - Buffers layer-17 hidden states every `chunk_tokens = 64` tokens, runs the full transposition loop,
         and injects `h[:, -1, :] += alpha * decay * delta_h` with smooth exponential decay across each chunk.
"""
from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from world_model_copilot import LatentWorldModelCopilot


# --------------------------------------------------------------------------- #
# 1. Bridges: Procrustes (Plato's Key), Ridge, and 2-Layer MLP
# --------------------------------------------------------------------------- #
class _BaseJEPABridge(nn.Module):
    """Common interface for bidirectional `LLM <-> JEPA` latent-space bridges."""

    def __init__(self, llm_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.llm_dim = int(llm_dim)
        self.latent_dim = int(latent_dim)
        self.is_fitted = False

    def fit(self, H_llm: torch.Tensor, Z_jepa: torch.Tensor) -> dict[str, Any]:
        raise NotImplementedError

    def llm_to_jepa(self, h: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def jepa_to_llm(self, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def transpose_delta(self, h_cur: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
        """Compute residual-preserving LLM delta: `jepa_to_llm(z_target) - jepa_to_llm(llm_to_jepa(h_cur))`.

        Guarantees bit-exact `0.0` drift when `z_target` equals `llm_to_jepa(h_cur)`.
        """
        z_cur = self.llm_to_jepa(h_cur)
        return self.jepa_to_llm(z_target) - self.jepa_to_llm(z_cur)

    @torch.no_grad()
    def evaluate_geometry(self, H_llm: torch.Tensor, Z_jepa: torch.Tensor) -> dict[str, float]:
        """Evaluate held-out forward, inverse, and roundtrip geometric fidelity."""
        H = H_llm.detach().float()
        Z = Z_jepa.detach().float()
        z_pred = self.llm_to_jepa(H)
        h_inv = self.jepa_to_llm(Z)
        h_rt = self.jepa_to_llm(z_pred)

        fwd_cos = float(F.cosine_similarity(z_pred, Z, dim=-1, eps=1e-8).mean().item())
        inv_cos = float(F.cosine_similarity(h_inv, H, dim=-1, eps=1e-8).mean().item())
        rt_cos = float(F.cosine_similarity(h_rt, H, dim=-1, eps=1e-8).mean().item())

        h_norm = torch.linalg.vector_norm(H, ord=2, dim=-1).clamp(min=1e-8)
        z_norm = torch.linalg.vector_norm(Z, ord=2, dim=-1).clamp(min=1e-8)
        rel_err = float((torch.linalg.vector_norm(h_rt - H, ord=2, dim=-1) / h_norm).mean().item())
        fwd_rel_err = float((torch.linalg.vector_norm(z_pred - Z, ord=2, dim=-1) / z_norm).mean().item())
        inv_rel_err = float((torch.linalg.vector_norm(h_inv - H, ord=2, dim=-1) / h_norm).mean().item())

        id_delta = self.transpose_delta(H, z_pred)
        id_max_abs = float(id_delta.abs().max().item()) if id_delta.numel() > 0 else 0.0

        return {
            "fwd_cos": round(fwd_cos, 6),
            "inv_cos": round(inv_cos, 6),
            "roundtrip_cos": round(rt_cos, 6),
            "rel_err": round(rel_err, 6),
            "fwd_rel_err": round(fwd_rel_err, 6),
            "inv_rel_err": round(inv_rel_err, 6),
            "identity_delta_max_abs": id_max_abs,
        }


class ProcrustesJEPABridge(_BaseJEPABridge):
    """Stanford *Plato's Key* Isometric Closed-Form Alignment between `Qwen3-4B` and `SIGReg JEPA`.

    Step 1: Center `H_llm` (`mu_h`), compute thin SVD PCA basis `U_pca [H_llm, D_lat]`.
    Step 2: Center `Z_jepa` (`mu_z`), solve exact Orthogonal Procrustes:
            `h_proj^T @ z_c = U S V^T -> R = U @ V^T in O(D_lat)`,
            `s = tr(S) / ||h_proj||_F^2`.
    """

    def __init__(self, llm_dim: int = 2560, latent_dim: int = 256) -> None:
        super().__init__(llm_dim=llm_dim, latent_dim=latent_dim)
        if self.latent_dim > self.llm_dim:
            raise ValueError(
                f"ProcrustesJEPABridge requires latent_dim ({self.latent_dim}) <= llm_dim ({self.llm_dim})"
            )
        self.register_buffer("mu_h", torch.zeros(self.llm_dim, dtype=torch.float32))
        self.register_buffer("U_pca", torch.eye(self.llm_dim, self.latent_dim, dtype=torch.float32))
        self.register_buffer("mu_z", torch.zeros(self.latent_dim, dtype=torch.float32))
        self.register_buffer("R", torch.eye(self.latent_dim, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(1.0, dtype=torch.float32))
        self.pca_explained_var_ratio: float = 0.0
        self.orthogonality_err: float = 0.0

    @torch.no_grad()
    def fit(self, H_llm: torch.Tensor, Z_jepa: torch.Tensor) -> dict[str, Any]:
        """Closed-form PCA + Orthogonal Procrustes + Global Scale fit in FP32."""
        t0 = time.perf_counter()
        H = H_llm.detach().float()
        Z = Z_jepa.detach().float()
        if H.ndim != 2 or Z.ndim != 2:
            raise ValueError(f"Expected 2D tensors, got H={tuple(H.shape)} and Z={tuple(Z.shape)}")
        if H.shape[0] != Z.shape[0]:
            raise ValueError(f"Sample count mismatch: H={H.shape[0]} vs Z={Z.shape[0]}")
        if H.shape[1] != self.llm_dim or Z.shape[1] != self.latent_dim:
            raise ValueError(
                f"Dimension mismatch: got H={H.shape[1]}, Z={Z.shape[1]}; "
                f"expected llm_dim={self.llm_dim}, latent_dim={self.latent_dim}"
            )

        dev = self.mu_h.device
        # Run SVD in float64 on CPU for maximum numerical accuracy, then cast buffers to float32 on target device
        H64 = H.to(device="cpu", dtype=torch.float64)
        Z64 = Z.to(device="cpu", dtype=torch.float64)
        N = int(H64.shape[0])

        # Step 1: Center H_llm & extract top-D_lat Platonic PCA subspace U_pca [H_llm, D_lat]
        mu_h64 = H64.mean(dim=0)
        H_c = H64 - mu_h64
        full_mat = N < self.latent_dim
        _, S_pca, Vh_pca = torch.linalg.svd(H_c, full_matrices=full_mat)
        U_pca64 = Vh_pca[: self.latent_dim, :].T.contiguous()  # [H_llm, D_lat]

        s_sq = S_pca.pow(2)
        tot_var = float(s_sq.sum().clamp(min=1e-18).item())
        top_var = float(s_sq[: self.latent_dim].sum().item())
        self.pca_explained_var_ratio = float(min(1.0, top_var / tot_var))

        h_proj = H_c @ U_pca64  # [N, D_lat]

        # Step 2: Center Z_jepa & solve exact Orthogonal Procrustes + Global Scale
        mu_z64 = Z64.mean(dim=0)
        Z_c = Z64 - mu_z64
        M = h_proj.T @ Z_c  # [D_lat, D_lat]
        U_p, S_p, Vh_p = torch.linalg.svd(M, full_matrices=True)
        R64 = (U_p @ Vh_p).contiguous()  # [D_lat, D_lat], orthogonal R^T R = I

        h_proj_norm_sq = float(h_proj.pow(2).sum().clamp(min=1e-18).item())
        s64 = float(S_p.sum().item()) / h_proj_norm_sq
        s64 = max(s64, 1e-8)

        # Store buffers on bridge's device in float32
        self.mu_h.copy_(mu_h64.to(device=dev, dtype=torch.float32))
        self.U_pca.copy_(U_pca64.to(device=dev, dtype=torch.float32))
        self.mu_z.copy_(mu_z64.to(device=dev, dtype=torch.float32))
        self.R.copy_(R64.to(device=dev, dtype=torch.float32))
        self.scale.fill_(float(s64))

        eye = torch.eye(self.latent_dim, device=dev, dtype=torch.float32)
        self.orthogonality_err = float(torch.linalg.norm(self.R.T @ self.R - eye, ord="fro").item())
        pca_orth_err = float(torch.linalg.norm(self.U_pca.T @ self.U_pca - eye, ord="fro").item())
        self.is_fitted = True

        return {
            "bridge": "Procrustes",
            "n_samples": N,
            "llm_dim": self.llm_dim,
            "latent_dim": self.latent_dim,
            "pca_explained_var_ratio": round(self.pca_explained_var_ratio, 6),
            "global_scale": round(float(s64), 6),
            "R_orthogonality_fro_err": self.orthogonality_err,
            "U_pca_orthogonality_fro_err": pca_orth_err,
            "fit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def project_subspace_and_perp(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decompose `h - mu_h` into Platonic subspace component and orthogonal complement `h_perp`."""
        h_c = h.float() - self.mu_h
        h_proj = h_c @ self.U_pca
        h_par = h_proj @ self.U_pca.T
        h_perp = h_c - h_par
        return h_par, h_perp

    def llm_to_jepa(self, h: torch.Tensor) -> torch.Tensor:
        """Forward isometric transposition: `s * ((h - mu_h) @ U_pca) @ R + mu_z`."""
        h_proj = (h.float() - self.mu_h) @ self.U_pca
        return self.scale * (h_proj @ self.R) + self.mu_z

    def jepa_to_llm(self, z: torch.Tensor) -> torch.Tensor:
        """Inverse isometric transposition: `mu_h + ((1 / s) * ((z - mu_z) @ R^T)) @ U_pca^T`."""
        inv_s = 1.0 / self.scale.clamp(min=1e-8)
        return self.mu_h + (inv_s * ((z.float() - self.mu_z) @ self.R.T)) @ self.U_pca.T

    def roundtrip_preserve_perp(self, h: torch.Tensor) -> torch.Tensor:
        """Roundtrip preserving the orthogonal complement `h_perp` (identical to `h + transpose_delta(h, llm_to_jepa(h))`)."""
        _, h_perp = self.project_subspace_and_perp(h)
        z = self.llm_to_jepa(h)
        return self.jepa_to_llm(z) + h_perp

    def sample_subspace_random_delta(
        self,
        h_cur: torch.Tensor,
        target_norms: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample a norm-matched random perturbation strictly inside the `D_lat`-d Platonic subspace."""
        lead_shape = h_cur.shape[:-1]
        z_rand = torch.randn(
            (*lead_shape, self.latent_dim),
            generator=generator,
            device=self.U_pca.device,
            dtype=torch.float32,
        )
        d_raw = z_rand @ self.U_pca.T  # strictly inside the top-D_lat Platonic subspace
        d_unit = d_raw / torch.linalg.vector_norm(d_raw, ord=2, dim=-1, keepdim=True).clamp(min=1e-8)
        tn = target_norms.to(device=d_unit.device, dtype=torch.float32)
        if tn.ndim < d_unit.ndim:
            tn = tn.unsqueeze(-1)
        return d_unit * tn


class RidgeJEPABridge(_BaseJEPABridge):
    """Closed-form L2-regularized linear Ridge bridge (`lambda=10.0`) matched control."""

    def __init__(self, llm_dim: int = 2560, latent_dim: int = 256, lam: float = 10.0) -> None:
        super().__init__(llm_dim=llm_dim, latent_dim=latent_dim)
        self.lam = float(lam)
        self.register_buffer("mu_h", torch.zeros(self.llm_dim, dtype=torch.float32))
        self.register_buffer("mu_z", torch.zeros(self.latent_dim, dtype=torch.float32))
        self.register_buffer("W_fwd", torch.zeros(self.llm_dim, self.latent_dim, dtype=torch.float32))
        self.register_buffer("W_inv", torch.zeros(self.latent_dim, self.llm_dim, dtype=torch.float32))

    @torch.no_grad()
    def fit(self, H_llm: torch.Tensor, Z_jepa: torch.Tensor) -> dict[str, Any]:
        t0 = time.perf_counter()
        dev = self.mu_h.device
        H64 = H_llm.detach().to(device="cpu", dtype=torch.float64)
        Z64 = Z_jepa.detach().to(device="cpu", dtype=torch.float64)

        mu_h64 = H64.mean(dim=0)
        mu_z64 = Z64.mean(dim=0)
        H_c = H64 - mu_h64
        Z_c = Z64 - mu_z64

        eye_h = torch.eye(self.llm_dim, dtype=torch.float64)
        eye_z = torch.eye(self.latent_dim, dtype=torch.float64)

        # Forward: (H_c^T H_c + lam I) W_fwd = H_c^T Z_c
        A_fwd = H_c.T @ H_c + self.lam * eye_h
        B_fwd = H_c.T @ Z_c
        W_fwd64 = torch.linalg.solve(A_fwd, B_fwd)

        # Inverse: (Z_c^T Z_c + lam I) W_inv = Z_c^T H_c
        A_inv = Z_c.T @ Z_c + self.lam * eye_z
        B_inv = Z_c.T @ H_c
        W_inv64 = torch.linalg.solve(A_inv, B_inv)

        self.mu_h.copy_(mu_h64.to(device=dev, dtype=torch.float32))
        self.mu_z.copy_(mu_z64.to(device=dev, dtype=torch.float32))
        self.W_fwd.copy_(W_fwd64.to(device=dev, dtype=torch.float32))
        self.W_inv.copy_(W_inv64.to(device=dev, dtype=torch.float32))
        self.is_fitted = True

        return {
            "bridge": "Ridge",
            "lambda": self.lam,
            "n_samples": int(H64.shape[0]),
            "fit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def llm_to_jepa(self, h: torch.Tensor) -> torch.Tensor:
        return (h.float() - self.mu_h) @ self.W_fwd + self.mu_z

    def jepa_to_llm(self, z: torch.Tensor) -> torch.Tensor:
        return (z.float() - self.mu_z) @ self.W_inv + self.mu_h


class MLPJEPABridge(_BaseJEPABridge):
    """2-layer nonlinear MLP forward + inverse bridge matched control."""

    def __init__(
        self,
        llm_dim: int = 2560,
        latent_dim: int = 256,
        *,
        hidden_dim: int = 512,
        epochs: int = 80,
        batch_size: int = 128,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        seed: int = 2026,
    ) -> None:
        super().__init__(llm_dim=llm_dim, latent_dim=latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)

        self.register_buffer("mu_h", torch.zeros(self.llm_dim, dtype=torch.float32))
        self.register_buffer("std_h", torch.ones(self.llm_dim, dtype=torch.float32))
        self.register_buffer("mu_z", torch.zeros(self.latent_dim, dtype=torch.float32))
        self.register_buffer("std_z", torch.ones(self.latent_dim, dtype=torch.float32))

        self.fwd_net = nn.Sequential(
            nn.Linear(self.llm_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )
        self.inv_net = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.llm_dim),
        )

    def fit(self, H_llm: torch.Tensor, Z_jepa: torch.Tensor) -> dict[str, Any]:
        t0 = time.perf_counter()
        dev = self.mu_h.device
        H = H_llm.detach().to(device=dev, dtype=torch.float32)
        Z = Z_jepa.detach().to(device=dev, dtype=torch.float32)
        N = int(H.shape[0])

        with torch.no_grad():
            self.mu_h.copy_(H.mean(dim=0))
            self.std_h.copy_(H.std(dim=0, unbiased=False).clamp(min=1e-4))
            self.mu_z.copy_(Z.mean(dim=0))
            self.std_z.copy_(Z.std(dim=0, unbiased=False).clamp(min=1e-4))
            Hn = (H - self.mu_h) / self.std_h
            Zn = (Z - self.mu_z) / self.std_z

        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        opt = torch.optim.AdamW(
            list(self.fwd_net.parameters()) + list(self.inv_net.parameters()),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, self.epochs), eta_min=self.lr * 0.05
        )

        self.train()
        bs = max(1, min(self.batch_size, N))
        last_fwd = 0.0
        last_inv = 0.0

        with torch.enable_grad():
            for _ in range(self.epochs):
                perm = torch.randperm(N, generator=gen).to(dev)
                ep_f, ep_i, nb = 0.0, 0.0, 0
                for b0 in range(0, N, bs):
                    idx = perm[b0 : b0 + bs]
                    hb = Hn[idx]
                    zb = Zn[idx]
                    opt.zero_grad(set_to_none=True)
                    loss_f = F.mse_loss(self.fwd_net(hb), zb)
                    loss_i = F.mse_loss(self.inv_net(zb), hb)
                    (loss_f + loss_i).backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
                    opt.step()
                    ep_f += float(loss_f.item())
                    ep_i += float(loss_i.item())
                    nb += 1
                sched.step()
                last_fwd = ep_f / max(1, nb)
                last_inv = ep_i / max(1, nb)

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.is_fitted = True

        return {
            "bridge": "MLP",
            "hidden_dim": self.hidden_dim,
            "epochs": self.epochs,
            "n_samples": N,
            "final_fwd_mse": round(last_fwd, 6),
            "final_inv_mse": round(last_inv, 6),
            "fit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def llm_to_jepa(self, h: torch.Tensor) -> torch.Tensor:
        hn = (h.float() - self.mu_h) / self.std_h
        return self.fwd_net(hn) * self.std_z + self.mu_z

    def jepa_to_llm(self, z: torch.Tensor) -> torch.Tensor:
        zn = (z.float() - self.mu_z) / self.std_z
        return self.inv_net(zn) * self.std_h + self.mu_h


# --------------------------------------------------------------------------- #
# 2. JEPA Latent Thought Evolution & Value-Guided Proximal Planning
# --------------------------------------------------------------------------- #
def evolve_thought_in_jepa(
    h_q: torch.Tensor,
    h_prefix: torch.Tensor | None,
    world_model: LatentWorldModelCopilot,
    bridge: _BaseJEPABridge,
    *,
    h_cur: torch.Tensor | None = None,
    mode: str = "jepa_value_planned",
    lookahead_k: int = 2,
    n_plan_steps: int = 8,
    plan_lr: float = 0.15,
    lambda_prox: float = 0.5,
    max_rel_norm: float = 0.15,
) -> dict[str, Any]:
    """Evolve a reasoning thought inside SIGReg JEPA space and transpose the delta back to LLM space.

    Args:
        h_q: `[H_llm]` or `[B, H_llm]` prompt middle-core vector.
        h_prefix: Optional `[S, H_llm]` or `[B, S, H_llm]` chunked prefix hidden states (`S >= 0`).
        world_model: Frozen trained `LatentWorldModelCopilot`.
        bridge: Fitted `ProcrustesJEPABridge` (or matched `Ridge`/`MLP` control).
        h_cur: Optional `[H_llm]` or `[B, H_llm]` current token hidden state to anchor `transpose_delta`
            and relative norm clamping. Defaults to last chunk of `h_prefix` (or `h_q` if `S == 0`).
        mode: `"jepa_lookahead"` (autonomous k-step rollout) or `"jepa_value_planned"` (k-step rollout +
            proximal latent gradient ascent maximizing `V_head(z) - lambda_prox * ||z - z_hat||^2`).
        lookahead_k: Autonomous JEPA rollout horizon (default `2`).
        n_plan_steps: Latent ascent steps for `jepa_value_planned` (default `8`).
        plan_lr: Latent ascent step size (default `0.15`).
        lambda_prox: Quadratic proximity penalty anchoring `z*` near `z_hat` (default `0.5`).
        max_rel_norm: Norm clamp `||delta_h||_2 <= max_rel_norm * ||h_cur||_2` (default `0.15`).

    Returns:
        Dict with `delta_h`, `z_cur`, `z_hat`, `z_star`, `v_hat`, `v_star`, `v_logit_hat`,
        `v_logit_star`, `v_gain`, `raw_delta_norm`, `clamped_delta_norm`, `rel_delta_norm`, `plan_ms`.
    """
    if mode not in ("jepa_lookahead", "jepa_value_planned", "identity"):
        raise ValueError(f"Unsupported evolution mode: {mode!r}")

    t0 = time.perf_counter()
    dev = next(world_model.parameters()).device
    unbatched = h_q.ndim == 1

    hq = h_q.unsqueeze(0) if unbatched else h_q
    hq = hq.detach().to(device=dev, dtype=torch.float32)
    B = int(hq.shape[0])

    if h_prefix is None or h_prefix.numel() == 0:
        hp = torch.empty((B, 0, hq.shape[-1]), device=dev, dtype=torch.float32)
    else:
        hp = h_prefix.unsqueeze(0) if (unbatched and h_prefix.ndim == 2) else h_prefix
        hp = hp.detach().to(device=dev, dtype=torch.float32)

    S = int(hp.shape[1])
    if h_cur is None:
        hcur = hp[:, -1, :] if S > 0 else hq
    else:
        hcur = h_cur.unsqueeze(0) if (unbatched and h_cur.ndim == 1) else h_cur
        hcur = hcur.detach().to(device=dev, dtype=torch.float32)

    K = max(1, int(lookahead_k))
    D = float(world_model.cfg.latent_dim)
    max_seq = max(1, int(world_model.cfg.max_steps))

    was_training = world_model.training
    if was_training:
        world_model.eval()

    try:
        with torch.no_grad():
            z_q = bridge.llm_to_jepa(hq)  # [B, D]
            z_cur = bridge.llm_to_jepa(hcur)  # [B, D]

            if S == 0:
                z_prefix = z_q.unsqueeze(1)  # [B, 1, D]
                z_t = z_q
                surp_cur = torch.zeros(B, device=dev, dtype=torch.float32)
                surp_mean = torch.zeros(B, device=dev, dtype=torch.float32)
                surp_max = torch.zeros(B, device=dev, dtype=torch.float32)
            else:
                z_steps = bridge.llm_to_jepa(hp)  # [B, S, D]
                if S > max_seq - 1:
                    z_steps = z_steps[:, -(max_seq - 1) :, :]
                S_eff = int(z_steps.shape[1])
                z_prefix = torch.cat([z_q.unsqueeze(1), z_steps], dim=1)  # [B, S_eff + 1, D]
                z_hat_obs = world_model._run_dynamics_seq(z_prefix)[:, :S_eff, :]
                surp_all = torch.linalg.vector_norm(z_hat_obs - z_steps, ord=2, dim=-1) / math.sqrt(D)
                z_t = z_steps[:, -1, :]
                surp_cur = surp_all[:, -1]
                surp_mean = surp_all.mean(dim=-1)
                surp_max = surp_all.max(dim=-1).values

            step_idx = max(1, min(S, max_seq))
            z_roll = world_model.rollout_k(z_prefix, k=K)  # [B, K, D]
            z_hat = z_roll[:, -1, :].detach()  # [B, D]

            v_logit_hat = world_model._value_from_rollout(
                z_t=z_t,
                z_roll=z_roll,
                z_q=z_q,
                surp_cur=surp_cur,
                surp_mean=surp_mean,
                surp_max=surp_max,
                step_idx=step_idx,
            ).detach()
            v_hat = torch.sigmoid(v_logit_hat)

        if mode == "identity":
            z_star = z_cur
            v_logit_star = v_logit_hat
            v_star = v_hat
        elif mode == "jepa_lookahead" or int(n_plan_steps) <= 0:
            z_star = z_hat
            v_logit_star = v_logit_hat
            v_star = v_hat
        else:
            # Mode B: Proximal latent-space gradient ascent maximizing:
            #   J(z) = V_logit(z) - lambda_prox * ||z - z_hat||_2^2
            # Because J(z_hat) = V_logit(z_hat) and lambda_prox >= 0, any iterate with
            # J(z) >= J(z_hat) mathematically guarantees V_logit(z) >= V_logit(z_hat)!
            z_prefix_roll = z_roll[:, :-1, :].detach() if K > 1 else None
            z_t_det = z_t.detach()
            z_q_det = z_q.detach()
            sc_det = surp_cur.detach()
            sm_det = surp_mean.detach()
            sx_det = surp_max.detach()

            z_cur_opt = z_hat.detach().clone()
            best_z = z_hat.detach().clone()
            best_obj = v_logit_hat.detach().clone()
            best_v_logit = v_logit_hat.detach().clone()
            cur_lr = torch.full((B, 1), float(plan_lr), device=dev, dtype=torch.float32)

            with torch.enable_grad():
                for _ in range(int(n_plan_steps)):
                    z_var = z_cur_opt.detach().requires_grad_(True)
                    z_roll_cand = (
                        z_var.unsqueeze(1)
                        if z_prefix_roll is None
                        else torch.cat([z_prefix_roll, z_var.unsqueeze(1)], dim=1)
                    )
                    v_logit_cand = world_model._value_from_rollout(
                        z_t=z_t_det,
                        z_roll=z_roll_cand,
                        z_q=z_q_det,
                        surp_cur=sc_det,
                        surp_mean=sm_det,
                        surp_max=sx_det,
                        step_idx=step_idx,
                    )
                    prox_pen = (z_var - z_hat).pow(2).sum(dim=-1)
                    obj = v_logit_cand - float(lambda_prox) * prox_pen
                    grad_z = torch.autograd.grad(obj.sum(), z_var, create_graph=False)[0]

                    with torch.no_grad():
                        # Stabilize step if gradient norm is large
                        g_norm = torch.linalg.vector_norm(grad_z, ord=2, dim=-1, keepdim=True).clamp(min=1e-8)
                        g_clipped = grad_z * torch.clamp(4.0 / g_norm, max=1.0)
                        z_next = z_var.detach() + cur_lr * g_clipped

                        z_roll_next = (
                            z_next.unsqueeze(1)
                            if z_prefix_roll is None
                            else torch.cat([z_prefix_roll, z_next.unsqueeze(1)], dim=1)
                        )
                        v_logit_next = world_model._value_from_rollout(
                            z_t=z_t_det,
                            z_roll=z_roll_next,
                            z_q=z_q_det,
                            surp_cur=sc_det,
                            surp_mean=sm_det,
                            surp_max=sx_det,
                            step_idx=step_idx,
                        )
                        obj_next = v_logit_next - float(lambda_prox) * (z_next - z_hat).pow(2).sum(dim=-1)

                        improved = torch.isfinite(obj_next) & (obj_next >= best_obj)
                        best_z = torch.where(improved.unsqueeze(-1), z_next, best_z)
                        best_obj = torch.where(improved, obj_next, best_obj)
                        best_v_logit = torch.where(improved, v_logit_next, best_v_logit)

                        # Accept improving steps; gently backtrack step size on overshoot
                        step_ok = torch.isfinite(obj_next) & (obj_next >= obj.detach())
                        z_cur_opt = torch.where(step_ok.unsqueeze(-1), z_next, best_z)
                        cur_lr = torch.where(step_ok.unsqueeze(-1), cur_lr, cur_lr * 0.5)

            z_star = best_z.detach()
            v_logit_star = best_v_logit.detach()
            v_star = torch.sigmoid(v_logit_star)

        with torch.no_grad():
            raw_delta = bridge.transpose_delta(hcur, z_star)  # [B, H_llm]
            h_norm = torch.linalg.vector_norm(hcur, ord=2, dim=-1, keepdim=True).clamp(min=1e-6)
            d_norm = torch.linalg.vector_norm(raw_delta, ord=2, dim=-1, keepdim=True)
            max_norm = float(max_rel_norm) * h_norm
            clamp_scale = torch.clamp(max_norm / d_norm.clamp(min=1e-8), max=1.0)
            delta_h = raw_delta * clamp_scale
            clamped_norm = torch.linalg.vector_norm(delta_h, ord=2, dim=-1)
            rel_norm = clamped_norm / h_norm.squeeze(-1)

        plan_ms = (time.perf_counter() - t0) * 1000.0
        if unbatched:
            return {
                "delta_h": delta_h[0],
                "z_cur": z_cur[0],
                "z_hat": z_hat[0],
                "z_star": z_star[0],
                "v_hat": float(v_hat[0].item()),
                "v_star": float(v_star[0].item()),
                "v_logit_hat": float(v_logit_hat[0].item()),
                "v_logit_star": float(v_logit_star[0].item()),
                "v_gain": float((v_star[0] - v_hat[0]).item()),
                "raw_delta_norm": float(d_norm[0, 0].item()),
                "clamped_delta_norm": float(clamped_norm[0].item()),
                "rel_delta_norm": float(rel_norm[0].item()),
                "plan_ms": plan_ms,
            }
        return {
            "delta_h": delta_h,
            "z_cur": z_cur,
            "z_hat": z_hat,
            "z_star": z_star,
            "v_hat": v_hat,
            "v_star": v_star,
            "v_logit_hat": v_logit_hat,
            "v_logit_star": v_logit_star,
            "v_gain": v_star - v_hat,
            "raw_delta_norm": d_norm.squeeze(-1),
            "clamped_delta_norm": clamped_norm,
            "rel_delta_norm": rel_norm,
            "plan_ms": plan_ms,
        }
    finally:
        if was_training:
            world_model.train()


# --------------------------------------------------------------------------- #
# 3. Zero-Weight-Change PyTorch Forward Hook for Live Closed-Loop Generation
# --------------------------------------------------------------------------- #
def resolve_qwen_layers(model: Any) -> nn.ModuleList:
    """Resolve `layers` ModuleList on `Qwen3ForCausalLM`, `PingPongLoopedQwen3`, or PEFT wrapper."""
    if hasattr(model, "qwen_model") and hasattr(model.qwen_model, "layers"):
        return model.qwen_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "get_base_model"):
        base = model.get_base_model()
        if hasattr(base, "model") and hasattr(base.model, "layers"):
            return base.model.layers
    raise AttributeError(f"Could not locate Qwen3 decoder layers on model type {type(model).__name__}")


class LLMJEPALLMHook:
    """Zero-weight-change PyTorch forward hook for closed-loop `LLM -> Procrustes -> JEPA -> InvProcrustes -> LLM`.

    Attaches to `qwen_model.layers[inject_layer]` (default layer `17`, matching `fwd_states[6]`):
      - When `alpha == 0.0` (or disabled), returns `None` immediately -> **100% bit-exact** frozen `Qwen3-4B`.
      - On prefill (`L > 1`), captures masked mean-pooled `h_q` and computes an initial JEPA thought delta
        (if `inject_on_prefill=True`).
      - During autoregressive decode (`L == 1`), buffers pre-injection hidden states every `chunk_tokens = 64`
        tokens, refreshes `delta_h` via `evolve_thought_in_jepa(...)`, and injects
        `h[:, -1, :] += (alpha * decay_gamma ** steps_since_update) * delta_h`.
    """

    def __init__(
        self,
        model: Any,
        world_model: LatentWorldModelCopilot,
        bridge: _BaseJEPABridge,
        *,
        inject_layer: int = 17,
        alpha: float = 0.15,
        mode: str = "jepa_value_planned",
        chunk_tokens: int = 64,
        lookahead_k: int = 2,
        n_plan_steps: int = 8,
        plan_lr: float = 0.15,
        lambda_prox: float = 0.5,
        max_rel_norm: float = 0.15,
        decay_gamma: float = 0.96,
        inject_on_prefill: bool = True,
    ) -> None:
        self.model = model
        self.world_model = world_model
        self.bridge = bridge
        layers = resolve_qwen_layers(model)
        self.inject_layer = min(int(inject_layer), len(layers) - 1)
        self._target_module = layers[self.inject_layer]

        self.alpha = float(alpha)
        self.mode = str(mode)
        self.chunk_tokens = max(1, int(chunk_tokens))
        self.lookahead_k = max(1, int(lookahead_k))
        self.n_plan_steps = int(n_plan_steps)
        self.plan_lr = float(plan_lr)
        self.lambda_prox = float(lambda_prox)
        self.max_rel_norm = float(max_rel_norm)
        self.decay_gamma = float(decay_gamma)
        self.inject_on_prefill = bool(inject_on_prefill)

        self.enabled: bool = True
        self._handle: Any = None

        # Per-generation episode state
        self._prompt_mask: torch.Tensor | None = None
        self._h_q: torch.Tensor | None = None
        self._completed_chunks: list[torch.Tensor] = []
        self._cur_chunk_sum: torch.Tensor | None = None
        self._cur_chunk_count: int = 0
        self._active_delta: torch.Tensor | None = None
        self._steps_since_update: int = 0

        # Cumulative telemetry across batches
        self.reset_stats()

    def reset_stats(self) -> None:
        self.n_updates: int = 0
        self.n_injections: int = 0
        self.total_jepa_ms: float = 0.0
        self._v_gains: list[float] = []
        self._rel_deltas: list[float] = []

    def reset(self, prompt_attention_mask: torch.Tensor | None = None) -> None:
        """Reset episode hidden-state buffers before starting a new `generate(...)` batch."""
        self._prompt_mask = prompt_attention_mask.detach() if prompt_attention_mask is not None else None
        self._h_q = None
        self._completed_chunks = []
        self._cur_chunk_sum = None
        self._cur_chunk_count = 0
        self._active_delta = None
        self._steps_since_update = 0

    def attach(self) -> "LLMJEPALLMHook":
        if self._handle is None:
            self._handle = self._target_module.register_forward_hook(self._hook_fn)
        return self

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> "LLMJEPALLMHook":
        self.attach()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.detach()

    def stats(self) -> dict[str, Any]:
        return {
            "inject_layer": self.inject_layer,
            "mode": self.mode,
            "alpha": self.alpha,
            "chunk_tokens": self.chunk_tokens,
            "decay_gamma": self.decay_gamma,
            "n_updates": int(self.n_updates),
            "n_injections": int(self.n_injections),
            "total_jepa_ms": round(self.total_jepa_ms, 2),
            "mean_jepa_ms_per_update": round(self.total_jepa_ms / max(1, self.n_updates), 3),
            "mean_v_gain": round(sum(self._v_gains) / len(self._v_gains), 5) if self._v_gains else 0.0,
            "mean_rel_delta": round(sum(self._rel_deltas) / len(self._rel_deltas), 5) if self._rel_deltas else 0.0,
        }

    def _refresh_delta(self, h_cur: torch.Tensor) -> None:
        assert self._h_q is not None
        if self._completed_chunks:
            h_pref = torch.stack(self._completed_chunks, dim=1)  # [B, S, H]
        else:
            h_pref = None
        res = evolve_thought_in_jepa(
            self._h_q,
            h_pref,
            self.world_model,
            self.bridge,
            h_cur=h_cur,
            mode=self.mode,
            lookahead_k=self.lookahead_k,
            n_plan_steps=self.n_plan_steps,
            plan_lr=self.plan_lr,
            lambda_prox=self.lambda_prox,
            max_rel_norm=self.max_rel_norm,
        )
        self._active_delta = res["delta_h"].to(device=h_cur.device, dtype=torch.float32)
        self._steps_since_update = 0
        self.n_updates += 1
        self.total_jepa_ms += float(res["plan_ms"])
        vg = res["v_gain"]
        rd = res["rel_delta_norm"]
        self._v_gains.append(float(vg.mean().item()) if isinstance(vg, torch.Tensor) else float(vg))
        self._rel_deltas.append(float(rd.mean().item()) if isinstance(rd, torch.Tensor) else float(rd))

    def _hook_fn(self, _module: nn.Module, _inputs: Any, output: Any) -> Any:
        # Bit-exact short-circuit when disabled or alpha == 0.0!
        if (not self.enabled) or self.alpha == 0.0:
            return None

        is_tuple = isinstance(output, tuple)
        h: torch.Tensor = output[0] if is_tuple else output
        if h.ndim != 3:
            return None

        B, L, _ = h.shape
        raw_last = h[:, -1, :].detach().float()

        # Detect prefill (`L > 1` or first forward after `reset()` or batch-size change)
        is_prefill = (self._h_q is None) or (L > 1) or (self._h_q.shape[0] != B)
        if is_prefill:
            if (
                self._prompt_mask is not None
                and self._prompt_mask.shape[0] == B
                and self._prompt_mask.shape[1] == L
            ):
                m = self._prompt_mask.to(device=h.device, dtype=torch.float32).unsqueeze(-1)
                denom = m.sum(dim=1).clamp(min=1.0)
                h_q = (h.detach().float() * m).sum(dim=1) / denom
            else:
                h_q = h.detach().float().mean(dim=1)

            self._h_q = h_q
            self._completed_chunks = []
            self._cur_chunk_sum = torch.zeros_like(h_q)
            self._cur_chunk_count = 0
            self._active_delta = None
            self._steps_since_update = 0

            if self.inject_on_prefill:
                self._refresh_delta(raw_last)
        else:
            # Autoregressive decode step (`L == 1`): buffer pre-injection layer-17 hidden state
            assert self._cur_chunk_sum is not None
            self._cur_chunk_sum = self._cur_chunk_sum + raw_last
            self._cur_chunk_count += 1
            if self._cur_chunk_count >= self.chunk_tokens:
                chunk_mean = self._cur_chunk_sum / float(self._cur_chunk_count)
                self._completed_chunks.append(chunk_mean)
                max_keep = max(1, int(self.world_model.cfg.max_steps) - 1)
                if len(self._completed_chunks) > max_keep:
                    self._completed_chunks = self._completed_chunks[-max_keep:]
                self._cur_chunk_sum = torch.zeros_like(self._cur_chunk_sum)
                self._cur_chunk_count = 0
                self._refresh_delta(raw_last)

        if self._active_delta is None:
            return None

        decay = self.decay_gamma ** self._steps_since_update
        eff_alpha = self.alpha * decay
        self._steps_since_update += 1
        if eff_alpha == 0.0:
            return None

        h_mod = h.clone()
        delta_cast = (eff_alpha * self._active_delta).to(device=h.device, dtype=h.dtype)
        h_mod[:, -1, :] = h_mod[:, -1, :] + delta_cast
        self.n_injections += 1

        if is_tuple:
            return (h_mod,) + output[1:]
        return h_mod
