"""Forward Weight-Space Programming (FWSP) CPU Prototype: Protected FisherGate & OrthGate (`fwsp_protected_edit.py`).

Implements deterministic, closed-form, forward-only weight-space operators inspired by
FWSP (`arXiv:2611.34612`, "Do We Really Need an LLM for Weight-Space Programming?"):

  1. **Protected FisherGate (`fit_protected_fishergate`):**
     Computes a closed-form, covariance-whitened linear readout direction `v_fg in R^d`
     separating verified-correct/concluding states (`H_pos`) from error/unfinished states (`H_neg`),
     constrained strictly to the orthogonal complement `P_perp = I - U_p U_p^T` of the top-`k`
     normal-reasoning subspace `U_p` (`H_protect`):
         v_fg = P_perp (P_perp Sigma_W P_perp + lambda * I)^{-1} P_perp (mu_pos - mu_neg)
     - Runs in milliseconds on CPU (`0` GPU, `0` backprop).
     - Compiles into a rank-1 `lm_head` readout row patch (`w_target += alpha * v_fg`) or
       10 KB zero-overhead scalar gate (`v_fg^T h`), with exact orthogonality `||U_p^T v_fg||_2 < 1e-10`.

  2. **Causal Layer Localization & Capability-Boundary Sweep (`run_fwsp_cpu_benchmark`):**
     Evaluates `Protected FisherGate` across:
       - All 4 cached `Qwen3-4B` tap layers `[17, 23, 29, 35]` (`d = 2560`)
       - Protected subspace ranks `k in [0, 16, 32, 64, 128, 256]` (directly measuring
         the FWSP *subspace entanglement* trade-off between normal-reasoning perturbation
         and held-out verification/halting AUROC!)
       - Both 5-fold task-grouped CV on `train_features_v4_super.pt` (`792` real `Qwen3-4B` rollouts)
         AND zero-shot transfer to strictly held-out `val_features.pt` (`160` rollouts).

  3. **OrthGate LoRA Subspace Audit & Protected Projection (`audit_and_project_lora`):**
     Measures how much of `Super-V4`'s residual-writing LoRA (`o_proj`, `down_proj` `B` matrices)
     collides with `Qwen3-4B`'s normal-reasoning subspace `U_p`, and optionally exports a clean
     PEFT-compatible protected adapter (`B_proj = (I - strength * U_p U_p^T) B`) in milliseconds on CPU.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) — zero GPU collision with active training!
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from typing import Any

import numpy as np
import safetensors.torch as st
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def roc_auc_numpy(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (handles ties cleanly, zero sklearn dependency)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Assign average ranks for tied scores
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def extract_protected_subspace(H_protect: np.ndarray, rank_k: int) -> tuple[np.ndarray, float]:
    """Compute top-`rank_k` orthonormal principal subspace `U_p in R^{d x k}` of `H_protect` (uncentered energy)."""
    d = int(H_protect.shape[1])
    if rank_k <= 0 or H_protect.shape[0] == 0:
        return np.zeros((d, 0), dtype=np.float64), 0.0
    X = np.asarray(H_protect, dtype=np.float64)
    # Use thin SVD on X (or Gram if N < d, or covariance if N >= d) for millisecond CPU speed!
    n = int(X.shape[0])
    k = min(int(rank_k), n, d)
    if n <= d:
        _, svals, vt = np.linalg.svd(X, full_matrices=False)
        e_all = float(np.sum(svals ** 2)) + 1e-12
        U_p = vt[:k].T.copy()
        captured = float(np.sum(svals[:k] ** 2)) / e_all
    else:
        cov = (X.T @ X) / float(n)
        evals, evecs = np.linalg.eigh(cov)
        idx = np.argsort(evals)[::-1]
        evals = np.maximum(evals[idx], 0.0)
        evecs = evecs[:, idx]
        U_p = evecs[:, :k].copy()
        captured = float(np.sum(evals[:k])) / (float(np.sum(evals)) + 1e-12)
    return U_p, captured


def fit_protected_fishergate(
    H_pos: np.ndarray,
    H_neg: np.ndarray,
    U_protect: np.ndarray | None = None,
    *,
    ridge_lambda: float = 0.15,
    mode: str = "protected_fisher",
) -> dict[str, Any]:
    """Closed-form FWSP Protected FisherGate / Mean-Diff / Unprotected Fisher solver (pure CPU).

    Uses Woodbury/dual identity when `N_total < d` or exact Cholesky solve in `R^d` for
    millisecond latency on `d = 2560`.

    Modes:
      - `"mean_diff"`: simple `mu_pos - mu_neg` (baseline, unprotected)
      - `"fisher"`: covariance-whitened `(Sigma_W + lam*I)^{-1} (mu_pos - mu_neg)` (unprotected)
      - `"protected_fisher"`: covariance-whitened strictly inside `P_perp = I - U_p U_p^T`,
        guaranteeing `||U_p^T v||_2 < 1e-10` while maximizing target Fisher SNR!
    """
    t0 = time.perf_counter()
    Xp = np.asarray(H_pos, dtype=np.float64)
    Xn = np.asarray(H_neg, dtype=np.float64)
    d = int(Xp.shape[1])

    mu_p = Xp.mean(axis=0)
    mu_n = Xn.mean(axis=0)
    delta_mu = mu_p - mu_n

    if U_protect is None or U_protect.shape[1] == 0:
        U_p = np.zeros((d, 0), dtype=np.float64)
    else:
        U_p = np.asarray(U_protect, dtype=np.float64)

    def _proj_perp(vec_or_mat: np.ndarray) -> np.ndarray:
        if U_p.shape[1] == 0:
            return vec_or_mat
        if vec_or_mat.ndim == 1:
            return vec_or_mat - U_p @ (U_p.T @ vec_or_mat)
        return vec_or_mat - (vec_or_mat @ U_p) @ U_p.T

    if mode == "mean_diff":
        v = delta_mu.copy()
    else:
        # Center within-class matrices
        Cp = Xp - mu_p
        Cn = Xn - mu_n
        if mode == "protected_fisher" and U_p.shape[1] > 0:
            Cp = _proj_perp(Cp)
            Cn = _proj_perp(Cn)
            rhs = _proj_perp(delta_mu)
        else:
            rhs = delta_mu

        # Build scaled low-rank factor Z (N x d) so Sigma_W = Z^T Z
        scale_p = 1.0 / np.sqrt(max(1, 2 * len(Xp)))
        scale_n = 1.0 / np.sqrt(max(1, 2 * len(Xn)))
        Z = np.vstack([Cp * scale_p, Cn * scale_n])  # shape (N, d)
        # Scale ridge relative to mean diagonal variance for scale invariance across layers
        mean_var = float(np.sum(Z ** 2)) / float(d)
        lam = max(1e-6, float(ridge_lambda) * max(mean_var, 1e-6))

        # Woodbury identity: (Z^T Z + lam I)^{-1} r = (1/lam) (r - Z^T (lam I_N + Z Z^T)^{-1} Z r)
        # When N < d (e.g. N=630, d=2560), solves a tiny N x N system in ~3-8 ms on CPU!
        n_rows = int(Z.shape[0])
        if n_rows < d:
            Zr = Z @ rhs
            G = Z @ Z.T
            G[np.diag_indices(n_rows)] += lam
            alpha = np.linalg.solve(G, Zr)
            v = (rhs - Z.T @ alpha) / lam
        else:
            S = Z.T @ Z
            S[np.diag_indices(d)] += lam
            v = np.linalg.solve(S, rhs)

        if mode == "protected_fisher" and U_p.shape[1] > 0:
            # Explicit re-orthogonalization to eliminate floating-point drift (<1e-12)
            v = _proj_perp(v)

    v_norm = float(np.linalg.norm(v))
    if v_norm > 1e-12:
        v = v / v_norm

    # Calibrate scalar bias at midpoint of projected class means
    m_p = float(mu_p @ v)
    m_n = float(mu_n @ v)
    bias = -0.5 * (m_p + m_n)
    if m_p < m_n:
        v = -v
        bias = -bias

    orth_err = float(np.linalg.norm(U_p.T @ v)) if U_p.shape[1] > 0 else 0.0
    solve_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "v": v,
        "bias": float(bias),
        "solve_ms": round(solve_ms, 2),
        "orth_err": orth_err,
        "mode": mode,
        "protect_rank": int(U_p.shape[1]),
    }


def load_cached_qwen3_states(
    pt_path: str,
    layer_slot: int = 3,
) -> dict[str, Any]:
    """Load real cached `Qwen3-4B` hidden states (`step_h[:, layer_slot, :]`) from `stopper_lab` .pt cache."""
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    records = obj["records"]
    tap_layers = obj.get("tap_layers", [17, 23, 29, 35])

    final_h: list[np.ndarray] = []
    labels: list[int] = []
    task_ids: list[str] = []
    families: list[str] = []
    protect_h: list[np.ndarray] = []

    for r in records:
        sh = r["step_h"]  # (S, 4, 2560)
        sv = r.get("step_valid")
        if sh.ndim != 3 or sh.shape[0] < 1:
            continue
        h_last = sh[-1, layer_slot, :].float().numpy()
        final_h.append(h_last)
        labels.append(int(r.get("ans_correct", 0)))
        task_ids.append(str(r.get("task_id", "")))
        families.append(str(r.get("family", "")))

        # Collect normal intermediate valid reasoning steps (strictly BEFORE final halt step!)
        if sh.shape[0] >= 2:
            for si in range(int(sh.shape[0]) - 1):
                if sv is None or int(sv[si]) == 1:
                    protect_h.append(sh[si, layer_slot, :].float().numpy())

    # Also add cached prompt states (`prompt_h_bank`, layer-35 prompt encoding) when layer_slot == 3
    pbank = obj.get("prompt_h_bank", {})
    if layer_slot == 3 and isinstance(pbank, dict):
        for tid, pt in pbank.items():
            if isinstance(pt, torch.Tensor) and pt.ndim == 2 and pt.shape[1] == int(obj.get("d_lm", 2560)):
                protect_h.append(pt.float().mean(dim=0).numpy())

    return {
        "H_final": np.stack(final_h, axis=0),
        "y": np.asarray(labels, dtype=np.int64),
        "task_ids": task_ids,
        "families": families,
        "H_protect": np.stack(protect_h, axis=0) if protect_h else np.zeros((0, final_h[0].shape[0]), dtype=np.float32),
        "layer_id": int(tap_layers[layer_slot]) if layer_slot < len(tap_layers) else layer_slot,
        "tap_layers": list(tap_layers),
        "n_records": len(final_h),
    }


def evaluate_task_grouped_cv(
    data: dict[str, Any],
    *,
    mode: str = "protected_fisher",
    protect_rank: int = 64,
    ridge_lambda: float = 0.15,
    n_folds: int = 5,
    val_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly task-grouped K-fold CV (zero task leakage!) + optional zero-shot transfer to `val_data`."""
    H = data["H_final"]
    y = data["y"]
    tids = data["task_ids"]
    H_prot = data["H_protect"]

    uniq_tasks = sorted(set(tids))
    task_to_fold = {tid: (i % n_folds) for i, tid in enumerate(uniq_tasks)}
    fold_arr = np.asarray([task_to_fold[t] for t in tids], dtype=np.int64)

    # Extract protected subspace once on normal reasoning states
    t_svd = time.perf_counter()
    U_p, cap_var = extract_protected_subspace(H_prot, protect_rank)
    svd_ms = (time.perf_counter() - t_svd) * 1000.0

    oof_scores = np.zeros(len(y), dtype=np.float64)
    solve_times: list[float] = []
    orth_errs: list[float] = []

    for f in range(n_folds):
        tr = fold_arr != f
        te = fold_arr == f
        H_pos = H[tr & (y == 1)]
        H_neg = H[tr & (y == 0)]
        fit = fit_protected_fishergate(
            H_pos, H_neg, U_protect=(U_p if mode == "protected_fisher" else None),
            ridge_lambda=ridge_lambda, mode=mode,
        )
        oof_scores[te] = H[te].astype(np.float64) @ fit["v"] + fit["bias"]
        solve_times.append(fit["solve_ms"])
        orth_errs.append(fit["orth_err"])

    cv_auc = roc_auc_numpy(y, oof_scores)

    # Fit full model on all train tasks to measure perturbation + zero-shot transfer to val_data
    full_fit = fit_protected_fishergate(
        H[y == 1], H[y == 0], U_protect=(U_p if mode == "protected_fisher" else None),
        ridge_lambda=ridge_lambda, mode=mode,
    )
    v = full_fit["v"]

    # Measure perturbation on normal reasoning states vs signal gap on target states
    prot_proj = H_prot.astype(np.float64) @ v if len(H_prot) else np.zeros(1)
    prot_rms = float(np.sqrt(np.mean(prot_proj ** 2)))
    top_subspace_leak = float(np.linalg.norm(U_p.T @ v)) if U_p.shape[1] > 0 else 0.0
    pos_scores = H[y == 1].astype(np.float64) @ v
    neg_scores = H[y == 0].astype(np.float64) @ v
    signal_gap = float(pos_scores.mean() - neg_scores.mean())
    snr = signal_gap / max(prot_rms, 1e-9)

    val_auc: float | None = None
    val_prot_rms: float | None = None
    if val_data is not None:
        v_scores = val_data["H_final"].astype(np.float64) @ v + full_fit["bias"]
        val_auc = roc_auc_numpy(val_data["y"], v_scores)
        if len(val_data["H_protect"]) > 0:
            vp = val_data["H_protect"].astype(np.float64) @ v
            val_prot_rms = float(np.sqrt(np.mean(vp ** 2)))

    return {
        "mode": mode,
        "layer_id": data["layer_id"],
        "protect_rank": protect_rank,
        "protect_var_captured": round(cap_var, 4),
        "cv_auroc": round(cv_auc, 4),
        "val_transfer_auroc": round(val_auc, 4) if val_auc is not None else None,
        "signal_gap": round(signal_gap, 4),
        "protect_rms": round(prot_rms, 4),
        "val_protect_rms": round(val_prot_rms, 4) if val_prot_rms is not None else None,
        "signal_to_leak_snr": round(snr, 3),
        "top_subspace_orth_err": top_subspace_leak,
        "mean_solve_ms": round(float(np.mean(solve_times)), 2),
        "svd_ms": round(svd_ms, 2),
        "v": v,
        "bias": full_fit["bias"],
    }


def audit_and_project_lora(
    adapter_dir: str,
    U_protect: np.ndarray,
    *,
    layers: tuple[int, ...] = tuple(range(24, 36)),
    modules: tuple[str, ...] = ("o_proj", "down_proj"),
    strength: float = 1.0,
    out_dir: str | None = None,
) -> dict[str, Any]:
    """Audit `Super-V4` LoRA residual writers' overlap with `U_protect` and optionally write protected PEFT adapter.

    For residual-stream writing LoRA modules (`o_proj`, `down_proj`), `DeltaW = (alpha/r) * B @ A`
    where `B in R^{d_lm x r}`. Projecting `B_proj = (I - strength * U_p U_p^T) B` strictly preserves
    rank-`r` PEFT safetensors format (`0` extra inference cost!) while removing energy in `U_p`.
    """
    t0 = time.perf_counter()
    st_in = os.path.join(adapter_dir, "adapter_model.safetensors")
    weights = st.load_file(st_in, device="cpu")
    U_t = torch.from_numpy(np.asarray(U_protect, dtype=np.float32))  # (d, k)
    d_lm = int(U_t.shape[0])

    per_layer: dict[int, dict[str, float]] = {}
    tot_energy = 0.0
    tot_in_prot = 0.0
    n_edited = 0
    new_weights = dict(weights)

    for key, tensor in weights.items():
        if ".lora_B.weight" not in key:
            continue
        # Parse layer index and module name
        parts = key.split(".")
        try:
            lid_idx = parts.index("layers") + 1
            lid = int(parts[lid_idx])
            mod = parts[lid_idx + 2]
        except Exception:
            continue
        if mod not in modules:
            continue
        if tensor.shape[0] != d_lm:
            continue

        B = tensor.float()  # (d_lm, r)
        proj_comp = U_t @ (U_t.T @ B)  # component inside U_protect
        e_tot = float((B ** 2).sum().item())
        e_prot = float((proj_comp ** 2).sum().item())
        frac = e_prot / max(e_tot, 1e-12)

        per_layer.setdefault(lid, {"energy_tot": 0.0, "energy_prot": 0.0})
        per_layer[lid]["energy_tot"] += e_tot
        per_layer[lid]["energy_prot"] += e_prot

        if lid in layers:
            tot_energy += e_tot
            tot_in_prot += e_prot
            B_new = B - float(strength) * proj_comp
            new_weights[key] = B_new.to(dtype=tensor.dtype).contiguous()
            n_edited += 1

    # Verify exact post-edit orthogonality when strength == 1.0
    max_post_orth = 0.0
    if strength >= 0.999:
        for key in new_weights:
            if ".lora_B.weight" not in key:
                continue
            parts = key.split(".")
            try:
                lid = int(parts[parts.index("layers") + 1])
                mod = parts[parts.index("layers") + 3]
            except Exception:
                continue
            if lid in layers and mod in modules and new_weights[key].shape[0] == d_lm:
                Bn = new_weights[key].float()
                res = float(torch.linalg.norm(U_t.T @ Bn).item()) / max(float(torch.linalg.norm(Bn).item()), 1e-12)
                max_post_orth = max(max_post_orth, res)

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        for fn in os.listdir(adapter_dir):
            src = os.path.join(adapter_dir, fn)
            dst = os.path.join(out_dir, fn)
            if fn == "adapter_model.safetensors":
                continue
            if os.path.isfile(src):
                shutil.copy2(src, dst)
        st.save_file(new_weights, os.path.join(out_dir, "adapter_model.safetensors"))

    layer_summary = {
        str(lid): round(v["energy_prot"] / max(v["energy_tot"], 1e-12), 4)
        for lid, v in sorted(per_layer.items())
    }
    return {
        "n_edited_matrices": n_edited,
        "protect_rank": int(U_t.shape[1]),
        "strength": float(strength),
        "target_layers": [min(layers), max(layers)] if layers else [],
        "collision_energy_frac": round(tot_in_prot / max(tot_energy, 1e-12), 4),
        "retained_energy_frac": round(1.0 - (tot_in_prot / max(tot_energy, 1e-12)), 4),
        "max_post_orth_rel_err": round(max_post_orth, 8),
        "per_layer_collision_frac": layer_summary,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "out_dir": out_dir,
    }


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ap = argparse.ArgumentParser(description="FWSP Protected FisherGate & OrthGate CPU Benchmark")
    ap.add_argument("--train-pt", default=os.path.join(ROOT, "stopper_lab", "outputs", "v4_super", "train_features_v4_super.pt"))
    ap.add_argument("--val-pt", default=os.path.join(ROOT, "stopper_lab", "outputs", "features", "val_features.pt"))
    ap.add_argument("--superv4-adapter", default=os.path.join(ROOT, "adapters", "native_mg_halt_v4_super", "final"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "fwsp_cpu_audit"))
    ap.add_argument("--export-protected-adapter", default=None, help="Optional dir to save OrthGate-projected Super-V4 adapter")
    ap.add_argument("--protect-rank", type=int, default=64)
    ap.add_argument("--ridge", type=float, default=0.15)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print("[FWSP-CPU] Loading real cached Qwen3-4B hidden states (0 GPU)...", flush=True)

    # 1. Layer-by-layer causal localization across [17, 23, 29, 35]
    layer_rows: list[dict[str, Any]] = []
    for slot in range(4):
        tr_s = load_cached_qwen3_states(args.train_pt, layer_slot=slot)
        va_s = load_cached_qwen3_states(args.val_pt, layer_slot=slot)
        res_md = evaluate_task_grouped_cv(tr_s, mode="mean_diff", protect_rank=0, val_data=va_s)
        res_fi = evaluate_task_grouped_cv(tr_s, mode="fisher", protect_rank=0, ridge_lambda=args.ridge, val_data=va_s)
        res_pf = evaluate_task_grouped_cv(tr_s, mode="protected_fisher", protect_rank=args.protect_rank, ridge_lambda=args.ridge, val_data=va_s)
        for r in (res_md, res_fi, res_pf):
            r_clean = {k: v for k, v in r.items() if k != "v"}
            layer_rows.append(r_clean)
        print(
            f"  Layer {tr_s['layer_id']:2d}: MeanDiff CV={res_md['cv_auroc']:.4f} (val={res_md['val_transfer_auroc']:.4f}) | "
            f"Fisher CV={res_fi['cv_auroc']:.4f} (val={res_fi['val_transfer_auroc']:.4f}, {res_fi['mean_solve_ms']:.1f}ms) | "
            f"ProtFisher(k={args.protect_rank}) CV={res_pf['cv_auroc']:.4f} (val={res_pf['val_transfer_auroc']:.4f}, "
            f"leak_rms={res_pf['protect_rms']:.3f} vs {res_fi['protect_rms']:.3f}, orth={res_pf['top_subspace_orth_err']:.1e})",
            flush=True,
        )

    # 2. Capability-boundary sweep on Layer 35 (final readout layer): k = 0, 16, 32, 64, 128, 256, 512
    tr_35 = load_cached_qwen3_states(args.train_pt, layer_slot=3)
    va_35 = load_cached_qwen3_states(args.val_pt, layer_slot=3)
    sweep_rows: list[dict[str, Any]] = []
    best_fg: dict[str, Any] | None = None
    print("\n[FWSP-CPU] Layer-35 Subspace-Entanglement Capability Boundary Sweep:", flush=True)
    for k in (0, 16, 32, 64, 128, 256, 512):
        mode_k = "fisher" if k == 0 else "protected_fisher"
        res_k = evaluate_task_grouped_cv(tr_35, mode=mode_k, protect_rank=k, ridge_lambda=args.ridge, val_data=va_35)
        if k == args.protect_rank:
            best_fg = res_k
        r_clean = {kk: vv for kk, vv in res_k.items() if kk != "v"}
        sweep_rows.append(r_clean)
        print(
            f"  k={k:3d} (var={res_k['protect_var_captured']*100:5.1f}%): CV_AUROC={res_k['cv_auroc']:.4f} | "
            f"Val_AUROC={res_k['val_transfer_auroc']:.4f} | Prot_RMS={res_k['protect_rms']:.4f} | "
            f"SNR={res_k['signal_to_leak_snr']:.2f} | solve={res_k['mean_solve_ms']:.1f}ms",
            flush=True,
        )

    # Save rank-1 Protected FisherGate readout vector (10 KB safetensors!)
    if best_fg is not None:
        st.save_file(
            {
                "fishergate_v": torch.from_numpy(best_fg["v"].astype(np.float32)),
                "fishergate_bias": torch.tensor([best_fg["bias"]], dtype=torch.float32),
            },
            os.path.join(args.out_dir, f"protected_fishergate_l35_k{args.protect_rank}.safetensors"),
        )

    # 3. Audit & optionally project Super-V4 LoRA weights against Qwen3-4B Layer-35 normal-reasoning subspace
    U_p35, _ = extract_protected_subspace(tr_35["H_protect"], args.protect_rank)
    lora_audit = audit_and_project_lora(
        args.superv4_adapter,
        U_p35,
        layers=tuple(range(24, 36)),
        modules=("o_proj", "down_proj"),
        strength=1.0,
        out_dir=args.export_protected_adapter,
    )
    print(
        f"\n[FWSP-CPU] Super-V4 LoRA Subspace Audit (layers 24..35, k={args.protect_rank}): "
        f"collision_energy={lora_audit['collision_energy_frac']*100:.1f}%, "
        f"retained_orth={lora_audit['retained_energy_frac']*100:.1f}%, "
        f"post_orth_err={lora_audit['max_post_orth_rel_err']:.2e} ({lora_audit['elapsed_ms']:.1f}ms on CPU!)",
        flush=True,
    )

    summary = {
        "train_pt": args.train_pt,
        "val_pt": args.val_pt,
        "n_train_records": tr_35["n_records"],
        "n_train_protect_states": int(tr_35["H_protect"].shape[0]),
        "n_val_records": va_35["n_records"],
        "layer_localization": layer_rows,
        "layer35_boundary_sweep": sweep_rows,
        "superv4_lora_audit": lora_audit,
    }
    out_json = os.path.join(args.out_dir, "fwsp_cpu_benchmark_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[FWSP-CPU] Saved summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
