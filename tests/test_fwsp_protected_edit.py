"""CPU-only verification suite for FWSP Protected FisherGate & OrthGate (`fwsp_protected_edit.py`, 0 GPU)."""
from __future__ import annotations

import os
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import safetensors.torch as st
import torch

from fwsp_protected_edit import (
    audit_and_project_lora,
    extract_protected_subspace,
    fit_protected_fishergate,
    roc_auc_numpy,
)


def test_woodbury_and_exact_orthogonality() -> None:
    rng = np.random.default_rng(42)
    d = 256
    # Construct a protected normal-reasoning subspace U_true (rank 12)
    U_true, _ = np.linalg.qr(rng.normal(size=(d, 12)))
    H_prot = rng.normal(size=(200, 12)) @ U_true.T + 0.02 * rng.normal(size=(200, d))
    U_p, cap = extract_protected_subspace(H_prot, rank_k=12)
    assert U_p.shape == (d, 12) and cap > 0.95, cap

    # Construct target signal with BOTH an entangled component in U_true AND an orthogonal signal
    v_orth = rng.normal(size=(d,))
    v_orth -= U_true @ (U_true.T @ v_orth)
    v_orth /= np.linalg.norm(v_orth)
    v_ent = U_true[:, 0]

    H_pos = rng.normal(scale=0.5, size=(60, d)) + 2.0 * v_orth + 3.0 * v_ent
    H_neg = rng.normal(scale=0.5, size=(60, d)) - 2.0 * v_orth - 3.0 * v_ent

    fit_unprot = fit_protected_fishergate(H_pos, H_neg, U_protect=None, mode="fisher")
    fit_prot = fit_protected_fishergate(H_pos, H_neg, U_protect=U_p, mode="protected_fisher")

    # Protected FisherGate MUST have near-zero projection onto U_p while keeping high AUROC!
    assert fit_prot["orth_err"] < 1e-10, fit_prot["orth_err"]
    leak_unprot = float(np.sqrt(np.mean((H_prot @ fit_unprot["v"]) ** 2)))
    leak_prot = float(np.sqrt(np.mean((H_prot @ fit_prot["v"]) ** 2)))
    assert leak_prot < leak_unprot * 0.15, (leak_prot, leak_unprot)

    H_te = np.vstack([H_pos, H_neg])
    y_te = np.concatenate([np.ones(len(H_pos), dtype=np.int64), np.zeros(len(H_neg), dtype=np.int64)])
    auc_prot = roc_auc_numpy(y_te, H_te @ fit_prot["v"] + fit_prot["bias"])
    assert auc_prot > 0.98, auc_prot
    print(f"[PASS] test_woodbury_and_exact_orthogonality (orth_err={fit_prot['orth_err']:.1e}, leak={leak_unprot:.3f}->{leak_prot:.4f}, auc={auc_prot:.4f})")


def test_lora_orthgate_projection_roundtrip() -> None:
    d_lm, r = 64, 8
    rng = np.random.default_rng(7)
    U_p, _ = np.linalg.qr(rng.normal(size=(d_lm, 10)))

    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src_adp")
        dst = os.path.join(td, "dst_adp")
        os.makedirs(src, exist_ok=True)
        with open(os.path.join(src, "adapter_config.json"), "w", encoding="utf-8") as f:
            f.write('{"r": 8, "lora_alpha": 16}')
        tensors = {
            "base_model.model.model.layers.30.self_attn.o_proj.lora_A.weight": torch.randn(r, d_lm, dtype=torch.bfloat16),
            "base_model.model.model.layers.30.self_attn.o_proj.lora_B.weight": torch.randn(d_lm, r, dtype=torch.bfloat16),
            "base_model.model.model.layers.30.mlp.down_proj.lora_B.weight": torch.randn(d_lm, r, dtype=torch.bfloat16),
            "base_model.model.model.layers.10.self_attn.o_proj.lora_B.weight": torch.randn(d_lm, r, dtype=torch.bfloat16),
        }
        st.save_file(tensors, os.path.join(src, "adapter_model.safetensors"))

        rep = audit_and_project_lora(
            src, U_p, layers=(30,), modules=("o_proj", "down_proj"), strength=1.0, out_dir=dst
        )
        assert rep["n_edited_matrices"] == 2, rep
        assert rep["max_post_orth_rel_err"] < 1e-2, rep  # bf16 quantization tolerance

        out_w = st.load_file(os.path.join(dst, "adapter_model.safetensors"), device="cpu")
        assert set(out_w.keys()) == set(tensors.keys())
        # Layer 10 MUST be untouched!
        assert torch.equal(
            out_w["base_model.model.model.layers.10.self_attn.o_proj.lora_B.weight"],
            tensors["base_model.model.model.layers.10.self_attn.o_proj.lora_B.weight"],
        )
        assert os.path.exists(os.path.join(dst, "adapter_config.json"))
    print(f"[PASS] test_lora_orthgate_projection_roundtrip (edited={rep['n_edited_matrices']}, post_orth={rep['max_post_orth_rel_err']:.2e})")


if __name__ == "__main__":
    test_woodbury_and_exact_orthogonality()
    test_lora_orthgate_projection_roundtrip()
    print("\nALL FWSP PROTECTED FISHERGATE & ORTHGATE CPU TESTS PASSED!")
