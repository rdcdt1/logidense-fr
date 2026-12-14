"""0-GPU CPU unit & integration tests for `eval_llm_jepa_llm_toy.py` (Track A)."""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_llm_jepa_llm_toy import (
    TranspositionResidualGate,
    fit_procrustes_bridge,
    forward_llm_with_mid_hook,
    get_mid_layer_idx,
    make_step_sep_injection_hook,
    train_transposition_gate,
)
from eval_step_jepa_bench import VOCAB_SIZE, sample_multihop_batch
from eval_step_jepa_v2_copilot import StepJEPAV2Model
from step_jepa import CausalTransformerBackbone, StepJEPAConfig


def test_orthogonal_procrustes_exactness() -> None:
    """Verify Orthogonal Procrustes (R^T R = I, exact recovery on synthetic rotated+scaled point clouds
    up to 1e-5, exact isometric roundtrip inverse, and zero NaN).
    """
    torch.manual_seed(1234)
    N_train, N_test, D = 512, 128, 32

    for case_idx, flip_sign in enumerate((False, True)):
        # Construct exact orthogonal matrix Q in O(D) via QR decomposition
        A = torch.randn((D, D), dtype=torch.float64)
        Q, _ = torch.linalg.qr(A)
        if flip_sign:
            Q[:, 0] = -Q[:, 0]

        s_true = 2.35 if not flip_sign else 0.42
        mu_h_true = torch.randn((D,), dtype=torch.float64) * 1.5
        mu_z_true = torch.randn((D,), dtype=torch.float64) * 2.0

        H_tr = torch.randn((N_train, D), dtype=torch.float64) + mu_h_true
        Z_tr = s_true * ((H_tr - mu_h_true) @ Q) + mu_z_true

        H_te = torch.randn((N_test, D), dtype=torch.float64) + mu_h_true
        Z_te = s_true * ((H_te - mu_h_true) @ Q) + mu_z_true

        # Test both float32 (model default) and float64
        for dtype, tol in ((torch.float64, 1e-10), (torch.float32, 1e-5)):
            bridge = fit_procrustes_bridge(H_tr.to(dtype), Z_tr.to(dtype))
            assert torch.isfinite(bridge.R).all() and not torch.isnan(bridge.R).any()
            assert torch.isfinite(bridge.mu_h).all() and torch.isfinite(bridge.mu_z).all()
            assert bridge.orthogonality_err < 1e-10, f"Case {case_idx}: ortho err {bridge.orthogonality_err}"

            eye = torch.eye(D, dtype=dtype)
            rtr_err = float((bridge.R.T @ bridge.R - eye).abs().max().item())
            rrt_err = float((bridge.R @ bridge.R.T - eye).abs().max().item())
            assert rtr_err < tol, f"R^T R != I ({dtype}): {rtr_err}"
            assert rrt_err < tol, f"R R^T != I ({dtype}): {rrt_err}"

            rot_err = float((bridge.R - Q.to(dtype)).abs().max().item())
            scale_err = abs(bridge.scale_s - s_true)
            assert rot_err < tol, f"Rotation recovery error ({dtype}): {rot_err}"
            assert scale_err < tol, f"Scale recovery error ({dtype}): {scale_err}"

            Z_pred = bridge.forward(H_te.to(dtype))
            H_rec = bridge.inverse(Z_pred)
            fwd_err = float((Z_pred - Z_te.to(dtype)).abs().max().item())
            rt_err = float((H_rec - H_te.to(dtype)).abs().max().item())
            assert torch.isfinite(Z_pred).all() and torch.isfinite(H_rec).all()
            assert fwd_err < tol, f"Forward recovery error ({dtype}): {fwd_err}"
            assert rt_err < tol, f"Roundtrip recovery error ({dtype}): {rt_err}"


def test_alpha_zero_hook_bit_exact_parity_and_frozen_gate() -> None:
    """Verify alpha=0 hook has bit-exact parity (max_abs_diff == 0.0) with unhooked LLM,
    active alpha>0 produces finite perturbation, and Arm 5 gate (<1K params) keeps LLM & JEPA frozen.
    """
    torch.manual_seed(42)
    rng = random.Random(42)
    device = torch.device("cpu")

    cfg = StepJEPAConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        block_size=1,
        sigreg_slices=32,
    )
    llm = CausalTransformerBackbone(cfg).to(device).eval()
    torch.manual_seed(999)
    jepa = StepJEPAV2Model(cfg).to(device).eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    for p in jepa.parameters():
        p.requires_grad_(False)

    mid_layer = get_mid_layer_idx(llm)
    batch = sample_multihop_batch(rng, batch_size=4, depth=3, device=device, mod_p=5)
    cot_ids = batch["cot_ids"]
    q_ids = batch["q_ids"]

    # Fit a valid Procrustes bridge on dummy random pairs of matching dim
    H_dummy = torch.randn((128, cfg.hidden_size), device=device)
    Z_dummy = torch.randn((128, cfg.hidden_size), device=device)
    bridge = fit_procrustes_bridge(H_dummy, Z_dummy).to(device)

    with torch.no_grad():
        logits_ref = llm.forward_tokens(cot_ids)

        for mode in ("baseline", "zero_grad", "random_delta"):
            hook_zero = make_step_sep_injection_hook(
                input_ids=cot_ids,
                q_ids=q_ids,
                jepa=jepa,
                bridge=bridge,
                mode=mode,
                alpha=0.0,
                k_steps=1,
            )
            logits_hooked = forward_llm_with_mid_hook(llm, cot_ids, mid_layer, hook_fn=hook_zero)
            max_abs_diff = float((logits_hooked - logits_ref).abs().max().item())
            assert max_abs_diff == 0.0, f"alpha=0 parity broken for mode={mode}: max_abs_diff={max_abs_diff}"

        # Identity roundtrip control must stay near-zero error
        hook_id = make_step_sep_injection_hook(
            input_ids=cot_ids,
            q_ids=q_ids,
            jepa=None,
            bridge=bridge,
            mode="identity",
        )
        logits_id = forward_llm_with_mid_hook(llm, cot_ids, mid_layer, hook_fn=hook_id)
        id_diff = float((logits_id - logits_ref).abs().max().item())
        assert torch.isfinite(logits_id).all() and id_diff < 1e-4, f"Identity control drift too high: {id_diff}"

        # Active zero-grad injection (K=1 and K=2) must be finite and non-trivial
        for k_steps in (1, 2):
            hook_act = make_step_sep_injection_hook(
                input_ids=cot_ids,
                q_ids=q_ids,
                jepa=jepa,
                bridge=bridge,
                mode="zero_grad",
                alpha=0.15,
                k_steps=k_steps,
            )
            logits_act = forward_llm_with_mid_hook(llm, cot_ids, mid_layer, hook_fn=hook_act)
            assert torch.isfinite(logits_act).all()
            assert float((logits_act - logits_ref).abs().max().item()) > 1e-5

    # Verify tiny gate (<1K params) trains cleanly while keeping LLM & JEPA 100% frozen
    gate_256 = TranspositionResidualGate(256)
    assert sum(p.numel() for p in gate_256.parameters()) < 1000
    gate, info = train_transposition_gate(
        llm,
        jepa,
        bridge,
        mid_layer=mid_layer,
        train_depths=(2, 3),
        train_steps=4,
        batch_size=4,
        lr=3e-3,
        seed=77,
        mod_p=5,
        device=device,
    )
    assert info["params"] < 1000
    assert info["llm_frozen_verified"] is True
    assert info["jepa_frozen_verified"] is True
    assert all(torch.isfinite(p).all() for p in gate.parameters())


def test_tiny_smoke_end_to_end_cli() -> None:
    """Verify end-to-end `--tiny-smoke` CPU run exits 0 and writes valid JSON with
    Procrustes vs Ridge vs MLP table and all 5 arms.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = os.path.join(tmpdir, "llm_jepa_llm_toy_smoke.json")
        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_llm_jepa_llm_toy.py"),
            "--tiny-smoke",
            "--mod-p",
            "5",
            "--device",
            "cpu",
            "--out",
            out_json,
        ]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert os.path.exists(out_json), f"Output JSON missing at {out_json}"

        with open(out_json, encoding="utf-8") as f:
            data = json.load(f)

        assert data["tiny_smoke"] is True
        assert data["mod_p"] == 5
        assert data["models"]["llm_frozen"]["seed"] != data["models"]["jepa_v2_frozen"]["seed"]

        # Verify Procrustes vs Ridge vs MLP bridge comparison table
        bc = data["bridge_comparison"]
        for bname in ("procrustes", "ridge", "mlp"):
            assert bname in bc, f"Missing bridge {bname}"
            for split in ("id", "ood"):
                m = bc[bname][split]
                for field in (
                    "fwd_cosine",
                    "fwd_rel_l2",
                    "roundtrip_cosine",
                    "roundtrip_rel_l2",
                    "roundtrip_next_token_kl",
                    "roundtrip_top1_agreement",
                ):
                    assert field in m, f"Missing {bname}.{split}.{field}"
                    assert torch.isfinite(torch.tensor(m[field])), f"Non-finite {bname}.{split}.{field}"

        # Procrustes must preserve exact isometric roundtrip geometry
        assert bc["procrustes"]["orthogonality_err"] < 1e-10
        assert bc["procrustes"]["id"]["roundtrip_cosine"] > 0.9999
        assert bc["procrustes"]["id"]["roundtrip_rel_l2"] < 1e-4
        assert bc["procrustes"]["id"]["roundtrip_next_token_kl"] < 1e-4
        assert bc["procrustes"]["ood"]["roundtrip_cosine"] > 0.9999
        assert bc["procrustes"]["ood"]["roundtrip_next_token_kl"] < 1e-4

        # Verify all 5 arms
        expected_arms = [
            "frozen_cot_baseline",
            "procrustes_identity_control",
            "random_delta_control",
            "llm_jepa_llm_zero_grad",
            "llm_jepa_llm_gated",
        ]
        assert data["completed_arms"] == expected_arms, f"Bad completed_arms: {data['completed_arms']}"
        for arm in expected_arms:
            assert arm in data["arms"], f"Missing arm {arm}"
            s = data["arms"][arm]["summary"]
            assert 0.0 <= s["id_mean_acc"] <= 1.0
            assert 0.0 <= s["ood_mean_acc"] <= 1.0
            assert "ood_delta_logp_next_step" in s
            assert "ood_delta_logp_answer" in s

        # Arm 4 must include both K=1 and K=2 lookahead reports
        assert "k1" in data["arms"]["llm_jepa_llm_zero_grad"]
        assert "k2" in data["arms"]["llm_jepa_llm_zero_grad"]

        # Arm 2 identity control must match Arm 1 baseline identically
        assert data["deltas"]["identity_minus_baseline_id_acc"] == 0.0
        assert data["deltas"]["identity_minus_baseline_ood_acc"] == 0.0

        # Arm 5 tiny gate verification
        assert data["gate_train"]["params"] < 1000
        assert data["gate_train"]["llm_frozen_verified"] is True
        assert data["gate_train"]["jepa_frozen_verified"] is True


def main() -> None:
    tests = [
        ("test_orthogonal_procrustes_exactness", test_orthogonal_procrustes_exactness),
        ("test_alpha_zero_hook_bit_exact_parity_and_frozen_gate", test_alpha_zero_hook_bit_exact_parity_and_frozen_gate),
        ("test_tiny_smoke_end_to_end_cli", test_tiny_smoke_end_to_end_cli),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
