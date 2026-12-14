"""CPU verification suite for Track B (`procrustes_jepa_bridge.py` & `eval_llm_jepa_llm_math.py`).

Verifies (strictly on CPU with `CUDA_VISIBLE_DEVICES=""`):
  1. `ProcrustesJEPABridge` orthogonality (`R^T R = I`, `U_pca^T U_pca = I`), exact recovery on
     synthetic rotated + scaled Platonic spaces, and bit-exact `0.0` `transpose_delta` when
     `z_target == llm_to_jepa(h_cur)` (plus matched controls `RidgeJEPABridge` and `MLPJEPABridge`).
  2. `evolve_thought_in_jepa` (`jepa_value_planned`) strictly increases `V_head(z*) >= V_head(z_hat)`
     with finite tensors and respects `max_rel_norm` clamping, even inside `torch.no_grad()`.
  3. `LLMJEPALLMHook` `alpha = 0.0` bit-exact `0.0` logit diff vs unhooked model (both single forward
     and autoregressive generation), and non-zero finite shift when `alpha > 0` with chunk refreshes.
  4. End-to-end CPU `--tiny-smoke` run of `eval_llm_jepa_llm_math.py` (`exit 0`, valid JSON containing
     complete Phase 1 geometry/KL/logit-shift + Phase 2 live generation & McNemar results).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from procrustes_jepa_bridge import (
    LLMJEPALLMHook,
    MLPJEPABridge,
    ProcrustesJEPABridge,
    RidgeJEPABridge,
    evolve_thought_in_jepa,
)
from world_model_copilot import LatentWorldModelCopilot, WorldModelCopilotConfig


def test_procrustes_orthogonality_recovery_and_zero_delta() -> None:
    """1. Verify R^T R = I, exact synthetic rotated+scaled recovery, and bit-exact 0.0 identity delta."""
    torch.manual_seed(2026)
    N, H_dim, D_dim = 512, 64, 16
    s_true = 2.75

    # Construct orthonormal Platonic subspace Q_true [H_dim, D_dim] and orthogonal rotation R_true [D_dim, D_dim]
    Q_true, _ = torch.linalg.qr(torch.randn(H_dim, D_dim, dtype=torch.float64))
    R_true, _ = torch.linalg.qr(torch.randn(D_dim, D_dim, dtype=torch.float64))
    mu_h_true = torch.randn(H_dim, dtype=torch.float64) * 0.5
    mu_z_true = torch.randn(D_dim, dtype=torch.float64) * 0.3

    # Generate paired points lying inside the D_dim Platonic subspace with exact rotated + scaled JEPA target
    coords = torch.randn(N, D_dim, dtype=torch.float64)
    H = (mu_h_true + coords @ Q_true.T).float()
    Z = (mu_z_true + s_true * (coords @ R_true)).float()

    H_tr, Z_tr = H[:384], Z[:384]
    H_te, Z_te = H[384:], Z[384:]

    bridge = ProcrustesJEPABridge(llm_dim=H_dim, latent_dim=D_dim)
    fit_info = bridge.fit(H_tr, Z_tr)

    # Orthogonality checks: R^T R = I and U_pca^T U_pca = I
    eye_d = torch.eye(D_dim, dtype=torch.float32)
    r_err = float(torch.linalg.norm(bridge.R.T @ bridge.R - eye_d, ord="fro").item())
    u_err = float(torch.linalg.norm(bridge.U_pca.T @ bridge.U_pca - eye_d, ord="fro").item())
    assert r_err < 1e-5, f"R not orthogonal: fro_err={r_err}"
    assert u_err < 1e-5, f"U_pca not orthonormal: fro_err={u_err}"
    assert abs(float(bridge.scale.item()) - s_true) < 1e-4, f"Scale mismatch: {bridge.scale.item()} vs {s_true}"
    assert fit_info["pca_explained_var_ratio"] > 0.99999, f"Expected full subspace capture, got {fit_info}"

    # Held-out exact recovery checks
    geom = bridge.evaluate_geometry(H_te, Z_te)
    assert geom["fwd_cos"] > 0.99999, f"Forward cosine too low: {geom}"
    assert geom["inv_cos"] > 0.99999, f"Inverse cosine too low: {geom}"
    assert geom["roundtrip_cos"] > 0.99999, f"Roundtrip cosine too low: {geom}"
    assert geom["rel_err"] < 1e-4, f"Roundtrip relative error too high: {geom}"

    # Bit-exact 0.0 transpose_delta when z_target == llm_to_jepa(h_cur) — even with orthogonal complement noise!
    H_full_noise = torch.randn(32, H_dim)
    z_cur = bridge.llm_to_jepa(H_full_noise)
    delta_zero = bridge.transpose_delta(H_full_noise, z_cur)
    max_abs = float(delta_zero.abs().max().item())
    assert max_abs == 0.0, f"Expected bit-exact 0.0 identity transpose_delta, got {max_abs}"

    # Verify residual-preserving roundtrip preserves orthogonal complement h_perp
    h_rt_perp = bridge.roundtrip_preserve_perp(H_full_noise)
    perp_err = float((h_rt_perp - H_full_noise).abs().max().item())
    assert perp_err < 1e-4, f"Residual-preserving roundtrip drifted: {perp_err}"

    # Matched controls: Ridge & MLP
    ridge = RidgeJEPABridge(llm_dim=H_dim, latent_dim=D_dim, lam=1.0)
    ridge.fit(H_tr, Z_tr)
    rg = ridge.evaluate_geometry(H_te, Z_te)
    assert rg["fwd_cos"] > 0.99 and rg["identity_delta_max_abs"] == 0.0, f"Ridge check failed: {rg}"

    mlp = MLPJEPABridge(llm_dim=H_dim, latent_dim=D_dim, hidden_dim=64, epochs=60, batch_size=64, lr=3e-3, seed=2026)
    mlp.fit(H_tr, Z_tr)
    mg = mlp.evaluate_geometry(H_te, Z_te)
    assert mg["fwd_cos"] > 0.90 and mg["identity_delta_max_abs"] == 0.0, f"MLP check failed: {mg}"
    print(
        f"[PASS] test_procrustes_orthogonality_recovery_and_zero_delta | "
        f"R_err={r_err:.2e} scale={bridge.scale.item():.4f} rt_cos={geom['roundtrip_cos']:.6f} id_delta=0.0",
        flush=True,
    )


def test_evolve_thought_in_jepa_value_monotonicity() -> None:
    """2. Verify `jepa_value_planned` strictly increases V_head(z*) >= V_head(z_hat) on CPU with finite tensors."""
    torch.manual_seed(77)
    H_dim, D_dim = 48, 16
    cfg = WorldModelCopilotConfig(
        llm_hidden_size=H_dim,
        latent_dim=D_dim,
        attn_dim=32,
        num_heads=4,
        ffn_dim=64,
        num_layers=2,
        lookahead_k=2,
        max_steps=16,
        dropout=0.0,
    )
    wm = LatentWorldModelCopilot(cfg).eval()
    for p in wm.parameters():
        p.requires_grad_(False)

    # Fit Procrustes bridge on paired (H, encode_steps(H))
    H_fit = torch.randn(256, H_dim)
    with torch.no_grad():
        Z_fit = wm.encode_steps(H_fit)
    bridge = ProcrustesJEPABridge(llm_dim=H_dim, latent_dim=D_dim)
    bridge.fit(H_fit, Z_fit)

    # Test inside torch.no_grad() to mimic inference-time forward hooks!
    B, S = 4, 3
    h_q = torch.randn(B, H_dim)
    h_pref = torch.randn(B, S, H_dim)
    max_rel = 0.15

    with torch.no_grad():
        res_la = evolve_thought_in_jepa(
            h_q, h_pref, wm, bridge, mode="jepa_lookahead", lookahead_k=2, max_rel_norm=max_rel
        )
        res_pl = evolve_thought_in_jepa(
            h_q,
            h_pref,
            wm,
            bridge,
            mode="jepa_value_planned",
            lookahead_k=2,
            n_plan_steps=8,
            plan_lr=0.15,
            lambda_prox=0.5,
            max_rel_norm=max_rel,
        )

    assert torch.isfinite(res_la["delta_h"]).all(), "Lookahead delta_h has non-finite values"
    assert torch.isfinite(res_pl["delta_h"]).all(), "Planned delta_h has non-finite values"
    assert torch.isfinite(res_pl["z_star"]).all(), "Planned z_star has non-finite values"

    # Relative norm clamp check
    assert float(res_la["rel_delta_norm"].max().item()) <= max_rel + 1e-5
    assert float(res_pl["rel_delta_norm"].max().item()) <= max_rel + 1e-5

    # Value monotonicity: V_head(z*) >= V_head(z_hat) for every batch item, and strictly > on mean!
    v_hat = res_pl["v_hat"]
    v_star = res_pl["v_star"]
    v_logit_hat = res_pl["v_logit_hat"]
    v_logit_star = res_pl["v_logit_star"]
    assert bool((v_star >= v_hat - 1e-7).all().item()), f"Value dropped: v_star={v_star} < v_hat={v_hat}"
    assert bool((v_logit_star >= v_logit_hat - 1e-6).all().item()), (
        f"Value logit dropped: {v_logit_star} < {v_logit_hat}"
    )
    mean_gain = float((v_star - v_hat).mean().item())
    assert mean_gain > 0.0, f"Expected strictly positive mean value gain, got {mean_gain}"

    print(
        f"[PASS] test_evolve_thought_in_jepa_value_monotonicity | "
        f"v_hat={v_hat.mean().item():.4f} -> v_star={v_star.mean().item():.4f} "
        f"(+{mean_gain:.4f}, plan_ms={res_pl['plan_ms']:.2f}ms)",
        flush=True,
    )


def test_hook_alpha_zero_bit_exact_and_nonzero_shift() -> None:
    """3. Verify LLMJEPALLMHook alpha=0.0 bit-exact 0.0 diff vs unhooked, and finite shift when alpha>0."""
    torch.manual_seed(123)
    vocab_size, H_dim, D_dim = 256, 32, 16
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=H_dim,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=256,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    wm = LatentWorldModelCopilot(
        WorldModelCopilotConfig(
            llm_hidden_size=H_dim,
            latent_dim=D_dim,
            attn_dim=32,
            num_heads=4,
            ffn_dim=64,
            num_layers=2,
            lookahead_k=2,
            max_steps=16,
            dropout=0.0,
        )
    ).eval()
    H_fit = torch.randn(128, H_dim)
    with torch.no_grad():
        Z_fit = wm.encode_steps(H_fit)
    bridge = ProcrustesJEPABridge(llm_dim=H_dim, latent_dim=D_dim)
    bridge.fit(H_fit, Z_fit)

    inp = torch.randint(3, vocab_size, (2, 12), dtype=torch.long)
    mask = torch.ones_like(inp)

    with torch.no_grad():
        logits_unhooked = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
        gen_unhooked = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=10,
            do_sample=False,
            use_cache=True,
            eos_token_id=2,
            pad_token_id=0,
        )

    # alpha == 0.0 -> 100% bit-exact 0.0 diff!
    hook_zero = LLMJEPALLMHook(
        model,
        wm,
        bridge,
        inject_layer=2,
        alpha=0.0,
        mode="jepa_value_planned",
        chunk_tokens=4,
    )
    with hook_zero:
        hook_zero.reset(prompt_attention_mask=mask)
        with torch.no_grad():
            logits_zero = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
        hook_zero.reset(prompt_attention_mask=mask)
        with torch.no_grad():
            gen_zero = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=10,
                do_sample=False,
                use_cache=True,
                eos_token_id=2,
                pad_token_id=0,
            )

    diff_zero = float((logits_zero - logits_unhooked).abs().max().item())
    assert diff_zero == 0.0, f"alpha=0.0 hook was NOT bit-exact: max_abs_diff={diff_zero}"
    assert torch.equal(gen_zero, gen_unhooked), "alpha=0.0 generation differed from unhooked baseline"

    # alpha > 0 -> non-zero finite shift on forward AND triggers periodic chunk updates on generation!
    hook_pos = LLMJEPALLMHook(
        model,
        wm,
        bridge,
        inject_layer=2,
        alpha=0.25,
        mode="jepa_value_planned",
        chunk_tokens=4,
        n_plan_steps=6,
    )
    with hook_pos:
        hook_pos.reset(prompt_attention_mask=mask)
        with torch.no_grad():
            logits_pos = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
        diff_pos = float((logits_pos - logits_unhooked).abs().max().item())
        assert torch.isfinite(logits_pos).all(), "Steered logits contain NaN/Inf"
        assert diff_pos > 1e-6, f"Expected non-zero logit shift for alpha>0, got {diff_pos}"

        hook_pos.reset_stats()
        hook_pos.reset(prompt_attention_mask=mask)
        with torch.no_grad():
            gen_pos = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=10,
                do_sample=False,
                use_cache=True,
                eos_token_id=2,
                pad_token_id=0,
            )
        st = hook_pos.stats()
        assert st["n_updates"] >= 2, f"Expected >=2 JEPA chunk updates during 10-tok decode with chunk=4, got {st}"
        assert st["n_injections"] >= 10, f"Expected >=10 injections, got {st}"
        assert gen_pos.shape[0] == 2

    # After context exit, hook is cleanly detached -> bit-exact 0.0 diff again!
    with torch.no_grad():
        logits_after = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
    assert float((logits_after - logits_unhooked).abs().max().item()) == 0.0

    print(
        f"[PASS] test_hook_alpha_zero_bit_exact_and_nonzero_shift | "
        f"alpha0_diff={diff_zero:.1f} alpha0.25_diff={diff_pos:.5f} updates={st['n_updates']} inj={st['n_injections']}",
        flush=True,
    )


def test_end_to_end_tiny_smoke_cli() -> None:
    """4. End-to-end CPU `--tiny-smoke` run of `eval_llm_jepa_llm_math.py` (`exit 0`, valid Phase 1+2 JSON)."""
    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "smoke_out.json")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_llm_jepa_llm_math.py"),
            "--tiny-smoke",
            "--out",
            out_json,
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, (
            f"tiny-smoke failed with rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert os.path.exists(out_json), "Expected JSON report was not written"
        data = json.load(open(out_json, encoding="utf-8"))

        # Validate Phase 1 fields
        p1 = data["phase1"]
        assert p1 is not None
        gt = p1["geometry_table"]
        for bname in ("Procrustes", "Ridge", "MLP"):
            assert bname in gt, f"Missing {bname} in geometry_table"
            assert "roundtrip_cos" in gt[bname]
            assert "live_roundtrip_kl_pure" in gt[bname]
            assert gt[bname]["live_roundtrip_kl_residual"] == 0.0
        assert gt["Procrustes"]["pca_var_explained"] is not None
        assert gt["Procrustes"]["R_orthogonality_fro_err"] < 1e-5

        tf = p1["teacher_forced_logit_shift"]
        assert tf["n_traces"] >= 1
        for arm in ("Procrustes-Identity", "Random-Delta", "JEPA-Lookahead", "JEPA-Value-Planned"):
            assert arm in tf["by_arm"]
            for ak in ("0.05", "0.15", "0.30"):
                assert ak in tf["by_arm"][arm]
        assert tf["by_arm"]["Procrustes-Identity"]["0.15"]["mean_delta_logp"] == 0.0

        # Validate Phase 2 fields
        p2 = data["phase2"]
        assert p2 is not None
        assert p2["baseline_t1"] is not None
        assert p2["llm_jepa_lookahead_llm"] is not None
        assert p2["llm_jepa_planned_llm"] is not None
        assert "llm_jepa_lookahead_llm" in p2["mcnemar_vs_baseline"]
        assert "llm_jepa_planned_llm" in p2["mcnemar_vs_baseline"]
        assert p2["llm_jepa_planned_llm"]["hook_stats"]["n_updates"] >= 2

        print(
            f"[PASS] test_end_to_end_tiny_smoke_cli | elapsed={data['elapsed_s']}s | "
            f"Procrustes_rt_cos={gt['Procrustes']['roundtrip_cos']:.4f} | "
            f"planned_updates={p2['llm_jepa_planned_llm']['hook_stats']['n_updates']}",
            flush=True,
        )


def main() -> None:
    test_procrustes_orthogonality_recovery_and_zero_delta()
    test_evolve_thought_in_jepa_value_monotonicity()
    test_hook_alpha_zero_bit_exact_and_nonzero_shift()
    test_end_to_end_tiny_smoke_cli()
    print("\nALL 4 TRACK B CPU TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
