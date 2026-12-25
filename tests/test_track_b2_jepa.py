"""CPU-only unit tests for Track B-2 (Frontier #3 — GDN-State JEPA World-Model Co-Pilot on Qwen3.5-4B)."""
from __future__ import annotations

import os
import sys
import tempfile

# Strictly enforce 100% CPU-only execution (never touch GPU while Track B-1 runs!)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from qwen35_gdn_jepa_copilot import (
    DEFAULT_GDN_LAYERS,
    GDNJEPAConfig,
    GDNStateJEPACoPilot,
    extract_gdn_states_from_cache,
)


class _MockGDNLayer:
    def __init__(self, state: torch.Tensor | None = None) -> None:
        self.recurrent_states = [state] if state is not None else []


class _MockHybridCache:
    """Mimics `transformers` Qwen3.5 hybrid `DynamicCache` with 32 layers (`24` GDN + `8` Full-Attn)."""

    def __init__(self, gdn_map: dict[int, torch.Tensor]) -> None:
        self.layers = [_MockGDNLayer(gdn_map.get(i)) for i in range(32)]


def test_1_world_state_encoder_shapes_finiteness_and_cache_extraction() -> None:
    torch.manual_seed(42)
    cfg = GDNJEPAConfig(hidden_size=2560, gdn_layers=DEFAULT_GDN_LAYERS, latent_dim=512)
    copilot = GDNStateJEPACoPilot(cfg)
    copilot.eval()

    # Exact Qwen3.5-4B shapes: h_last [1, 2560], GDN states [1, 32, 128, 128] for layers (14, 22, 30)
    h_last = torch.randn(1, 2560)
    gdn_states = {
        14: torch.randn(1, 32, 128, 128),
        22: torch.randn(1, 32, 128, 128) * 50.0,   # stress large-norm state
        30: torch.randn(1, 32, 128, 128) * 500.0,  # stress extreme-norm state
    }

    # 1. Direct dict input
    z_dict = copilot.encode_online(h_last, gdn_states)
    assert z_dict.shape == (1, 512), f"Expected (1, 512), got {tuple(z_dict.shape)}"
    assert torch.isfinite(z_dict).all(), "WorldStateEncoder produced non-finite values!"

    # 2. Hybrid cache extraction parity
    mock_cache = _MockHybridCache(gdn_states)
    extracted = extract_gdn_states_from_cache(mock_cache, DEFAULT_GDN_LAYERS)
    assert set(extracted.keys()) == {14, 22, 30}
    z_cache = copilot.encode_online(h_last, mock_cache)
    assert torch.allclose(z_dict, z_cache, atol=1e-6), "Cache extraction mismatch!"

    # 3. Precomputed GDN features parity (zero full-matrix flatten: [1, 3, 512])
    gdn_feats = copilot.summarize_gdn_states(gdn_states)
    assert gdn_feats.shape == (1, 3, 512), f"Expected (1, 3, 512), got {tuple(gdn_feats.shape)}"
    assert torch.isfinite(gdn_feats).all()
    z_pre = copilot.encode_online(h_last, gdn_feats, precomputed_feats=True)
    assert torch.allclose(z_dict, z_pre, atol=1e-6), "Precomputed feature encoding mismatch!"

    print(
        f"[PASS] test_1_world_state_encoder (z={tuple(z_dict.shape)}, gdn_feats={tuple(gdn_feats.shape)}, "
        f"finite=True, params={copilot.param_count():,} = {copilot.param_mb_bf16():.3f} MB BF16)"
    )


def _make_synthetic_trajectories(
    n_samples: int = 96,
    hidden_size: int = 2560,
    gdn_feat_dim: int = 512,
    seed: int = 123,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Create a synthetic causal world-model environment:
    Taking `e_win` transitions `(h_t, gdn_t)` into the winning future state basin (`outcome = 1`);
    taking `e_fail` transitions `(h_t, gdn_t)` into the failing future state basin (`outcome = 0`).
    """
    gen = torch.Generator().manual_seed(seed)

    # Distinct unit prototypes for winning vs failing actions and future states
    e_win = torch.randn(hidden_size, generator=gen)
    e_win = e_win / e_win.norm() * 8.0
    e_fail = torch.randn(hidden_size, generator=gen)
    e_fail = e_fail / e_fail.norm() * 8.0

    # Orthogonal state shift directions for winning vs failing future world states
    h_shift_win = torch.randn(hidden_size, generator=gen)
    h_shift_win = h_shift_win / h_shift_win.norm() * 6.0
    h_shift_fail = torch.randn(hidden_size, generator=gen)
    h_shift_fail = h_shift_fail / h_shift_fail.norm() * 6.0

    g_shift_win = torch.randn(3, gdn_feat_dim, generator=gen) * 1.5
    g_shift_fail = torch.randn(3, gdn_feat_dim, generator=gen) * 1.5

    half = n_samples // 2
    h_t = torch.randn(n_samples, hidden_size, generator=gen) * 0.6
    g_t = torch.randn(n_samples, 3, gdn_feat_dim, generator=gen) * 0.6

    e_a = torch.zeros(n_samples, hidden_size)
    h_next = torch.zeros(n_samples, hidden_size)
    g_next = torch.zeros(n_samples, 3, gdn_feat_dim)
    outcome = torch.zeros(n_samples)

    # First half: winning action -> winning future state
    e_a[:half] = e_win.unsqueeze(0) + 0.15 * torch.randn(half, hidden_size, generator=gen)
    h_next[:half] = 0.5 * h_t[:half] + h_shift_win.unsqueeze(0) + 0.15 * torch.randn(half, hidden_size, generator=gen)
    g_next[:half] = 0.5 * g_t[:half] + g_shift_win.unsqueeze(0) + 0.15 * torch.randn(half, 3, gdn_feat_dim, generator=gen)
    outcome[:half] = 1.0

    # Second half: failing action -> failing future state
    e_a[half:] = e_fail.unsqueeze(0) + 0.15 * torch.randn(n_samples - half, hidden_size, generator=gen)
    h_next[half:] = 0.5 * h_t[half:] + h_shift_fail.unsqueeze(0) + 0.15 * torch.randn(n_samples - half, hidden_size, generator=gen)
    g_next[half:] = 0.5 * g_t[half:] + g_shift_fail.unsqueeze(0) + 0.15 * torch.randn(n_samples - half, 3, gdn_feat_dim, generator=gen)
    outcome[half:] = 0.0

    data = {
        "h_t": h_t,
        "gdn_t": g_t,
        "e_a": e_a,
        "h_next": h_next,
        "gdn_next": g_next,
        "outcome": outcome,
    }
    proto = {"e_win": e_win, "e_fail": e_fail}
    return data, proto


def test_2_jepa_vicreg_value_convergence_and_test_3_fork_steering() -> GDNStateJEPACoPilot:
    torch.manual_seed(7)
    cfg = GDNJEPAConfig(
        hidden_size=2560,
        gdn_layers=DEFAULT_GDN_LAYERS,
        latent_dim=512,
        tau_entropy=0.70,
        top_k=4,
        lambda_jepa=0.50,
        ema_decay=0.95,
    )
    copilot = GDNStateJEPACoPilot(cfg)
    assert all(not p.requires_grad for p in copilot.target_encoder.parameters()), "EMA target must be stop-grad!"
    ema_w0 = copilot.target_encoder.fuse_fc1.weight.detach().clone()

    data, proto = _make_synthetic_trajectories(n_samples=96, hidden_size=2560, gdn_feat_dim=512, seed=123)
    opt = torch.optim.AdamW(copilot.parameters(), lr=2.0e-3, weight_decay=1e-4)

    first_metrics: dict[str, float] | None = None
    last_metrics: dict[str, float] | None = None

    copilot.train()
    for step in range(45):
        opt.zero_grad()
        out = copilot.compute_loss(
            data["h_t"], data["gdn_t"], data["e_a"], data["h_next"], data["gdn_next"], data["outcome"],
            precomputed_feats=True,
        )
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(copilot.parameters(), 1.0)
        opt.step()
        copilot.update_ema()

        rec = {
            "loss": float(out["loss"].detach().item()),
            "l_jepa": out["l_jepa"],
            "l_var": out["l_var"],
            "l_cov": out["l_cov"],
            "l_val": out["l_val"],
            "cos_sim": out["cos_sim"],
            "val_acc": out["val_acc"],
            "z_std_mean": out["z_std_mean"],
        }
        if first_metrics is None:
            first_metrics = rec
        last_metrics = rec

    assert first_metrics is not None and last_metrics is not None
    ema_delta = float((copilot.target_encoder.fuse_fc1.weight.detach() - ema_w0).abs().mean().item())
    assert ema_delta > 0.0, "EMA target encoder did not update!"
    assert last_metrics["loss"] < first_metrics["loss"] * 0.5, f"Total loss failed to converge: {first_metrics} -> {last_metrics}"
    assert last_metrics["l_jepa"] < first_metrics["l_jepa"] * 0.4, f"JEPA cosine loss failed to converge: {first_metrics} -> {last_metrics}"
    assert last_metrics["cos_sim"] > 0.80, f"Expected high JEPA cosine similarity (>0.80), got {last_metrics['cos_sim']}"
    assert last_metrics["l_val"] < first_metrics["l_val"] * 0.25, f"Value BCE failed to converge: {first_metrics} -> {last_metrics}"
    assert last_metrics["val_acc"] >= 0.95, f"Expected Value Head acc >= 0.95, got {last_metrics['val_acc']}"
    assert last_metrics["z_std_mean"] >= 0.50, f"Representation collapse detected: z_std_mean={last_metrics['z_std_mean']}"

    print(
        f"[PASS] test_2_jepa_vicreg_value_convergence ("
        f"loss {first_metrics['loss']:.3f}->{last_metrics['loss']:.3f}, "
        f"jepa_cos {first_metrics['cos_sim']:.3f}->{last_metrics['cos_sim']:.3f}, "
        f"val_bce {first_metrics['l_val']:.3f}->{last_metrics['l_val']:.3f}, "
        f"val_acc {100*last_metrics['val_acc']:.1f}%, z_std={last_metrics['z_std_mean']:.3f})"
    )

    # -------------------------------------------------------------------------
    # Test 3: Fork-Only Latent Steering (H <= tau -> 0% calls; H > tau -> picks winning action!)
    # -------------------------------------------------------------------------
    copilot.eval()
    enc_calls = 0

    def _count_hook(_mod: nn.Module, _inp: tuple, _out: torch.Tensor) -> None:
        nonlocal enc_calls
        enc_calls += 1

    handle = copilot.encoder.register_forward_hook(_count_hook)
    try:
        vocab_size = 64
        emb_table = torch.randn(vocab_size, 2560) * 0.2
        bad_tok = 5
        good_tok = 11
        emb_table[bad_tok] = proto["e_fail"]
        emb_table[good_tok] = proto["e_win"]

        def _embed_fn(tok_ids: torch.Tensor) -> torch.Tensor:
            return emb_table[tok_ids]

        h_cur = torch.randn(1, 2560) * 0.3
        gdn_cur = {
            14: torch.randn(1, 32, 128, 128) * 0.2,
            22: torch.randn(1, 32, 128, 128) * 0.2,
            30: torch.randn(1, 32, 128, 128) * 0.2,
        }

        # 3a. Low-entropy tokens (H <= 0.70): MUST make 0 calls and match greedy top-1 bit-for-bit!
        for tok_target in range(15):
            logits_low = torch.full((vocab_size,), -8.0)
            logits_low[tok_target] = 8.0  # H ~ 0.0001 <= 0.70
            chosen, info = copilot.steer_next_token(
                logits_low, h_cur, gdn_cur, _embed_fn, lambda_jepa=0.50, tau_entropy=0.70, top_k=4,
            )
            assert chosen == tok_target, f"Low-entropy drift: expected {tok_target}, got {chosen}"
            assert not info["copilot_called"] and not info["flipped_top1"]
        assert enc_calls == 0, f"Expected 0 encoder calls on low-entropy tokens, got {enc_calls}"

        # 3b. High-entropy fork (H > 0.70): LLM slightly prefers `bad_tok`, JEPA lookahead MUST flip to `good_tok`!
        logits_fork = torch.full((vocab_size,), -10.0)
        logits_fork[bad_tok] = 2.05     # stock greedy top-1 (failing action!)
        logits_fork[good_tok] = 1.95    # close runner-up (winning action!)
        logits_fork[20] = 1.50
        logits_fork[21] = 1.40          # 4-way fork -> H ~ 1.33 > 0.70

        # Frozen base (lambda=0) -> 0 calls, picks bad_tok
        chosen_base, info_base = copilot.steer_next_token(
            logits_fork, h_cur, gdn_cur, _embed_fn, lambda_jepa=0.0, tau_entropy=0.70, top_k=4,
        )
        assert chosen_base == bad_tok and not info_base["copilot_called"] and enc_calls == 0

        # State-only V(z_t) without JEPA lookahead -> constant value across actions -> cannot rescue bad_tok
        chosen_nolook, info_nolook = copilot.steer_next_token(
            logits_fork, h_cur, gdn_cur, _embed_fn, lambda_jepa=0.50, tau_entropy=0.70, top_k=4, use_jepa_lookahead=False,
        )
        assert chosen_nolook == bad_tok
        v_nl = info_nolook["cand_v_logits"]
        assert max(v_nl) - min(v_nl) < 1e-6, f"State-only V(z_t) must be action-invariant, got {v_nl}"

        # Full JEPA lookahead V(Predictor(z_t, e_a)) -> flips from bad_tok to good_tok!
        calls_before = enc_calls
        chosen_jepa, info_jepa = copilot.steer_next_token(
            logits_fork, h_cur, gdn_cur, _embed_fn, lambda_jepa=0.50, tau_entropy=0.70, top_k=4, use_jepa_lookahead=True,
        )
        assert enc_calls == calls_before + 1, "Expected exactly 1 encoder call per fork!"
        assert info_jepa["is_fork"] and info_jepa["copilot_called"] and info_jepa["flipped_top1"]
        assert chosen_jepa == good_tok, (
            f"JEPA lookahead failed to select winning action {good_tok}: got {chosen_jepa}, info={info_jepa}"
        )
    finally:
        handle.remove()

    print(
        f"[PASS] test_3_fork_only_steering (low-H calls=0/15 exact identity; "
        f"fork H={info_jepa['entropy']:.2f} > 0.70 -> base={chosen_base}, V(z_t)={chosen_nolook}, "
        f"JEPA V(Pred(z_t,e_a))={chosen_jepa} [WIN!], v_logits={info_jepa['cand_v_logits']})"
    )
    return copilot


def test_4_save_load_bf16_footprint(copilot: GDNStateJEPACoPilot) -> None:
    torch.manual_seed(99)
    param_mb = copilot.param_mb_bf16()
    assert 3.5 <= param_mb < 6.0, f"Expected BF16 param footprint ~4-6 MB (< 6 MB), got {param_mb:.3f} MB"

    with tempfile.TemporaryDirectory() as td:
        ckpt_path = os.path.join(td, "qwen35_gdn_jepa_copilot_b2.pt")
        copilot.save(ckpt_path, dtype=torch.bfloat16)
        disk_mb = os.path.getsize(ckpt_path) / (1024 ** 2)
        assert disk_mb < 6.0, f"Saved BF16 checkpoint exceeded 6 MB: {disk_mb:.3f} MB"

        reloaded = GDNStateJEPACoPilot.load(ckpt_path, device="cpu", dtype=torch.float32)
        assert reloaded.param_count() == copilot.param_count()

        h = torch.randn(1, 2560)
        g = {14: torch.randn(1, 32, 128, 128), 22: torch.randn(1, 32, 128, 128), 30: torch.randn(1, 32, 128, 128)}
        e_a = torch.randn(1, 2560)

        with torch.no_grad():
            z1 = copilot.encode_online(h, g)
            z2 = reloaded.encode_online(h, g)
            p1 = copilot.predict_next_state(z1, e_a)
            p2 = reloaded.predict_next_state(z2, e_a)
            v1 = copilot.value_logit(p1)
            v2 = reloaded.value_logit(p2)

        max_z_diff = float((z1 - z2).abs().max().item())
        max_v_diff = float((v1 - v2).abs().max().item())
        assert max_z_diff < 5e-2, f"BF16 reload z drift too large: {max_z_diff}"
        assert max_v_diff < 1e-1, f"BF16 reload value drift too large: {max_v_diff}"

    print(
        f"[PASS] test_4_save_load_bf16_footprint ("
        f"params={copilot.param_count():,}, param_bf16={param_mb:.3f} MB, disk_bf16={disk_mb:.3f} MB < 6.0 MB, "
        f"max_z_diff={max_z_diff:.4f}, max_v_diff={max_v_diff:.4f})"
    )


if __name__ == "__main__":
    test_1_world_state_encoder_shapes_finiteness_and_cache_extraction()
    trained_copilot = test_2_jepa_vicreg_value_convergence_and_test_3_fork_steering()
    test_4_save_load_bf16_footprint(trained_copilot)
    print("\nALL 4/4 TRACK B-2 (FRONTIER #3 GDN-STATE JEPA WORLD-MODEL CO-PILOT) CPU TESTS PASSED!")
