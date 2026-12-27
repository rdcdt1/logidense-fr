"""100% Pure-CPU Verification Suite for Stage N-8 (`eval_track_b4d_scaled_pingpong_v2.py`).

CRITICAL: Runs strictly on CPU (`CUDA_VISIBLE_DEVICES='-1'`, zero GPU/CUDA touch!).
Verifies:
  1. Zero Lockbox V2 overlap (exact + 8-gram) & active contamination rejection on mined `360 + 24` traces.
  2. `DualHybridPingPongBridge` exact zero-init identity (`max_err == 0.0`) & non-zero step-1/step-2 gradients.
  3. Read-Only Shadow Pass leaves `pkv_1` GDN (`conv_states`, `recurrent_states`) & Full-Attn (`K/V`)
     states bit-for-bit UNMUTATED (`torch.equal`) AND `max_err == 0.0` at zero-init.
  4. Top-64 Shannon entropy gate triggers selectively on high-entropy tokens and skips low-entropy tokens.
  5. `ChunkedCEKLLoss` + `KLGuard(kl_cap=0.01)` training, held-out contrast diagnostics, & save/load round-trip.
  6. `py_compile` clean & `--cpu-smoke` subprocess exit 0 under `CUDA_VISIBLE_DEVICES='-1'`.
"""
from __future__ import annotations

import math
import os
import py_compile
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_track_b4d_scaled_pingpong_v2 import (
    DualHybridPingPongBridge,
    DualHybridPingPongConfig,
    LockboxContaminationFilter,
    SingleReverseBridge,
    _load_json_safe,
    _load_lockbox_v2,
    _make_hybrid_cache,
    _make_tiny_qwen35_cpu,
    _run_layer_cached,
    _save_merged_atomic,
    _snapshot_dynamic_pre_step,
    assert_cache_snapshots_equal,
    compute_top_k_entropy,
    generate_dual_pingpong,
    mine_disjoint_verified_traces,
    run_readonly_shadow_pass2,
    snapshot_full_cache_for_audit,
    train_dual_pingpong_bridges,
    verify_zero_lockbox_overlap,
)


def test_zero_lockbox_v2_overlap_and_contamination_filter() -> None:
    by_suite = _load_lockbox_v2()
    lb_filter = LockboxContaminationFilter(by_suite, ngram_n=8)

    # Active contamination filter checks (exact match + 8-gram embedded paraphrase)
    sample_lb = by_suite["math_l5"][0]
    lb_q = str(sample_lb["question"])
    bad_exact, reason_exact = lb_filter.is_contaminated(lb_q)
    assert bad_exact and reason_exact == "exact_norm"

    words = lb_q.split()
    assert len(words) >= 10
    paraphrase = "Completely new intro prefix here " + " ".join(words[1:10]) + " and different suffix."
    bad_8g, reason_8g = lb_filter.is_contaminated(paraphrase)
    assert bad_8g and reason_8g in ("word_8gram", "alnum_8gram"), (bad_8g, reason_8g)

    # Full 360 + 24 disjoint trace mining audit
    train_pool, calib_pool, stats = mine_disjoint_verified_traces(
        n_train=360, n_calib=24, seed=20268, lockbox_by_suite=by_suite
    )
    assert len(train_pool) == 360
    assert len(calib_pool) == 24
    assert stats["verified_zero_lockbox_overlap"] is True
    assert stats["train_calib_overlap"] == 0
    assert stats["train_by_domain"]["math"] >= 180
    assert stats["train_by_domain"]["code"] >= 60
    assert stats["train_by_domain"]["stem"] >= 60

    audit_all = verify_zero_lockbox_overlap(train_pool + calib_pool, lb_filter)
    assert audit_all["n_leaks"] == 0 and audit_all["zero_overlap_verified"] is True


def test_dual_bridge_zero_init_identity_and_gradients() -> None:
    tiny_m = _make_tiny_qwen35_cpu(20268)
    cfg = DualHybridPingPongConfig(
        hidden_size=64, dst1_layer=3, mid_layer=5, src2_layer=7, bridge_rank=16, num_passes=2, init_alpha=0.0
    )
    pp = DualHybridPingPongBridge(tiny_m, cfg=cfg)
    assert pp.alpha_1 == 0.0 and pp.alpha_2 == 0.0

    # Verify full-scale Qwen3.5-4B (D=2560, rank=128) compact BF16 footprint (< 3 MB!)
    b1_full = SingleReverseBridge(hidden_size=2560, rank=128, init_alpha=0.0)
    b2_full = SingleReverseBridge(hidden_size=2560, rank=128, init_alpha=0.0)
    n_full_params = sum(p.numel() for m in (b1_full, b2_full) for p in m.parameters())
    bf16_mb_full = (n_full_params * 2) / (1024 ** 2)
    assert 1.5 <= bf16_mb_full <= 3.0, f"Unexpected 4B dual bridge BF16 MB: {bf16_mb_full}"

    # 1. Exact step-0 zero-init identity (`max_err == 0.0`) on forward AND all 3 generation modes + left-pad B=2
    probe = torch.randint(1, 128, (1, 12))
    with torch.no_grad():
        z1 = pp(probe, num_passes=1)
        z2 = pp(probe, num_passes=2)
        max_err = float((z1 - z2).abs().max().item())
        assert max_err == 0.0, f"Step-0 forward drift: {max_err}"

        g1 = generate_dual_pingpong(pp, probe, mode="t1", max_new_tokens=6, use_cudagraph=False, stop_on_boxed_repeat=0)
        g2 = generate_dual_pingpong(pp, probe, mode="t2_full_dual_cache", max_new_tokens=6, use_cudagraph=False, stop_on_boxed_repeat=0)
        g3 = generate_dual_pingpong(
            pp, probe, mode="t2_entropy_gated", tau_entropy=-1.0, max_new_tokens=6, use_cudagraph=False, stop_on_boxed_repeat=0
        )
        assert torch.equal(g1["sequences"], g2["sequences"])
        assert torch.equal(g1["sequences"], g3["sequences"])

        # Left-padded B=2 exact parity for both t2_full_dual_cache and t2_entropy_gated
        pad_probe = torch.cat([torch.zeros((1, 3), dtype=torch.long), probe], dim=1)
        b2_ids = torch.cat([pad_probe, torch.randint(1, 128, (1, 15))], dim=0)
        b2_mask = torch.ones((2, 15), dtype=torch.long)
        b2_mask[0, :3] = 0
        g2_b2 = generate_dual_pingpong(
            pp, b2_ids, attention_mask=b2_mask, mode="t2_full_dual_cache",
            max_new_tokens=6, use_cudagraph=False, stop_on_boxed_repeat=0
        )
        g3_b2 = generate_dual_pingpong(
            pp, b2_ids, attention_mask=b2_mask, mode="t2_entropy_gated", tau_entropy=-1.0,
            max_new_tokens=6, use_cudagraph=False, stop_on_boxed_repeat=0
        )
        assert torch.equal(g2_b2["sequences"][0, 15:], g1["sequences"][0, 12:])
        assert torch.equal(g3_b2["sequences"][0, 15:], g1["sequences"][0, 12:])

    # 2. Step-1 non-zero gradients on alpha_1, alpha_2 AND Step-2 non-zero gradients on down/up/norm!
    opt = torch.optim.AdamW(pp.trainable_parameters(), lr=1e-2)
    opt.zero_grad()
    loss1 = pp(probe, num_passes=2).float().pow(2).mean()
    loss1.backward()
    assert pp.bridge1.alpha.grad is not None and float(pp.bridge1.alpha.grad.abs().item()) > 0.0
    assert pp.bridge2.alpha.grad is not None and float(pp.bridge2.alpha.grad.abs().item()) > 0.0
    opt.step()

    opt.zero_grad()
    loss2 = pp(probe, num_passes=2).float().pow(2).mean()
    loss2.backward()
    for b in (pp.bridge1, pp.bridge2):
        assert b.down.weight.grad is not None and float(b.down.weight.grad.abs().max().item()) > 0.0
        assert b.up.weight.grad is not None and float(b.up.weight.grad.abs().max().item()) > 0.0
        assert b.norm.weight.grad is not None and float(b.norm.weight.grad.abs().max().item()) > 0.0


def test_readonly_shadow_pass_never_mutates_pkv1_gdn_and_full_attn() -> None:
    """Prove bit-for-bit (`torch.equal`) ZERO mutation of `pkv_1` across ALL GDN + Full-Attn layers!"""
    tiny_m = _make_tiny_qwen35_cpu(20269)
    cfg = DualHybridPingPongConfig(
        hidden_size=64, dst1_layer=3, mid_layer=5, src2_layer=7, bridge_rank=16, num_passes=2, init_alpha=0.0
    )
    pp = DualHybridPingPongBridge(tiny_m, cfg=cfg)
    inner = tiny_m.model
    nl = len(inner.layers)
    layer_types = list(tiny_m.config.layer_types)

    B, L0 = 2, 10
    inp = torch.randint(1, 128, (B, L0))
    pkv_1, is_static = _make_hybrid_cache(tiny_m, max_cache_len=32)
    assert not is_static, "CPU test should exercise Qwen3_5DynamicCache"

    with torch.no_grad():
        # Prefill `pkv_1`
        h = inner.embed_tokens(inp)
        pos_pre = torch.arange(L0, dtype=torch.long).unsqueeze(0).expand(B, -1)
        pe_pre = inner.rotary_emb(h, pos_pre.unsqueeze(0).expand(3, -1, -1))
        q_i = torch.arange(L0).view(1, 1, L0, 1)
        k_i = torch.arange(L0).view(1, 1, 1, L0)
        fm_pre = (k_i <= q_i).expand(B, 1, L0, L0)
        for lid in range(nl):
            h = _run_layer_cached(inner.layers[lid], layer_types[lid], h, pe_pre, fm_pre, None, pos_pre, pkv_1, None)

        # Decode step t = L0: capture pre-step snapshot BEFORE Pass 1 layers `3..7`
        step_ids = torch.randint(1, 128, (B, 1))
        cur_pos = torch.full((B, 1), L0, dtype=torch.long)
        hs = inner.embed_tokens(step_ids)
        pe = inner.rotary_emb(hs, cur_pos.unsqueeze(0).expand(3, -1, -1))
        fm = torch.ones((B, 1, 1, L0 + 1), dtype=torch.bool)

        pre_state = _snapshot_dynamic_pre_step(pkv_1, cfg.dst1_layer, nl)
        for lid in range(0, cfg.dst1_layer):
            hs = _run_layer_cached(inner.layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, pkv_1, None)
        hs_dst1_in = hs
        for lid in range(cfg.dst1_layer, cfg.mid_layer + 1):
            hs = _run_layer_cached(inner.layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, pkv_1, None)
        hs_mid_1 = hs
        hs_src2_1 = hs_mid_1
        for lid in range(cfg.mid_layer + 1, nl):
            hs = _run_layer_cached(inner.layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, pkv_1, None)
            if lid == cfg.src2_layer:
                hs_src2_1 = hs
        z1 = tiny_m.lm_head(inner.norm(hs)[:, -1:, :])[:, -1, :]

        # Snapshot EVERY tensor inside `pkv_1` BEFORE shadow pass (both GDN & Full-Attn!)
        snap_before = snapshot_full_cache_for_audit(pkv_1)
        assert len(snap_before["conv"]) == 6 and len(snap_before["rec"]) == 6
        assert len(snap_before["k"]) == 2 and len(snap_before["v"]) == 2

        # 1. Zero-init shadow pass: `z2_zero == z1` BIT-FOR-BIT (`max_err == 0.0`) AND `pkv_1` UNMUTATED!
        z2_zero = run_readonly_shadow_pass2(
            pp, hs_dst1_in, hs_mid_1, hs_src2_1,
            pos_emb=pe, full_mask=fm, cur_pos=cur_pos,
            pkv_1=pkv_1, is_static=False, cpos=L0, pre_state=pre_state,
        )
        assert float((z2_zero - z1).abs().max().item()) == 0.0
        assert_cache_snapshots_equal(snap_before, snapshot_full_cache_for_audit(pkv_1))

        # 2. Active non-zero bridges (`alpha_1=0.25, alpha_2=-0.20`): `z2_active != z1` AND `pkv_1` STILL 100% UNMUTATED!
        pp.bridge1.alpha.fill_(0.25)
        pp.bridge2.alpha.fill_(-0.20)
        z2_active = run_readonly_shadow_pass2(
            pp, hs_dst1_in, hs_mid_1, hs_src2_1,
            pos_emb=pe, full_mask=fm, cur_pos=cur_pos,
            pkv_1=pkv_1, is_static=False, cpos=L0, pre_state=pre_state,
        )
        assert float((z2_active - z1).abs().max().item()) > 1e-4
        assert_cache_snapshots_equal(snap_before, snapshot_full_cache_for_audit(pkv_1))

        # 3. Row-sliced shadow pass (`row_indices=[1]`): matches full batch row 1 AND `pkv_1` STILL 100% UNMUTATED!
        row1 = torch.tensor([1], dtype=torch.long)
        z2_row1 = run_readonly_shadow_pass2(
            pp, hs_dst1_in, hs_mid_1, hs_src2_1,
            pos_emb=pe, full_mask=fm, cur_pos=cur_pos,
            pkv_1=pkv_1, is_static=False, cpos=L0, pre_state=pre_state, row_indices=row1,
        )
        assert float((z2_row1[0] - z2_active[1]).abs().max().item()) < 1e-5
        assert_cache_snapshots_equal(snap_before, snapshot_full_cache_for_audit(pkv_1))


def test_entropy_gate_selectivity_and_top_k_entropy() -> None:
    # 1. Exact Shannon entropy properties
    logits = torch.full((3, 128), -100.0)
    logits[0, 5] = 20.0                          # Peaked -> H ~= 0.0
    logits[1, 5] = 10.0; logits[1, 6] = 10.0     # Exact 2-way tie -> H = ln(2) ~= 0.6931
    logits[2, :64] = 0.0                         # Uniform over top-64 -> H = ln(64) ~= 4.1589
    ent = compute_top_k_entropy(logits, top_k=64)
    assert float(ent[0].item()) < 1e-4
    assert abs(float(ent[1].item()) - math.log(2.0)) < 1e-4
    assert abs(float(ent[2].item()) - math.log(64.0)) < 1e-4
    # Default tau=0.65 skips confident token 0 and triggers uncertain tokens 1 & 2!
    assert (ent > 0.65).tolist() == [False, True, True]

    # 2. Live selective gating on tiny Qwen3_5ForCausalLM with active bridges
    tiny_m = _make_tiny_qwen35_cpu(20270)
    cfg = DualHybridPingPongConfig(
        hidden_size=64, dst1_layer=3, mid_layer=5, src2_layer=7, bridge_rank=16, num_passes=2, init_alpha=0.0
    )
    pp = DualHybridPingPongBridge(tiny_m, cfg=cfg)
    with torch.no_grad():
        pp.bridge1.alpha.fill_(0.30)
        pp.bridge2.alpha.fill_(0.25)

    probe = torch.randint(1, 128, (1, 10))
    # High tau (10.0): 0% gated -> bit-for-bit identical to `t1`!
    r_t1 = generate_dual_pingpong(pp, probe, mode="t1", max_new_tokens=10, use_cudagraph=False, stop_on_boxed_repeat=0)
    r_hi = generate_dual_pingpong(
        pp, probe, mode="t2_entropy_gated", tau_entropy=10.0, max_new_tokens=10, use_cudagraph=False, stop_on_boxed_repeat=0
    )
    assert r_hi["pct_tokens_gated_t2"] == 0.0
    assert torch.equal(r_hi["sequences"], r_t1["sequences"])

    # Negative tau (-1.0): 100% gated!
    r_lo = generate_dual_pingpong(
        pp, probe, mode="t2_entropy_gated", tau_entropy=-1.0, max_new_tokens=10, use_cudagraph=False, stop_on_boxed_repeat=0
    )
    assert r_lo["pct_tokens_gated_t2"] == 100.0
    assert r_lo["mean_entropy"] is not None and r_lo["mean_entropy"] > 0.0

    # Intermediate tau set to mean_entropy -> selective partial gating (0 < pct < 100)!
    tau_mid = float(r_lo["mean_entropy"])
    r_mid = generate_dual_pingpong(
        pp, probe, mode="t2_entropy_gated", tau_entropy=tau_mid, max_new_tokens=10, use_cudagraph=False, stop_on_boxed_repeat=0
    )
    assert 0.0 < r_mid["pct_tokens_gated_t2"] < 100.0, f"Expected partial gating at tau={tau_mid}, got {r_mid['pct_tokens_gated_t2']}%"


def test_training_kl_guard_diagnostics_and_save_load_roundtrip(tmp_path) -> None:
    tiny_m = _make_tiny_qwen35_cpu(20271)
    cfg = DualHybridPingPongConfig(
        hidden_size=64, dst1_layer=3, mid_layer=5, src2_layer=7, bridge_rank=16, num_passes=2, init_alpha=0.0
    )
    pp = DualHybridPingPongBridge(tiny_m, cfg=cfg)

    torch.manual_seed(20271)
    train_samples = [{"id": f"tr-{i}", "prompt_len": 6, "ids": torch.randint(1, 128, (1, 22))} for i in range(6)]
    calib_samples = [{"id": f"ca-{i}", "prompt_len": 6, "ids": torch.randint(1, 128, (1, 22))} for i in range(3)]

    res = train_dual_pingpong_bridges(
        pp, None, train_samples, calib_samples,
        epochs=2, lr_bridge=4e-4, lr_alpha=6e-3, beta_kl=2.5, kl_cap=0.01, grad_accum=2, lm_chunk=16, max_seq_len=64,
    )
    assert res["kl_guard_passed"] is True
    assert res["verified_mean_kl"] <= 0.01
    assert abs(res["trained_alpha_1"]) > 0.0 and abs(res["trained_alpha_2"]) > 0.0
    diag = res["contrast_diagnostics"]
    assert "heldout_nll_gain" in diag and "hard_tok_nll_gain" in diag and diag["n_calib"] == 3

    # Save / reload exact round-trip
    ckpt_path = str(tmp_path / "dual_bridge_b4d.pt")
    pp.save(ckpt_path, extra_meta=res)
    pp2 = DualHybridPingPongBridge.from_pretrained(tiny_m, ckpt_path)
    probe = torch.randint(1, 128, (1, 12))
    with torch.no_grad():
        err = float((pp(probe, num_passes=2) - pp2(probe, num_passes=2)).abs().max().item())
        assert err == 0.0, f"Save/load mismatch: {err}"

    # Atomic JSON checkpoint merge check
    out_json = str(tmp_path / "b4d_resume.json")
    _save_merged_atomic(out_json, "stage1", {"ok": True})
    _save_merged_atomic(out_json, "stage2", {"score": 42})
    loaded = _load_json_safe(out_json)
    assert loaded["stage1"] == {"ok": True} and loaded["stage2"] == {"score": 42} and "last_updated" in loaded


def test_py_compile_and_cpu_smoke_subprocess() -> None:
    script_path = os.path.join(ROOT, "eval_track_b4d_scaled_pingpong_v2.py")
    py_compile.compile(script_path, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    proc = subprocess.run(
        [sys.executable, "-u", script_path, "--cpu-smoke"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"--cpu-smoke failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL STAGE N-8 (TRACK B4d) CPU-ONLY SMOKE CHECKS PASSED!" in proc.stdout
