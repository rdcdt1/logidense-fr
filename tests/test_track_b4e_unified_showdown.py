"""100% Pure CPU-Only Verification Suite for Stage N-9 (`eval_track_b4e_unified_showdown.py`).

CRITICAL: Runs strictly on CPU (`CUDA_VISIBLE_DEVICES='-1'`, zero GPU/CUDA touch!).
Verifies:
  1. Combined `UpperLoRA + DualHybridPingPongBridge + Budget-Forced <think>` unified generation works
     cleanly on a tiny real `Qwen3_5ForCausalLM` with ZERO cache corruption (`torch.equal` on all GDN
     & Full-Attn states), exact zero-init identity, exact `B=2` left-pad parity, and selective entropy gating.
  2. `CenteredSpanOverwriteBank` O(1) memory-capped unified Arm 5 generation strictly bounds KV slots
     while running active `UpperLoRA + DualHybridPingPongBridge + Budget-Forced <think>`.
  3. Lockbox V2 SHA-256 verification (including tamper detection) + `code_live` real Python execution grading
     with `<think>` stripping via `grade_item_v2`.
  4. Smart zero-redundancy cache-reuse validator (`b4c` & `b4d`) strictly verifies exact item IDs,
     generation config, adapter status, partial prefix reuse, and `--no-reuse-cache`.
  5. Paired McNemar summary builder across all 4 suites (`n=140`) & 5 arms + graceful missing-adapter fallback.
  6. `py_compile` clean & `--cpu-smoke` subprocess exit 0 under `CUDA_VISIBLE_DEVICES='-1'`.
"""
from __future__ import annotations

import json
import math
import os
import py_compile
import shutil
import subprocess
import sys

# Enforce pure CPU before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = "-1" if os.name == "nt" else ""

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_track_b4c_budget_forced_think import (
    _exact_mcnemar_p,
    generate_budget_forced_think_tensors,
)
from eval_track_b4d_scaled_pingpong_v2 import (
    DualHybridPingPongBridge,
    DualHybridPingPongConfig,
    _make_hybrid_cache,
    _make_tiny_qwen35_cpu,
    _run_layer_cached,
    _snapshot_dynamic_pre_step,
    assert_cache_snapshots_equal,
    run_readonly_shadow_pass2,
    snapshot_full_cache_for_audit,
)
from eval_track_b4e_unified_showdown import (
    ALL_ARMS,
    DEFAULT_BRIDGE_CKPT,
    DEFAULT_LORA_CKPT,
    DEFAULT_SUITE_LIMITS,
    DEFAULT_SUITES,
    LOCKBOX_JSONL,
    LOCKBOX_MANIFEST,
    attach_and_load_upper_lora_graceful,
    build_unified_showdown_summary,
    generate_o1_capped_unified_arm5_single,
    generate_unified_budget_pingpong_tensors,
    grade_lockbox_v2_item_unified,
    load_dual_pingpong_graceful,
    load_lockbox_v2_explicit,
    paired_mcnemar_vs_ref,
    resolve_best_think_budget,
    summarize_arm_suite_rows,
    validate_and_load_cached_arm_rows,
)
from qwen35_onpolicy_rlvr_pingpong import save_upper_loras, set_loras_active


def test_0_strict_cpu_only_environment() -> None:
    assert not torch.cuda.is_available(), "Tests must run strictly on CPU (CUDA_VISIBLE_DEVICES='-1')!"


def test_1_unified_stack_lora_pingpong_budget_think_zero_corruption() -> None:
    """Verify combined `UpperLoRA + DualHybridPingPongBridge + Budget-Forced <think>` on tiny real Qwen3.5."""
    tiny_m = _make_tiny_qwen35_cpu(20269)
    loras, l_stat = attach_and_load_upper_lora_graceful(
        tiny_m, ckpt_path="", default_start_layer=4, default_rank=4, default_alpha=8.0, lora_dtype=torch.float32
    )
    assert l_stat["loaded"] is False and l_stat["fallback"] == "zero_init_identity"

    cfg = DualHybridPingPongConfig(
        hidden_size=64, dst1_layer=3, mid_layer=5, src2_layer=7, bridge_rank=16, num_passes=2, init_alpha=0.0, tau_entropy=0.65
    )
    pp = DualHybridPingPongBridge(tiny_m, cfg=cfg)
    close_seq = [100, 101, 100]
    q0 = torch.randint(3, 90, (1, 10))
    q1 = torch.randint(3, 90, (1, 14))

    # 1a. Zero-init identity: unified `t2_entropy_gated` == unified `t1` == Block 2 `generate_budget_forced_think_tensors`!
    with torch.no_grad():
        g_b4c = generate_budget_forced_think_tensors(
            tiny_m, q0, think_budget=4, answer_budget=4, think_end_id=101, close_seq_ids=close_seq,
            eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        g_t1 = generate_unified_budget_pingpong_tensors(
            pp, q0, mode="t1", think_budget=4, answer_budget=4, think_end_id=101, close_seq_ids=close_seq,
            eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        g_u0 = generate_unified_budget_pingpong_tensors(
            pp, q0, mode="t2_entropy_gated", tau_entropy=-1.0, think_budget=4, answer_budget=4,
            think_end_id=101, close_seq_ids=close_seq, eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        assert g_t1["per_item_gen_ids"][0] == g_b4c["per_item_gen_ids"][0]
        assert g_u0["per_item_gen_ids"][0] == g_b4c["per_item_gen_ids"][0]
        assert g_u0["pct_tokens_gated_t2"] == 100.0

    # 1b. Activate BOTH UpperLoRA AND DualHybridPingPongBridge with non-zero trained weights
    with torch.no_grad():
        torch.manual_seed(99)
        for w in loras:
            w.lora_b.normal_(0.0, 0.08)
        pp.bridge1.alpha.fill_(0.30)
        pp.bridge2.alpha.fill_(-0.25)

        # Confirm LoRA ON vs OFF truly alters Pass 1 & Pass 2 outputs
        set_loras_active(loras, False)
        z_lora_off = pp(q0, num_passes=2)
        set_loras_active(loras, True)
        z_lora_on = pp(q0, num_passes=2)
        assert float((z_lora_on - z_lora_off).abs().max().item()) > 1e-4

        # 1c. Bit-exact ZERO cache mutation audit with active UpperLoRA + active DualHybridPingPongBridge!
        inner = tiny_m.model
        nl = len(inner.layers)
        ltypes = list(tiny_m.config.layer_types)
        pkv_1, is_static = _make_hybrid_cache(tiny_m, max_cache_len=32)
        assert not is_static
        B, L0 = 2, 10
        inp = torch.randint(3, 90, (B, L0))
        h = inner.embed_tokens(inp)
        pos_pre = torch.arange(L0, dtype=torch.long).unsqueeze(0).expand(B, -1)
        pe_pre = inner.rotary_emb(h, pos_pre.unsqueeze(0).expand(3, -1, -1))
        fm_pre = (torch.arange(L0).view(1, 1, 1, L0) <= torch.arange(L0).view(1, 1, L0, 1)).expand(B, 1, L0, L0)
        for lid in range(nl):
            h = _run_layer_cached(inner.layers[lid], ltypes[lid], h, pe_pre, fm_pre, None, pos_pre, pkv_1, None)

        step_ids = torch.randint(3, 90, (B, 1))
        cur_pos = torch.full((B, 1), L0, dtype=torch.long)
        hs = inner.embed_tokens(step_ids)
        pe = inner.rotary_emb(hs, cur_pos.unsqueeze(0).expand(3, -1, -1))
        fm = torch.ones((B, 1, 1, L0 + 1), dtype=torch.bool)
        pre_state = _snapshot_dynamic_pre_step(pkv_1, cfg.dst1_layer, nl)
        for lid in range(0, cfg.dst1_layer):
            hs = _run_layer_cached(inner.layers[lid], ltypes[lid], hs, pe, fm, None, cur_pos, pkv_1, None)
        hs_d = hs
        for lid in range(cfg.dst1_layer, cfg.mid_layer + 1):
            hs = _run_layer_cached(inner.layers[lid], ltypes[lid], hs, pe, fm, None, cur_pos, pkv_1, None)
        hs_m = hs
        for lid in range(cfg.mid_layer + 1, nl):
            hs = _run_layer_cached(inner.layers[lid], ltypes[lid], hs, pe, fm, None, cur_pos, pkv_1, None)
        hs_s = hs
        z1 = tiny_m.lm_head(inner.norm(hs)[:, -1:, :])[:, -1, :]

        snap_before = snapshot_full_cache_for_audit(pkv_1)
        z2 = run_readonly_shadow_pass2(
            pp, hs_d, hs_m, hs_s, pos_emb=pe, full_mask=fm, cur_pos=cur_pos,
            pkv_1=pkv_1, is_static=False, cpos=L0, pre_state=pre_state,
        )
        assert float((z2 - z1).abs().max().item()) > 1e-4
        assert_cache_snapshots_equal(snap_before, snapshot_full_cache_for_audit(pkv_1))

        # 1d. Active unified `B=2` left-padded matches `B=1` unpadded token-for-token!
        ga = generate_unified_budget_pingpong_tensors(
            pp, q0, mode="t2_entropy_gated", tau_entropy=-1.0, think_budget=4, answer_budget=4,
            think_end_id=101, close_seq_ids=close_seq, eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        gb = generate_unified_budget_pingpong_tensors(
            pp, q1, mode="t2_entropy_gated", tau_entropy=-1.0, think_budget=4, answer_budget=4,
            think_end_id=101, close_seq_ids=close_seq, eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        q_b2 = torch.cat([torch.cat([torch.zeros((1, 4), dtype=torch.long), q0], dim=1), q1], dim=0)
        m_b2 = torch.ones((2, 14), dtype=torch.long)
        m_b2[0, :4] = 0
        gb2 = generate_unified_budget_pingpong_tensors(
            pp, q_b2, attention_mask=m_b2, mode="t2_entropy_gated", tau_entropy=-1.0, think_budget=4, answer_budget=4,
            think_end_id=101, close_seq_ids=close_seq, eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        assert gb2["per_item_gen_ids"][0] == ga["per_item_gen_ids"][0]
        assert gb2["per_item_gen_ids"][1] == gb["per_item_gen_ids"][0]
        # Verify forced close injected exact `[100, 101, 100]` at think_budget=4 (when not naturally closed)
        for bi in (0, 1):
            if gb2["forced_close"][bi]:
                ids_b = gb2["per_item_gen_ids"][bi]
                assert ids_b[4:7] == [100, 101, 100], f"Expected forced close seq at [4:7], got {ids_b}"
                assert gb2["think_steps"][bi] == 4

        # 1e. Selective entropy gating (`tau=10.0` -> 0% == T=1; intermediate `tau=mean_entropy` -> partial)
        r_t1_act = generate_unified_budget_pingpong_tensors(
            pp, q0, mode="t1", think_budget=5, answer_budget=5, think_end_id=101, close_seq_ids=close_seq,
            eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        r_hi = generate_unified_budget_pingpong_tensors(
            pp, q0, mode="t2_entropy_gated", tau_entropy=10.0, think_budget=5, answer_budget=5,
            think_end_id=101, close_seq_ids=close_seq, eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        assert r_hi["pct_tokens_gated_t2"] == 0.0
        assert r_hi["per_item_gen_ids"][0] == r_t1_act["per_item_gen_ids"][0]

        r_lo = generate_unified_budget_pingpong_tensors(
            pp, q0, mode="t2_entropy_gated", tau_entropy=-1.0, think_budget=5, answer_budget=5,
            think_end_id=101, close_seq_ids=close_seq, eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        tau_mid = float(r_lo["mean_entropy"])
        r_mid = generate_unified_budget_pingpong_tensors(
            pp, q0, mode="t2_entropy_gated", tau_entropy=tau_mid, think_budget=5, answer_budget=5,
            think_end_id=101, close_seq_ids=close_seq, eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        assert 0.0 < r_mid["pct_tokens_gated_t2"] < 100.0


def test_2_o1_centered_span_overwrite_unified_arm5_stress() -> None:
    """Verify `CenteredSpanOverwriteBank` O(1) KV capping runs cleanly under Unified Arm 5."""
    tiny_m = _make_tiny_qwen35_cpu(20270)
    loras, _ = attach_and_load_upper_lora_graceful(
        tiny_m, ckpt_path="", default_start_layer=4, default_rank=4, default_alpha=8.0, lora_dtype=torch.float32
    )
    cfg = DualHybridPingPongConfig(
        hidden_size=64, dst1_layer=3, mid_layer=5, src2_layer=7, bridge_rank=16, num_passes=2, init_alpha=0.0
    )
    pp = DualHybridPingPongBridge(tiny_m, cfg=cfg)
    with torch.no_grad():
        for w in loras:
            w.lora_b.normal_(0.0, 0.05)
        pp.bridge1.alpha.fill_(0.20)
        pp.bridge2.alpha.fill_(0.15)
        set_loras_active(loras, True)

    long_inp = torch.randint(3, 90, (1, 224))
    r_unc = generate_o1_capped_unified_arm5_single(
        pp, long_inp, enable_o1_cap=False, prefill_chunk=64, tau_entropy=-1.0,
        think_budget=4, answer_budget=4, think_end_id=101, close_seq_ids=[100, 101, 100], eos_token_id=2,
    )
    r_cap = generate_o1_capped_unified_arm5_single(
        pp, long_inp, enable_o1_cap=True, kv_bank=None, sink=16, window=48, m_sal=32,
        span_len=16, left_ctx=6, fold_trigger=16, prefill_chunk=64, tau_entropy=-1.0,
        think_budget=4, answer_budget=4, think_end_id=101, close_seq_ids=[100, 101, 100], eos_token_id=2,
    )
    assert r_unc["folds"] == 0 and r_unc["steady_kv_slots"] == 224
    assert r_cap["folds"] >= 1
    assert r_cap["steady_kv_slots"] <= 16 + 32 + 48
    assert r_cap["steady_kv_mib"] < r_unc["steady_kv_mib"]
    assert r_cap["pct_tokens_gated_t2"] == 100.0
    assert r_cap["n_tokens"] >= 1


def test_3_lockbox_v2_sha256_and_code_live_grading(tmp_path) -> None:
    """Verify Sealed Lockbox V2 SHA-256 integrity, tamper detection, and `code_live` execution grading."""
    by_suite = load_lockbox_v2_explicit(LOCKBOX_JSONL, LOCKBOX_MANIFEST, verify_seal=True)
    for sw, lim in DEFAULT_SUITE_LIMITS.items():
        assert sw in by_suite and len(by_suite[sw]) >= lim, f"{sw}: {len(by_suite.get(sw, []))}"

    # Tamper detection check on a temp copy
    bad_jsonl = str(tmp_path / "tampered.jsonl")
    shutil.copyfile(LOCKBOX_JSONL, bad_jsonl)
    with open(bad_jsonl, "a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="SHA-256"):
        load_lockbox_v2_explicit(bad_jsonl, LOCKBOX_MANIFEST, verify_seal=True)

    # Real Lockbox V2 `code_live` item executes safely under `grade_item_v2`
    real_cl_item = by_suite["code_live"][0]
    ok_real, _ = grade_lockbox_v2_item_unified(real_cl_item, "code_live", "<think>quick</think>\n```python\nprint(0)\n```")
    assert ok_real is False

    # Synthetic `code_live` item matching Lockbox V2 schema verifies BOTH pass & fail + `<think>` stripping!
    synth_cl_item = {
        "id": "lcb-synth-add",
        "category": "code_live",
        "suite": "code_live",
        "question": "Read two integers a and b and print a + b.",
        "gold": "",
        "meta": {
            "source": "LiveCodeBench-Synth",
            "starter_code": "",
            "metadata": {},
            "tests": [
                {"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
                {"input": "10 25\n", "output": "35\n", "testtype": "stdin"},
            ],
        },
    }
    good_resp = (
        "<think>\nWe just read two ints and print their sum.\n</think>\n"
        "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    )
    bad_resp = "<think>\nOops.\n</think>\n```python\nprint(999)\n```"
    ok_good, _ = grade_lockbox_v2_item_unified(synth_cl_item, "code_live", good_resp)
    ok_bad, _ = grade_lockbox_v2_item_unified(synth_cl_item, "code_live", bad_resp)
    assert ok_good is True
    assert ok_bad is False


def test_4_cache_reuse_validator_and_think_budget_resolver(tmp_path) -> None:
    """Verify strict ID + config validation for zero-redundancy cache reuse and auto think_budget resolution."""
    # 4a. Auto think_budget resolution
    b4c_p = str(tmp_path / "b4c.json")
    with open(b4c_p, "w", encoding="utf-8") as f:
        json.dump({"part1_budget_sweep": {"best_think_budget": 1792}}, f)
    tb, src = resolve_best_think_budget(b4c_p, cli_override=0, fallback=1280)
    assert tb == 1792 and "part1_budget_sweep" in src
    tb_cli, src_cli = resolve_best_think_budget(b4c_p, cli_override=768, fallback=1280)
    assert tb_cli == 768 and src_cli == "cli_override"
    tb_fb, src_fb = resolve_best_think_budget(str(tmp_path / "missing.json"), cli_override=0, fallback=1280)
    assert tb_fb == 1280 and src_fb == "fallback_default"

    # 4b. Construct verified mock b4c & b4d JSON payloads
    b4c_data = {
        "part2_train": {"lora_ckpt": "adapters/qwen35_budget_forced_think_b4c.pt"},
        "part3_eval": {
            "config": {"think_budget": 1280, "answer_budget": 512, "direct_max_new": 2048, "decoding": "greedy (T=0.0)"},
            "aime_24_25": {
                "n": 20,
                "arm1_base_direct_2k": {"n": 20, "elapsed_s": 100.0, "trunc_rate": 0.1},
                "arm2_base_budget_forced_think": {"n": 20, "elapsed_s": 120.0, "trunc_rate": 0.05},
                "arm3_trained_concise_think_lora": {"n": 20, "elapsed_s": 110.0, "trunc_rate": 0.05},
                "rows": [
                    {
                        "id": f"aime-{i}",
                        "arm1_ok": i % 2 == 0, "arm2_ok": i % 2 == 0, "arm3_ok": i < 12,
                        "arm1_pred": "1", "arm2_pred": "1", "arm3_pred": "1",
                        "arm1_toks": 1100, "arm2_toks": 1300, "arm3_toks": 1050,
                        "arm2_nat_close": False, "arm3_nat_close": True,
                        "arm2_forced": True, "arm3_forced": False,
                    }
                    for i in range(20)
                ],
            },
        },
    }
    b4d_data = {
        "bridge_train": {"ckpt": "adapters/qwen35_scaled_pingpong_v2_b4d.pt"},
        "eval_olympiad_physics": {
            "max_new": 2048,
            "tau_entropy": 0.65,
            "n": 50,
            "arm1_t1_base": {"n": 50, "decode_tok_s": 70.0, "total_elapsed_s": 200.0, "pct_tokens_gated_t2": 0.0},
            "arm3_t2_dual_bridge_entropy_gated": {"n": 50, "decode_tok_s": 58.0, "total_elapsed_s": 250.0, "pct_tokens_gated_t2": 22.5},
            "rows": [
                {
                    "id": f"phys-{i}",
                    "arm1_t1_base_ok": i < 25, "arm1_t1_base_pred": "3.14", "arm1_t1_base_toks": 800,
                    "arm3_t2_dual_bridge_entropy_gated_ok": i < 30, "arm3_t2_dual_bridge_entropy_gated_pred": "3.14",
                    "arm3_t2_dual_bridge_entropy_gated_toks": 820,
                }
                for i in range(50)
            ],
        },
    }

    # Exact prefix slice reuse: 30 olympiad_physics items from 50-item b4d eval -> 30/30 hit!
    phys_30 = [{"id": f"phys-{i}"} for i in range(30)]
    c_a4 = validate_and_load_cached_arm_rows(
        arm="arm4_pingpong_v2_entropy_gated", suite="olympiad_physics", target_items=phys_30,
        b4d_data=b4d_data, direct_max_new=2048, tau_entropy=0.65,
        bridge_ckpt_path=DEFAULT_BRIDGE_CKPT, bridge_loaded=True, reuse_cache=True,
    )
    assert len(c_a4["reused_by_id"]) == 30 and c_a4["missing_indices"] == [] and c_a4["cache_source"] == "b4d"
    assert c_a4["full_suite_meta"]["pct_tokens_gated_t2"] == 22.5

    # Partial prefix reuse: 20/30 AIME items reused from b4c, 10 missing!
    aime_30 = [{"id": f"aime-{i}"} for i in range(30)]
    c_a3 = validate_and_load_cached_arm_rows(
        arm="arm3_concise_think_lora", suite="aime_24_25", target_items=aime_30,
        b4c_data=b4c_data, think_budget=1280, answer_budget=512,
        lora_ckpt_path=DEFAULT_LORA_CKPT, lora_loaded=True, reuse_cache=True,
    )
    assert len(c_a3["reused_by_id"]) == 20 and c_a3["missing_indices"] == list(range(20, 30)) and c_a3["cache_source"] == "b4c"

    # Strict rejections:
    # 1. --no-reuse-cache
    c_off = validate_and_load_cached_arm_rows(
        arm="arm4_pingpong_v2_entropy_gated", suite="olympiad_physics", target_items=phys_30,
        b4d_data=b4d_data, reuse_cache=False,
    )
    assert len(c_off["reused_by_id"]) == 0 and len(c_off["missing_indices"]) == 30

    # 2. tau_entropy mismatch
    c_tau = validate_and_load_cached_arm_rows(
        arm="arm4_pingpong_v2_entropy_gated", suite="olympiad_physics", target_items=phys_30,
        b4d_data=b4d_data, tau_entropy=0.80, bridge_loaded=True, reuse_cache=True,
    )
    assert len(c_tau["reused_by_id"]) == 0

    # 3. think_budget mismatch
    c_tb = validate_and_load_cached_arm_rows(
        arm="arm3_concise_think_lora", suite="aime_24_25", target_items=aime_30,
        b4c_data=b4c_data, think_budget=1792, answer_budget=512, lora_loaded=True, reuse_cache=True,
    )
    assert len(c_tb["reused_by_id"]) == 0

    # 4. Missing adapter fallback active (`lora_loaded=False` / `bridge_loaded=False`)
    c_fb = validate_and_load_cached_arm_rows(
        arm="arm3_concise_think_lora", suite="aime_24_25", target_items=aime_30,
        b4c_data=b4c_data, think_budget=1280, answer_budget=512, lora_loaded=False, reuse_cache=True,
    )
    assert len(c_fb["reused_by_id"]) == 0

    # 5. arm5_unified_stack NEVER reuses b4c/b4d cache
    c_a5 = validate_and_load_cached_arm_rows(
        arm="arm5_unified_stack", suite="olympiad_physics", target_items=phys_30,
        b4c_data=b4c_data, b4d_data=b4d_data, reuse_cache=True,
    )
    assert len(c_a5["reused_by_id"]) == 0


def test_5_mcnemar_summary_builder_and_graceful_adapter_roundtrip(tmp_path) -> None:
    """Verify McNemar summary builder across all 4 suites (`n=140`) & 5 arms + adapter save/load round-trip."""
    arm_results: dict[str, dict[str, dict]] = {a: {} for a in ALL_ARMS}
    # Construct deterministic paired outcomes across all 140 items
    rates = {
        "arm1_base_direct_2k": 0.50,
        "arm2_base_budget_forced_think": 0.60,
        "arm3_concise_think_lora": 0.65,
        "arm4_pingpong_v2_entropy_gated": 0.55,
        "arm5_unified_stack": 0.75,
    }
    for suite in DEFAULT_SUITES:
        n = DEFAULT_SUITE_LIMITS[suite]
        for arm in ALL_ARMS:
            k_ok = int(round(n * rates[arm]))
            rows = [{"id": f"{suite}-{i}", "ok": i < k_ok, "n_tokens": 900, "truncated": False} for i in range(n)]
            arm_results[arm][suite] = summarize_arm_suite_rows(
                arm, suite, rows,
                agg_tok_s=65.0 if arm != "arm5_unified_stack" else 58.0,
                pct_tokens_gated_t2=24.0 if arm in ("arm4_pingpong_v2_entropy_gated", "arm5_unified_stack") else 0.0,
            )

    summ = build_unified_showdown_summary(arm_results, arms=ALL_ARMS, suites=DEFAULT_SUITES, peak_vram_mb=4680.5, elapsed_min=68.2)
    ov1 = summ["overall_by_arm"]["arm1_base_direct_2k"]
    ov5 = summ["overall_by_arm"]["arm5_unified_stack"]
    assert ov1["n_total"] == 140 and ov5["n_total"] == 140
    assert ov1["ok_total"] == 70 and ov5["ok_total"] == 104  # 25+15+15+15=70 vs 38+22+22+22=104
    vs1 = ov5["vs_arm1"]
    assert vs1["wins"] == ov5["ok_total"] - ov1["ok_total"] and vs1["losses"] == 0
    assert vs1["mcnemar_p"] == round(_exact_mcnemar_p(vs1["wins"], 0), 4)
    assert vs1["mcnemar_p"] < 1e-6
    assert "arm5_vs_arm3_concise_think_lora" in summ["arm5_pairwise_vs_constituents"]
    for a in ALL_ARMS:
        assert a in summ["markdown_table"]

    # Also verify exact paired McNemar formula directly
    ref = [{"id": f"x{i}", "ok": i < 4} for i in range(10)]
    cand = [{"id": f"x{i}", "ok": i < 9} for i in range(10)]
    pm = paired_mcnemar_vs_ref(ref, cand)
    assert pm["wins"] == 5 and pm["losses"] == 0 and abs(pm["mcnemar_p"] - round(2 * (0.5 ** 5), 4)) < 1e-6

    # Graceful missing-checkpoint fallback & real save/load round-trip on tiny Qwen3.5
    m1 = _make_tiny_qwen35_cpu(20271)
    loras1, st1 = attach_and_load_upper_lora_graceful(m1, str(tmp_path / "missing_lora.pt"), default_start_layer=4, default_rank=4, lora_dtype=torch.float32)
    assert st1["loaded"] is False
    pp1, bst1 = load_dual_pingpong_graceful(m1, str(tmp_path / "missing_bridge.pt"), tau_entropy=0.65, bridge_rank=16)
    assert bst1["loaded"] is False

    # Mutate & save both, then reload onto a fresh identical model and confirm bit-exact match!
    with torch.no_grad():
        for w in loras1:
            w.lora_b.fill_(0.03)
        pp1.bridge1.alpha.fill_(0.22)
        pp1.bridge2.alpha.fill_(-0.18)
    lora_p = str(tmp_path / "lora_rt.pt")
    bridge_p = str(tmp_path / "bridge_rt.pt")
    save_upper_loras(loras1, lora_p, {"start_layer": 4, "rank": 4, "alpha": 16.0})
    pp1.save(bridge_p)

    m2 = _make_tiny_qwen35_cpu(20271)
    loras2, st2 = attach_and_load_upper_lora_graceful(m2, lora_p, lora_dtype=torch.float32)
    pp2, bst2 = load_dual_pingpong_graceful(m2, bridge_p, tau_entropy=0.65)
    assert st2["loaded"] is True and bst2["loaded"] is True
    probe = torch.randint(3, 90, (1, 12))
    with torch.no_grad():
        err = float((pp1(probe, num_passes=2) - pp2(probe, num_passes=2)).abs().max().item())
        assert err == 0.0, f"Combined adapter reload drift: {err}"


def test_6_py_compile_and_cpu_smoke_subprocess() -> None:
    script_path = os.path.join(ROOT, "eval_track_b4e_unified_showdown.py")
    py_compile.compile(script_path, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1" if os.name == "nt" else ""
    proc = subprocess.run(
        [sys.executable, "-u", script_path, "--cpu-smoke"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"--cpu-smoke failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL STAGE N-9 (TRACK B-4e) UNIFIED SHOWDOWN PURE CPU-ONLY SMOKE CHECKS PASSED!" in proc.stdout
