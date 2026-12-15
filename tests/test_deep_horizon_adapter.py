"""0-GPU CPU unit & end-to-end smoke tests for Track I-8 (`eval_deep_horizon_adapter.py`)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import eval_deep_horizon_adapter as edh
from eval_deep_horizon_adapter import (
    DEFAULT_BASELINE_6144_PATHS,
    DEFAULT_LOOP_ADAPTER,
    DEFAULT_PREDS_MATH_L5,
    DEFAULT_PREDS_MMLU_PRO_STEM,
    build_cross_architecture_analysis,
    build_tiny_smoke_adapter_model,
    compute_two_stage_suite_trajectory,
    decode_continuation_vram_safe,
    detect_adapter_arch,
    is_stage1_truncated,
    is_stage2_truncated,
    load_and_verify_cached_6144_baseline,
    load_looped_adapter_auto,
    pool_two_stage_trajectories,
)
from eval_lockbox_v2 import load_sealed_lockbox_v2
from eval_selective_continuation_4096 import load_and_verify_cached_2048_baseline
from eval_verified_skill_compilation import _eos_and_pad
from multi_loop_qwen3 import MultiLoopPingPongQwen3
from pingpong_looped_qwen3 import PingPongLoopedQwen3


# ---------------------------------------------------------------------------
# Test 1: Exact 50/50 Alignment, 0 Regrade Mismatches & Exact >=2046t Truncated
#         Counts on Real Track I-7 `multiloop_nested_cross` 2,048t JSONLs
#         (22 math + 16 STEM = 38 items!), plus Real Adapter Arch & Track I-5 Baselines
# ---------------------------------------------------------------------------
def test_real_nested_cross_alignment_regrade_trunc_counts_and_baselines() -> None:
    by_suite = load_sealed_lockbox_v2(verify_seal=True)
    suite_items = {s: list(by_suite[s])[:50] for s in ("math_l5", "mmlu_pro_stem")}

    expected_nested = {
        "math_l5": {
            "path": os.path.join(ROOT, DEFAULT_PREDS_MATH_L5),
            "ok": 27,
            "n_truncated": 22,
            "n_finished": 28,
        },
        "mmlu_pro_stem": {
            "path": os.path.join(ROOT, DEFAULT_PREDS_MMLU_PRO_STEM),
            "ok": 32,
            "n_truncated": 16,
            "n_finished": 34,
        },
    }

    total_trunc = 0
    for suite, exp in expected_nested.items():
        path = exp["path"]
        assert os.path.exists(path), f"Missing real nested_cross 2048t JSONL: {path}"
        res = load_and_verify_cached_2048_baseline(
            path, suite_items[suite], suite=suite, trunc_threshold=2046, verify_regrade=True
        )
        assert res["n"] == 50, f"{suite}: expected n=50, got {res['n']}"
        assert res["exact_prefix_order_match"] is True, f"{suite}: prefix order mismatch"
        assert res["exact_full_order_match"] is True, f"{suite}: full order mismatch"
        assert res["regrade_mismatches"] == 0, f"{suite}: expected 0 regrade mismatches"
        assert res["ok"] == exp["ok"], f"{suite}: expected ok={exp['ok']}, got {res['ok']}"
        assert res["n_truncated"] == exp["n_truncated"], (
            f"{suite}: expected >=2046t truncated={exp['n_truncated']}, got {res['n_truncated']}"
        )
        assert res["n_finished"] == exp["n_finished"], (
            f"{suite}: expected finished={exp['n_finished']}, got {res['n_finished']}"
        )
        total_trunc += int(res["n_truncated"])

    assert total_trunc == 38, f"Expected 22 + 16 = 38 total truncated items, got {total_trunc}"

    # Verify real adapter architecture detection on BOTH Multi-Loop and Ping-Pong adapters
    nc_dir = os.path.join(ROOT, DEFAULT_LOOP_ADAPTER)
    assert os.path.exists(nc_dir), f"Missing nested_cross adapter dir: {nc_dir}"
    nc_info = detect_adapter_arch(nc_dir)
    assert nc_info["arch"] == "multi_loop_qwen3"
    assert nc_info["topology"] == "nested_cross"

    pp_dir = os.path.join(ROOT, "adapters", "coda_pingpong_rlvr_v1", "final")
    assert os.path.exists(pp_dir), f"Missing coda_pp_v1 adapter dir: {pp_dir}"
    pp_info = detect_adapter_arch(pp_dir)
    assert pp_info["arch"] == "pingpong_looped_qwen3"

    # Negative guards for detect_adapter_arch
    with tempfile.TemporaryDirectory() as td:
        try:
            detect_adapter_arch(td)
            raise AssertionError("Expected FileNotFoundError on missing loop_config.json")
        except FileNotFoundError:
            pass
        with open(os.path.join(td, "loop_config.json"), "w", encoding="utf-8") as f:
            json.dump({"arch": "unknown_arch_xyz"}, f)
        try:
            detect_adapter_arch(td)
            raise AssertionError("Expected ValueError on unsupported arch")
        except ValueError:
            pass

    # Verify all 4 real Track I-5 6,144t baselines align 50/50 with 0 regrade mismatches
    for bl_name, suite_map in DEFAULT_BASELINE_6144_PATHS.items():
        for suite, rel_p in suite_map.items():
            abs_p = os.path.join(ROOT, rel_p)
            assert os.path.exists(abs_p), f"Missing Track I-5 baseline {bl_name}/{suite}: {abs_p}"
            bl = load_and_verify_cached_6144_baseline(
                abs_p, suite_items[suite], suite=suite, trunc_threshold=6142, verify_regrade=True
            )
            assert bl["n"] == 50 and bl["regrade_mismatches"] == 0

    print(
        "[PASS] test_real_nested_cross_alignment_regrade_trunc_counts_and_baselines "
        "(math_l5: 27/50 ok, 22 trunc; mmlu_pro_stem: 32/50 ok, 16 trunc; total=38/100 trunc, 0 regrade mismatches)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Test 2: Both `multi_loop_qwen3` & `pingpong_looped_qwen3` Auto-Dispatch,
#         CUDA OOM -> Dynamic Fallback, and 2-Stage `2k -> 4k -> 6k` Cost & Cascade Accounting
# ---------------------------------------------------------------------------
def test_arch_dispatch_oom_fallback_and_two_stage_cascade_accounting() -> None:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    # 2A. Save & auto-reload BOTH architectures via `load_looped_adapter_auto` on CPU
    ml_model, tok, _ = build_tiny_smoke_adapter_model(arch="multi_loop_qwen3", topology="nested_cross", seed=2026)
    pp_model, _, _ = build_tiny_smoke_adapter_model(arch="pingpong_looped_qwen3", seed=2026)
    eos_ids, pad_id = _eos_and_pad(tok)

    with tempfile.TemporaryDirectory() as td:
        ml_dir = os.path.join(td, "ml_adapter")
        pp_dir = os.path.join(td, "pp_adapter")
        ml_model.save_loop_adapter(ml_dir)
        pp_model.save_loop_adapter(pp_dir)

        tiny_cfg = Qwen3Config(
            vocab_size=len(tok),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=2048,
        )
        fresh_base_1 = Qwen3ForCausalLM(tiny_cfg).eval()
        loaded_ml, info_ml = load_looped_adapter_auto(fresh_base_1, ml_dir, num_passes=3, omega=0.15)
        assert isinstance(loaded_ml, MultiLoopPingPongQwen3)
        assert info_ml["arch"] == "multi_loop_qwen3" and info_ml["topology"] == "nested_cross"
        assert loaded_ml.cfg.num_passes == 3 and abs(loaded_ml.cfg.loop_cd_omega - 0.15) < 1e-6

        fresh_base_2 = Qwen3ForCausalLM(tiny_cfg).eval()
        loaded_pp, info_pp = load_looped_adapter_auto(fresh_base_2, pp_dir, num_passes=3, omega=0.15)
        assert isinstance(loaded_pp, PingPongLoopedQwen3)
        assert info_pp["arch"] == "pingpong_looped_qwen3"
        assert loaded_pp.cfg.num_passes == 3 and abs(loaded_pp.cfg.loop_cd_omega - 0.15) < 1e-6

    # 2B. Live CPU decode dispatch on BOTH architectures
    prefix = tok.encode("Solve x + 2 = 5.", add_special_tokens=False)
    gen_ml = decode_continuation_vram_safe(
        ml_model,
        prefix,
        arch="multi_loop_qwen3",
        extra_tokens=4,
        num_passes=3,
        omega=0.15,
        spec_k=4,
        eos_ids=eos_ids,
        pad_id=pad_id,
        use_cudagraph=False,
        item_id="unit-ml",
    )
    assert gen_ml["decode_engine"] == "multiloop_generate"
    assert gen_ml["acceptance_rate"] is None
    assert gen_ml["oom_fallback_to_dynamic"] is False
    assert 1 <= len(gen_ml["raw_new_ids"]) <= 4

    gen_pp = decode_continuation_vram_safe(
        pp_model,
        prefix,
        arch="pingpong_looped_qwen3",
        extra_tokens=4,
        num_passes=3,
        omega=0.15,
        spec_k=3,
        eos_ids=eos_ids,
        pad_id=pad_id,
        use_cudagraph=False,
        item_id="unit-pp",
    )
    assert gen_pp["decode_engine"] == "self_speculative"
    assert gen_pp["acceptance_rate"] is not None
    assert gen_pp["n_drafted"] > 0
    assert gen_pp["oom_fallback_to_dynamic"] is False
    assert 1 <= len(gen_pp["raw_new_ids"]) <= 4

    # 2C. CUDA OOM -> LoopedDynamicCache fallback on BOTH `multi_loop_qwen3` AND `pingpong_looped_qwen3`
    ml_cg_calls: list[bool] = []

    class _FakeMultiLoopModel:
        def parameters(self):
            return iter([torch.zeros(1)])

        def generate(self, *, input_ids, use_cudagraph, **kwargs):
            ml_cg_calls.append(bool(use_cudagraph))
            if use_cudagraph:
                raise torch.cuda.OutOfMemoryError("Simulated OOM in MultiLoop LoopedStaticCache")
            new_toks = torch.tensor([[10, 11, 12]], dtype=torch.long)
            return torch.cat([input_ids, new_toks], dim=-1)

    oom_ml = decode_continuation_vram_safe(
        _FakeMultiLoopModel(),
        [1, 2, 3],
        arch="multi_loop_qwen3",
        extra_tokens=3,
        num_passes=3,
        omega=0.15,
        spec_k=6,
        eos_ids=eos_ids,
        pad_id=pad_id,
        use_cudagraph=True,
        item_id="oom-ml",
        _force_cudagraph_flag=True,
    )
    assert ml_cg_calls == [True, False]
    assert oom_ml["oom_fallback_to_dynamic"] is True
    assert oom_ml["used_cudagraph"] is False
    assert oom_ml["raw_new_ids"] == [10, 11, 12]

    pp_cg_calls: list[bool] = []
    orig_spec_fn = edh.generate_self_speculative

    def _fake_self_spec(model, inp, *, use_cudagraph, **kwargs):
        pp_cg_calls.append(bool(use_cudagraph))
        if use_cudagraph:
            raise torch.cuda.OutOfMemoryError("Simulated OOM in PingPong LoopedStaticCache")
        new_toks = torch.tensor([[20, 21]], dtype=torch.long)
        return {
            "sequences": torch.cat([inp, new_toks], dim=-1),
            "n_drafted": 4,
            "n_accepted_draft": 3,
            "n_verify_calls": 1,
            "acceptance_rate": 0.75,
            "wall_s": 0.05,
            "used_cudagraph": False,
        }

    edh.generate_self_speculative = _fake_self_spec
    try:
        oom_pp = decode_continuation_vram_safe(
            _FakeMultiLoopModel(),
            [1, 2, 3],
            arch="pingpong_looped_qwen3",
            extra_tokens=2,
            num_passes=3,
            omega=0.15,
            spec_k=6,
            eos_ids=eos_ids,
            pad_id=pad_id,
            use_cudagraph=True,
            item_id="oom-pp",
            _force_cudagraph_flag=True,
        )
    finally:
        edh.generate_self_speculative = orig_spec_fn

    assert pp_cg_calls == [True, False]
    assert oom_pp["oom_fallback_to_dynamic"] is True
    assert oom_pp["used_cudagraph"] is False
    assert oom_pp["acceptance_rate"] == 0.75
    assert oom_pp["raw_new_ids"] == [20, 21]

    # 2D. Stage truncation predicates & 2-stage 2k -> 4k -> 6k trajectory + cross-arch cascade accounting
    assert is_stage1_truncated({"n_tokens": 2045}, 2046) is False
    assert is_stage1_truncated({"n_tokens": 2046}, 2046) is True
    assert is_stage1_truncated({"n_tokens": 2048}, 2046) is True
    assert is_stage2_truncated({"n_tokens": 4093, "hit_eos": False, "still_truncated_4096": False}, 4094) is False
    assert is_stage2_truncated({"n_tokens": 4094, "hit_eos": False, "still_truncated_4096": True}, 4094) is True
    assert is_stage2_truncated({"n_tokens": 4096, "hit_eos": True, "still_truncated_4096": False}, 4094) is False
    assert is_stage2_truncated({"n_tokens": 4094}, 4094) is True

    items = [{"id": f"m-{i}", "subfamily": "math_l5"} for i in range(5)]
    # m-0: finished @ 2k (1000t, ok) -> skipped S1 & S2
    # m-1: trunc @ 2k (2048t, wrong) -> rescued S1 (3200t, ok, hit_eos) -> skipped S2
    # m-2: trunc @ 2k (2048t, wrong) -> trunc S1 (4096t, wrong) -> rescued S2 (5100t, ok, hit_eos)
    # m-3: trunc @ 2k (2048t, wrong) -> trunc S1 (4096t, wrong) -> trunc S2 (6144t, ok WITH valid \boxed{9})
    # m-4: trunc @ 2k (2048t, wrong) -> trunc S1 (4096t, wrong) -> trunc S2 (6144t, wrong NO answer -> fallback!)
    s1_recs = [
        {"id": "m-0", "subfamily": "math_l5", "tokens_2048": 1000, "extra_tokens_4096": 0, "n_tokens": 1000, "was_truncated_2048": False, "still_truncated_4096": False, "was_continued": False, "hit_eos": True, "correct_2048": True, "correct": True, "ans_key": "1", "response": "\\boxed{1}"},
        {"id": "m-1", "subfamily": "math_l5", "tokens_2048": 2048, "extra_tokens_4096": 1152, "n_tokens": 3200, "was_truncated_2048": True, "still_truncated_4096": False, "was_continued": True, "hit_eos": True, "correct_2048": False, "correct": True, "ans_key": "2", "response": "\\boxed{2}", "wall_s": 10.0},
        {"id": "m-2", "subfamily": "math_l5", "tokens_2048": 2048, "extra_tokens_4096": 2048, "n_tokens": 4096, "was_truncated_2048": True, "still_truncated_4096": True, "was_continued": True, "hit_eos": False, "correct_2048": False, "correct": False, "ans_key": "", "response": "step 2...", "wall_s": 20.0},
        {"id": "m-3", "subfamily": "math_l5", "tokens_2048": 2048, "extra_tokens_4096": 2048, "n_tokens": 4096, "was_truncated_2048": True, "still_truncated_4096": True, "was_continued": True, "hit_eos": False, "correct_2048": False, "correct": False, "ans_key": "", "response": "step 3...", "wall_s": 20.0},
        {"id": "m-4", "subfamily": "math_l5", "tokens_2048": 2048, "extra_tokens_4096": 2048, "n_tokens": 4096, "was_truncated_2048": True, "still_truncated_4096": True, "was_continued": True, "hit_eos": False, "correct_2048": False, "correct": False, "ans_key": "", "response": "step 4...", "wall_s": 20.0},
    ]
    s2_recs = [
        {"id": "m-0", "subfamily": "math_l5", "tokens_2048": 1000, "extra_tokens_4096": 0, "tokens_4096": 1000, "extra_tokens_6144": 0, "n_tokens": 1000, "was_truncated_2048": False, "was_truncated_4096": False, "still_truncated_6144": False, "was_continued_stage1": False, "was_continued_stage2": False, "hit_eos": True, "correct_2048": True, "correct_4096": True, "correct": True, "ans_key": "1", "response": "\\boxed{1}"},
        {"id": "m-1", "subfamily": "math_l5", "tokens_2048": 2048, "extra_tokens_4096": 1152, "tokens_4096": 3200, "extra_tokens_6144": 0, "n_tokens": 3200, "was_truncated_2048": True, "was_truncated_4096": False, "still_truncated_6144": False, "was_continued_stage1": True, "was_continued_stage2": False, "hit_eos": True, "correct_2048": False, "correct_4096": True, "correct": True, "ans_key": "2", "response": "\\boxed{2}"},
        {"id": "m-2", "subfamily": "math_l5", "tokens_2048": 2048, "extra_tokens_4096": 2048, "tokens_4096": 4096, "extra_tokens_6144": 1004, "n_tokens": 5100, "was_truncated_2048": True, "was_truncated_4096": True, "still_truncated_6144": False, "was_continued_stage1": True, "was_continued_stage2": True, "hit_eos": True, "correct_2048": False, "correct_4096": False, "correct": True, "ans_key": "3", "response": "\\boxed{3}", "wall_s": 10.0},
        {"id": "m-3", "subfamily": "math_l5", "tokens_2048": 2048, "extra_tokens_4096": 2048, "tokens_4096": 4096, "extra_tokens_6144": 2048, "n_tokens": 6144, "was_truncated_2048": True, "was_truncated_4096": True, "still_truncated_6144": True, "was_continued_stage1": True, "was_continued_stage2": True, "hit_eos": False, "correct_2048": False, "correct_4096": False, "correct": True, "ans_key": "9", "response": "Thus \\boxed{9} and checking...", "wall_s": 20.0},
        {"id": "m-4", "subfamily": "math_l5", "tokens_2048": 2048, "extra_tokens_4096": 2048, "tokens_4096": 4096, "extra_tokens_6144": 2048, "n_tokens": 6144, "was_truncated_2048": True, "was_truncated_4096": True, "still_truncated_6144": True, "was_continued_stage1": True, "was_continued_stage2": True, "hit_eos": False, "correct_2048": False, "correct_4096": False, "correct": False, "ans_key": "", "response": "Wait let us expand x + y =", "wall_s": 20.0, "oom_fallback_to_dynamic": True},
    ]

    traj = compute_two_stage_suite_trajectory(
        suite="math_l5",
        arch="multi_loop_qwen3",
        topology="nested_cross",
        items=items,
        stage1_records=s1_recs,
        stage2_records=s2_recs,
        stage1_trunc_threshold=2046,
        stage1_extra=2048,
        stage2_trunc_threshold=4094,
        stage2_extra=2048,
    )
    assert traj["ok_2048"] == 1 and traj["ok_4096"] == 2 and traj["ok_6144"] == 4
    assert traj["wins_2048_to_4096"] == 1 and traj["losses_2048_to_4096"] == 0
    assert traj["wins_4096_to_6144"] == 2 and traj["losses_4096_to_6144"] == 0
    assert traj["wins_2048_to_6144"] == 3 and traj["losses_2048_to_6144"] == 0
    assert abs(traj["mcnemar_p_2048_to_6144"] - (2.0 * (0.5 ** 3))) < 1e-6
    assert traj["n_truncated_2048"] == 4 and traj["n_truncated_4096"] == 3 and traj["n_still_truncated_6144"] == 2
    assert traj["finished_precision_6144"] == 1.0  # 3/3 finished items correct
    assert traj["stage1_continued_items"] == 4 and traj["stage2_continued_items"] == 3
    assert traj["total_oom_fallbacks"] == 1

    exp_2k = 1000 + 4 * 2048
    exp_4k = 1000 + 3200 + 3 * 4096
    exp_6k = 1000 + 3200 + 5100 + 6144 + 6144
    assert traj["total_tokens_2048"] == exp_2k
    assert traj["total_tokens_4096"] == exp_4k
    assert traj["total_tokens_6144"] == exp_6k
    assert abs(traj["cost_vs_2048"] - round(exp_6k / exp_2k, 4)) < 1e-6

    pooled = pool_two_stage_trajectories({"math_l5": traj}, ["math_l5"])
    assert pooled["ok_6144"] == 4 and pooled["total_tokens_6144"] == exp_6k

    # Cross-Architecture Zero-Oracle Cascades
    coda_rows = [
        {"id": "m-0", "n_tokens": 6144, "tokens_2048": 2048, "correct_2048": False, "correct": False, "ans_key": "", "response": "incomplete..."},  # Coda trunc -> fallback to Adapter (m-0 ok!)
        {"id": "m-1", "n_tokens": 1200, "tokens_2048": 1200, "correct_2048": False, "correct": False, "ans_key": "0", "response": "\\boxed{0}"},    # Coda fin wrong -> NO fallback!
        {"id": "m-2", "n_tokens": 2000, "tokens_2048": 2000, "correct_2048": True, "correct": True, "ans_key": "3", "response": "\\boxed{3}"},
        {"id": "m-3", "n_tokens": 2500, "tokens_2048": 2048, "correct_2048": False, "correct": True, "ans_key": "9", "response": "\\boxed{9}"},
        {"id": "m-4", "n_tokens": 1800, "tokens_2048": 1800, "correct_2048": True, "correct": True, "ans_key": "5", "response": "\\boxed{5}"},      # Rescues Adapter's m-4!
    ]
    base_rows = [
        {"id": "m-0", "n_tokens": 900, "tokens_2048": 900, "correct_2048": True, "correct": True, "ans_key": "1", "response": "\\boxed{1}"},
        {"id": "m-1", "n_tokens": 1500, "tokens_2048": 1500, "correct_2048": False, "correct": False, "ans_key": "0", "response": "\\boxed{0}"},
        {"id": "m-2", "n_tokens": 6144, "tokens_2048": 2048, "correct_2048": False, "correct": False, "ans_key": "", "response": "cut off"},
        {"id": "m-3", "n_tokens": 3000, "tokens_2048": 2048, "correct_2048": False, "correct": False, "ans_key": "0", "response": "\\boxed{0}"},
        {"id": "m-4", "n_tokens": 2200, "tokens_2048": 2048, "correct_2048": False, "correct": True, "ans_key": "5", "response": "\\boxed{5}"},     # Rescues Adapter's m-4!
    ]

    ca = build_cross_architecture_analysis(
        suites=["math_l5"],
        suite_items={"math_l5": items},
        adapter_preds_6144={"math_l5": s2_recs},
        adapter_name="nested_cross",
        budget_6144_trunc=6142,
        coda_pp_v1_baselines={"math_l5": {"aligned_rows": coda_rows}},
        base_t1_baselines={"math_l5": {"aligned_rows": base_rows}},
    )
    # Head-to-head: Coda=3/5 vs Adapter=4/5 (+2/-1, Union=5/5)
    h_coda = ca["head_to_head_vs_coda_pp_v1_6144"]["math_l5"]
    assert h_coda["baseline_ok"] == 3 and h_coda["adapter_ok"] == 4 and h_coda["union_oracle_ok"] == 5
    assert h_coda["wins"] == 2 and h_coda["losses"] == 1

    # Coda-PP-v1 -> Adapter: m-0 falls back to Adapter (+1 -> 4/5); m-1 finished so stays wrong; total fb tokens = 1000
    c2a = ca["cascade_coda_pp_v1_to_adapter"]["math_l5"]
    assert c2a["ok"] == 4 and c2a["union_oracle_ok"] == 5 and c2a["n_fallback"] == 1
    assert c2a["total_fallback_tokens_paid"] == 1000

    # Adapter -> Coda-PP-v1: m-3 trunc WITH valid \boxed{9} -> NO fallback! m-4 trunc NO ans -> falls back to Coda (+1 -> 5/5)!
    a2c = ca["cascade_adapter_to_coda_pp_v1"]["math_l5"]
    assert a2c["ok"] == 5 and a2c["union_oracle_ok"] == 5
    assert a2c["n_primary_finished"] == 3 and a2c["n_primary_trunc_valid_ans"] == 1 and a2c["n_fallback"] == 1
    assert a2c["total_fallback_tokens_paid"] == 1800
    assert a2c["total_cascade_tokens"] == exp_6k + 1800

    # Adapter -> Base: m-4 falls back to Base (+1 -> 5/5), paying 2200 Base tokens
    a2b = ca["cascade_adapter_to_base"]["math_l5"]
    assert a2b["ok"] == 5 and a2b["n_fallback"] == 1 and a2b["total_fallback_tokens_paid"] == 2200

    print("[PASS] test_arch_dispatch_oom_fallback_and_two_stage_cascade_accounting", flush=True)


# ---------------------------------------------------------------------------
# Test 3: End-to-End CPU `--tiny-smoke` (`nested_cross` 2-Stage + `--resume`
#         Bit-Exactness + Full JSON Schema)
# ---------------------------------------------------------------------------
def test_end_to_end_cpu_tiny_smoke_nested_cross_resume_and_schema() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "deep_horizon_smoke.json")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""

        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_deep_horizon_adapter.py"),
            "--tiny-smoke",
            "--suites",
            "math_l5,mmlu_pro_stem",
            "--n-test",
            "3",
            "--out",
            out_json,
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, (
            f"--tiny-smoke failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert os.path.exists(out_json), "Expected summary JSON output!"

        data = json.load(open(out_json, encoding="utf-8"))
        assert data["experiment"] == "Track_I8_Deep_Horizon_Adapter_6144"
        assert data["tiny_smoke"] is True
        assert data["arch"] == "multi_loop_qwen3"
        assert data["topology"] == "nested_cross"
        assert data["suites"] == ["math_l5", "mmlu_pro_stem"]
        assert data["total_truncated_items_at_2048"] == 2  # 1 per suite

        required_traj_keys = {
            "ok_2048", "acc_2048", "ok_4096", "acc_4096", "ok_6144", "acc_6144",
            "mcnemar_2048_to_4096", "mcnemar_4096_to_6144", "mcnemar_2048_to_6144",
            "n_truncated_2048", "n_truncated_4096", "n_still_truncated_6144",
            "finished_precision_2048", "finished_precision_4096", "finished_precision_6144",
            "cost_4096_vs_2048", "cost_vs_2048", "stage1_continued_items", "stage2_continued_items",
            "total_oom_fallbacks", "peak_vram_mb", "max_post_gc_vram_mb",
            "stage1_ckpt_jsonl", "preds_4096_jsonl", "stage2_ckpt_jsonl", "preds_6144_jsonl",
        }
        orig_preds_6144_text: dict[str, str] = {}
        for s in ("math_l5", "mmlu_pro_stem"):
            tr = data["trajectory"][s]
            missing_k = required_traj_keys - set(tr.keys())
            assert not missing_k, f"{s} trajectory missing keys: {missing_k}"
            assert tr["n"] == 3 and tr["regrade_mismatches_2048"] == 0
            assert tr["n_truncated_2048"] == 1
            assert tr["stage1_continued_items"] == 1 and tr["stage1_skipped_items"] == 2
            assert tr["stage2_continued_items"] == 1 and tr["stage2_skipped_items"] == 2
            assert tr["per_item"][0]["extra_tokens_4096"] == 0 and tr["per_item"][0]["extra_tokens_6144"] == 0
            assert tr["per_item"][1]["extra_tokens_4096"] > 0 and tr["per_item"][1]["extra_tokens_6144"] > 0
            assert tr["per_item"][2]["extra_tokens_4096"] == 0 and tr["per_item"][2]["extra_tokens_6144"] == 0
            for fp in (tr["stage1_ckpt_jsonl"], tr["preds_4096_jsonl"], tr["stage2_ckpt_jsonl"], tr["preds_6144_jsonl"]):
                assert os.path.exists(fp), f"Missing output file: {fp}"
                assert len([ln for ln in open(fp, encoding="utf-8") if ln.strip()]) == 3
            orig_preds_6144_text[s] = open(tr["preds_6144_jsonl"], encoding="utf-8").read()

        assert "combined" in data["trajectory"]
        assert data["trajectory"]["combined"]["n"] == 6

        # Verify ALL cross-architecture head-to-head + 3 directional cascade blocks
        ca = data["cross_architecture"]
        assert ca is not None
        for h_key in ("head_to_head_vs_coda_pp_v1_6144", "head_to_head_vs_base_t1_6144"):
            blk = ca[h_key]
            assert blk is not None
            for sk in ("math_l5", "mmlu_pro_stem", "combined"):
                assert sk in blk
                assert blk[sk]["union_oracle_ok"] >= max(blk[sk]["baseline_ok"], blk[sk]["adapter_ok"])

        for c_key in (
            "cascade_coda_pp_v1_to_adapter",
            "cascade_adapter_to_coda_pp_v1",
            "cascade_adapter_to_base",
        ):
            blk = ca[c_key]
            assert blk is not None
            for sk in ("math_l5", "mmlu_pro_stem", "combined"):
                assert sk in blk
                e = blk[sk]
                assert e["ok"] <= e["union_oracle_ok"]
                assert "vs_primary_6144" in e and "cost_vs_primary_2048" in e
            assert blk["combined"]["n"] == 6

        # Partial checkpoint resume test across BOTH Stage 1 & Stage 2 -> bit-exact match!
        s1_ckpt_math = data["trajectory"]["math_l5"]["stage1_ckpt_jsonl"]
        s2_ckpt_math = data["trajectory"]["math_l5"]["stage2_ckpt_jsonl"]
        s2_ckpt_stem = data["trajectory"]["mmlu_pro_stem"]["stage2_ckpt_jsonl"]

        for ck_p in (s1_ckpt_math, s2_ckpt_math):
            lines = [ln for ln in open(ck_p, encoding="utf-8") if ln.strip()]
            with open(ck_p, "w", encoding="utf-8") as f:
                f.write(lines[0] + "\n")
        os.remove(s2_ckpt_stem)

        proc2 = subprocess.run(cmd + ["--resume"], env=env, capture_output=True, text=True, timeout=180)
        assert proc2.returncode == 0, (
            f"--tiny-smoke --resume failed (rc={proc2.returncode}):\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
        )
        data2 = json.load(open(out_json, encoding="utf-8"))
        assert data2["trajectory"]["math_l5"]["stage1_resumed_items"] == 1
        assert data2["trajectory"]["math_l5"]["stage2_resumed_items"] == 1
        assert data2["trajectory"]["mmlu_pro_stem"]["stage1_resumed_items"] == 3
        assert data2["trajectory"]["mmlu_pro_stem"]["stage2_resumed_items"] == 0

        for s in ("math_l5", "mmlu_pro_stem"):
            assert data2["trajectory"][s]["correct_vec_4096"] == data["trajectory"][s]["correct_vec_4096"]
            assert data2["trajectory"][s]["correct_vec_6144"] == data["trajectory"][s]["correct_vec_6144"]
            assert data2["trajectory"][s]["total_tokens_4096"] == data["trajectory"][s]["total_tokens_4096"]
            assert data2["trajectory"][s]["total_tokens_6144"] == data["trajectory"][s]["total_tokens_6144"]
            resumed_text = open(data2["trajectory"][s]["preds_6144_jsonl"], encoding="utf-8").read()
            assert resumed_text == orig_preds_6144_text[s], f"Resumed 6144 preds differ on {s}!"

        for c_key in (
            "cascade_coda_pp_v1_to_adapter",
            "cascade_adapter_to_coda_pp_v1",
            "cascade_adapter_to_base",
        ):
            assert data2["cross_architecture"][c_key]["combined"]["ok"] == data["cross_architecture"][c_key]["combined"]["ok"]
            assert (
                data2["cross_architecture"][c_key]["combined"]["total_cascade_tokens"]
                == data["cross_architecture"][c_key]["combined"]["total_cascade_tokens"]
            )

    print("[PASS] test_end_to_end_cpu_tiny_smoke_nested_cross_resume_and_schema", flush=True)


def main() -> None:
    test_real_nested_cross_alignment_regrade_trunc_counts_and_baselines()
    test_arch_dispatch_oom_fallback_and_two_stage_cascade_accounting()
    test_end_to_end_cpu_tiny_smoke_nested_cross_resume_and_schema()
    print("\nALL 3 TRACK I-8 CPU TEST SUITES PASSED!", flush=True)


if __name__ == "__main__":
    main()
