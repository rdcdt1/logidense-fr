"""0-GPU CPU unit & end-to-end smoke tests for Track I-1 (`eval_recursive_bootstrap_t3.py`)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from adaptive_reverse_inference import generate_self_speculative
from eval_lockbox_v2 import load_sealed_lockbox_v2
from eval_recursive_bootstrap_t3 import (
    DEFAULT_CACHED_T3_BASELINES,
    load_and_verify_cached_t3_baseline,
    load_saved_overlay,
    save_bf16_overlay,
)
from eval_verified_skill_compilation import _detach_plastic_overlay, build_tiny_smoke_model_and_cache
from living_plastic_weights import LivingPlasticConfig, LivingPlasticOverlay


def test_self_spec_vs_eager_t3_bit_exact_with_active_plastic_overlay() -> None:
    """Verify bit-exact greedy token parity between `generate_self_speculative` (`T=1 -> T=3`)
    and eager `model.generate(num_passes=3)` WITH `LivingPlasticOverlay` active and non-zero weights!
    """
    model, tok, _ = build_tiny_smoke_model_and_cache(seed=2026)

    # Wrap BOTH core layers (1, 2, which hold PassGatedLoRALinear) AND coda layer (3)!
    pcfg = LivingPlasticConfig(
        rank=4,
        alpha=8.0,
        layer_start=1,
        layer_end=4,
        targets=("o_proj", "down_proj"),
    )
    overlay = LivingPlasticOverlay(model, cfg=pcfg)
    with torch.no_grad():
        g = torch.Generator().manual_seed(777)
        for mod in overlay.plastic_modules.values():
            mod.plastic_b.copy_(torch.randn(mod.plastic_b.shape, generator=g, dtype=mod.plastic_b.dtype) * 0.35)
    assert overlay.total_delta_norm() > 1.0, "Expected non-zero plastic delta_norm!"

    prompt_ids = torch.tensor(
        [tok.encode("Compute 17 * 6 + 4 step by step.", add_special_tokens=False)[:16]],
        dtype=torch.long,
    )
    max_new = 18
    omega = 0.15

    # 1. Confirm plastic weights genuinely change T=3 logits when toggled active=True vs active=False
    with torch.no_grad():
        overlay.set_active(False)
        lg_off = model(input_ids=prompt_ids, use_cache=False, num_passes=3, loop_cd_omega=omega)["logits"]
        overlay.set_active(True)
        lg_on = model(input_ids=prompt_ids, use_cache=False, num_passes=3, loop_cd_omega=omega)["logits"]
        max_diff = float((lg_on.float() - lg_off.float()).abs().max().item())
        assert max_diff > 1e-2, f"Expected active plastic weights to alter T=3 logits, got max_diff={max_diff}"

    # 2. Bit-exact greedy token parity: generate_self_speculative vs model.generate(num_passes=3)
    overlay.set_active(True)
    with torch.no_grad():
        eager_ids = model.generate(
            input_ids=prompt_ids,
            max_new_tokens=max_new,
            num_passes=3,
            loop_cd_omega=omega,
            temperature=0.0,
            eos_token_id=[],
            use_cudagraph=False,
        )
        spec_res = generate_self_speculative(
            model,
            prompt_ids,
            max_new_tokens=max_new,
            num_passes=3,
            spec_k=4,
            loop_cd_omega=omega,
            eos_token_id=[],
            use_cudagraph=False,
        )
        spec_ids = spec_res["sequences"]

    assert eager_ids.shape == spec_ids.shape, f"Shape mismatch: eager={eager_ids.shape} vs spec={spec_ids.shape}"
    assert torch.equal(eager_ids, spec_ids), (
        f"Token mismatch with active LivingPlasticOverlay!\n"
        f"eager={eager_ids[0].tolist()}\n"
        f"spec ={spec_ids[0].tolist()}"
    )
    assert spec_res["n_generated"] == max_new
    assert spec_res["n_verify_calls"] > 0

    # 3. Verify BF16 save -> detach -> reload preserves exact BF16 weights & identical T=3 generation
    with tempfile.TemporaryDirectory() as td:
        with torch.no_grad():
            for mod in overlay.plastic_modules.values():
                mod.plastic_a.copy_(mod.plastic_a.to(torch.bfloat16).to(mod.plastic_a.dtype))
                mod.plastic_b.copy_(mod.plastic_b.to(torch.bfloat16).to(mod.plastic_b.dtype))
        meta = save_bf16_overlay(overlay, td)
        assert meta["format"] == "living_plastic_bf16_v1"
        assert meta["bf16_bytes"] == overlay.param_count() * 2

        ref_ids = generate_self_speculative(
            model,
            prompt_ids,
            max_new_tokens=10,
            num_passes=3,
            spec_k=4,
            loop_cd_omega=omega,
            eos_token_id=[],
            use_cudagraph=False,
        )["sequences"]

        _detach_plastic_overlay(overlay)
        ov_reloaded, reload_summary = load_saved_overlay(model, tok, td)
        assert reload_summary["precision"] == "bf16"
        assert reload_summary["size_bytes"] == meta["bf16_bytes"]
        ov_reloaded.set_active(True)
        reloaded_ids = generate_self_speculative(
            model,
            prompt_ids,
            max_new_tokens=10,
            num_passes=3,
            spec_k=4,
            loop_cd_omega=omega,
            eos_token_id=[],
            use_cudagraph=False,
        )["sequences"]
        assert torch.equal(ref_ids, reloaded_ids), "BF16 reload produced different T=3 tokens!"
        _detach_plastic_overlay(ov_reloaded)


def test_exact_50_of_50_cached_t3_baseline_alignment() -> None:
    """Verify exact 50/50 ID-order alignment against real cached Coda-PP-v1 T=3 baselines
    (`math_l5`: 31/50 = 62.0%, `mmlu_pro_stem`: 29/50 = 58.0%) + error guards.
    """
    by_suite = load_sealed_lockbox_v2(verify_seal=True)

    # 1. Real math_l5 champion baseline: 31/50 = 62.0%
    math_path = os.path.join(ROOT, DEFAULT_CACHED_T3_BASELINES["math_l5"])
    assert os.path.exists(math_path), f"Expected cached math_l5 T=3 baseline at {math_path}"
    math_res = load_and_verify_cached_t3_baseline(
        math_path, by_suite["math_l5"], suite="math_l5", max_new_tokens=2048
    )
    assert math_res["n"] == 50, f"Expected 50 math_l5 items, got {math_res['n']}"
    assert math_res["ok"] == 31, f"Expected 31/50 math_l5 ok, got {math_res['ok']}"
    assert abs(math_res["acc"] - 0.62) < 1e-6
    assert math_res["exact_prefix_order_match"] is True
    assert math_res["exact_full_order_match"] is True

    # 2. Real mmlu_pro_stem baseline: 29/50 = 58.0%
    mmlu_path = os.path.join(ROOT, DEFAULT_CACHED_T3_BASELINES["mmlu_pro_stem"])
    assert os.path.exists(mmlu_path), f"Expected cached mmlu_pro_stem T=3 baseline at {mmlu_path}"
    mmlu_res = load_and_verify_cached_t3_baseline(
        mmlu_path, by_suite["mmlu_pro_stem"], suite="mmlu_pro_stem", max_new_tokens=2048
    )
    assert mmlu_res["n"] == 50, f"Expected 50 mmlu_pro_stem items, got {mmlu_res['n']}"
    assert mmlu_res["ok"] == 29, f"Expected 29/50 mmlu_pro_stem ok, got {mmlu_res['ok']}"
    assert abs(mmlu_res["acc"] - 0.58) < 1e-6
    assert mmlu_res["exact_prefix_order_match"] is True
    assert mmlu_res["exact_full_order_match"] is True
    assert len(mmlu_res["by_subfamily"]) == 5

    # 3. Negative checks: wrong suite, missing ID, duplicate ID must raise ValueError
    try:
        load_and_verify_cached_t3_baseline(math_path, by_suite["mmlu_pro_stem"], suite="mmlu_pro_stem")
        raise AssertionError("Expected ValueError when passing math_l5 JSONL for mmlu_pro_stem")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory() as td:
        p_dup = os.path.join(td, "dup.jsonl")
        with open(p_dup, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": "a", "suite": "math_l5", "correct": True, "n_tokens": 10}) + "\n")
            f.write(json.dumps({"id": "a", "suite": "math_l5", "correct": False, "n_tokens": 10}) + "\n")
        try:
            load_and_verify_cached_t3_baseline(p_dup, [{"id": "a"}], suite="math_l5")
            raise AssertionError("Expected ValueError on duplicate ID")
        except ValueError:
            pass


def test_end_to_end_cpu_tiny_smoke() -> None:
    """End-to-end 0-GPU CPU execution of `eval_recursive_bootstrap_t3.py --tiny-smoke` (incl. save/load overlay)."""
    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "recursive_boot_smoke.json")
        ov_dir = os.path.join(td, "saved_bf16_overlay")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_recursive_bootstrap_t3.py"),
            "--tiny-smoke",
            "--suites",
            "math_l5,mmlu_pro_stem",
            "--keep-bf16",
            "--use-self-spec",
            "--save-overlay",
            ov_dir,
            "--out",
            out_json,
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, (
            f"--tiny-smoke failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert os.path.exists(out_json), "Expected output JSON report!"
        assert os.path.exists(os.path.join(ov_dir, "living_plastic_bf16.safetensors")), "Expected BF16 overlay file!"

        data = json.load(open(out_json, encoding="utf-8"))
        assert data["tiny_smoke"] is True
        assert data["keep_bf16"] is True
        assert data["use_self_spec"] is True
        assert data["zero_leakage_audit"]["exact_matches"] == 0

        comp = data["compilation"]
        assert comp["precision"] == "bf16"
        assert comp["kl_before"] == 0.0
        assert comp["within_safe_kl"] is True
        assert comp["total_pivots_compiled"] > 0
        assert comp["size_mb"] > 0.0

        for s in ("math_l5", "mmlu_pro_stem"):
            assert s in data["before_t3"]
            assert s in data["after_t3_bootstrapped"]
            assert s in data["comparisons"]
            assert data["after_t3_bootstrapped"][s]["n"] == 2
            assert data["after_t3_bootstrapped"][s]["micro_acceptance_rate"] is not None
            ckpt_p = data["after_t3_bootstrapped"][s]["ckpt_jsonl"]
            assert ckpt_p and os.path.exists(ckpt_p), f"Expected incremental ckpt jsonl for {s}"
            lines = [ln for ln in open(ckpt_p, encoding="utf-8") if ln.strip()]
            assert len(lines) == 2, f"Expected 2 checkpointed items for {s}, got {len(lines)}"
            mc = data["comparisons"][s]["mcnemar"]
            assert mc["n"] == 2
            assert 0.0 <= mc["p_value"] <= 1.0

        # Also verify --load-overlay + --resume cleanly reuses saved BF16 overlay & checkpoints!
        out_json_2 = os.path.join(td, "recursive_boot_smoke.json")
        cmd2 = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_recursive_bootstrap_t3.py"),
            "--tiny-smoke",
            "--suites",
            "math_l5",
            "--load-overlay",
            ov_dir,
            "--resume",
            "--out",
            out_json_2,
        ]
        proc2 = subprocess.run(cmd2, env=env, capture_output=True, text=True, timeout=120)
        assert proc2.returncode == 0, f"load-overlay+resume failed:\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
        data2 = json.load(open(out_json_2, encoding="utf-8"))
        assert data2["compilation"]["loaded_from"] == ov_dir
        assert data2["after_t3_bootstrapped"]["math_l5"]["n_resumed"] == 2


if __name__ == "__main__":
    for fn in (
        test_self_spec_vs_eager_t3_bit_exact_with_active_plastic_overlay,
        test_exact_50_of_50_cached_t3_baseline_alignment,
        test_end_to_end_cpu_tiny_smoke,
    ):
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print("\nALL TRACK I-1 RECURSIVE BOOTSTRAP T=3 CPU TESTS PASSED!", flush=True)
