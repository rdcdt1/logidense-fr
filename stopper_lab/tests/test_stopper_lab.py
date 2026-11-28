"""Comprehensive CPU-only verification suite for Stopper Lab.

Verifies:
  1. 2,400-task real halting dataset step-parser & Z3/AST per-step labeler audit
     (100% 1R valid, 100% 2R-R1 error localized, exact root-cause matching, zero footer leakage)
  2. Model math, finite gradients, save/load parity, and MultiMax non-dilution invariance
  3. Anti-confounder metric calculations (AUROC, AUPRC, ECE, pairwise, length-residualized)
  4. Full end-to-end CPU --tiny-smoke pipeline (extract -> train all 6 models -> live loops -> report)
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from stopper_lab.models import (
    MultiMaxProbeStopper,
    build_stopper,
    count_parameters,
    load_stopper_ckpt,
    save_stopper_ckpt,
)
from stopper_lab.step_parser import (
    label_round_steps,
    parse_prompt_segments,
    strip_post_check_footer,
)
from stopper_lab.train_eval_stoppers import (
    calibrate_temperature,
    compute_auprc,
    compute_auroc,
    compute_ece_brier,
    compute_length_residualized_auroc,
    compute_simulated_best_of_rounds,
    compute_within_prompt_pairwise,
)


def test_real_halting_dataset_step_labeler():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"), encoding="utf-8")]
    assert len(rows) == 2400

    n_1r_ok = 0
    n_2r_err = 0
    n_2r_tot = 0
    n_exact_var_hit = 0
    n_exact_var_tot = 0

    for r in rows:
        # 1. Anti-leakage check on 1R
        clean1, _ = strip_post_check_footer(r["gold_trace_1r"])
        assert "TRUE FINAL" not in clean1, f"leak in 1R {r['id']}"
        assert "CONTRA:" not in clean1, f"leak in 1R {r['id']}"

        res1 = label_round_steps(r["prompt"], r["gold_trace_1r"], r, gold_aware=True)
        assert res1["round_valid"] and res1["first_err_step"] == -1, (
            f"1R failed on {r['id']} ({r['subfamily']}): {res1['step_reasons']} / {res1['sound_diag']}"
        )
        n_1r_ok += 1

        # 2. Prompt segmentation sanity
        segs = parse_prompt_segments(r["prompt"])
        assert 1 <= len(segs) <= 32

        # 3. Corrupted R1 localization check on 2R
        if r.get("gold_trace_2r") and "CHECK: CONTRA:" in r["gold_trace_2r"]:
            r1_txt, after = r["gold_trace_2r"].split("CHECK: CONTRA:", 1)
            diag_line = after.splitlines()[0].strip()
            clean2, _ = strip_post_check_footer(r1_txt + "CHECK: CONTRA: " + diag_line)
            assert "CONTRA:" not in clean2 and "TRUE FINAL" not in clean2
            res2 = label_round_steps(r["prompt"], r1_txt, r, gold_aware=True)
            n_2r_tot += 1
            assert (not res2["round_valid"]) and res2["first_err_step"] >= 0, (
                f"2R-R1 missed on {r['id']} ({r['subfamily']}): diag={diag_line}, res={res2['step_reasons']}"
            )
            n_2r_err += 1

            # Verify root-cause variable match on arith_err(var) / set_err(var)
            m_var = re.match(r"(?:arith_err|set_err)\(([A-Za-z_]\w*)\)", diag_line)
            if m_var:
                n_exact_var_tot += 1
                var_name = m_var.group(1)
                err_txt = res2["steps"][res2["first_err_step"]]["text"]
                if var_name in err_txt:
                    n_exact_var_hit += 1

    assert n_1r_ok == 2400
    assert n_2r_err == n_2r_tot == 770
    loc_rate = n_exact_var_hit / max(1, n_exact_var_tot)
    assert loc_rate >= 0.98, f"Exact root-cause var localization too low: {loc_rate:.3f}"
    print(
        f"[PASS] Real dataset audit: 1R={n_1r_ok}/2400 (100%), "
        f"2R-R1={n_2r_err}/{n_2r_tot} (100%), exact arith/set var loc={n_exact_var_hit}/{n_exact_var_tot} ({100*loc_rate:.1f}%)",
        flush=True,
    )


def test_models_gradients_and_multimax_invariance():
    torch.manual_seed(0)
    B, S, M, d_lm, P, W = 4, 10, 4, 64, 6, 12
    batch = {
        "step_h": torch.randn(B, S, M, d_lm),
        "step_dyn": torch.randn(B, S, 5),
        "step_types": torch.randint(0, 9, (B, S)),
        "step_rounds": torch.randint(0, 4, (B, S)),
        "step_mask": torch.tensor([
            [True] * 10,
            [True] * 5 + [False] * 5,
            [True] * 1 + [False] * 9,
            [False] * 10,  # extreme empty-row NaN guard test!
        ]),
        "prompt_h": torch.randn(B, P, d_lm),
        "prompt_mask": torch.tensor([[True] * 6, [True] * 3 + [False] * 3, [True] * 2 + [False] * 4, [False] * 6]),
        "win_h": torch.randn(B, W, d_lm),
        "win_mask": torch.tensor([[True] * 12, [True] * 4 + [False] * 8, [True] * 1 + [False] * 11, [False] * 12]),
        "meta_feats": torch.randn(B, 11),
    }

    with tempfile.TemporaryDirectory() as td:
        for kind in ("dummy_len", "mlp_last", "multimax", "step_tx_multimax", "kv_cross_attn"):
            m = build_stopper(kind, d_lm=d_lm, n_layers=M)
            out = m(batch)
            assert out["stop_logit"].shape == (B,)
            assert out["action_logits"].shape == (B, 3)
            assert torch.isfinite(out["stop_logit"]).all(), f"NaN in {kind}"
            assert torch.isfinite(out["action_logits"]).all(), f"NaN action in {kind}"
            loss = out["stop_logit"].pow(2).mean() + out["action_logits"].pow(2).mean()
            if out["step_logits"] is not None:
                assert out["step_logits"].shape == (B, S)
                assert torch.isfinite(out["step_logits"]).all()
                loss = loss + out["step_logits"].pow(2).mean()
            loss.backward()
            grad_ok = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.parameters())
            assert grad_ok, f"Zero gradients in {kind}"

            # Save / load exact parity
            m.eval()
            p_ckpt = os.path.join(td, f"{kind}.pt")
            save_stopper_ckpt(m, p_ckpt, {"kind": kind, "d_lm": d_lm, "n_layers": M, "kwargs": {}})
            m2, _ = load_stopper_ckpt(p_ckpt)
            with torch.no_grad():
                diff = (m(batch)["stop_logit"] - m2(batch)["stop_logit"]).abs().max().item()
            assert diff < 1e-6, f"Save/load mismatch for {kind}: {diff}"

    # MultiMax non-dilution invariance proof:
    # A strong error vector at step 0 must produce IDENTICAL max head activation
    # whether surrounded by 2 benign steps or 30 benign steps!
    mm = MultiMaxProbeStopper(d_lm=d_lm, n_layers=M, d_proj=64, n_heads=8, dropout=0.0).eval()
    err_vec = torch.ones(1, 1, M, d_lm) * 5.0
    benign = torch.zeros(1, 1, M, d_lm)
    short_h = torch.cat([err_vec, benign.repeat(1, 2, 1, 1)], dim=1)
    long_h = torch.cat([err_vec, benign.repeat(1, 30, 1, 1)], dim=1)
    with torch.no_grad():
        o_short = mm({"step_h": short_h, "step_mask": torch.ones(1, 3, dtype=torch.bool)})
        o_long = mm({"step_h": long_h, "step_mask": torch.ones(1, 31, dtype=torch.bool)})
    max_diff = (o_short["aux"]["multimax"] - o_long["aux"]["multimax"]).abs().max().item()
    assert max_diff < 1e-6, f"MultiMax diluted by length! diff={max_diff}"
    print("[PASS] Models, gradients, empty-mask guard, save/load, and MultiMax non-dilution verified!", flush=True)


def test_metrics_math():
    y = np.array([0, 0, 1, 1])
    s_perf = np.array([0.1, 0.2, 0.8, 0.9])
    assert abs(compute_auroc(y, s_perf) - 1.0) < 1e-9
    assert abs(compute_auprc(y, s_perf) - 1.0) < 1e-9
    ece, brier = compute_ece_brier(y, s_perf)
    assert ece < 0.2 and brier < 0.05

    recs = [
        {"task_id": "t1", "episode_idx": 0, "round_idx": 0, "round_valid": 0, "n_draft_tokens": 100, "n_cur_steps": 5, "family_id": 0},
        {"task_id": "t1", "episode_idx": 0, "round_idx": 1, "round_valid": 1, "n_draft_tokens": 100, "n_cur_steps": 5, "family_id": 0},
        {"task_id": "t2", "episode_idx": 0, "round_idx": 0, "round_valid": 1, "n_draft_tokens": 80, "n_cur_steps": 4, "family_id": 1},
        {"task_id": "t2", "episode_idx": 0, "round_idx": 1, "round_valid": 0, "n_draft_tokens": 80, "n_cur_steps": 4, "family_id": 1},
    ]
    pw, n_pw = compute_within_prompt_pairwise(recs, np.array([0.2, 0.9, 0.85, 0.15]))
    assert pw == 1.0 and n_pw == 2
    sim = compute_simulated_best_of_rounds(recs, np.array([0.2, 0.9, 0.85, 0.15]), tau_stop=0.65)
    assert sim["pass1"] == 0.5 and sim["stop_sim"] == 1.0 and sim["c_to_w"] == 0.0 and sim["w_to_c"] == 0.5

    T = calibrate_temperature(np.array([-5.0, -4.0, 4.0, 5.0, -3.0, 3.0]), np.array([0, 0, 1, 1, 0, 1]))
    assert 0.1 <= T <= 10.0
    print("[PASS] Anti-confounder metric calculations verified!", flush=True)


def test_full_cpu_tiny_smoke_pipeline():
    smoke_out = os.path.join(ROOT, "stopper_lab", "outputs", "_cpu_smoke_test")
    if os.path.exists(smoke_out):
        shutil.rmtree(smoke_out)
    cmd = [
        sys.executable, "-u", os.path.join(ROOT, "stopper_lab", "run_stopper_benchmark.py"),
        "--tiny-smoke", "--out-root", smoke_out,
    ]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print("STDOUT:\n", r.stdout[-3000:])
        print("STDERR:\n", r.stderr[-3000:])
    assert r.returncode == 0, f"tiny-smoke pipeline failed rc={r.returncode}"

    assert os.path.exists(os.path.join(smoke_out, "features", "train_features.pt"))
    assert os.path.exists(os.path.join(smoke_out, "features", "val_features.pt"))
    assert os.path.exists(os.path.join(smoke_out, "benchmark", "benchmark_results.json"))
    assert os.path.exists(os.path.join(smoke_out, "benchmark", "benchmark_table.md"))
    assert os.path.exists(os.path.join(smoke_out, "benchmark", "ckpts", "step_tx_multimax.pt"))
    assert os.path.exists(os.path.join(smoke_out, "benchmark", "ckpts", "kv_cross_attn.pt"))
    assert os.path.exists(os.path.join(smoke_out, "benchmark", "ckpts", "lora_stopper", "stopper_head.pt"))
    assert os.path.exists(os.path.join(smoke_out, "STOPPER_REPORT.md"))

    res = json.load(open(os.path.join(smoke_out, "benchmark", "benchmark_results.json"), encoding="utf-8"))
    names = {x["name"] for x in res["val"]}
    expected = {"h1_self_fork", "dummy_len", "mlp_last", "multimax", "step_tx_multimax", "kv_cross_attn", "lora_stopper"}
    assert expected.issubset(names), f"Missing models in benchmark: {expected - names}"

    live_sum = json.load(open(os.path.join(smoke_out, "live", "all_live_summary.json"), encoding="utf-8"))
    expected_live = {"h1_self_fork", "cand_a_step_tx", "cand_a_pre_ans", "cand_b1_kv_xattn", "cand_b2_lora_stopper"}
    assert expected_live.issubset(set(live_sum.keys())), f"Missing live modes: {expected_live - set(live_sum.keys())}"
    assert os.path.exists(os.path.join(smoke_out, "benchmark", "ckpts", "lora_stopper", "adapter_config.json"))

    shutil.rmtree(smoke_out, ignore_errors=True)
    print("[PASS] Full CPU --tiny-smoke end-to-end pipeline (all 7 benchmark entries + all 5 live modes incl. multi-adapter lora_stopper + report) passed!", flush=True)


if __name__ == "__main__":
    test_real_halting_dataset_step_labeler()
    test_models_gradients_and_multimax_invariance()
    test_metrics_math()
    test_full_cpu_tiny_smoke_pipeline()
    print("\nALL STOPPER LAB CPU VERIFICATION TESTS PASSED!", flush=True)
