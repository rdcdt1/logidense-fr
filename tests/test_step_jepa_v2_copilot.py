"""0-GPU CPU unit & integration tests for `eval_step_jepa_v2_copilot.py` (Track 1)."""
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

from eval_step_jepa_bench import EOS_ID, VOCAB_SIZE, sample_multihop_batch
from eval_step_jepa_v2_copilot import (
    StepJEPAV2Model,
    generate_cot_candidates_batched,
    parse_cot_generation,
)
from step_jepa import CausalTransformerBackbone, StepJEPAConfig


def test_autonomous_rollout_shapes_sigreg_and_finite_grads() -> None:
    """Verify autonomous rollout shapes, dual SIGReg, Latent Value Critic, finite gradients, and zero NaN."""
    torch.manual_seed(42)
    rng = random.Random(42)
    cfg = StepJEPAConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        block_size=2,
        sigreg_weight=0.20,
        jepa_weight=1.0,
        halt_weight=0.50,
        decode_weight=0.25,
        sigreg_slices=32,
    )
    model = StepJEPAV2Model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    B, d = 10, 4
    batch = sample_multihop_batch(rng, batch_size=B, depth=d, device=torch.device("cpu"), mod_p=5)

    # Verify standalone rollout_autonomous shapes directly
    q_emb = model.backbone.embed(batch["q_ids"])
    z_hat_roll, halt_lg, v_lg = model.rollout_autonomous(q_emb, d, auto_prob=1.0)
    assert z_hat_roll.shape == (B, d, cfg.block_size, cfg.hidden_size), f"Bad rollout shape: {z_hat_roll.shape}"
    assert halt_lg.shape == (B, d), f"Bad halt shape: {halt_lg.shape}"
    assert v_lg.shape == (B, d), f"Bad value shape: {v_lg.shape}"
    assert torch.isfinite(z_hat_roll).all()
    assert torch.isfinite(halt_lg).all()
    assert torch.isfinite(v_lg).all()

    # Verify scheduled mixing (auto_prob=0.6) and pure autonomous unroll (auto_prob=1.0)
    for ap in (0.6, 1.0):
        opt.zero_grad(set_to_none=True)
        out = model.forward_train_batch(
            batch["q_ids"], batch["step_ids"], batch["ans_ids"], auto_prob=ap
        )
        assert out["z_hat_rollout"].shape == (B, d, cfg.block_size, cfg.hidden_size)
        for key in ("loss", "l_jepa", "l_jepa_1step", "l_sigreg", "l_halt", "l_ans", "l_dec", "l_value"):
            val = out[key]
            assert torch.isfinite(val).all(), f"Non-finite {key}: {val}"
            assert not torch.isnan(val).any(), f"NaN in {key}"
        assert float(out["l_sigreg"].item()) > 0.0, "Dual SIGReg loss must be active and > 0"
        assert out["z_all_stats"]["effective_rank"] > 1.0
        assert out["z_rollout_stats"]["effective_rank"] > 1.0

        out["loss"].backward()
        total_grad = 0.0
        checked_params = 0
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
                assert not torch.isnan(p.grad).any(), f"NaN grad in {name}"
                total_grad += float(p.grad.norm().item())
                checked_params += 1
        assert checked_params > 0 and total_grad > 0.0
        # Ensure critic heads and predictor head all received gradients
        assert model.value_head[0].weight.grad is not None
        assert model.step_critic[0].weight.grad is not None
        assert model.pred_head[0].weight.grad is not None
        assert model.halt_head[0].weight.grad is not None
        opt.step()

    # Verify adaptive inference runs cleanly and returns V(z_hat) scores & answer log-probs
    inf = model.infer_adaptive(
        batch["q_ids"][:1], max_latent_steps=6, halt_threshold=0.5, max_ans_tokens=3, eos_id=EOS_ID
    )
    assert 1 <= inf["latent_steps"] <= 6
    assert len(inf["p_dones"]) == inf["latent_steps"]
    assert len(inf["v_scores"]) == inf["latent_steps"]
    assert inf["first_ans_log_probs"] is not None
    assert inf["first_ans_log_probs"].shape == (VOCAB_SIZE,)
    assert torch.isfinite(inf["first_ans_log_probs"]).all()


def test_world_model_copilot_scorer_on_k4_candidates() -> None:
    """Verify World-Model Co-Pilot scorer (JEPA surprise + latent value + lookahead) on K=4 CoT candidates."""
    torch.manual_seed(77)
    rng = random.Random(77)
    cfg = StepJEPAConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        block_size=2,
        sigreg_slices=32,
    )
    cot_model = CausalTransformerBackbone(cfg)
    wm_model = StepJEPAV2Model(cfg)

    batch = sample_multihop_batch(rng, batch_size=1, depth=4, device=torch.device("cpu"), mod_p=5)
    q_ids = batch["q_ids"]

    gen = torch.Generator(device=torch.device("cpu"))
    gen.manual_seed(1234)
    cands = generate_cot_candidates_batched(
        cot_model,
        q_ids,
        num_candidates=4,
        max_new_tokens=24,
        temperature=0.7,
        eos_id=EOS_ID,
        generator=gen,
    )
    assert len(cands) == 4
    for c in cands:
        assert "gen_ids" in c and "steps" in c and "mean_logprob" in c and "pred_answer" in c

    # Also test structured ground-truth candidate + empty malformed candidate together (K=4 total)
    gt_steps = [s[0].tolist() for s in batch["step_ids"]]
    gt_ans = int(batch["ans_ids"][0, 0].item())
    mixed_cands = [
        {"steps": gt_steps, "pred_answer": gt_ans, "mean_logprob": -0.5},
        cands[0],
        cands[1],
        {"steps": [], "pred_answer": -1, "mean_logprob": -5.0},
    ]

    wm_out = wm_model.score_cot_candidates(q_ids, mixed_cands, max_latent_steps=8)
    assert 0 <= wm_out["best_idx"] < 4, f"Invalid best_idx: {wm_out['best_idx']}"
    assert len(wm_out["candidate_scores"]) == 4
    # Empty candidate (idx 3) must NOT win over valid structured candidate (idx 0)
    assert wm_out["best_idx"] != 3, "Malformed empty candidate should not be selected"
    for cs in wm_out["candidate_scores"]:
        for field in ("jepa_surprise", "v_log_mean", "c_log_mean", "ans_lp_auto", "ans_lp_cond", "total_score"):
            assert torch.isfinite(torch.tensor(cs[field])), f"Non-finite scorer field {field}: {cs}"

    # Verify parser on a real ground-truth CoT sequence
    cot_tail = batch["cot_ids"][0, batch["cot_prompt_len"] :].tolist()
    parsed = parse_cot_generation(cot_tail)
    assert parsed["has_ans_sep"] is True
    assert parsed["pred_answer"] == gt_ans
    assert len(parsed["steps"]) == 4


def test_tiny_smoke_end_to_end_cli() -> None:
    """Verify end-to-end `--tiny-smoke` CPU run exits 0 and writes valid JSON with all 4 arms + controls."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = os.path.join(tmpdir, "step_jepa_v2_tiny_smoke.json")
        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_step_jepa_v2_copilot.py"),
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
        assert os.path.exists(out_json), f"Output JSON not written at {out_json}"

        with open(out_json, encoding="utf-8") as f:
            data = json.load(f)

        assert data["tiny_smoke"] is True
        assert data["mod_p"] == 5
        expected_arms = [
            "explicit_cot_k1",
            "stepjepa_v1_teacher_forced",
            "stepjepa_v2_rollout_conditioned",
            "hybrid_copilot",
        ]
        assert data["completed_arms"] == expected_arms, f"Bad completed_arms: {data['completed_arms']}"
        for arm in expected_arms:
            assert arm in data["arms"], f"Missing arm {arm}"
            s = data["arms"][arm]["summary"]
            assert 0.0 <= s["id_mean_acc"] <= 1.0
            assert 0.0 <= s["ood_mean_acc"] <= 1.0

        for ctrl in ("cot_random_of_4", "cot_logprob_of_4", "cot_oracle_pass_at_4"):
            assert ctrl in data["controls"], f"Missing control {ctrl}"
            s = data["controls"][ctrl]["summary"]
            assert 0.0 <= s["id_mean_acc"] <= 1.0
            assert 0.0 <= s["ood_mean_acc"] <= 1.0

        assert "deltas" in data
        for k in ("v2_minus_v1_id_acc", "copilot_minus_cot_k1_ood_acc", "copilot_minus_logprob4_ood_acc"):
            assert k in data["deltas"]
            assert isinstance(data["deltas"][k], (int, float))


def main() -> None:
    tests = [
        ("test_autonomous_rollout_shapes_sigreg_and_finite_grads", test_autonomous_rollout_shapes_sigreg_and_finite_grads),
        ("test_world_model_copilot_scorer_on_k4_candidates", test_world_model_copilot_scorer_on_k4_candidates),
        ("test_tiny_smoke_end_to_end_cli", test_tiny_smoke_end_to_end_cli),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
