"""Unit & end-to-end 0-GPU CPU verification tests for Track 2 Latent World-Model Co-Pilot."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from eval_world_model_copilot_math import (
    PREFIX_CUTOFFS,
    SELECTOR_ARMS,
    assert_zero_overlap,
    load_disjoint_authentic_math_train,
    load_sealed_math_l5_test,
)
from world_model_copilot import (
    LatentWorldModelCopilot,
    StaticPrefixCritic,
    WorldModelCopilotConfig,
    count_parameters,
)


class TestWorldModelCopilotUnit(unittest.TestCase):
    def test_param_budget_and_matched_control_at_qwen3_4b_dim(self) -> None:
        cfg = WorldModelCopilotConfig(llm_hidden_size=2560, latent_dim=256, lookahead_k=3)
        wm = LatentWorldModelCopilot(cfg)
        st = StaticPrefixCritic(cfg)
        n_wm = count_parameters(wm)
        n_st = count_parameters(st)
        self.assertLess(n_wm, 1_500_000, f"WorldModelCopilot must be < 1.5M params, got {n_wm:,}")
        self.assertLess(n_st, 1_500_000, f"StaticPrefixCritic must be < 1.5M params, got {n_st:,}")
        rel_diff = abs(n_wm - n_st) / max(n_wm, n_st)
        self.assertLess(rel_diff, 0.05, f"Matched control param diff too large: WM={n_wm:,} vs Static={n_st:,}")

    def test_shapes_multistep_unroll_causality_and_score_api(self) -> None:
        torch.manual_seed(42)
        cfg = WorldModelCopilotConfig(llm_hidden_size=64, latent_dim=32, attn_dim=16, num_heads=4, ffn_dim=24, lookahead_k=3)
        wm = LatentWorldModelCopilot(cfg).eval()

        B, S, H = 4, 6, 64
        h_q = torch.randn(B, H)
        h_steps = torch.randn(B, S, H)

        z_q = wm.encode_question(h_q)
        z_steps = wm.encode_steps(h_steps)
        self.assertEqual(tuple(z_q.shape), (B, 32))
        self.assertEqual(tuple(z_steps.shape), (B, S, 32))

        z_pref = torch.cat([z_q.unsqueeze(1), z_steps[:, :3, :]], dim=1)  # [B, 4, 32]
        z_roll = wm.rollout_k(z_pref, k=3)
        self.assertEqual(tuple(z_roll.shape), (B, 3, 32))
        self.assertTrue(torch.isfinite(z_roll).all().item())

        # Causality check: changing future step index 4 must NOT change prefix [0..3] scoring!
        h_steps_mod = h_steps.clone()
        h_steps_mod[:, 4:, :] += 10.0
        sc_a = wm.score_prefix(h_q[0], h_steps[0, :3])
        sc_b = wm.score_prefix(h_q[0], h_steps_mod[0, :3])
        for k in ("lookahead_value", "mean_surprise", "max_surprise", "combined_score"):
            self.assertIn(k, sc_a)
            self.assertAlmostEqual(sc_a[k], sc_b[k], places=6)
            self.assertTrue(0.0 <= sc_a["lookahead_value"] <= 1.0)

        # Batched & empty prefix (S=0) edge cases
        sc_batch = wm.score_prefix(h_q, h_steps[:, :3], return_latents=True)
        self.assertEqual(len(sc_batch["combined_score"]), B)
        self.assertEqual(tuple(sc_batch["z_rollout"].shape), (B, 3, 32))

        sc_empty = wm.score_prefix(h_q[0], torch.empty((0, H)))
        self.assertEqual(sc_empty["mean_surprise"], 0.0)
        self.assertTrue(0.0 <= sc_empty["lookahead_value"] <= 1.0)

    def test_losses_sigreg_and_backward_gradients_zero_nan(self) -> None:
        torch.manual_seed(7)
        B, S, H = 8, 5, 64
        h_q = torch.randn(B, H)
        h_steps = torch.randn(B, S, H)
        lengths = torch.tensor([2, 3, 5, 4, 5, 1, 4, 3], dtype=torch.long)
        labels = torch.tensor([1, 0, 1, 0, 1, 0, 0, 1], dtype=torch.float32)

        for sig_w in (0.20, 0.0):
            cfg = WorldModelCopilotConfig(
                llm_hidden_size=H, latent_dim=32, attn_dim=16, num_heads=4, ffn_dim=24,
                lookahead_k=3, sigreg_weight=sig_w, sigreg_slices=16,
            )
            wm = LatentWorldModelCopilot(cfg).train()
            out = wm.compute_loss(h_q, h_steps, lengths, labels)
            loss = out["loss"]
            self.assertTrue(torch.isfinite(loss).item())
            self.assertGreater(float(out["l_jepa"].item()), 0.0)
            self.assertGreater(float(out["l_val"].item()), 0.0)
            if sig_w > 0.0:
                self.assertGreater(float(out["l_sigreg"].item()), 0.0)
            else:
                self.assertEqual(float(out["l_sigreg"].item()), 0.0)

            loss.backward()
            for name, p in wm.named_parameters():
                self.assertIsNotNone(p.grad, f"Missing gradient for {name}")
                self.assertTrue(torch.isfinite(p.grad).all().item(), f"Non-finite gradient in {name}")
                if name != "pos_embed.weight":
                    self.assertGreater(float(p.grad.abs().sum().item()), 0.0, f"Zero gradient in {name}")

        # Verify StaticPrefixCritic loss + gradients
        cfg_st = WorldModelCopilotConfig(
            llm_hidden_size=H, latent_dim=32, attn_dim=16, num_heads=4, ffn_dim=24, lookahead_k=3
        )
        st = StaticPrefixCritic(cfg_st).train()
        out_st = st.compute_loss(h_q, h_steps, lengths, labels)
        self.assertTrue(torch.isfinite(out_st["loss"]).item())
        self.assertEqual(float(out_st["l_jepa"].item()), 0.0)
        self.assertEqual(float(out_st["l_sigreg"].item()), 0.0)
        out_st["loss"].backward()
        for name, p in st.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing StaticPrefixCritic gradient for {name}")
            self.assertTrue(torch.isfinite(p.grad).all().item(), f"Non-finite StaticPrefixCritic grad in {name}")


class TestZeroLeakageGuard(unittest.TestCase):
    def test_authentic_math_disjoint_from_lockbox_math_l5(self) -> None:
        test_items, lockbox_bank = load_sealed_math_l5_test(n_test=50)
        self.assertEqual(len(test_items), 50)
        train_items, audit = load_disjoint_authentic_math_train(
            n_train=50, lockbox_check_items=lockbox_bank, seed=2026
        )
        self.assertEqual(len(train_items), 50)
        self.assertEqual(audit["exact_matches"], 0)
        self.assertLess(audit["max_6gram_jaccard"], 0.25)
        self.assertEqual(audit["pairs_checked"], len(train_items) * len(lockbox_bank))

        # Negative test 1: exact duplicate must raise AssertionError
        bad_exact = list(train_items[:-1]) + [{"id": "dup-exact", "question": test_items[0]["question"]}]
        with self.assertRaises(AssertionError):
            assert_zero_overlap(bad_exact, test_items)

        # Negative test 2: near-duplicate 6-gram overlap must raise AssertionError
        near_q = test_items[1]["question"] + " Please simplify your final answer."
        bad_near = list(train_items[:-1]) + [{"id": "dup-near", "question": near_q}]
        with self.assertRaises(AssertionError):
            assert_zero_overlap(bad_near, test_items)


class TestEndToEndTinySmoke(unittest.TestCase):
    def test_cli_tiny_smoke_and_cache_reload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = os.path.join(td, "wm_smoke.json")
            cache_dir = os.path.join(td, "cache")
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""

            cmd = [
                sys.executable,
                "-u",
                os.path.join(ROOT, "eval_world_model_copilot_math.py"),
                "--tiny-smoke",
                "--cache-dir",
                cache_dir,
                "--out",
                out_json,
            ]
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"tiny-smoke failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            self.assertTrue(os.path.exists(out_json))

            with open(out_json, encoding="utf-8") as f:
                data = json.load(f)
            self.assertTrue(data["tiny_smoke"])
            self.assertEqual(data["zero_overlap_audit"]["exact_matches"], 0)
            self.assertLess(data["zero_overlap_audit"]["max_6gram_jaccard"], 0.25)

            ev = data["evaluation"]
            self.assertIn("oracle_pass_at_k", ev)
            oracle = float(ev["oracle_pass_at_k"])
            self.assertTrue(0.0 <= oracle <= 1.0)

            for cname, _ in PREFIX_CUTOFFS:
                self.assertIn(cname, ev["by_cutoff"])
                cblock = ev["by_cutoff"][cname]
                for arm in SELECTOR_ARMS:
                    self.assertIn(arm, cblock["selector_accuracy"])
                    acc = float(cblock["selector_accuracy"][arm])
                    self.assertTrue(0.0 <= acc <= 1.0)
                    if arm != "K=1 Greedy":
                        self.assertLessEqual(acc, oracle + 1e-6)
                for scored_arm in ("Logprob-of-4", "Static-Probe-of-4", "WorldModel-NoSIGReg-of-4", "WorldModel-SIGReg-of-4"):
                    self.assertIsNotNone(cblock["auroc"][scored_arm])
                    self.assertTrue(0.0 <= float(cblock["auroc"][scored_arm]) <= 1.0)
                self.assertIn("savings_multiplier_vs_bo4", cblock["compute_savings"])
                self.assertIn("cost_vs_k1", cblock["compute_savings"])
                self.assertIn("wm_sigreg_vs_k1_greedy", cblock["mcnemar"])
                self.assertIn("wm_sigreg_vs_logprob", cblock["mcnemar"])

            rk = ev["latent_effective_rank"]
            self.assertGreater(rk["WorldModel-SIGReg"]["encoded_z"]["effective_rank"], 1.0)
            self.assertGreater(rk["WorldModel-SIGReg"]["lookahead_z_hat"]["effective_rank"], 1.0)
            self.assertIn("@192t", ev["early_abort_routing"])

            # Verify cached second run succeeds and loads directly from cache
            res2 = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(res2.returncode, 0, f"cached reload failed:\n{res2.stderr}")
            self.assertIn("[cache] Loaded train harvest", res2.stdout)
            self.assertIn("[cache] Loaded test harvest", res2.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
