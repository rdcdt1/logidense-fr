"""0-GPU CPU unit & end-to-end verification tests for Track I-2:
World-Model-Weighted Adaptive Search (`eval_wm_adaptive_search_2048.py`).
"""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_wm_adaptive_search_2048 import (
    ARM_NAMES,
    DEFAULT_GREEDY_PREDS,
    extract_normalized_math_answer,
    load_and_verify_cached_greedy,
    normalize_math_answer,
    select_best_of_k,
    select_escalated_indices,
    unweighted_majority_vote,
    weighted_majority_vote,
)
from eval_world_model_copilot_math import load_sealed_math_l5_test


class TestAnswerExtractionAndVoting(unittest.TestCase):
    def test_normalized_math_answer_extraction(self) -> None:
        # Equivalent LaTeX variants normalize identically
        a1 = extract_normalized_math_answer(r"Therefore the answer is $$\boxed{\dfrac{\pi}{9}}$$.")
        a2 = extract_normalized_math_answer(r"Final answer: \boxed{\frac{ \pi }{ 9 }}.")
        self.assertEqual(a1, r"\frac{\pi}{9}")
        self.assertEqual(a1, a2)

        # Thousands commas, leading +, \text wrapper, -0
        self.assertEqual(normalize_math_answer(r"\text{+1,000}"), "1000")
        self.assertEqual(normalize_math_answer("$-0.0$"), "0")
        # Ordered pairs must NOT lose commas
        self.assertEqual(normalize_math_answer("(1, 200)"), "(1,200)")

        # Explicit non-boxed final answer works
        self.assertEqual(extract_normalized_math_answer("Step 1...\n=> ANS: 42"), "42")
        self.assertEqual(extract_normalized_math_answer("Compute...\nFinal answer is: 13."), "13")

        # Truncated prose without boxed/explicit final answer returns "" (no spurious votes!)
        trunc_trace = (
            "Let us check mod 13:\n"
            "Now, 13 is prime, so multiplicative group mod 13 is cyclic of order 12"
        )
        self.assertEqual(extract_normalized_math_answer(trunc_trace), "")
        self.assertEqual(extract_normalized_math_answer(""), "")

    def test_wm_maj_voting_tie_break_missing_and_beta0_identity(self) -> None:
        # 1. Tie-breaking: 2 vs 2 votes -> greedy (idx 0) wins on unweighted & beta=0
        cands_tie = [
            {"id": "c0", "vote_key": "11", "correct": True},
            {"id": "c1", "vote_key": "12", "correct": False},
            {"id": "c2", "vote_key": "12", "correct": False},
            {"id": "c3", "vote_key": "11", "correct": True},
            {"id": "c4", "vote_key": "", "correct": False},  # truncated missing answer
        ]
        scores_favor_12 = [0.10, 0.95, 0.90, 0.15, 0.99]

        maj = unweighted_majority_vote(cands_tie)
        self.assertEqual(maj["winning_key"], "11")
        self.assertEqual(maj["picked_idx"], 0)

        # beta=0 MUST match unweighted Maj@5 exactly even when scores strongly favor "12"
        wm_b0 = weighted_majority_vote(cands_tie, scores_favor_12, beta=0.0, weight_mode="exp")
        self.assertEqual(wm_b0["winning_key"], maj["winning_key"])
        self.assertEqual(wm_b0["picked_idx"], maj["picked_idx"])

        # beta=2.0 with high scores on "12" flips consensus to "12" (while still ignoring missing idx 4!)
        wm_b2 = weighted_majority_vote(cands_tie, scores_favor_12, beta=2.0, weight_mode="exp")
        self.assertEqual(wm_b2["winning_key"], "12")
        self.assertEqual(wm_b2["picked_idx"], 1)

        # Softmax LP-Maj@5 weights sum to 1.0 and obey same weighting
        lp_maj = weighted_majority_vote(cands_tie, [-2.0, -0.1, -0.2, -1.8, -0.01], beta=2.0, weight_mode="softmax")
        self.assertAlmostEqual(sum(lp_maj["weights"]), 1.0, places=6)
        self.assertEqual(lp_maj["winning_key"], "12")
        self.assertEqual(lp_maj["picked_idx"], 1)

        # 2. Missing-answer handling: 4 truncated traces must NOT beat 1 valid boxed candidate
        cands_mostly_missing = [
            {"id": "g", "vote_key": "", "correct": False},
            {"id": "s0", "vote_key": "", "correct": False},
            {"id": "s1", "vote_key": "256\\pi", "correct": True},
            {"id": "s2", "vote_key": "", "correct": False},
            {"id": "s3", "vote_key": "", "correct": False},
        ]
        res_valid = weighted_majority_vote(cands_mostly_missing, [0.9, 0.9, 0.2, 0.9, 0.9], beta=2.0)
        self.assertFalse(res_valid["all_missing"])
        self.assertEqual(res_valid["winning_key"], "256\\pi")
        self.assertEqual(res_valid["picked_idx"], 2)

        # 3. All-missing fallback: beta=0 -> idx 0 (Greedy); beta>0 -> highest score
        cands_all_missing = [{"id": f"c{i}", "vote_key": "", "correct": False} for i in range(5)]
        scores_am = [0.2, 0.8, 0.5, 0.95, 0.1]
        am_b0 = weighted_majority_vote(cands_all_missing, scores_am, beta=0.0)
        am_b2 = weighted_majority_vote(cands_all_missing, scores_am, beta=2.0)
        self.assertTrue(am_b0["all_missing"])
        self.assertEqual(am_b0["picked_idx"], 0)
        self.assertEqual(am_b2["picked_idx"], 3)

        # 4. Randomized fuzz check: beta=0 ALWAYS equals unweighted_majority_vote
        rng = random.Random(12345)
        vocab = ["", "", "3", "7", "11", r"\frac{1}{2}"]
        for _ in range(100):
            pool = [{"id": f"k{j}", "vote_key": rng.choice(vocab), "correct": bool(j % 2)} for j in range(5)]
            scs = [rng.uniform(-3.0, 3.0) for _ in range(5)]
            r_unw = unweighted_majority_vote(pool)
            r_b0 = weighted_majority_vote(pool, scs, beta=0.0, weight_mode="exp")
            r_sm0 = weighted_majority_vote(pool, scs, beta=0.0, weight_mode="softmax")
            self.assertEqual(r_b0["picked_idx"], r_unw["picked_idx"])
            self.assertEqual(r_b0["winning_key"], r_unw["winning_key"])
            self.assertEqual(r_sm0["picked_idx"], r_unw["picked_idx"])
            self.assertEqual(r_sm0["winning_key"], r_unw["winning_key"])

        # 5. Best-of-K and escalation selection sanity
        bo = select_best_of_k(cands_tie, [0.5, 0.9, 0.9, 0.2, 0.1])
        self.assertEqual(bo["picked_idx"], 1)  # earliest tie-break among 0.9
        esc = select_escalated_indices([0.9, 0.1, 0.5, 0.2, 0.8, 0.3], escalate_frac=0.50)
        self.assertEqual(esc, [1, 3, 5])


class TestCachedGreedyAlignment(unittest.TestCase):
    def test_exact_50_of_50_id_and_regrade_alignment(self) -> None:
        items, _ = load_sealed_math_l5_test(n_test=50)
        self.assertEqual(len(items), 50)
        preds_path = os.path.join(ROOT, DEFAULT_GREEDY_PREDS)
        self.assertTrue(os.path.exists(preds_path), f"Missing cached greedy preds: {preds_path}")

        recs, audit = load_and_verify_cached_greedy(items, preds_path)
        self.assertEqual(len(recs), 50)
        self.assertTrue(audit["exact_id_match"])
        self.assertEqual(audit["stored_ok"], 31)
        self.assertEqual(audit["regraded_ok"], 31)
        self.assertTrue(audit["regrade_exact_match"])
        self.assertAlmostEqual(audit["k1_greedy_acc"], 0.62, places=4)
        self.assertEqual(audit["boxed_correct_count"], 31)

        # Negative test: shuffled items MUST fail alignment guard
        bad_items = list(reversed(items))
        with self.assertRaises(AssertionError):
            load_and_verify_cached_greedy(bad_items, preds_path)


class TestEndToEndTinySmoke(unittest.TestCase):
    def test_cpu_tiny_smoke_cli_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = os.path.join(td, "wm_search_smoke.json")
            cache_dir = os.path.join(td, "cache")
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""

            cmd = [
                sys.executable,
                "-u",
                os.path.join(ROOT, "eval_wm_adaptive_search_2048.py"),
                "--tiny-smoke",
                "--cache-dir",
                cache_dir,
                "--out",
                out_json,
            ]
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(
                res.returncode,
                0,
                f"--tiny-smoke failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )
            self.assertTrue(os.path.exists(out_json))

            with open(out_json, encoding="utf-8") as f:
                data = json.load(f)

            self.assertTrue(data["tiny_smoke"])
            self.assertEqual(data["zero_overlap_audit"]["exact_matches"], 0)
            self.assertLess(data["zero_overlap_audit"]["max_6gram_jaccard"], 0.25)

            # Check primary results: all 6 arms + Oracle Pass@5 + McNemar + compute multiplier + beta sweep
            pr = data["primary_results"]
            self.assertEqual(pr["trigger_mode"], "prefix384")
            self.assertEqual(set(pr["arms"].keys()), set(ARM_NAMES))
            self.assertEqual(len(pr["arms"]), 6)

            oracle = pr["oracle_pass5"]
            self.assertIn("acc", oracle)
            self.assertIn("mcnemar_vs_greedy", oracle)
            oracle_acc = float(oracle["acc"])
            self.assertTrue(0.0 <= oracle_acc <= 1.0)

            for arm_name in ARM_NAMES:
                arm = pr["arms"][arm_name]
                acc = float(arm["acc"])
                self.assertTrue(0.0 <= acc <= 1.0)
                self.assertLessEqual(acc, oracle_acc + 1e-6)
                self.assertIn("p_value", arm["mcnemar_vs_greedy"])
                self.assertIn("a_wins", arm["mcnemar_vs_greedy"])
                self.assertIn("b_wins", arm["mcnemar_vs_greedy"])
                self.assertGreaterEqual(float(arm["cost_vs_k1"]), 1.0)

            self.assertAlmostEqual(float(pr["arms"]["K=1 Greedy"]["cost_vs_k1"]), 1.0, places=4)
            self.assertGreater(float(pr["compute"]["cost_vs_k1"]), 1.0)

            # Verify beta sweep keys and beta=0.0 matching unweighted Maj@5
            sweep = pr["wm_maj_beta_sweep"]
            for bk in ("0.0", "1.0", "2.0", "4.0"):
                self.assertIn(bk, sweep)
            self.assertEqual(sweep["0.0"]["ok"], pr["arms"]["Maj@5"]["ok"])
            self.assertEqual(sweep["2.0"]["ok"], pr["arms"]["WM-Maj@5"]["ok"])

            # Verify BOTH @384t and full triggers are present in trigger_comparison
            tc = data["trigger_comparison"]
            self.assertIn("prefix384", tc)
            self.assertIn("full", tc)
            self.assertEqual(tc["prefix384"]["n_escalated"], tc["full"]["n_escalated"])

            # Verify diagnostics contain AUROC & error recall
            diag = data["greedy_world_model_diagnostics"]
            self.assertIsNotNone(diag["auroc_wm_prefix384"])
            self.assertIsNotNone(diag["auroc_wm_full"])
            self.assertTrue(math.isfinite(float(diag["auroc_wm_full"])))

            # Verify incremental checkpoint file was written
            ckpt_files = [fn for fn in os.listdir(cache_dir) if fn.endswith(".ckpt.pt")]
            self.assertGreaterEqual(len(ckpt_files), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
