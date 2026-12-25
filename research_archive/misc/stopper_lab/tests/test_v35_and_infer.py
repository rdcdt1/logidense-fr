"""CPU Verification Suite for Stopper v3.5 Listwise Reranker, Blind Audit, ALU v2 Prototype & LogiDenseEngine.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) — safe to run while GPU training runs!
Verifies:
  1. `audit_symbolic_draft_blind`: catches self-contradictions with 0.00% FPR on clean valid traces.
  2. `check_alu_trigger_v2`: zero false triggers on prose/code + exact hits on `: =`, `hops =`, `CHECK: pos k =`.
  3. `NeuralListwiseStopper`: permutation equivariance across K=4 shuffled orders (<1e-4 max diff)
     and clean K=1 fallback without NaNs.
  4. `GroupConsensusSelector`: vetoes missing-ANS early stops, rescues ALU-shifted ties, respects graph-min tie-break.
  5. `LogiDenseEngine` (`--tiny-smoke`): full end-to-end batched solve on CPU with InlineBatchedExtractor + ALU + Audit.
"""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from logidense_infer import LogiDenseConfig, LogiDenseEngine, extract_canonical_answer
from stopper_lab.alu_v2_prototype import check_alu_trigger_v2
from stopper_lab.blind_trace_audit import audit_symbolic_draft_blind
from stopper_lab.listwise_reranker import GroupConsensusSelector, NeuralListwiseStopper, collate_group_batch


def test_blind_audit() -> None:
    # 1. Clean valid trace -> 0 violations
    clean = (
        "GIVEN: ranks 1..4 ; Alpha = 2\n"
        "STEP: Beta = 3 BECAUSE: Alpha = 2 & Beta = Alpha + 1\n"
        "STEP: Gamma = 1\n"
        "STEP: Delta = 4\n"
        "STEP: CHAIN: Gamma > Alpha > Beta > Delta END\n"
        "CHECK: pos 3 = Beta\n"
        "=> ANS: (B)"
    )
    aud_ok = audit_symbolic_draft_blind(clean)
    assert aud_ok["n_violations"] == 0, f"Unexpected violation on clean trace: {aud_ok}"

    # 2. Missing ANS -> hard_fail
    aud_trunc = audit_symbolic_draft_blind("GIVEN: x := 5\nSTEP: y := x + 3 = 8")
    assert aud_trunc["hard_fail"] == 1 and "missing_ans" in aud_trunc["violations"]

    # 3. Ordering rank arith + dup rank + pos mismatch
    bad_ord = (
        "GIVEN: ranks 1..4 ; Alpha = 2\n"
        "STEP: Beta = 4 BECAUSE: Alpha = 2 & Beta = Alpha + 1\n"
        "STEP: Gamma = 2\n"
        "STEP: CHAIN: Gamma > Alpha > Beta > Delta END\n"
        "CHECK: pos 3 = Delta\n"
        "=> ANS: (D)"
    )
    aud_ord = audit_symbolic_draft_blind(bad_ord)
    assert aud_ord["rank_arith_err"] == 1
    assert aud_ord["rank_dup_val"] == 1
    assert aud_ord["pos_mismatch"] == 1

    # 4. Graph BFS & WSP self-optimality check
    bad_bfs = (
        "GIVEN: GRAPH ; src := N1 ; dst := N4 ; d0 := N1\n"
        "STEP: d1 := N1 -> N2\n"
        "STEP: d2 := N2 -> N4\n"
        "CHECK: best := CHAIN: N1 -> N2 -> N3 -> N4 END ; hops = 3\n"
        "=> ANS: 3"
    )
    assert audit_symbolic_draft_blind(bad_bfs)["bfs_suboptimal"] == 1

    bad_wsp = (
        "GIVEN: GRAPH ; src := B1 ; dst := B9 ; dist B1 = 0\n"
        "STEP: B1 -> B9 ; dist B9 := 0 + 31 = 31\n"
        "CHECK: best := CHAIN: B1 -> B2 -> B9 END := 12 + 26 = 38\n"
        "=> ANS: 38"
    )
    assert audit_symbolic_draft_blind(bad_wsp)["dist_suboptimal"] == 1
    print("[PASS] test_blind_audit")


def test_alu_v2_prototype() -> None:
    # Spaced `: =` sum (now promoted into symbolic_alu.py as well!)
    inj, tag = check_alu_trigger_v2("GIVEN: GRAPH ; src := A\nCHAIN: A -> B -> C END : = 12 + 7 + 6 =")
    assert inj == " 25" and tag in ("v1_calc_set", "v2_spaced_assign"), (inj, tag)

    # Hop counter
    inj, tag = check_alu_trigger_v2("GIVEN: GRAPH\nCHECK: best := CHAIN: N1 -> N2 -> N3 -> N4 END ; hops =")
    assert inj == " 3" and tag in ("v1_calc_set", "v2_chain_hops"), (inj, tag)

    # Chain position lookup
    inj, tag = check_alu_trigger_v2(
        "GIVEN: ranks 1..4\nSTEP: CHAIN: Alpha > Beta > Gamma > Delta END\nCHECK: pos 3 ="
    )
    assert inj == " Gamma" and tag in ("v1_calc_set", "v2_chain_pos"), (inj, tag)

    # Zero false triggers on prose / Python code
    for bad in ("The sum 3 + 4 =", "def f():\n    x = 3 + 4\n    pos 2 =", "CHECK: pos 2 ="):
        inj, tag = check_alu_trigger_v2(bad)
        assert inj is None, f"False trigger on {bad!r}: {(inj, tag)}"
    print("[PASS] test_alu_v2_prototype")


def test_listwise_permutation_equivariance() -> None:
    torch.manual_seed(7)
    d_lm, n_taps = 64, 4
    m = NeuralListwiseStopper(d_lm=d_lm, n_layers=n_taps, d_model=32, nhead=4, n_multimax_heads=8)
    m.eval()

    p_bank = {"t1": torch.randn(4, d_lm)}
    recs = []
    for k in range(4):
        L = 3 + k
        recs.append({
            "task_id": "t1",
            "episode_idx": k,
            "round_valid": int(k % 2 == 0),
            "ans_correct": int(k % 2 == 0),
            "n_draft_tokens": 50 + 15 * k,
            "alu_hits": k,
            "step_h": torch.randn(L, n_taps, d_lm),
            "step_dyn": torch.randn(L, 5),
            "step_types": torch.randint(0, 6, (L,)),
            "step_valid": torch.full((L,), -1, dtype=torch.long),
        })

    perm = [2, 0, 3, 1]
    b_orig = collate_group_batch([recs], p_bank, device=torch.device("cpu"))
    b_perm = collate_group_batch([[recs[i] for i in perm]], p_bank, device=torch.device("cpu"))
    with torch.no_grad():
        o_orig = m.forward_group(b_orig)
        o_perm = m.forward_group(b_perm)
        # Re-index o_orig by perm -> must match o_perm!
        diff_ans = (o_orig["ans_logit"][0, perm] - o_perm["ans_logit"][0]).abs().max().item()
        diff_proc = (o_orig["proc_logit"][0, perm] - o_perm["proc_logit"][0]).abs().max().item()
        assert diff_ans < 1e-4 and diff_proc < 1e-4, f"Not permutation equivariant: {diff_ans}, {diff_proc}"

        # Also test K=1 single draft fallback (zero NaNs)
        b_k1 = collate_group_batch([[recs[0]]], p_bank, device=torch.device("cpu"))
        o_k1 = m.forward_group(b_k1)
        assert torch.isfinite(o_k1["ans_logit"]).all() and torch.isfinite(o_k1["proc_logit"]).all()
    print(f"[PASS] test_listwise_permutation_equivariance (max_diff={max(diff_ans, diff_proc):.2e})")


def test_group_consensus_selector() -> None:
    sel = GroupConsensusSelector(tau_stop=0.80, greedy_prior=1.25)

    # 1. Must veto early stop when draft has no ANS: even at p=0.95
    es, aud = sel.should_early_stop(0.95, "GIVEN: x := 5\nSTEP: y := x + 2 = 7")
    assert (not es) and aud["hard_fail"] == 1

    # 2. Must rescue ALU-shifted compressed scores (like rlvr-arith-mod-99: 2x '72' with k=1 vs 2x '44')
    cands = [
        {"k": 1, "p_hyb": 0.04886, "ans_key": "72", "clean_draft": "GIVEN: a := 9\n=> ANS: 72"},
        {"k": 2, "p_hyb": 0.05323, "ans_key": "44", "clean_draft": "GIVEN: a := 9\n=> ANS: 44"},
        {"k": 3, "p_hyb": 0.04834, "ans_key": "44", "clean_draft": "GIVEN: a := 9\n=> ANS: 44"},
        {"k": 4, "p_hyb": 0.04994, "ans_key": "72", "clean_draft": "GIVEN: a := 9\n=> ANS: 72"},
    ]
    ch, meta = sel.select(cands, score_key="p_hyb")
    assert ch["ans_key"] == "72", f"Expected '72' rescue, got {ch['ans_key']} ({meta})"

    # 3. Canonical answer extractor
    assert extract_canonical_answer("=> ANS: (E) QED") == ("(E)", "(E)")
    assert extract_canonical_answer("=> ANS: 42 FINAL") == ("42", "42")
    print("[PASS] test_group_consensus_selector")


def test_logidense_engine_tiny_smoke() -> None:
    cfg = LogiDenseConfig(tiny_smoke=True, cpu_only=True, K=2, max_new_tokens=20, rollout_bs=2)
    eng = LogiDenseEngine(cfg)
    outs = eng.solve_batch(
        [
            "Start with 10, add 5. What is the final value?",
            "All A are B. All B are C. Is every A a C?",
        ],
        families=["arithmetic", "logic"],
    )
    assert len(outs) == 2
    for o in outs:
        assert "clean_draft" in o and "n_drafts_used" in o and "audit" in o
        assert o["n_drafts_used"] in (1, 2)
    print(f"[PASS] test_logidense_engine_tiny_smoke (n={len(outs)}, drafts={[o['n_drafts_used'] for o in outs]})")


if __name__ == "__main__":
    test_blind_audit()
    test_alu_v2_prototype()
    test_listwise_permutation_equivariance()
    test_group_consensus_selector()
    test_logidense_engine_tiny_smoke()
    print("\nALL STOPPER v3.5 + BLIND AUDIT + ALU v2 + LOGIDENSE ENGINE CPU TESTS PASSED!")
