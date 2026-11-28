"""Blind Symbolic Trace Self-Consistency Auditor (Zero Gold, Zero Prompt, Zero Z3).

Reads ONLY the model's own generated symbolic text (`clean_draft` / `raw_text`) —
matching the exact zero-gold, zero-prompt purity guarantee of `symbolic_alu.py`.
Runs in <0.2 ms per draft on CPU and produces continuous + boolean structural
self-consistency signals usable both for:
  1. Hard guardrails in production inference (e.g., never early-stop on missing ANS)
  2. Rich gold-free features for the Listwise / Group-Contrastive Reranker (`Stopper v3.5`)
  3. Candidate blind extensions to `symbolic_alu.py` (hop counting, CHAIN sum `: =`, pos lookup).

Strictly verified on BOTH `eval_items_v2.json` (No-ALU) and `alu_eval_items.json` (+ALU)
to measure exact false-positive rate on correct drafts vs catch rate on wrong drafts.
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys
from fractions import Fraction
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from native_symbolic import to_meta
from reward_symbolic import _safe_eval_arith, is_degenerate_text

_ANS_LINE_RE = re.compile(r"(?:=>\s*)?ANS:\s*([^\r\n]+)")
_CHAIN_ARROW_RE = re.compile(r"CHAIN:\s*(.+?)\s*END")
_HOPS_RE = re.compile(r"\bhops\s*=\s*(-?\d+)")
_POS_CHECK_RE = re.compile(r"\b(?:pos|position)\s+(\d+)\s*=\s*([A-Za-z0-9_-]+)", re.IGNORECASE)
_DIST_ASSIGN_RE = re.compile(r"\bdist\s+([A-Za-z0-9_-]+)\s*:?=\s*(?:[^=\r\n;]+=\s*)?(-?\d+)")
_STAGE_COUNT_RE = re.compile(r"\bstages\s*:?=\s*(\d+)")
_P_STEP_RE = re.compile(r"\bSTEP:\s*p(\d+)\s*:=\s*([A-Za-z0-9_-]+)")
_RANK_ASSIGN_RE = re.compile(r"\bSTEP:\s*([A-Za-z0-9_-]+)\s*=\s*(\d+)\b")
_RANK_EQ_BECAUSE_RE = re.compile(
    r"\b([A-Za-z0-9_-]+)\s*=\s*(-?\d+)\s+BECAUSE:\s*(.+)$"
)
_GIVEN_RANK_RE = re.compile(r"\b([A-Za-z0-9_-]+)\s*=\s*(\d+)\b")
_GIVEN_DST_RE = re.compile(r"\bdst\s*:?=\s*([A-Za-z0-9_-]+)")
_BFS_DEPTH_RE = re.compile(r"\bSTEP:\s*d(\d+)\s*:=\s*(.+)$")
_CASE_LINE_RE = re.compile(r"^CASE:\s*([A-Za-z0-9_-]+)\s*;(.*)$")
_SPLIT_LINE_RE = re.compile(r"^SPLIT:\s*(.+)$")
_CHAIN_SUM_RE = re.compile(r"CHAIN:\s*(.+?)\s*END\s*:\s*=\s*([0-9\s+\-*/()]+)\s*=\s*(-?\d+)")
_CHAIN_ASSIGN_SUM_RE = re.compile(r"CHAIN:\s*(.+?)\s*END\s*:=\s*([0-9\s+\-*/()]+)\s*=\s*(-?\d+)")


def audit_symbolic_draft_blind(text: str) -> dict[str, Any]:
    """Run strictly blind (draft-only) self-consistency checks in <0.2 ms.

    Returns a dictionary of numeric features + detected `violations` list.
    Every violation means the draft contradicted ITSELF (never inspects prompt or gold!).
    """
    raw = text or ""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    violations: list[str] = []

    has_ans = False
    ans_str = ""
    m_ans = None
    for ln in reversed(lines):
        m = _ANS_LINE_RE.search(ln)
        if m:
            has_ans = True
            ans_str = m.group(1).strip()
            # strip trailing QED / FINAL
            ans_str = re.sub(r"\s+(?:QED|FINAL)\b.*$", "", ans_str).strip()
            m_ans = m
            break
    if not has_ans:
        violations.append("missing_ans")

    degen = bool(is_degenerate_text(raw))
    if degen:
        violations.append("degenerate_loop")

    # Track dst if model wrote `GIVEN: GRAPH ; src := X ; dst := Y`
    dst_node = None
    expected_stages = None
    for ln in lines:
        if ln.startswith("GIVEN:"):
            md = _GIVEN_DST_RE.search(ln)
            if md:
                dst_node = md.group(1)
            ms = _STAGE_COUNT_RE.search(ln)
            if ms:
                expected_stages = int(ms.group(1))

    # 1. Hop-count check on `CHAIN: A -> B -> ... END ; hops = H`
    hop_mismatch = 0
    chain_sum_mismatch = 0
    chain_dup_nodes = 0
    last_order_chain: list[str] = []
    last_arrow_chain: list[str] = []

    for ln in lines:
        mc = _CHAIN_ARROW_RE.search(ln)
        if mc:
            body = mc.group(1).strip()
            if "->" in body:
                nodes = [x.strip() for x in body.split("->") if x.strip()]
                last_arrow_chain = nodes
                mh = _HOPS_RE.search(ln)
                if mh and len(nodes) >= 2:
                    claimed_hops = int(mh.group(1))
                    actual_hops = len(nodes) - 1
                    if claimed_hops != actual_hops:
                        hop_mismatch += 1
                        violations.append(f"hop_mismatch:{claimed_hops}!={actual_hops}")
                # Check if `END : = a + b + c = total` arithmetic matches
                for sum_re in (_CHAIN_SUM_RE, _CHAIN_ASSIGN_SUM_RE):
                    msum = sum_re.search(ln)
                    if msum:
                        expr_s = msum.group(2).strip()
                        claimed = int(msum.group(3))
                        try:
                            val = _safe_eval_arith(to_meta(expr_s), {}, floor_div=True)
                            if val.denominator == 1 and int(val.numerator) != claimed:
                                chain_sum_mismatch += 1
                                violations.append(f"chain_sum_mismatch:{claimed}!={int(val.numerator)}")
                        except Exception:
                            pass
                        break
                # Check topo chain duplicates (`STEP: topo := CHAIN: ...`)
                if "topo" in ln.lower() and len(nodes) != len(set(nodes)):
                    chain_dup_nodes += 1
                    violations.append("topo_chain_duplicate_node")
            elif ">" in body or "<" in body:
                sep = ">" if ">" in body else "<"
                nodes = [x.strip() for x in body.split(sep) if x.strip()]
                last_order_chain = nodes
                if len(nodes) != len(set(nodes)):
                    chain_dup_nodes += 1
                    violations.append("order_chain_duplicate_entity")

    # 2. Topo step count / duplicate check (`GIVEN: GRAPH ; stages := N` vs `STEP: pK := ...`)
    p_steps: dict[int, str] = {}
    p_overflow = 0
    p_dup_entity = 0
    seen_p_ents: set[str] = set()
    for ln in lines:
        mp = _P_STEP_RE.match(ln)
        if mp:
            idx_p = int(mp.group(1))
            ent = mp.group(2)
            if expected_stages is not None and idx_p > expected_stages:
                p_overflow += 1
            if ent in seen_p_ents:
                p_dup_entity += 1
            seen_p_ents.add(ent)
            p_steps[idx_p] = ent
    if p_overflow > 0:
        violations.append(f"topo_step_overflow:{p_overflow}")
    if p_dup_entity > 0:
        violations.append(f"topo_duplicate_step_entity:{p_dup_entity}")

    # 3. `CHECK: pos k = X` consistency with own `CHAIN:` (ordering or topo)
    pos_mismatch = 0
    ref_chain = last_order_chain if last_order_chain else last_arrow_chain
    if ref_chain:
        for ln in lines:
            if ln.startswith("CHECK:"):
                mpos = _POS_CHECK_RE.search(ln)
                if mpos:
                    k_pos = int(mpos.group(1))
                    claimed_ent = mpos.group(2)
                    if 1 <= k_pos <= len(ref_chain):
                        actual_ent = ref_chain[k_pos - 1]
                        if actual_ent.lower() != claimed_ent.lower():
                            pos_mismatch += 1
                            violations.append(f"pos_mismatch:pos{k_pos}:{claimed_ent}!={actual_ent}")

    # 4. Ordering rank arithmetic & chain consistency (`STEP: X = r` vs `CHAIN:` & inline `X = Y + d`)
    rank_env: dict[str, int] = {}
    rank_arith_err = 0
    rank_chain_err = 0
    rank_dup_val = 0
    rank_oob = 0
    rank_range: tuple[int, int] | None = None
    for ln in lines:
        if ln.startswith("GIVEN:"):
            m_rng = re.search(r"\branks?\s+(\d+)\s*\.\.\s*(\d+)", ln, re.IGNORECASE)
            if m_rng:
                rank_range = (int(m_rng.group(1)), int(m_rng.group(2)))
            for ent, r_s in _GIVEN_RANK_RE.findall(ln):
                if ent.lower() not in ("ranks", "rank", "pos", "position", "stages", "n"):
                    rank_env[ent] = int(r_s)
        elif ln.startswith("STEP:"):
            mr = _RANK_ASSIGN_RE.match(ln)
            if mr:
                ent, r_val = mr.group(1), int(mr.group(2))
                if rank_range is not None and not (rank_range[0] <= r_val <= rank_range[1]):
                    rank_oob += 1
                    violations.append(f"rank_oob:{ent}={r_val}")
                # Check if BECAUSE has `ent = other +/- k` with known `other`
                mb = _RANK_EQ_BECAUSE_RE.search(ln)
                if mb:
                    rhs = mb.group(3)
                    m_rel = re.search(
                        rf"\b{re.escape(ent)}\s*=\s*([A-Za-z0-9_-]+)\s*([+-])\s*(\d+)\b",
                        rhs,
                    )
                    if m_rel:
                        other, op, delta_s = m_rel.group(1), m_rel.group(2), int(m_rel.group(3))
                        if other in rank_env:
                            expected_r = rank_env[other] + delta_s if op == "+" else rank_env[other] - delta_s
                            if expected_r != r_val:
                                rank_arith_err += 1
                                violations.append(f"rank_arith_err:{ent}={r_val}!={other}{op}{delta_s}({expected_r})")
                rank_env[ent] = r_val
    if rank_range is not None and len(rank_env) >= 2:
        val_owners: dict[int, list[str]] = collections.defaultdict(list)
        for ent, r_val in rank_env.items():
            val_owners[r_val].append(ent)
        for r_val, owners in val_owners.items():
            if len(owners) > 1:
                rank_dup_val += 1
                violations.append(f"rank_dup_val:{r_val}:{','.join(owners)}")
    if last_order_chain and rank_env:
        # Check if chain is ascending (1..N) or descending (N..1) using GIVEN/STEP ranks
        pos_of = {ent: idx + 1 for idx, ent in enumerate(last_order_chain)}
        rev_pos_of = {ent: len(last_order_chain) - idx for idx, ent in enumerate(last_order_chain)}
        mism_fwd = sum(1 for e, r in rank_env.items() if e in pos_of and pos_of[e] != r)
        mism_rev = sum(1 for e, r in rank_env.items() if e in rev_pos_of and rev_pos_of[e] != r)
        mism = min(mism_fwd, mism_rev)
        if mism > 0:
            rank_chain_err = mism
            violations.append(f"rank_chain_contradiction:{mism}")

    # 5. Weighted/Unweighted Graph self-optimality check (did draft find a STRICTLY better dist to dst earlier?)
    dist_suboptimal = 0
    bfs_suboptimal = 0
    if dst_node is not None and has_ans:
        ans_num_m = re.match(r"^-?\d+$", ans_str)
        if ans_num_m:
            ans_num = int(ans_str)
            # Check all `dist <dst> := ... = v` in trace
            dst_dists: list[int] = []
            for ln in lines:
                for node, d_s in _DIST_ASSIGN_RE.findall(ln):
                    if node == dst_node:
                        dst_dists.append(int(d_s))
            if dst_dists and min(dst_dists) < ans_num:
                dist_suboptimal = 1
                violations.append(f"wsp_suboptimal_vs_own_trace:min={min(dst_dists)}<ans={ans_num}")

            # Check unweighted BFS depths `STEP: dK := ... -> <dst>`
            bfs_hits: list[int] = []
            for ln in lines:
                mb = _BFS_DEPTH_RE.match(ln)
                if mb:
                    d_k = int(mb.group(1))
                    body = mb.group(2)
                    if re.search(rf"->\s*{re.escape(dst_node)}\b", body):
                        bfs_hits.append(d_k)
            if bfs_hits and min(bfs_hits) < ans_num:
                bfs_suboptimal = 1
                violations.append(f"bfs_suboptimal_vs_own_trace:d{min(bfs_hits)}<ans={ans_num}")

    # 6. Disjunctive branch-agreement contradiction:
    # If `SPLIT: ...` has >=2 branches and ALL `CASE:` branches end with `-> T END` (same target T)
    # and the draft concludes `CHECK: X |/= T = FALSE` + `ANS: FALSE`!
    disj_contra = 0
    case_targets: list[str] = []
    for ln in lines:
        if ln.startswith("CASE:"):
            mc = _CHAIN_ARROW_RE.search(ln)
            if mc and "->" in mc.group(1):
                nodes = [x.strip() for x in mc.group(1).split("->") if x.strip()]
                if nodes:
                    case_targets.append(nodes[-1])
    if len(case_targets) >= 2 and len(set(case_targets)) == 1:
        common_t = case_targets[0]
        if any(f"|/= {common_t}" in ln for ln in lines) and ans_str.upper() == "FALSE":
            disj_contra = 1
            violations.append(f"disj_all_cases_reach_{common_t}_but_ans_false")

    n_viol = len(violations)
    # Continuous self-consistency score in [0, 1]
    hard_fail = int(not has_ans or degen)
    soft_viols = sum(1 for v in violations if v not in ("missing_ans", "degenerate_loop"))

    return {
        "has_ans": int(has_ans),
        "degenerate": int(degen),
        "n_violations": n_viol,
        "hard_fail": hard_fail,
        "soft_violations": soft_viols,
        "hop_mismatch": hop_mismatch,
        "chain_sum_mismatch": chain_sum_mismatch,
        "chain_dup_nodes": chain_dup_nodes,
        "p_overflow": p_overflow,
        "p_dup_entity": p_dup_entity,
        "pos_mismatch": pos_mismatch,
        "rank_arith_err": rank_arith_err,
        "rank_chain_err": rank_chain_err,
        "rank_dup_val": rank_dup_val,
        "rank_oob": rank_oob,
        "dist_suboptimal": dist_suboptimal,
        "bfs_suboptimal": bfs_suboptimal,
        "disj_contra": disj_contra,
        "violations": violations,
    }


def _run_benchmark() -> None:
    datasets = [
        ("alu_eval_items (Track1 +ALU)", os.path.join(ROOT, "results", "alu_ablation", "alu_eval_items.json")),
        ("eval_items_v2 (Phase2 No-ALU)", os.path.join(ROOT, "stopper_lab", "outputs", "v2", "eval_items_v2.json")),
    ]
    for label, path in datasets:
        if not os.path.exists(path):
            print(f"[skip] {path} not found")
            continue
        items = json.load(open(path, encoding="utf-8"))
        tp = fp = tn = fn = 0
        viol_ok = collections.Counter()
        viol_bad = collections.Counter()
        by_sf_caught = collections.Counter()
        by_sf_fp = collections.Counter()
        for it in items:
            c0 = it["candidates"][0]
            draft = c0.get("clean_draft", "")
            if not draft:
                continue
            ok = bool(c0["grade"]["ans_correct"])
            aud = audit_symbolic_draft_blind(draft)
            flagged = aud["n_violations"] > 0
            if not ok and flagged:
                tp += 1
                by_sf_caught[it.get("subfamily", it["family"])] += 1
                for v in aud["violations"]:
                    viol_bad[v.split(":")[0]] += 1
            elif ok and flagged:
                fp += 1
                by_sf_fp[it.get("subfamily", it["family"])] += 1
                for v in aud["violations"]:
                    viol_ok[v.split(":")[0]] += 1
            elif ok and not flagged:
                tn += 1
            else:
                fn += 1
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        fpr = fp / max(1, fp + tn)
        print(f"\n=== {label} (n={tp+fp+tn+fn}) ===")
        print(f"  Flagged Wrong (TP)={tp} | False Alarms on Correct (FP)={fp} | Missed Wrong (FN)={fn} | Clean Correct (TN)={tn}")
        print(f"  Precision={100*prec:.1f}% | Recall on R1 failures={100*rec:.1f}% | FPR on correct={100*fpr:.2f}%")
        print(f"  Violations on WRONG drafts:   {dict(viol_bad)}")
        print(f"  Violations on CORRECT drafts: {dict(viol_ok)}")
        print(f"  Caught by subfamily:          {dict(by_sf_caught)}")
        print(f"  FP by subfamily:              {dict(by_sf_fp)}")


if __name__ == "__main__":
    _run_benchmark()
