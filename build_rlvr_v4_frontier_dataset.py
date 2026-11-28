"""Build RLVR v4 Frontier-Hard Training + Coldstart SFT + Val Dataset (`data/rlvr_v4_frontier_tasks.jsonl`).

Generates 1,500 strictly disjoint Frontier-Hard v2 training + coldstart tasks (with verified
exact Mode-2 gold symbolic traces `gold_trace_1r` / `target_sft`), blends 700 hardest replay
tasks from `data/rlvr_tasks_halting.jsonl` (zero catastrophic forgetting), and attaches the
250-task `data/frontier_v2_hard.jsonl` benchmark as `rlvr_val` (zero overlap!).

Splits produced:
  - `coldstart`  :   250 Frontier-Hard v2 tasks (50/family, seeds 770001..770005)
  - `rlvr_train` : 1,250 Frontier-Hard v2 tasks (250/family, seeds 771001..771005)
                   + 700 hardest replay tasks from `rlvr_tasks_halting.jsonl` (`rlvr_train`)
                   = 1,950 RLVR training tasks
  - `rlvr_val`   :   250 held-out `frontier_v2_hard.jsonl` tasks (seed 202699)
  Total          : 2,450 strictly verified tasks

Every generated gold trace is verified end-to-end by `verify_frontier_v2.score_frontier_v2_native`
(requiring `ans_correct=True`, `process_valid=True`, `reward >= 0.90`) AND checked for zero
prompt overlap with `frontier_v2_hard.jsonl` and `rlvr_tasks_halting.jsonl`.

Usage:
  python -u build_rlvr_v4_frontier_dataset.py
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import time
from typing import Any

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from build_frontier_v2_tasks import (
    gen_arith_inverse_crt,
    gen_disjunctive_nested_sat,
    gen_graph_waypoint_wsp,
    gen_ordering_csp_hard,
    gen_set_inclusion_exclusion,
)
from native_symbolic import SYS_MODE2_HALTING
from symbolic_alu import check_alu_trigger
from verify_frontier_v2 import score_frontier_v2_native

OUT_DEFAULT = os.path.join(ROOT, "data", "rlvr_v4_frontier_tasks.jsonl")

_MODE2_SUFFIX = {
    "ordering_csp_hard": (
        "\n\nSolve using compact symbolic steps (GIVEN:, CHAIN: e1 > ... > en END, "
        "CHECK: pos k = ent), ending with => ANS: (X) followed by CHECK: TRUE FINAL "
        "(or CHECK: CONTRA: <error> to revise)."
    ),
    "graph_waypoint_wsp": (
        "\n\nSolve using compact symbolic steps (GIVEN:, CHAIN: u -> ... -> v ; hops = h ; cost = c END, "
        "STEP: total := leg1 + leg2 = ...), ending with => ANS: <number> followed by CHECK: TRUE FINAL "
        "(or CHECK: CONTRA: <error> to revise)."
    ),
    "arith_inverse_crt": (
        "\n\nSolve using compact symbolic SSA steps (GIVEN:, STEP:, :=, =, CHECK:), ending with "
        "=> ANS: <number> followed by CHECK: TRUE FINAL (or CHECK: CONTRA: <error> to revise)."
    ),
    "set_inclusion_exclusion": (
        "\n\nSolve using compact symbolic SSA steps (GIVEN:, STEP:, :=, =), ending with "
        "=> ANS: <number> followed by CHECK: TRUE FINAL (or CHECK: CONTRA: <error> to revise)."
    ),
    "disjunctive_nested_sat": (
        "\n\nSolve using compact symbolic case analysis (GIVEN:, SPLIT:, CASE:, ->, CONTRA:), "
        "ending with => ANS: TRUE|FALSE followed by CHECK: TRUE FINAL (or CHECK: CONTRA: <error> to revise)."
    ),
}


def _det3(m: list[list[int]]) -> int:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _fmt_cramer_expr(m: list[list[int]]) -> str:
    return (
        f"({m[0][0]}) * (({m[1][1]}) * ({m[2][2]}) - ({m[1][2]}) * ({m[2][1]})) "
        f"- ({m[0][1]}) * (({m[1][0]}) * ({m[2][2]}) - ({m[1][2]}) * ({m[2][0]})) "
        f"+ ({m[0][2]}) * (({m[1][0]}) * ({m[2][1]}) - ({m[1][1]}) * ({m[2][0]}))"
    )


def _build_gold_trace(task: dict[str, Any]) -> tuple[str, str]:
    """Return `(gold_trace_qed, gold_trace_1r)` with 100% verified SSA / CHAIN / SPLIT steps."""
    sf = task["subfamily"]
    v = task["verifier"]
    gold = str(task["gold"])

    if sf == "ordering_csp_hard":
        perm = v["perm"]
        q_pos = v["q_pos"]
        ent = v["gold_entity"]
        chain_s = " > ".join(perm)
        body = (
            f"GIVEN: ORDER n := {v['n']} ; query_pos := {q_pos}\n"
            f"CHAIN: {chain_s} END\n"
            f"CHECK: pos {q_pos} = {ent}\n"
            f"=> ANS: {gold}"
        )
        nl = f"Position {q_pos} is {ent}, option {gold}. Answer: {gold}"
        return f"{body} QED\n{nl}", f"{body}\nCHECK: TRUE FINAL\n{nl}"

    if sf == "graph_waypoint_wsp":
        p1, c1 = v["leg1_path"], int(v["leg1_cost"])
        p2, c2 = v["leg2_path"], int(v["leg2_cost"])
        tot = int(v["total_cost"])
        body = (
            f"GIVEN: GRAPH src := {v['src']} ; way := {v['way']} ; dst := {v['dst']} ; banned := {v['banned']}\n"
            f"CHAIN: {' -> '.join(p1)} ; hops = {len(p1) - 1} ; cost = {c1} END\n"
            f"CHAIN: {' -> '.join(p2)} ; hops = {len(p2) - 1} ; cost = {c2} END\n"
            f"STEP: leg1 := {c1}\n"
            f"STEP: leg2 := {c2}\n"
            f"STEP: total := leg1 + leg2 = {tot}\n"
            f"=> ANS: {tot}"
        )
        nl = f"Minimum latency via {v['way']} avoiding {v['banned']} is {tot} ms. Answer: {tot}"
        return f"{body} QED\n{nl}", f"{body}\nCHECK: TRUE FINAL\n{nl}"

    if sf == "arith_inverse_crt":
        if v["kind"] == "crt":
            m1, m2, m3 = v["moduli"]
            r1, r2, r3 = v["remainders"]
            lower = int(v["lower"])
            ans = int(v["ans"])
            M12 = m1 * m2
            t1 = next(t for t in range(m2) if (r1 + t * m1) % m2 == r2)
            x12 = r1 + t1 * m1
            M = M12 * m3
            t2 = next(t for t in range(m3) if (x12 + t * M12) % m3 == r3)
            x0 = x12 + t2 * M12
            k = (ans - x0) // M
            body = (
                f"GIVEN: INT m1 := {m1} ; m2 := {m2} ; m3 := {m3} ; r1 := {r1} ; r2 := {r2} ; r3 := {r3} ; lower := {lower}\n"
                f"STEP: M12 := m1 * m2 = {M12}\n"
                f"STEP: x12 := r1 + {t1} * m1 = {x12}\n"
                f"STEP: M := M12 * m3 = {M}\n"
                f"STEP: x0 := x12 + {t2} * M12 = {x0}\n"
                f"STEP: k := (lower - x0) // M + 1 = {k}\n"
                f"STEP: ans := x0 + k * M = {ans}\n"
                f"CHECK: ans % m1 = {ans % m1} ; ans % m2 = {ans % m2} ; ans % m3 = {ans % m3}\n"
                f"=> ANS: {ans}"
            )
            nl = f"The smallest integer x > {lower} is {ans}. Answer: {ans}"
            return f"{body} QED\n{nl}", f"{body}\nCHECK: TRUE FINAL\n{nl}"
        else:
            mat = v["mat"]
            rhs = v["rhs"]
            x, y, z = v["sol"]
            p, q = int(v["p"]), int(v["q"])
            ans = int(v["ans"])
            D = _det3(mat)
            mx = [[rhs[r], mat[r][1], mat[r][2]] for r in range(3)]
            my = [[mat[r][0], rhs[r], mat[r][2]] for r in range(3)]
            mz = [[mat[r][0], mat[r][1], rhs[r]] for r in range(3)]
            Dx, Dy, Dz = _det3(mx), _det3(my), _det3(mz)
            body = (
                f"GIVEN: INT p := {p} ; q := {q}\n"
                f"STEP: D := {_fmt_cramer_expr(mat)} = {D}\n"
                f"STEP: Dx := {_fmt_cramer_expr(mx)} = {Dx}\n"
                f"STEP: Dy := {_fmt_cramer_expr(my)} = {Dy}\n"
                f"STEP: Dz := {_fmt_cramer_expr(mz)} = {Dz}\n"
                f"STEP: x := Dx // D = {x}\n"
                f"STEP: y := Dy // D = {y}\n"
                f"STEP: z := Dz // D = {z}\n"
                f"STEP: val := p * x * y + q * z * z - (x + y) = {ans}\n"
                f"=> ANS: {ans}"
            )
            nl = f"Solving gives (x, y, z) = ({x}, {y}, {z}), so value is {ans}. Answer: {ans}"
            return f"{body} QED\n{nl}", f"{body}\nCHECK: TRUE FINAL\n{nl}"

    if sf == "set_inclusion_exclusion":
        r000, r100, r010, r001, r110, r101, r011, r111 = v["regions"]
        U = r000 + r100 + r010 + r001 + r110 + r101 + r011 + r111
        A = r100 + r110 + r101 + r111
        B = r010 + r110 + r011 + r111
        C = r001 + r101 + r011 + r111
        AB, AC, BC = r110 + r111, r101 + r111, r011 + r111
        union_all = U - r000
        ans = int(v["ans"])
        if v["variant"] == "exact_one":
            s_sing = A + B + C
            s_pair = AB + AC + BC
            exact_two = s_pair - 3 * r111
            body = (
                f"GIVEN: INT U := {U} ; none_cnt := {r000} ; A := {A} ; B := {B} ; C := {C} ; AB := {AB} ; AC := {AC} ; BC := {BC}\n"
                f"STEP: union_all := U - none_cnt = {union_all}\n"
                f"STEP: sum_singles := A + B + C = {s_sing}\n"
                f"STEP: sum_pairs := AB + AC + BC = {s_pair}\n"
                f"STEP: inter_all := union_all - sum_singles + sum_pairs = {r111}\n"
                f"STEP: exact_two := sum_pairs - 3 * inter_all = {exact_two}\n"
                f"STEP: exact_one := union_all - exact_two - inter_all = {ans}\n"
                f"=> ANS: {ans}"
            )
        elif v["variant"] == "exact_two":
            s_sing = A + B + C
            s_pair = s_sing - union_all + r111
            body = (
                f"GIVEN: INT A := {A} ; B := {B} ; C := {C} ; union_all := {union_all} ; inter_all := {r111}\n"
                f"STEP: sum_singles := A + B + C = {s_sing}\n"
                f"STEP: sum_pairs := sum_singles - union_all + inter_all = {s_pair}\n"
                f"STEP: exact_two := sum_pairs - 3 * inter_all = {ans}\n"
                f"=> ANS: {ans}"
            )
        else:
            u_ab, u_ac, u_bc = A + B - AB, A + C - AC, B + C - BC
            body = (
                f"GIVEN: INT A := {A} ; B := {B} ; C := {C} ; u_ab := {u_ab} ; u_ac := {u_ac} ; u_bc := {u_bc} ; union_all := {union_all}\n"
                f"STEP: AB := A + B - u_ab = {AB}\n"
                f"STEP: AC := A + C - u_ac = {AC}\n"
                f"STEP: BC := B + C - u_bc = {BC}\n"
                f"STEP: inter_all := union_all - (A + B + C) + (AB + AC + BC) = {r111}\n"
                f"STEP: sym_ab_c := AC + BC - 2 * inter_all = {ans}\n"
                f"=> ANS: {ans}"
            )
        nl = f"By inclusion-exclusion, the exact count is {ans}. Answer: {ans}"
        return f"{body} QED\n{nl}", f"{body}\nCHECK: TRUE FINAL\n{nl}"

    if sf == "disjunctive_nested_sat":
        # Reconstruct exact rules directly from the prompt text (works on both fresh & frontier_v2_hard.jsonl!)
        prompt = task["prompt"]
        m_start = re.search(r"specimen_\d+ has property (\w+)\.", prompt)
        p0 = m_start.group(1) if m_start else "p0"
        deads = list(v["dead_exclusions"])
        dead_set = set(deads)
        target = v["target"]
        impls: dict[str, list[str]] = collections.defaultdict(list)
        for a, b in re.findall(r"has property (\w+), it also has property (\w+)\.", prompt):
            impls[a].append(b)
        m_or3 = re.search(r"has property (\w+), it has at least one of: (\w+), (\w+), or (\w+)\.", prompt)
        or3 = list(m_or3.groups()[1:]) if m_or3 else []
        m_or2 = re.search(r"has property (\w+), it has either (\w+) or (\w+)\.", prompt)
        or2_src = m_or2.group(1) if m_or2 else ""
        or2 = [m_or2.group(2), m_or2.group(3)] if m_or2 else []

        def _chain_from(node: str) -> list[str]:
            seq = [node]
            cur = node
            for _ in range(6):
                nxts = impls.get(cur, [])
                if not nxts or nxts[0] in seq:
                    break
                cur = nxts[0]
                seq.append(cur)
            return seq

        lines = [f"GIVEN: {p0} ; ~{deads[0]} ; ~{deads[1]}"]
        lines.append(f"SPLIT: {p0} -> {' | '.join(or3)}")
        for br in or3:
            if br == or2_src:
                lines.append(f"CASE: {br} -> SPLIT: {or2[0]} | {or2[1]}")
                for sb in or2:
                    ch = _chain_from(sb)
                    if ch[-1] in dead_set:
                        lines.append(f"CASE: {' -> '.join(ch)} CONTRA: ~{ch[-1]}")
                    elif ch[-1] == target:
                        lines.append(f"CASE: {' -> '.join(ch)} |= {target}")
                    else:
                        lines.append(f"CASE: {' -> '.join(ch)} |/= {target}")
            else:
                ch = _chain_from(br)
                if ch[-1] in dead_set:
                    lines.append(f"CASE: {' -> '.join(ch)} CONTRA: ~{ch[-1]}")
                elif ch[-1] == target:
                    lines.append(f"CASE: {' -> '.join(ch)} |= {target}")
                else:
                    lines.append(f"CASE: {' -> '.join(ch)} |/= {target}")
        lines.append(f"=> ANS: {gold}")
        body = "\n".join(lines)
        nl = f"All surviving branches {'entail' if gold == 'TRUE' else 'do not entail'} {target}. Answer: {gold}"
        return f"{body} QED\n{nl}", f"{body}\nCHECK: TRUE FINAL\n{nl}"

    raise ValueError(f"Unsupported subfamily: {sf}")


def enrich_frontier_task(task: dict[str, Any], split: str) -> dict[str, Any]:
    """Attach full `rlvr_tasks_halting.jsonl` schema + verified gold symbolic trace."""
    sf = task["subfamily"]
    gold_qed, gold_1r = _build_gold_trace(task)
    prompt_mode2 = task["prompt"] + _MODE2_SUFFIX[sf]
    t = dict(task)
    t["split"] = split
    t["prompt_mode2"] = prompt_mode2
    t["messages"] = [
        {"role": "system", "content": "You are a careful, precise reasoning assistant."},
        {"role": "user", "content": task["prompt"]},
    ]
    t["messages_mode2"] = [
        {"role": "system", "content": SYS_MODE2_HALTING},
        {"role": "user", "content": prompt_mode2},
    ]
    t["gold_trace"] = gold_qed
    t["gold_trace_1r"] = gold_1r
    t["gold_trace_2r"] = None
    t["halting_mode"] = "1round"
    t["target_sft"] = gold_1r
    t["sft_unmask_char_start"] = 0
    t["gold_word_budget"] = max(80, int(round(len(gold_1r.split()) * 1.45)))
    t["gold_meta_count"] = len(re.findall(r"\b(?:GIVEN|STEP|CHAIN|SPLIT|CASE|CONTRA|CHECK|ANS|FINAL|END)\b:?|:=|=>|->", gold_1r))
    sc = score_frontier_v2_native(task["prompt"], gold_1r, t)
    assert sc["ans_correct"] and sc["process_valid"] and sc["reward"] >= 0.90, (
        f"Gold trace self-verification failed on {t['id']} ({sf}): {sc}"
    )
    assert check_alu_trigger(task["prompt"]) is None, f"Prompt ALU trigger on {t['id']}"
    t["meta"] = {
        "verified": True,
        "gold_reward": sc["reward"],
        "contaminated": False,
        "mode": "frontier_v2_rlvr_v4",
    }
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description="Build RLVR v4 Frontier-Hard Dataset (2,450 tasks)")
    ap.add_argument("--coldstart-per-fam", type=int, default=50)
    ap.add_argument("--train-per-fam", type=int, default=250)
    ap.add_argument("--replay-n", type=int, default=700)
    ap.add_argument("--seed-base", type=int, default=770000)
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()

    t0 = time.time()
    gens = [
        ("ordering_csp_hard", gen_ordering_csp_hard),
        ("graph_waypoint_wsp", gen_graph_waypoint_wsp),
        ("arith_inverse_crt", gen_arith_inverse_crt),
        ("set_inclusion_exclusion", gen_set_inclusion_exclusion),
        ("disjunctive_nested_sat", gen_disjunctive_nested_sat),
    ]

    # Load held-out frontier_v2_hard.jsonl (val) & legacy rlvr_tasks_halting.jsonl (replay)
    val_raw = [json.loads(l) for l in open(os.path.join(ROOT, "data", "frontier_v2_hard.jsonl"), encoding="utf-8")]
    val_tasks = [enrich_frontier_task(r, split="rlvr_val") for r in val_raw]
    val_prompts = {r["prompt"].strip() for r in val_tasks}

    legacy_all = [json.loads(l) for l in open(os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"), encoding="utf-8")]
    legacy_prompts = {r["prompt"].strip() for r in legacy_all}

    coldstart_tasks: list[dict[str, Any]] = []
    train_frontier_tasks: list[dict[str, Any]] = []

    for fi, (name, fn) in enumerate(gens, start=1):
        ts = time.time()
        cs_raw = fn(args.coldstart_per_fam, args.seed_base + fi)
        tr_raw = fn(args.train_per_fam, args.seed_base + 1000 + fi)
        for idx, r in enumerate(cs_raw, start=1):
            r["id"] = f"v4cs-{name[:6]}-{idx:04d}"
            enr = enrich_frontier_task(r, split="coldstart")
            assert enr["prompt"].strip() not in val_prompts and enr["prompt"].strip() not in legacy_prompts
            coldstart_tasks.append(enr)
        for idx, r in enumerate(tr_raw, start=1):
            r["id"] = f"v4tr-{name[:6]}-{idx:04d}"
            enr = enrich_frontier_task(r, split="rlvr_train")
            assert enr["prompt"].strip() not in val_prompts and enr["prompt"].strip() not in legacy_prompts
            train_frontier_tasks.append(enr)
        print(
            f"[rlvr-v4] {name:26s}: coldstart={len(cs_raw):3d} train={len(tr_raw):3d} "
            f"(100% gold-trace verified) in {time.time()-ts:.1f}s",
            flush=True,
        )

    # Confirm zero coldstart <-> train prompt collision
    cs_prompts = {r["prompt"].strip() for r in coldstart_tasks}
    assert all(r["prompt"].strip() not in cs_prompts for r in train_frontier_tasks), "coldstart/train overlap!"

    # Select hardest balanced replay tasks from legacy rlvr_train (zero forgetting)
    leg_train = [r for r in legacy_all if r.get("split") == "rlvr_train"]
    rng = random.Random(args.seed_base + 999)
    by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    diff_rank = {"extreme": 3, "hard": 2, "medium": 1, "easy": 0}
    for r in leg_train:
        by_fam[r["family"]].append(r)
    replay_tasks: list[dict[str, Any]] = []
    per_f = args.replay_n // max(1, len(by_fam))
    rem = args.replay_n - per_f * len(by_fam)
    for fi, fam in enumerate(sorted(by_fam)):
        grp = list(by_fam[fam])
        rng.shuffle(grp)
        grp.sort(key=lambda x: diff_rank.get(str(x.get("difficulty", "")), 1), reverse=True)
        take = per_f + (1 if fi < rem else 0)
        replay_tasks.extend(grp[:take])

    all_rows = coldstart_tasks + train_frontier_tasks + replay_tasks + val_tasks
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sp_cnt = collections.Counter(r["split"] for r in all_rows)
    print(
        f"[rlvr-v4] Saved {len(all_rows)} tasks -> {args.out} "
        f"(splits={dict(sp_cnt)}, replay={len(replay_tasks)}) in {time.time()-t0:.1f}s"
    )


if __name__ == "__main__":
    main()
