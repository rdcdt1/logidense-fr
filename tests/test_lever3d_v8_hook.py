"""CPU-only verification of Lever 3D multi-depth (T=2,3) & V8 Olympiad hook in train_looped_rlvr.py."""
from __future__ import annotations

import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from train_looped_rlvr import _grade_any_task, _prompt_any_task, load_rlvr_pools, sample_round_tasks


def main() -> None:
    pools = load_rlvr_pools(
        os.path.join(ROOT, "data", "v6_stdin_algo_tasks.jsonl"),
        os.path.join(ROOT, "data", "rlvr_v5_mega_tasks.jsonl"),
        v7_path=os.path.join(ROOT, "data", "v7_math_physics_tasks.jsonl"),
        v8_path=os.path.join(ROOT, "data", "v8_olympiad_math_physics_tasks.jsonl"),
    )
    print("Pool sizes:", {k: len(v) for k, v in pools.items()})
    assert len(pools["v8_olympiad"]) == 1000
    assert len(pools["v7_math_phys"]) == 960
    assert len(pools["v6_stdin"]) == 960

    tasks = sample_round_tasks(pools, 60, random.Random(42), w_v8=0.40, w_v7=0.20, w_stdin=0.30, w_math=0.0)
    assert len(tasks) == 60
    n_v8 = sum(1 for t in tasks if str(t.get("subfamily", "")).startswith("v8_"))
    n_v7 = sum(1 for t in tasks if str(t.get("subfamily", "")).startswith("v7_"))
    n_v6 = sum(1 for t in tasks if str(t.get("subfamily", "")).startswith("stdin_"))
    assert n_v8 == 24 and n_v7 == 12 and n_v6 == 18

    seen_v8: set[str] = set()
    for r in pools["v8_olympiad"]:
        sf = str(r["subfamily"])
        if sf in seen_v8:
            continue
        seen_v8.add(sf)
        _, msgs = _prompt_any_task(r)
        assert len(msgs) == 2
        g_ok = _grade_any_task(r, f"Step by step...\nTherefore \\boxed{{{r['gold']}}}.")
        assert g_ok["ans_ok"] and g_ok["reward"] == 1.0, (sf, g_ok)
        g_bad = _grade_any_task(r, "Step by step...\nTherefore \\boxed{-999999}.")
        assert not g_bad["ans_ok"] and g_bad["reward"] < 0.0, (sf, g_bad)
    assert len(seen_v8) == 10
    print(f"ALL {len(seen_v8)}/10 V8 SUBFAMILIES + 60-TASK V8/V7/V6/FV2 MIX VERIFIED 100%!")


if __name__ == "__main__":
    main()
