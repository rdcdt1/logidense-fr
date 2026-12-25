"""CPU-only unit tests for V6 Procedural Stdin/Stdout Competitive Algorithmic Suite."""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from grounded_exec_loop import extract_public_samples_from_prompt
from train_lever2_plain_rlvr import (
    clean_plain_prompt,
    grade_plain_rollout,
    run_public_sandbox_feedback,
    sample_round_pool,
)
from verify_v6_stdin_algo import (
    V6_STDIN_ALGO_SUBFAMILIES,
    check_stdin_code_ast_safety,
    grade_v6_stdin_plain,
    run_v6_public_feedback,
)


def main() -> None:
    # 1. AST safety checks
    ok, why = check_stdin_code_ast_safety("import sys, heapq\ndata = sys.stdin.read().split()\nprint(len(data))\n")
    assert ok, f"Expected safe stdin code, got {why}"
    ok_bad1, _ = check_stdin_code_ast_safety("import os\nos.system('echo hi')\n")
    assert not ok_bad1, "os import must be blocked"
    ok_bad2, _ = check_stdin_code_ast_safety("open('secret.txt').read()\n")
    assert not ok_bad2, "open() must be blocked"
    ok_bad3, _ = check_stdin_code_ast_safety("import sys\nprint(sys._getframe())\n")
    assert not ok_bad3, "sys._getframe must be blocked"
    print("[test_v6] 1/5 AST safety checks passed")

    # 2. Dataset integrity & per-family gold / wrong / public-feedback verification
    v6_path = os.path.join(ROOT, "data", "v6_stdin_algo_tasks.jsonl")
    assert os.path.exists(v6_path), f"Missing {v6_path}"
    rows = [json.loads(ln) for ln in open(v6_path, encoding="utf-8")]
    assert len(rows) >= 960, f"Unexpected dataset size: {len(rows)}"

    seen_fams: set[str] = set()
    for r in rows:
        sf = r["subfamily"]
        if sf in seen_fams:
            continue
        seen_fams.add(sf)

        # Prompt format + public sample parser
        u_txt, msgs = clean_plain_prompt(r)
        assert len(msgs) == 2 and "stdin/stdout" in u_txt
        spec = extract_public_samples_from_prompt(r["prompt"])
        assert spec["mode"] == "stdin" and len(spec["samples"]) == len(r["public_cases"])

        # Gold passes 100% through BOTH verify_v6_stdin_algo AND train_lever2_plain_rlvr
        gold_resp = f"Plan: optimal algorithm.\n```python\n{r['gold_code']}\n```"
        g_v6 = grade_v6_stdin_plain(r, gold_resp)
        assert g_v6["correct"] and g_v6["reward"] == 1.0, f"Gold failed on {sf}: {g_v6}"
        g_l2 = grade_plain_rollout(r, gold_resp)
        assert g_l2["ans_ok"] and g_l2["reward"] >= 1.0, f"L2 gold failed on {sf}: {g_l2}"

        # Wrong code fails cleanly & public feedback reports ONLY public sample diff (never hidden!)
        wrong_code = "import sys\n_ = sys.stdin.read()\nprint(-999999999)\n"
        g_bad = grade_plain_rollout(r, f"```python\n{wrong_code}\n```")
        assert not g_bad["ans_ok"] and g_bad["reward"] < 0.0
        pub_ok, fb_direct = run_v6_public_feedback(r, f"```python\n{wrong_code}\n```")
        assert not pub_ok and "Public sample execution failed" in fb_direct
        fb_l2 = run_public_sandbox_feedback(r, wrong_code)
        assert "Public sample execution failed" in fb_l2
        # Verify ZERO hidden input strings leak into feedback!
        for hc in r["hidden_cases"]:
            assert hc["stdin"].strip() not in fb_l2 or hc["stdin"].strip() in r["public_cases"][0]["stdin"]

    assert seen_fams == V6_STDIN_ALGO_SUBFAMILIES, f"Missing families: {V6_STDIN_ALGO_SUBFAMILIES - seen_fams}"
    print(f"[test_v6] 2/5 Verified all {len(seen_fams)}/8 families (gold pass, wrong fail, zero-leak public feedback)")

    # 3. Verify public-pass-but-hidden-fail case gives clean generic feedback (no hidden test leakage!)
    sample_r = rows[0]
    p0_in = sample_r["public_cases"][0]["stdin"]
    p0_out = sample_r["public_cases"][0]["expected"]
    p1_in = sample_r["public_cases"][1]["stdin"]
    p1_out = sample_r["public_cases"][1]["expected"]
    hardcoded = (
        "import sys\n"
        "s = sys.stdin.read()\n"
        f"if s == {p0_in!r}: print({p0_out!r})\n"
        f"elif s == {p1_in!r}: print({p1_out!r})\n"
        "else: print(-1)\n"
    )
    pub_ok, fb_hc = run_v6_public_feedback(sample_r, f"```python\n{hardcoded}\n```")
    assert pub_ok and "All 2 public sample cases passed" in fb_hc, f"Unexpected hardcoded feedback: {fb_hc}"
    g_hc = grade_plain_rollout(sample_r, f"```python\n{hardcoded}\n```")
    assert not g_hc["ans_ok"], "Hardcoded public-only hack MUST fail hidden+stress grading!"
    print("[test_v6] 3/5 Anti-hardcoding & zero hidden-test leakage verified")

    # 4. Balanced curriculum sampling with v5 + v6 mix
    v5_path = os.path.join(ROOT, "data", "rlvr_v5_mega_tasks.jsonl")
    v5_tr = [json.loads(ln) for ln in open(v5_path, encoding="utf-8") if json.loads(ln).get("split") == "rlvr_train"]
    v6_tr = [r for r in rows if r.get("split") == "rlvr_train"]
    pool = sample_round_pool(v5_tr + v6_tr, cap=80, seed=42, v6_weight=0.55)
    assert len(pool) == 80
    n_v6 = sum(1 for r in pool if r["subfamily"] in V6_STDIN_ALGO_SUBFAMILIES)
    assert 40 <= n_v6 <= 48, f"Expected ~44 V6 tasks in 80-task round, got {n_v6}"
    v6_sfs = {r["subfamily"] for r in pool if r["subfamily"] in V6_STDIN_ALGO_SUBFAMILIES}
    assert len(v6_sfs) == 8, f"All 8 V6 families must appear in a round, got {len(v6_sfs)}"
    print(f"[test_v6] 4/5 Balanced V5+V6 curriculum sampling verified ({n_v6}/80 V6 across 8/8 families)")

    # 5. Backward compatibility (v6_weight=0.0 yields 0 V6 tasks)
    pool0 = sample_round_pool(v5_tr, cap=80, seed=42, v6_weight=0.0)
    assert len(pool0) == 80 and all(r["subfamily"] not in V6_STDIN_ALGO_SUBFAMILIES for r in pool0)
    print("[test_v6] 5/5 Backward compatibility verified")
    print("[test_v6] ALL TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
