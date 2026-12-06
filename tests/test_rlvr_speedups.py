"""Pure-CPU unit tests for `train_looped_rlvr.py` speedup & compact-code features."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from train_looped_rlvr import (
    SYS_CODE_COMPACT,
    _prompt_any_task_cas,
    should_stop_task_early,
)


def _ok() -> dict:
    return {"ans_ok": True, "reward": 1.0, "reason": "ok", "degen": False}


def _bad(degen: bool = False, reason: str = "wrong") -> dict:
    return {"ans_ok": False, "reward": -0.2, "reason": reason, "degen": degen}


def test_should_stop_task_early_rules() -> None:
    # 1. Never stops after only 1 wave.
    assert not should_stop_task_early([_ok()], [100], max_new=1024, anti_rush=True)
    assert not should_stop_task_early([_bad()], [100], max_new=1024, anti_rush=True)

    # 2. Never drops 0/k unsolved hard tasks.
    assert not should_stop_task_early([_bad(), _bad()], [200, 300], max_new=1024, anti_rush=True)
    assert not should_stop_task_early([_bad(), _bad(), _bad()], [200, 300, 400], max_new=1024, anti_rush=False)

    # 3. All-pass stops only after >= 3 waves.
    assert not should_stop_task_early([_ok(), _ok()], [200, 210], max_new=1024, anti_rush=True)
    assert should_stop_task_early([_ok(), _ok(), _ok()], [200, 210, 190], max_new=1024, anti_rush=True)

    # 4. Win + finished failure stops after 2 waves (optimal SimPO + GRPO unit ready).
    assert should_stop_task_early([_ok(), _bad()], [300, 450], max_new=1024, anti_rush=True)
    assert should_stop_task_early([_bad(), _ok()], [450, 300], max_new=1024, anti_rush=True)

    # 5. Anti-rush protects clean truncated failures: keeps running to search for a finished negative!
    assert not should_stop_task_early([_ok(), _bad()], [300, 1024], max_new=1024, anti_rush=True)
    assert should_stop_task_early([_ok(), _bad()], [300, 1024], max_new=1024, anti_rush=False)

    # 6. Degenerate/repeat-loop truncated failures ARE valid SimPO negatives even under anti_rush=True.
    assert should_stop_task_early(
        [_ok(), _bad(degen=True, reason="repeat_loop")], [300, 1024], max_new=1024, anti_rush=True
    )
    print("  [PASS] should_stop_task_early zero-signal-loss policy verified")


def test_compact_code_prompt_routing() -> None:
    code_task = {
        "id": "v6-test-1",
        "subfamily": "stdin_dp_state_machine",
        "prompt": "Read N from stdin and print N*2.",
    }
    body, msgs, uses_cas = _prompt_any_task_cas(code_task, use_cas=True, compact_code=True)
    assert body == "Read N from stdin and print N*2."
    assert not uses_cas
    assert msgs[0]["role"] == "system" and msgs[0]["content"] == SYS_CODE_COMPACT
    assert msgs[1]["role"] == "user" and msgs[1]["content"] == body

    # Non-compact code falls back to normal plain prompt.
    _, msgs_plain, uses_cas_plain = _prompt_any_task_cas(code_task, use_cas=False, compact_code=False)
    assert not uses_cas_plain
    assert msgs_plain[0]["content"] != SYS_CODE_COMPACT

    # Non-code math task is untouched by compact_code=True.
    math_task = {
        "id": "v8-test-1",
        "subfamily": "v8_aime_modular_order",
        "prompt": "Find 2^10 mod 1000.",
    }
    _, msgs_math, uses_cas_math = _prompt_any_task_cas(math_task, use_cas=False, compact_code=True)
    assert not uses_cas_math
    assert msgs_math[0]["content"] != SYS_CODE_COMPACT
    print("  [PASS] compact_code prompt routing verified")


def test_tiny_smoke_speedup_flags() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONUTF8"] = "1"
        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "train_looped_rlvr.py"),
            "--tiny-smoke",
            "--early-stop-waves",
            "--compact-code-prompt",
            "--anti-rush",
            "--train-passes",
            "3",
            "--multi-depth",
            "--out",
            td,
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        assert res.returncode == 0, f"tiny-smoke failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        log_path = os.path.join(td, "train_looped_rlvr.log.jsonl")
        assert os.path.exists(log_path)
        rec = json.loads(open(log_path, encoding="utf-8").read().strip().splitlines()[-1])
        assert "rollouts_run" in rec and "rollouts_saved" in rec
        meta_path = os.path.join(td, "final", "loop_config.json")
        assert os.path.exists(meta_path)
        meta = json.loads(open(meta_path, encoding="utf-8").read())
        assert meta.get("early_stop_waves") is True
        assert meta.get("compact_code_prompt") is True
    print("  [PASS] train_looped_rlvr.py --tiny-smoke --early-stop-waves --compact-code-prompt verified")


if __name__ == "__main__":
    test_should_stop_task_early_rules()
    test_compact_code_prompt_routing()
    test_tiny_smoke_speedup_flags()
    print("[ALL PASS] test_rlvr_speedups.py")
