"""Deterministic `stdin/stdout` Execution Verifier for V6 Competitive Algorithmic RLVR (`verify_v6_stdin_algo.py`).

100% procedural, zero external benchmark contamination.
Executes candidate `stdin/stdout` Python scripts safely in an isolated `python -I` subprocess:
  - Compiles candidate code once and runs each `(stdin, expected_stdout)` test case in a fresh
    `{"__name__": "__main__"}` namespace with `io.StringIO` stdin/stdout redirection.
  - Handles `SystemExit` (`sys.exit(0)`), syntax errors, runtime exceptions, timeouts, and
    per-test stress time budgets (killing naive `O(N^2)` / `O(N!)` solutions cleanly!).
  - Supports both full hidden+stress evaluation (for RLVR reward) AND strictly public-sample-only
    execution feedback (zero hidden-test leakage for Turn-2 Execution-Grounded Repair!).
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from typing import Any

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval.code_tasks import extract_code
from reward_symbolic import is_degenerate_text

V6_STDIN_ALGO_SUBFAMILIES = frozenset({
    "stdin_dp_state_machine",
    "stdin_graph_constrained_sp",
    "stdin_greedy_sweep_intervals",
    "stdin_binary_search_answer",
    "stdin_prefix_subarray_mod",
    "stdin_stack_monotonic",
    "stdin_combinatorics_mod",
    "stdin_bitmask_state_bfs",
})

_FORBIDDEN_IMPORTS_STDIN = frozenset({
    "os", "subprocess", "shutil", "pathlib", "socket", "http", "urllib",
    "requests", "ctypes", "multiprocessing", "threading", "signal", "importlib",
    "builtins", "tempfile", "glob", "pickle", "marshal", "pty", "fcntl",
    "webbrowser", "ftplib", "smtplib", "ssl", "sqlite3",
})
_FORBIDDEN_CALLS_STDIN = frozenset({
    "open", "eval", "exec", "compile", "__import__", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
})
_FORBIDDEN_SYS_ATTRS = frozenset({
    "modules", "meta_path", "path_hooks", "_getframe", "addaudithook", "audit",
})


def check_stdin_code_ast_safety(code: str) -> tuple[bool, str]:
    """AST-validate candidate `stdin/stdout` Python code (allows `sys.stdin`, `input`, stdlib algos)."""
    if not code or not code.strip():
        return False, "empty_code"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError:{e.msg}(line {e.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = (alias.name or "").split(".")[0]
                if root in _FORBIDDEN_IMPORTS_STDIN:
                    return False, f"forbidden_import:{root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_IMPORTS_STDIN:
                return False, f"forbidden_import:{root}"
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in _FORBIDDEN_CALLS_STDIN:
                return False, f"forbidden_call:{fn.id}"
            if isinstance(fn, ast.Attribute) and fn.attr in _FORBIDDEN_CALLS_STDIN:
                return False, f"forbidden_call:{fn.attr}"
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_SYS_ATTRS or (node.attr.startswith("__") and node.attr.endswith("__") and node.attr not in ("__name__", "__main__")):
                return False, f"forbidden_attr:{node.attr}"
    return True, "ok"


def normalize_stdout(s: str) -> str:
    """Normalize stdout for competitive programming comparison (strip trailing spaces/blank edges)."""
    lines = [ln.rstrip() for ln in (s or "").replace("\r\n", "\n").strip().splitlines()]
    return "\n".join(lines)


def _run_stdin_cases_subprocess(
    code: str,
    cases: list[dict[str, Any]],
    per_case_budget_s: float | None = None,
    total_timeout: float = 4.5,
) -> dict[str, Any]:
    """Execute `code` on a list of `{"stdin": str, "expected": str, "budget_s"?: float}` cases in `python -I`."""
    safe, why = check_stdin_code_ast_safety(code)
    if not safe:
        kind = "syntax" if why.startswith("SyntaxError") else "safety"
        return {
            "syntax_ok": not why.startswith("SyntaxError"),
            "safe": safe,
            "passed": 0,
            "total": len(cases),
            "all_passed": False,
            "max_dt": 0.0,
            "error_kind": kind,
            "feedback": why,
        }

    payload = json.dumps({
        "code": code,
        "cases": cases,
        "default_budget": per_case_budget_s,
    })

    harness = (
        "import io, json, sys, time, traceback\n"
        "__raw_stdin = sys.stdin.read()\n"
        "__cfg = json.loads(__raw_stdin)\n"
        "__code_src = __cfg['code']\n"
        "__cases = __cfg['cases']\n"
        "__def_budget = __cfg['default_budget']\n"
        "__real_stdout = sys.stdout\n"
        "__code_obj = compile(__code_src, '<solution>', 'exec')\n"
        "def __norm(s):\n"
        "    return '\\n'.join(ln.rstrip() for ln in (s or '').replace('\\r\\n', '\\n').strip().splitlines())\n"
        "__passed = 0\n"
        "__max_dt = 0.0\n"
        "__err_kind = 'none'\n"
        "__fb = ''\n"
        "for __i, __c in enumerate(__cases):\n"
        "    __inp = __c['stdin']\n"
        "    __exp = __norm(__c['expected'])\n"
        "    __bud = __c.get('budget_s', __def_budget)\n"
        "    __buf_out = io.StringIO()\n"
        "    sys.stdin = io.StringIO(__inp)\n"
        "    sys.stdout = __buf_out\n"
        "    __t0 = time.perf_counter()\n"
        "    try:\n"
        "        exec(__code_obj, {'__name__': '__main__'})\n"
        "    except SystemExit as __se:\n"
        "        if __se.code not in (None, 0):\n"
        "            __dt = time.perf_counter() - __t0\n"
        "            if __dt > __max_dt: __max_dt = __dt\n"
        "            if not __fb:\n"
        "                __err_kind = 'runtime'\n"
        "                __fb = f'Case {__i+1}: SystemExit({__se.code})'\n"
        "            continue\n"
        "    except Exception as __e:\n"
        "        __dt = time.perf_counter() - __t0\n"
        "        if __dt > __max_dt: __max_dt = __dt\n"
        "        if not __fb:\n"
        "            __err_kind = 'runtime'\n"
        "            __fb = f'Case {__i+1}: {type(__e).__name__}: {__e}'\n"
        "        continue\n"
        "    __dt = time.perf_counter() - __t0\n"
        "    if __dt > __max_dt: __max_dt = __dt\n"
        "    __got = __norm(__buf_out.getvalue())\n"
        "    if __got != __exp:\n"
        "        if not __fb:\n"
        "            __err_kind = 'wrong_answer'\n"
        "            __fb = f'Case {__i+1} wrong answer: expected={__exp[:160]!r}, got={__got[:160]!r}'\n"
        "        continue\n"
        "    if __bud is not None and __dt > float(__bud):\n"
        "        if not __fb:\n"
        "            __err_kind = 'tle'\n"
        "            __fb = f'Case {__i+1} TLE: {__dt:.3f}s > {float(__bud):.2f}s budget'\n"
        "        continue\n"
        "    __passed += 1\n"
        "sys.stdout = __real_stdout\n"
        "print('__V6_RES__' + json.dumps({'passed': __passed, 'total': len(__cases), 'max_dt': round(__max_dt, 4), 'error_kind': __err_kind, 'feedback': __fb}))\n"
    )

    try:
        r = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=total_timeout,
        )
    except subprocess.TimeoutExpired:
        return {
            "syntax_ok": True,
            "safe": True,
            "passed": 0,
            "total": len(cases),
            "all_passed": False,
            "max_dt": total_timeout,
            "error_kind": "timeout",
            "feedback": f"TimeoutExpired (>{total_timeout:.1f}s total — likely O(N^2)/O(N!) or infinite loop)",
        }
    except Exception as e:
        return {
            "syntax_ok": True,
            "safe": True,
            "passed": 0,
            "total": len(cases),
            "all_passed": False,
            "max_dt": 0.0,
            "error_kind": "runtime",
            "feedback": f"subprocess_error:{e}",
        }

    for ln in reversed((r.stdout or "").splitlines()):
        if ln.startswith("__V6_RES__"):
            try:
                d = json.loads(ln[len("__V6_RES__"):])
                passed = int(d["passed"])
                total = int(d["total"])
                return {
                    "syntax_ok": True,
                    "safe": True,
                    "passed": passed,
                    "total": total,
                    "all_passed": (total > 0 and passed == total),
                    "max_dt": float(d["max_dt"]),
                    "error_kind": "none" if (total > 0 and passed == total) else str(d.get("error_kind", "wrong_answer")),
                    "feedback": str(d.get("feedback", "")),
                }
            except Exception:
                break

    err_tail = (r.stderr or r.stdout or "no_output").strip()[-300:]
    return {
        "syntax_ok": True,
        "safe": True,
        "passed": 0,
        "total": len(cases),
        "all_passed": False,
        "max_dt": 0.0,
        "error_kind": "runtime",
        "feedback": err_tail,
    }


def grade_v6_stdin_plain(
    task: dict[str, Any],
    raw_text: str,
    total_timeout: float = 5.0,
) -> dict[str, Any]:
    """Grade a Plain-CoT `stdin/stdout` completion on public + hidden + stress tests."""
    degen = is_degenerate_text(raw_text)
    code = extract_code(raw_text)
    if degen or not code.strip():
        return {
            "correct": False,
            "reward": 0.0,
            "passed": 0,
            "total": len(task.get("public_cases", [])) + len(task.get("hidden_cases", [])) + len(task.get("stress_cases", [])),
            "max_dt": 0.0,
            "error_kind": "degen" if degen else "empty",
            "feedback": "degenerate_or_empty",
            "degen": degen,
        }

    all_cases: list[dict[str, Any]] = []
    for c in task.get("public_cases", []):
        all_cases.append({"stdin": c["stdin"], "expected": c["expected"], "budget_s": 1.0})
    for c in task.get("hidden_cases", []):
        all_cases.append({"stdin": c["stdin"], "expected": c["expected"], "budget_s": 1.0})
    stress_budget = float(task.get("stress_budget_s", 0.45))
    for c in task.get("stress_cases", []):
        all_cases.append({"stdin": c["stdin"], "expected": c["expected"], "budget_s": stress_budget})

    res = _run_stdin_cases_subprocess(code, all_cases, total_timeout=total_timeout)
    tot = max(1, res["total"])
    frac = res["passed"] / tot
    reward = 1.0 if res["all_passed"] else round(0.45 * frac, 4)
    return {
        "correct": bool(res["all_passed"]),
        "reward": float(reward),
        "passed": int(res["passed"]),
        "total": int(res["total"]),
        "max_dt": float(res["max_dt"]),
        "error_kind": res["error_kind"],
        "feedback": res["feedback"],
        "degen": False,
    }


def run_v6_public_feedback(task: dict[str, Any], raw_text: str) -> tuple[bool, str]:
    """Strictly PUBLIC-SAMPLE-ONLY sandbox execution (zero hidden-test leakage for Turn-2 repair!)."""
    code = extract_code(raw_text)
    pub_cases = [
        {"stdin": c["stdin"], "expected": c["expected"], "budget_s": 1.5}
        for c in task.get("public_cases", [])
    ]
    res = _run_stdin_cases_subprocess(code, pub_cases, total_timeout=3.0)
    if res["all_passed"]:
        return True, (
            f"All {res['total']} public sample cases passed, but hidden edge cases or large-N "
            f"time/complexity constraints failed. Re-check boundary conditions, integer overflow/modulo, "
            f"disconnected/empty edge cases, and ensure optimal time complexity."
        )
    return False, (
        f"Public sample execution failed ({res['passed']}/{res['total']} passed, {res['error_kind']}): "
        f"{res['feedback']}"
    )
