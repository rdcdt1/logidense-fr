"""Lever 1: Execution-Grounded Fresh-KV Repair & Plain-CoT Python Scratchpad Engine.

100% ZERO-CHEATING / ZERO-GOLD / ZERO-CONTAMINATION:
  - Reads ONLY the raw user prompt string (`prompt_text`) and the model's own generated text.
  - NEVER touches hidden test suites, `item["meta"]["tests"]`, `item["meta"]["inputs"]`, or `gold`.
  - Runs all candidate Python code strictly inside AST-checked isolated `python -I` subprocesses
    with hard 2.5s timeouts and stdlib-only math/algorithm modules (zero Z3, zero OS/IO/network).

Two core grounded loops:
  1. `run_code_grounded_repair(...)` — for competition coding (`code_live`, `code_hard`) AND
     unstructured real-world Python tasks:
       * Parses public Sample Input/Output (AtCoder, Codeforces/APPS) OR LeetCode functional
         `Example k: Input: ... Output: ...` + `class Solution` starter signature directly from
         `prompt_text` alone.
       * Executes candidate code in `python -I` against all extracted public samples (or runs
         AST/smoke/self-assert checks on unstructured real-world code).
       * On ANY syntax error, runtime crash, timeout, or sample mismatch, discards the old KV
         cache completely (FRESH KV — zero self-anchoring!) and runs targeted grounded repair
         given the exact `python -I` traceback / expected-vs-actual diff.
       * Monotonic hill-climbing across attempts & `K` seeds: never replaces a candidate that
         passed MORE public samples with one that passed fewer.

  2. `run_scratchpad_math_loop(...)` — for Plain-CoT math, physics, STEM, symbolic, and real-world
     quantitative reasoning (`math_l5`, `physics_hard`, `frontier_v2`, `mmlu_pro_stem`, `rw10`):
       * Turn 0: Model solves step by step with a concise self-contained pure-Python calculation
         script (`math`, `fractions`, `decimal`, `itertools`, `collections`, `heapq`, `bisect`).
       * Executes the script in isolated `python -I` (with 1 Fresh-KV repair on runtime/syntax error).
       * Turn 1 (Short Fresh-KV Final Readout): Feeds exact computed `stdout` back to emit a clean,
         unit-checked, exact final answer — eliminating mental arithmetic/decimal/combinatorial slips!
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import time
from typing import Any, Callable

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval.code_tasks import extract_code
from verify_code_reveng_mod import check_code_ast_safety

_SAFE_CODE_PRELUDE = (
    "from typing import *\n"
    "import math, fractions, decimal, collections, itertools, functools, heapq, bisect, re, json\n"
)

# Relaxed AST check for competition stdin/stdout code (allows `import sys` for `sys.stdin` / `sys.setrecursionlimit`)
_FORBIDDEN_IMPORTS_EXEC = frozenset({
    "os", "subprocess", "shutil", "pathlib", "socket", "http", "urllib", "requests",
    "ctypes", "multiprocessing", "threading", "signal", "importlib", "builtins",
    "tempfile", "glob", "pickle", "marshal", "pty", "fcntl", "webbrowser",
})
_FORBIDDEN_CALLS_EXEC = frozenset({
    "open", "eval", "exec", "compile", "__import__", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
})


def check_exec_ast_safety(code: str, allow_sys_io: bool = True) -> tuple[bool, str]:
    """AST safety gate permitting `sys` (for stdin/stdout/recursionlimit) while blocking OS/net/files."""
    if not code or not code.strip():
        return False, "empty_code"
    if len(code) > 25000:
        return False, "code_too_long"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} (line {e.lineno})"

    forb_imp = _FORBIDDEN_IMPORTS_EXEC if allow_sys_io else (_FORBIDDEN_IMPORTS_EXEC | {"sys", "io"})
    forb_call = _FORBIDDEN_CALLS_EXEC if allow_sys_io else (_FORBIDDEN_CALLS_EXEC | {"input"})

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                rm = al.name.split(".")[0]
                if rm in forb_imp:
                    return False, f"forbidden_import:{rm}"
        elif isinstance(node, ast.ImportFrom):
            rm = (node.module or "").split(".")[0]
            if rm in forb_imp:
                return False, f"forbidden_import:{rm}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forb_call:
                return False, f"forbidden_call:{node.func.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            if node.attr not in (
                "__init__", "__len__", "__repr__", "__str__", "__eq__", "__lt__",
                "__le__", "__gt__", "__ge__", "__hash__", "__iter__", "__next__",
                "__contains__", "__getitem__", "__setitem__", "__name__", "__main__",
            ):
                return False, f"forbidden_dunder:{node.attr}"
    return True, "ok"


# --------------------------------------------------------------------------- #
# 1. Pure Prompt-Only Public Sample Extractor (ZERO Gold / Hidden Test Access!)
# --------------------------------------------------------------------------- #
def _extract_starter_signature(prompt_text: str) -> tuple[str, str | None, bool]:
    """Detect optional Starter Code block + entry function name + whether it's class Solution."""
    m = re.search(r"Starter code:\s*```(?:python|py)?\s*\n(.*?)```", prompt_text, re.DOTALL | re.IGNORECASE)
    if not m:
        return "", None, False
    starter = m.group(1)
    is_sol = "class Solution" in starter
    m_fn = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", starter)
    fn_name = m_fn.group(1) if m_fn else None
    return starter, fn_name, is_sol


def _parse_kwarg_assignment_line(inp_str: str) -> dict[str, Any] | None:
    """Safely parse LeetCode `Input: n = 4, k = 6` or `nums = [1, 2], target = 3` into kwargs dict."""
    s = inp_str.strip()
    if not s:
        return None
    # Convert `a = 1, b = [2, 3]` into Python call `f(a=1, b=[2, 3])` and parse AST strictly for literals!
    # Replace JSON booleans/null only outside quotes if simple
    s_py = re.sub(r"\btrue\b", "True", s)
    s_py = re.sub(r"\bfalse\b", "False", s_py)
    s_py = re.sub(r"\bnull\b", "None", s_py)
    try:
        tree = ast.parse(f"__f({s_py})", mode="eval")
        call = tree.body
        if not isinstance(call, ast.Call):
            return None
        kwargs: dict[str, Any] = {}
        for kw in call.keywords:
            if kw.arg is None:
                return None
            kwargs[kw.arg] = ast.literal_eval(kw.value)
        if kwargs:
            return kwargs
        if call.args:
            return {"__pos__": [ast.literal_eval(a) for a in call.args]}
    except Exception:
        return None
    return None


def _parse_json_or_py_literal(s: str) -> tuple[bool, Any]:
    raw = s.strip()
    if not raw:
        return False, None
    try:
        return True, json.loads(raw)
    except Exception:
        pass
    try:
        s_py = re.sub(r"\btrue\b", "True", raw)
        s_py = re.sub(r"\bfalse\b", "False", s_py)
        s_py = re.sub(r"\bnull\b", "None", s_py)
        return True, ast.literal_eval(s_py)
    except Exception:
        return False, raw


def _clean_io_block(txt: str) -> str:
    # Stop if explanatory prose starts after a blank line in AtCoder Sample Output
    lines = txt.strip().splitlines()
    out: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            if out:
                break
            continue
        # Stop at obvious prose explanation lines following a sample output
        if out and re.match(
            r"^(?:Note|Explanation|Since|Thus|There are|There is|It is|In the|For the|Sample |Example |Constraints|-----)",
            s,
        ):
            break
        out.append(ln.rstrip())
    return "\n".join(out).strip()


def extract_public_samples_from_prompt(prompt_text: str) -> dict[str, Any]:
    """Extract public sample test cases strictly from `prompt_text` alone (zero gold!).

    Returns:
      {
        "mode": "functional" | "stdin" | "none",
        "starter_code": str,
        "func_name": str | None,
        "is_solution_class": bool,
        "samples": list[dict],   # {"input": ..., "output": ...}
      }
    """
    text = prompt_text or ""
    starter, fn_name, is_sol = _extract_starter_signature(text)

    # 1. Functional LeetCode-style (`Starter code` + `Example k: Input: ... Output: ...`)
    if starter and fn_name:
        func_samples: list[dict[str, Any]] = []
        pat_ex = re.compile(
            r"Input:\s*(.+?)\s*\n\s*Output:\s*(.+?)(?:\n\s*(?:Explanation:|Example\s+\d+|Constraints:|Starter code:|$)|\Z)",
            re.DOTALL,
        )
        for m in pat_ex.finditer(text):
            inp_raw = m.group(1).strip().splitlines()[0].strip()
            out_raw = m.group(2).strip().splitlines()[0].strip()
            kw = _parse_kwarg_assignment_line(inp_raw)
            ok_o, exp_val = _parse_json_or_py_literal(out_raw)
            if kw is not None and ok_o:
                func_samples.append({"kwargs": kw, "output": exp_val, "raw_in": inp_raw, "raw_out": out_raw})
        if func_samples:
            return {
                "mode": "functional",
                "starter_code": starter,
                "func_name": fn_name,
                "is_solution_class": is_sol,
                "samples": func_samples[:6],
            }

    # 2. AtCoder / CodeChef / Kattis / LiveCodeBench / APPS Stdin/Stdout:
    #    matches `Sample Input 1`, `Sample Input:`, `Sample Input 1:`, `-----Sample Input 1:-----`
    stdin_samples: list[dict[str, str]] = []
    pat_at = re.compile(
        r"(?:-*\s*)?Sample Input\s*(\d*)\s*:?\s*-*\s*\n+(.*?)\n+(?:-*\s*)?Sample Output\s*\1\s*:?\s*-*\s*\n+(.*?)(?=\n+(?:-*\s*)?Sample Input|\n+(?:-*\s*)?Constraints|\n+(?:-*\s*)?Notes?|\n+(?:-*\s*)?EXPLANATION|\n+-----|\Z)",
        re.DOTALL | re.IGNORECASE,
    )
    for m in pat_at.finditer(text):
        inp = _clean_io_block(m.group(2))
        out = _clean_io_block(m.group(3))
        if inp and out:
            stdin_samples.append({"input": inp + "\n", "output": out})

    # 3. Codeforces / APPS `-----Examples-----` / `-----Example-----` with repeating `Input\n...\nOutput\n...`
    if not stdin_samples:
        ex_sec = text
        m_sec = re.search(r"-{3,}\s*Examples?\s*-{3,}(.*?)(?:-{3,}\s*Notes?\s*-{3,}|\Z)", text, re.DOTALL | re.IGNORECASE)
        if m_sec:
            ex_sec = m_sec.group(1)
        pat_cf = re.compile(
            r"(?:^|\n)\s*Input\s*:?\s*\n(.*?)\n\s*Output\s*:?\s*\n(.*?)(?=\n\s*Input\s*:?\s*\n|\n\s*-{3,}|\n\s*Note\b|\n\s*Explanation\b|\Z)",
            re.DOTALL,
        )
        for m in pat_cf.finditer(ex_sec):
            inp = m.group(1).strip()
            out = _clean_io_block(m.group(2))
            if inp and out:
                stdin_samples.append({"input": inp + "\n", "output": out})

    # 4. Generic `Input:\n...\nOutput:\n...` fallback (if not functional)
    if not stdin_samples and not starter:
        pat_gen = re.compile(
            r"Example\s*\d*\s*:?\s*\n+Input\s*:?\s*\n+(.*?)\n+Output\s*:?\s*\n+(.*?)(?=\n+Example|\n+Explanation|\n+Constraints|\Z)",
            re.DOTALL,
        )
        for m in pat_gen.finditer(text):
            inp = _clean_io_block(m.group(1))
            out = _clean_io_block(m.group(2))
            if inp and out and "=" not in inp.splitlines()[0]:
                stdin_samples.append({"input": inp + "\n", "output": out})

    if stdin_samples:
        return {
            "mode": "stdin",
            "starter_code": starter,
            "func_name": fn_name,
            "is_solution_class": is_sol,
            "samples": stdin_samples[:6],
        }

    return {
        "mode": "none",
        "starter_code": starter,
        "func_name": fn_name,
        "is_solution_class": is_sol,
        "samples": [],
    }


# --------------------------------------------------------------------------- #
# 2. Isolated Subprocess Execution Engine (`python -I`, 2.5s timeout)
# --------------------------------------------------------------------------- #
def _norm_stdout(s: str) -> str:
    return "\n".join(ln.rstrip() for ln in (s or "").strip().splitlines())


def execute_code_against_public_samples(
    code: str,
    spec: dict[str, Any],
    timeout: float = 2.5,
) -> dict[str, Any]:
    """Execute candidate Python code against prompt-only public samples (or syntax/self-test smoke).

    Returns:
      {
        "syntax_ok": bool,
        "passed": int,
        "total": int,
        "all_passed": bool,
        "feedback": str,      # Crisp diagnostic for Fresh-KV repair
        "error_kind": str,    # "ok" | "syntax" | "runtime" | "timeout" | "mismatch" | "unsafe"
      }
    """
    safe, why = check_exec_ast_safety(code, allow_sys_io=True)
    if not safe:
        kind = "syntax" if why.startswith("SyntaxError") else "unsafe"
        return {
            "syntax_ok": False, "passed": 0, "total": len(spec.get("samples") or []),
            "all_passed": False, "feedback": f"Code check failed: {why}", "error_kind": kind,
        }

    mode = spec.get("mode", "none")
    samples = list(spec.get("samples") or [])

    # Mode A: Functional (`class Solution` or top-level `def`)
    if mode == "functional" and samples:
        starter = spec.get("starter_code", "")
        fn_name = spec["func_name"]
        is_sol = bool(spec.get("is_solution_class", False))
        body = code if (not is_sol or "class Solution" in code) else (starter + "\n" + code)
        passed = 0
        first_fb = ""
        first_kind = "ok"
        for idx, smp in enumerate(samples, 1):
            kw = smp["kwargs"]
            exp = smp["output"]
            if "__pos__" in kw:
                call_stmt = f"_res = _fn(*{kw['__pos__']!r})"
            else:
                call_stmt = f"_res = _fn(**{kw!r})"
            target_fn = f"Solution().{fn_name}" if is_sol else fn_name
            harness = (
                _SAFE_CODE_PRELUDE + body + "\n\n"
                f"_fn = {target_fn}\n"
                f"{call_stmt}\n"
                "print('__RES_JSON__' + json.dumps(_res))\n"
            )
            try:
                r = subprocess.run(
                    [sys.executable, "-I", "-c", harness],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                first_fb = first_fb or f"Public Example {idx} ({smp['raw_in']}) TIMED OUT (>{timeout}s — algorithm too slow or infinite loop)."
                first_kind = "timeout"
                break
            if r.returncode != 0:
                err_ln = (r.stderr or r.stdout or "RuntimeError").strip().splitlines()
                tail = "\n".join(err_ln[-4:])
                first_fb = first_fb or f"Public Example {idx} ({smp['raw_in']}) CRASHED:\n{tail}"
                first_kind = "runtime"
                break
            got_line = ""
            for ln in reversed((r.stdout or "").splitlines()):
                if ln.startswith("__RES_JSON__"):
                    got_line = ln[len("__RES_JSON__"):]
                    break
            try:
                got_val = json.loads(got_line)
            except Exception:
                got_val = got_line
            if got_val == exp:
                passed += 1
            else:
                first_fb = first_fb or (
                    f"Public Example {idx} WRONG ANSWER on Input ({smp['raw_in']}):\n"
                    f"  Expected: {exp!r}\n  Actual:   {got_val!r}"
                )
                first_kind = "mismatch"
        return {
            "syntax_ok": True, "passed": passed, "total": len(samples),
            "all_passed": (passed == len(samples)),
            "feedback": first_fb or f"All {passed}/{len(samples)} public examples passed.",
            "error_kind": "ok" if passed == len(samples) else first_kind,
        }

    # Mode B: Stdin/Stdout script
    if mode == "stdin" and samples:
        full_code = _SAFE_CODE_PRELUDE + code
        passed = 0
        first_fb = ""
        first_kind = "ok"
        for idx, smp in enumerate(samples, 1):
            try:
                r = subprocess.run(
                    [sys.executable, "-I", "-c", full_code],
                    input=smp["input"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                first_fb = first_fb or f"Sample {idx} TIMED OUT (>{timeout}s — check infinite loop or complexity) on input:\n{smp['input'][:240]}"
                first_kind = "timeout"
                break
            if r.returncode != 0:
                err_ln = (r.stderr or r.stdout or "RuntimeError").strip().splitlines()
                tail = "\n".join(err_ln[-4:])
                first_fb = first_fb or f"Sample {idx} CRASHED on input:\n{smp['input'][:200]}\nError:\n{tail}"
                first_kind = "runtime"
                break
            got = _norm_stdout(r.stdout)
            exp = _norm_stdout(smp["output"])
            if got == exp:
                passed += 1
            else:
                first_fb = first_fb or (
                    f"Sample {idx} WRONG OUTPUT on input:\n{smp['input'][:200]}\n"
                    f"Expected output:\n{exp[:200]}\nActual output:\n{got[:200] or '(empty stdout)'}"
                )
                first_kind = "mismatch"
        return {
            "syntax_ok": True, "passed": passed, "total": len(samples),
            "all_passed": (passed == len(samples)),
            "feedback": first_fb or f"All {passed}/{len(samples)} public samples passed.",
            "error_kind": "ok" if passed == len(samples) else first_kind,
        }

    # Mode C: General Python snippet (unstructured real-world code — run module + any self-asserts!)
    # If code doesn't read stdin (`input(` / `sys.stdin`), execute it to catch NameError/AssertionError/TypeError
    reads_stdin = bool(re.search(r"\binput\s*\(|sys\.stdin", code))
    if reads_stdin:
        return {
            "syntax_ok": True, "passed": 0, "total": 0, "all_passed": True,
            "feedback": "Syntax & AST clean (no public stdin samples extracted).", "error_kind": "ok",
        }
    try:
        r = subprocess.run(
            [sys.executable, "-I", "-c", _SAFE_CODE_PRELUDE + code],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {
            "syntax_ok": True, "passed": 0, "total": 1, "all_passed": False,
            "feedback": f"Self-test execution TIMED OUT (>{timeout}s).", "error_kind": "timeout",
        }
    if r.returncode != 0:
        err_ln = (r.stderr or r.stdout or "RuntimeError").strip().splitlines()
        tail = "\n".join(err_ln[-5:])
        return {
            "syntax_ok": True, "passed": 0, "total": 1, "all_passed": False,
            "feedback": f"Self-test / code execution CRASHED:\n{tail}", "error_kind": "runtime",
        }
    return {
        "syntax_ok": True, "passed": 1, "total": 1, "all_passed": True,
        "feedback": "Code & self-tests executed cleanly (exit 0).", "error_kind": "ok",
    }


def execute_python_scratchpad(code: str, timeout: float = 2.5) -> dict[str, Any]:
    """Execute a pure-Python calculation/verification scratchpad in isolated `python -I`."""
    safe, why = check_exec_ast_safety(code, allow_sys_io=False)
    if not safe:
        return {"ok": False, "stdout": "", "stderr": why}
    harness = _SAFE_CODE_PRELUDE + code
    try:
        r = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "stderr": f"TimeoutError: script exceeded {timeout}s"}
    if r.returncode != 0:
        err_ln = (r.stderr or "RuntimeError").strip().splitlines()
        return {"ok": False, "stdout": (r.stdout or "").strip()[:500], "stderr": "\n".join(err_ln[-4:])}
    out = (r.stdout or "").strip()
    if len(out) > 1500:
        out = out[:700] + "\n...[truncated]...\n" + out[-700:]
    return {"ok": True, "stdout": out, "stderr": ""}


# --------------------------------------------------------------------------- #
# 3. Grounded Loop Drivers (Model-Agnostic `generate_fn(messages, temp, max_new)`)
# --------------------------------------------------------------------------- #
GenerateFn = Callable[[list[dict[str, str]], float, int], str]


def run_code_grounded_repair(
    generate_fn: GenerateFn,
    prompt_text: str,
    max_repairs: int = 2,
    K: int = 1,
    max_new: int = 768,
    temp_extra: float = 0.65,
    timeout: float = 2.5,
) -> dict[str, Any]:
    """Propose -> Run Public Sandbox -> Fresh-KV Grounded Repair (with monotonic hill-climbing).

    `generate_fn(messages, temp, max_new) -> str` runs a completely FRESH KV forward/generate.
    """
    spec = extract_public_samples_from_prompt(prompt_text)
    best_cand: dict[str, Any] | None = None
    trace_log: list[dict[str, Any]] = []
    n_llm_calls = 0

    def _rank_key(ev: dict[str, Any]) -> tuple[int, int, int]:
        return (int(ev["all_passed"]), int(ev["passed"]), int(ev["syntax_ok"]))

    for seed_idx in range(max(1, K)):
        temp0 = 0.0 if seed_idx == 0 else temp_extra
        msgs0 = [
            {"role": "system", "content": "You are an expert competitive programmer and software engineer. Think carefully about edge cases and time complexity, then return clean complete Python code inside a ```python code block."},
            {"role": "user", "content": prompt_text},
        ]
        raw = generate_fn(msgs0, temp0, max_new)
        n_llm_calls += 1
        code = extract_code(raw)
        ev = execute_code_against_public_samples(code, spec, timeout=timeout)
        cand = {"raw_text": raw, "code": code, "eval": ev, "seed": seed_idx, "repair_step": 0}
        trace_log.append({"seed": seed_idx, "step": 0, "passed": ev["passed"], "total": ev["total"], "kind": ev["error_kind"]})

        cur_best = cand
        if best_cand is None or _rank_key(ev) > _rank_key(best_cand["eval"]):
            best_cand = cand

        # Fast-exit when ALL public samples pass on first shot!
        if ev["all_passed"] and spec["samples"]:
            break

        # Fresh-KV Grounded Repair Loop (zero KV self-anchoring — brand-new prompt with real error!)
        for r_step in range(1, max_repairs + 1):
            if cur_best["eval"]["all_passed"]:
                break
            repair_prompt = (
                f"{prompt_text}\n\n"
                f"---\n"
                f"A previous Python attempt FAILED verification:\n"
                f"```python\n{cur_best['code'][:4000]}\n```\n\n"
                f"Exact execution result from Python sandbox:\n"
                f"{cur_best['eval']['feedback']}\n\n"
                f"Diagnose the exact bug or edge case causing this failure, fix it cleanly, "
                f"and return the COMPLETE corrected Python code in a ```python code block."
            )
            msgs_r = [
                {"role": "system", "content": "You are an expert debugger and algorithm engineer. Fix the exact failure shown by the sandbox execution trace and return the complete corrected Python code in a ```python code block."},
                {"role": "user", "content": repair_prompt},
            ]
            raw_r = generate_fn(msgs_r, 0.25 if r_step == 1 else 0.55, max_new)
            n_llm_calls += 1
            code_r = extract_code(raw_r)
            ev_r = execute_code_against_public_samples(code_r, spec, timeout=timeout)
            cand_r = {"raw_text": raw_r, "code": code_r, "eval": ev_r, "seed": seed_idx, "repair_step": r_step}
            trace_log.append({"seed": seed_idx, "step": r_step, "passed": ev_r["passed"], "total": ev_r["total"], "kind": ev_r["error_kind"]})

            # Monotonic hill-climbing: keep improved candidate, never regress passing count!
            if _rank_key(ev_r) >= _rank_key(cur_best["eval"]):
                cur_best = cand_r
            if _rank_key(ev_r) > _rank_key(best_cand["eval"]):
                best_cand = cand_r
            if ev_r["all_passed"] and spec["samples"]:
                break

        if best_cand["eval"]["all_passed"] and spec["samples"]:
            break

    assert best_cand is not None
    return {
        "final_text": best_cand["raw_text"],
        "final_code": best_cand["code"],
        "public_mode": spec["mode"],
        "public_passed": best_cand["eval"]["passed"],
        "public_total": best_cand["eval"]["total"],
        "public_all_passed": best_cand["eval"]["all_passed"],
        "repaired": best_cand["repair_step"] > 0,
        "n_llm_calls": n_llm_calls,
        "trace": trace_log,
    }


def run_scratchpad_math_loop(
    generate_fn: GenerateFn,
    prompt_text: str,
    answer_format_hint: str,
    max_repairs: int = 1,
    max_new_code: int = 640,
    max_new_final: int = 256,
    timeout: float = 2.5,
) -> dict[str, Any]:
    """Plain-CoT Python Scratchpad -> Isolated `python -I` Execution -> Fresh-KV Final Readout."""
    sys_msg = (
        "You are a precise mathematical, scientific, and logical problem solver. "
        "Whenever a problem involves calculation, algebra, probability, counting, physics formulas, "
        "or constraint search, write a short, self-contained Python script inside a ```python ... ``` block "
        "(using standard library only: math, fractions, decimal, itertools, collections, heapq, bisect) "
        "that computes and prints the exact intermediate values and final answer. "
        "For purely conceptual questions with no calculation, answer concisely without unnecessary code."
    )
    user0 = f"{prompt_text}\n\n{answer_format_hint}"
    raw0 = generate_fn([{"role": "system", "content": sys_msg}, {"role": "user", "content": user0}], 0.0, max_new_code)
    n_llm_calls = 1
    code0 = extract_code(raw0)

    # Check if model actually emitted a Python code block (with fenced ```python)
    has_fence = "```" in raw0 and bool(code0.strip())
    if not has_fence:
        return {
            "final_text": raw0, "used_python": False, "exec_ok": False,
            "stdout": "", "repaired": False, "n_llm_calls": n_llm_calls,
        }

    ex = execute_python_scratchpad(code0, timeout=timeout)
    repaired = False
    cur_code = code0
    for _ in range(max_repairs):
        if ex["ok"] and ex["stdout"]:
            break
        err_msg = ex["stderr"] or "Script ran with empty stdout (forgot to print the result)."
        rep_user = (
            f"{prompt_text}\n\n"
            f"Your Python calculation script failed:\n```python\n{cur_code[:2500]}\n```\n"
            f"Python output/error:\n{err_msg}\n\n"
            f"Fix the Python script so it runs cleanly and prints the exact final result in a ```python block."
        )
        raw_r = generate_fn([{"role": "system", "content": sys_msg}, {"role": "user", "content": rep_user}], 0.2, max_new_code)
        n_llm_calls += 1
        code_r = extract_code(raw_r)
        if code_r.strip():
            ex_r = execute_python_scratchpad(code_r, timeout=timeout)
            cur_code = code_r
            ex = ex_r
            if ex_r["ok"] and ex_r["stdout"]:
                repaired = True
                break

    if not (ex["ok"] and ex["stdout"]):
        return {
            "final_text": raw0, "used_python": True, "exec_ok": False,
            "stdout": "", "repaired": repaired, "n_llm_calls": n_llm_calls,
        }

    # Fresh-KV Final Readout pass grounded strictly in exact Python stdout!
    readout_user = (
        f"Problem:\n{prompt_text}\n\n"
        f"Executed Python verification script:\n```python\n{cur_code[:2500]}\n```\n"
        f"Exact Python stdout:\n```\n{ex['stdout']}\n```\n\n"
        f"Check that the script matches every constraint and unit of the problem, then output the clean final answer.\n"
        f"{answer_format_hint}"
    )
    final_raw = generate_fn(
        [
            {"role": "system", "content": "You are a careful reasoning assistant. Use the exact computed Python output to state the final answer cleanly and concisely."},
            {"role": "user", "content": readout_user},
        ],
        0.0,
        max_new_final,
    )
    n_llm_calls += 1
    return {
        "final_text": final_raw,
        "used_python": True,
        "exec_ok": True,
        "stdout": ex["stdout"],
        "repaired": repaired,
        "n_llm_calls": n_llm_calls,
    }
