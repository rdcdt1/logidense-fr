"""Lever 4: CoT-Preserving Compact-Notation + Isolated Python Verifier for Math & Olympiad Physics (`math_phys_verifier.py`).

Directly addresses the three root causes uncovered by our Lockbox V2 forensic truncation audit:
  1. **LaTeX BPE density loss (`2.68 chars/tok` on AIME, `3.02` on Olympiad Physics) & redundant equation copying:**
     Compact prompts instruct the model to skip verbose Markdown/`$$...$$` re-copying and offload multi-step
     algebra/arithmetic/integrals to a concise self-contained Python block (`math`, `fractions`, `sympy`, `numpy`).
  2. **Mental arithmetic & algebra slips on 40-line Olympiad derivations:**
     Executes extracted Python blocks inside an isolated, AST-guarded `python -I` subprocess (`timeout=3.0s`),
     checks domain sanity (`0..999` integer for AIME, finite scalar for Physics), and runs at most 1 fast
     crash-only repair if a syntax/runtime error occurred.
  3. **Zero CoT regression (fixes Lever 1's scratchpad failure):**
     Never discards Plain-CoT reasoning. Combines `K` candidates using Verifier-Weighted Consensus Voting:
       - `weight = 3.0`: Python ran cleanly AND matched `\boxed{...}` (plus domain sanity passed)
       - `weight = 2.0`: Python ran cleanly with valid output (uses exact executed stdout — even rescues truncated `\boxed{}`!)
       - `weight = 1.0`: CoT-only `\boxed{...}` fallback when no runnable Python block exists
       - `weight = 0.1`: Invalid / out-of-range / degenerate draft
  4. **Anti-backtracking prompt for competitive coding (`code_live` had `51.9%` verbal planning loops):**
     Short 2-4 sentence algorithm plan, then immediate clean Python implementation.
"""
from __future__ import annotations

import ast
import collections
import math
import os
import re
import subprocess
import sys
import tempfile
from typing import Any

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_lockbox_v2 import _parse_olympiad_num

_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_UNCLOSED_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*)$", re.DOTALL | re.IGNORECASE)

_FORBIDDEN_MODULES = frozenset({
    "os", "sys", "subprocess", "shutil", "socket", "urllib", "http", "requests",
    "pathlib", "ctypes", "multiprocessing", "threading", "signal", "importlib",
    "pickle", "marshal", "builtins", "io", "tempfile", "glob", "ftplib", "smtplib",
})
_FORBIDDEN_CALLS = frozenset({
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "exit", "quit",
})


def build_compact_messages(item: dict[str, Any], suite: str, use_python: bool = True) -> list[dict[str, str]]:
    """Build anti-bloat, high-density prompts tailored to each Lockbox V2 suite (zero new vocab IDs)."""
    q = str(item.get("question") or item.get("prompt") or "").strip()

    if suite == "aime_24_25":
        if use_python:
            sys_msg = (
                "You are an expert AIME competition mathematician. Think concisely — do NOT re-copy full equations "
                "or write verbose display $$...$$ narration. Set up the key mathematical relations in a few short lines, "
                "then write a short self-contained ```python block (using math, fractions, itertools, or sympy) that "
                "computes and prints the exact final integer (0 to 999) on the last line, and end with \\boxed{<int>}."
            )
        else:
            sys_msg = (
                "You are an expert AIME competition mathematician. Be concise — avoid verbose prose and do NOT re-copy "
                "equations line by line. Derive the exact integer answer (0 to 999) cleanly and end with \\boxed{<int>}."
            )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}]

    if suite == "olympiad_physics":
        if use_python:
            sys_msg = (
                "You are an expert Olympiad physicist. Be concise — state the governing physical equations briefly "
                "(do NOT re-copy long LaTeX integrals/expressions line by line), then write a short self-contained "
                "```python block (using math, numpy, or sympy) to plug in all constants and print the exact final "
                "numerical answer in the requested units on the last line, and end with \\boxed{<number>}."
            )
        else:
            sys_msg = (
                "You are an expert Olympiad physicist. Keep your derivation compact and direct (do NOT re-copy long "
                "equations repeatedly), compute the final value in the requested units, and end with \\boxed{<number>}."
            )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}]

    if suite == "math_l5":
        if use_python:
            sys_msg = (
                "You are an expert competition mathematician. Keep steps concise (no redundant equation re-copying). "
                "When helpful, include a short self-contained ```python block (using math, fractions, or sympy) to "
                "compute and verify the exact simplified answer (printed on the last line), then end with \\boxed{...}."
            )
        else:
            sys_msg = (
                "You are an expert competition mathematician. Solve concisely without repeating equations, "
                "and put your exact simplified final answer inside \\boxed{...}."
            )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}]

    if suite in ("code_live", "code_hard"):
        sys_msg = (
            "You are an expert competitive programmer. State your algorithm and time complexity in 2-4 concise "
            "sentences maximum — do NOT ramble, restart, or second-guess repeatedly. Then immediately write the "
            "complete, clean, fast Python solution inside a single ```python code block."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}]

    if suite == "frontier_v2":
        if use_python:
            sys_msg = (
                "You are a precise reasoning assistant. Analyze constraints concisely, optionally use a short "
                "```python block to verify/search small finite constraints and print the final answer, and end with "
                "=> ANS: <answer>."
            )
        else:
            sys_msg = (
                "You are a careful, precise reasoning assistant. Think concisely step by step and end with => ANS: <answer>."
            )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}]

    # mmlu_pro_stem or general MC
    from eval_frontier_hard import _item_messages
    return _item_messages(item, suite, mode2_symbolic=False)


def extract_python_blocks(text: str) -> list[str]:
    """Extract all fenced Python blocks (including an unclosed block if truncated near cap)."""
    raw = text or ""
    blocks = [m.group(1).strip() for m in _PY_BLOCK_RE.finditer(raw) if m.group(1).strip()]
    if blocks:
        return blocks
    m_un = _UNCLOSED_PY_RE.search(raw)
    if m_un and m_un.group(1).strip():
        return [m_un.group(1).strip()]
    return []


def check_python_ast_safety(code: str) -> tuple[bool, str]:
    """Static AST check: ensures valid Python syntax and blocks dangerous I/O, process, or network imports."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} (line {e.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _FORBIDDEN_MODULES:
                    return False, f"ForbiddenImport: {top}"
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top in _FORBIDDEN_MODULES:
                return False, f"ForbiddenImport: {top}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return False, f"ForbiddenCall: {node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen", "remove", "unlink", "rmdir"):
                return False, f"ForbiddenAttr: {node.func.attr}"
    return True, "ok"


def execute_math_python_block(code: str, timeout: float = 3.0) -> dict[str, Any]:
    """Execute a math/physics Python snippet inside isolated `python -I` subprocess."""
    safe, msg = check_python_ast_safety(code)
    if not safe:
        kind = "syntax" if msg.startswith("SyntaxError") else "forbidden"
        return {
            "ran_ok": False,
            "syntax_ok": kind != "syntax",
            "error_kind": kind,
            "stdout": "",
            "last_line": "",
            "feedback": msg,
        }

    # Wrap with clean math prelude ONLY if not already imported, keeping code intact
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code + "\n")
        tmp_path = tf.name

    try:
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode != 0:
            tail_err = "\n".join(err.splitlines()[-4:]) if err else f"exit code {proc.returncode}"
            return {
                "ran_ok": False,
                "syntax_ok": True,
                "error_kind": "runtime",
                "stdout": out,
                "last_line": "",
                "feedback": tail_err,
            }
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        last_ln = lines[-1] if lines else ""
        if not last_ln:
            return {
                "ran_ok": False,
                "syntax_ok": True,
                "error_kind": "no_output",
                "stdout": "",
                "last_line": "",
                "feedback": "Code ran without printing any output.",
            }
        return {
            "ran_ok": True,
            "syntax_ok": True,
            "error_kind": "none",
            "stdout": out,
            "last_line": last_ln,
            "feedback": "",
        }
    except subprocess.TimeoutExpired:
        return {
            "ran_ok": False,
            "syntax_ok": True,
            "error_kind": "timeout",
            "stdout": "",
            "last_line": "",
            "feedback": f"TimeoutExpired after {timeout}s",
        }
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def normalize_exec_answer(suite: str, last_line: str) -> tuple[bool, str]:
    """Parse & domain-validate the printed Python result for `suite`. Returns `(valid, canonical_str)`."""
    s = (last_line or "").strip()
    if not s or len(s) > 96:
        return False, ""
    if "=" in s:
        s = s.split("=")[-1].strip()
    s_clean = s.strip().strip("$").strip()

    if suite == "aime_24_25":
        # Must be exact integer in 0..999 (accept 204.0 cleanly)
        m = re.fullmatch(r"0*(\d{1,3})(?:\.0+)?", s_clean)
        if m:
            v = int(m.group(1))
            if 0 <= v <= 999:
                return True, str(v)
        # Try float parse if exact integer within 1e-6 (e.g. sympy float 204.0000000)
        val = _parse_olympiad_num(s_clean)
        if val is not None and math.isfinite(val) and abs(val - round(val)) < 1e-6:
            iv = int(round(val))
            if 0 <= iv <= 999:
                return True, str(iv)
        return False, ""

    if suite == "olympiad_physics":
        val = _parse_olympiad_num(s_clean)
        if val is not None and math.isfinite(val):
            return True, f"{val:.6g}"
        return False, ""

    if suite == "math_l5":
        # Accept exact fractions (`3/4` -> `\frac{3}{4}`), ints, floats, or clean sympy strings
        if any(bad in s_clean.lower() for bad in ("nan", "zoo", "oo", "inf", "error", "traceback", "none")):
            return False, ""
        mf = re.fullmatch(r"([-+]?\d+)\s*/\s*(\d+)", s_clean)
        if mf and int(mf.group(2)) != 0:
            num, den = int(mf.group(1)), int(mf.group(2))
            g = math.gcd(abs(num), den)
            num //= g
            den //= g
            return True, (str(num) if den == 1 else f"\\frac{{{num}}}{{{den}}}")
        val = _parse_olympiad_num(s_clean)
        if val is not None and math.isfinite(val):
            if abs(val - round(val)) < 1e-9:
                return True, str(int(round(val)))
            return True, f"{val:.6g}"
        # Allow short symbolic sympy string (e.g., `2*sqrt(3)` or `pi/6`)
        if len(s_clean) <= 48 and not any(ch in s_clean for ch in ("\n", "{", "}")):
            return True, s_clean
        return False, ""

    # frontier_v2 or general
    return True, s_clean


def extract_cot_answer(suite: str, raw_text: str) -> tuple[bool, str]:
    """Extract canonical CoT answer from `\\boxed{...}` or `=> ANS:` (without Python execution)."""
    from eval.datasets import _extract_boxed

    txt = raw_text or ""
    if suite == "frontier_v2":
        m = re.findall(r"(?:=>\s*)?ANS:\s*([^\r\n]+)", txt)
        if m:
            return True, m[-1].strip()
        return False, ""

    boxed = _extract_boxed(txt)
    if boxed is None:
        return False, ""
    return normalize_exec_answer(suite, boxed)


def _answers_consistent(suite: str, ans_exec: str, ans_cot: str) -> bool:
    if not ans_exec or not ans_cot:
        return False
    if suite == "olympiad_physics":
        v1 = _parse_olympiad_num(ans_exec)
        v2 = _parse_olympiad_num(ans_cot)
        if v1 is not None and v2 is not None:
            return abs(v1 - v2) <= max(1e-4, 0.015 * max(abs(v1), abs(v2)))
    return ans_exec.strip().lower() == ans_cot.strip().lower()


def verify_and_score_candidate(suite: str, raw_text: str, timeout: float = 3.0) -> dict[str, Any]:
    """Run isolated Python verification (if present) on ONE candidate and assign a principled trust weight."""
    blocks = extract_python_blocks(raw_text)
    cot_ok, cot_ans = extract_cot_answer(suite, raw_text)

    best_exec: dict[str, Any] | None = None
    exec_ok = False
    exec_ans = ""
    for code in reversed(blocks):
        ev = execute_math_python_block(code, timeout=timeout)
        if best_exec is None:
            best_exec = ev
        if ev["ran_ok"]:
            ok_norm, canon = normalize_exec_answer(suite, ev["last_line"])
            if ok_norm:
                best_exec = ev
                exec_ok = True
                exec_ans = canon
                break

    consistent = bool(exec_ok and cot_ok and _answers_consistent(suite, exec_ans, cot_ans))
    if consistent:
        weight = 3.0
        chosen_ans = exec_ans
        source = "exec_and_boxed_match"
    elif exec_ok:
        weight = 2.0
        chosen_ans = exec_ans
        source = "exec_only_override"
    elif cot_ok:
        weight = 1.0
        chosen_ans = cot_ans
        source = "cot_fallback"
    else:
        weight = 0.1
        chosen_ans = ""
        source = "unparsed"

    # Build clean synthetic graded response so existing deterministic graders receive the verified answer cleanly!
    if chosen_ans:
        if suite == "frontier_v2":
            verified_text = f"{raw_text}\n=> ANS: {chosen_ans}"
        else:
            verified_text = f"{raw_text}\n\nVerified answer: \\boxed{{{chosen_ans}}}"
    else:
        verified_text = raw_text

    return {
        "raw_text": raw_text,
        "verified_text": verified_text,
        "chosen_ans": chosen_ans,
        "weight": weight,
        "source": source,
        "exec_ok": exec_ok,
        "exec_ans": exec_ans,
        "cot_ok": cot_ok,
        "cot_ans": cot_ans,
        "consistent": consistent,
        "has_code": bool(blocks),
        "exec_info": best_exec or {"ran_ok": False, "error_kind": "no_code", "feedback": ""},
        "last_code": blocks[-1] if blocks else "",
    }


def select_verified_consensus(candidates: list[dict[str, Any]], suite: str) -> dict[str, Any]:
    """Verifier-weighted consensus vote across `K` candidates (clusters physics scalars within 1.5%)."""
    assert candidates
    if len(candidates) == 1:
        return candidates[0]

    # Cluster canonical keys (exact string for AIME/math/frontier; 1.5% tolerance bucket for physics)
    clusters: list[dict[str, Any]] = []
    for c in candidates:
        ak = c.get("chosen_ans", "")
        if not ak:
            continue
        placed = False
        for cl in clusters:
            if _answers_consistent(suite, ak, cl["rep"]):
                cl["weight"] += float(c["weight"])
                cl["members"].append(c)
                placed = True
                break
        if not placed:
            clusters.append({"rep": ak, "weight": float(c["weight"]), "members": [c]})

    if not clusters:
        return max(candidates, key=lambda x: float(x["weight"]))

    best_cl = max(
        clusters,
        key=lambda cl: (cl["weight"], max(float(m["weight"]) for m in cl["members"]), len(cl["members"])),
    )
    return max(best_cl["members"], key=lambda m: float(m["weight"]))


def solve_math_phys_verified(
    generate_fn,
    item: dict[str, Any],
    suite: str,
    K: int = 4,
    temp: float = 0.60,
    max_new: int = 2048,
    timeout: float = 3.0,
    crash_repair: bool = True,
) -> dict[str, Any]:
    """Run K-wave CoT-preserving compact Math/Physics solve with isolated Python execution & crash-only repair.

    `generate_fn(messages, temp, max_new) -> str`
    """
    msgs = build_compact_messages(item, suite, use_python=True)
    candidates: list[dict[str, Any]] = []
    n_calls = 0

    for wave in range(max(1, int(K))):
        raw = generate_fn(msgs, 0.0 if wave == 0 else float(temp), int(max_new))
        n_calls += 1
        cand = verify_and_score_candidate(suite, raw, timeout=timeout)
        cand["wave"] = wave
        cand["repaired"] = False

        # Targeted 1-shot crash-only repair ONLY on wave 0 if Python code had a syntax/runtime crash!
        if (
            crash_repair
            and wave == 0
            and cand["has_code"]
            and (not cand["exec_ok"])
            and cand["exec_info"].get("error_kind") in ("syntax", "runtime", "no_output")
        ):
            rep_msgs = [
                {
                    "role": "system",
                    "content": "Fix the bug in this Python calculation snippet and return a concise corrected ```python block that prints the final answer, ending with \\boxed{...}.",
                },
                {
                    "role": "user",
                    "content": (
                        f"{msgs[-1]['content']}\n\nPrevious Python calculation failed:\n"
                        f"```python\n{cand['last_code'][:2500]}\n```\nError: {cand['exec_info'].get('feedback', '')}\n\n"
                        f"Fix the bug cleanly and print the final answer."
                    ),
                },
            ]
            raw_r = generate_fn(rep_msgs, 0.20, min(int(max_new), 1024))
            n_calls += 1
            cand_r = verify_and_score_candidate(suite, raw_r, timeout=timeout)
            cand_r["wave"] = wave
            cand_r["repaired"] = True
            if cand_r["weight"] > cand["weight"]:
                cand = cand_r

        candidates.append(cand)
        # Fast-exit optimization: if Wave 0 & Wave 1 BOTH pass Python verification AND agree -> 100% confident!
        if wave >= 1 and cand["consistent"] and candidates[0]["consistent"] and _answers_consistent(suite, cand["chosen_ans"], candidates[0]["chosen_ans"]):
            break

    chosen = select_verified_consensus(candidates, suite)
    return {
        "chosen": chosen,
        "verified_text": chosen["verified_text"],
        "chosen_ans": chosen["chosen_ans"],
        "source": chosen["source"],
        "n_calls": n_calls,
        "n_exec_ok": sum(int(c["exec_ok"]) for c in candidates),
        "n_consistent": sum(int(c["consistent"]) for c in candidates),
        "candidates": [
            {
                "wave": c["wave"],
                "ans": c["chosen_ans"],
                "weight": c["weight"],
                "source": c["source"],
                "exec_ok": c["exec_ok"],
                "repaired": c["repaired"],
            }
            for c in candidates
        ],
    }
