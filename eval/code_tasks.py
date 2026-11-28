"""Code + retrieval eval tasks (Gate 0 capability extension).

Generators:
  * niah               - needle-in-a-haystack long-context retrieval (synthetic)
  * code_comprehension - predict the output of a short Python snippet (synthetic)
  * code_creation      - write a function from a spec (HumanEval)
  * code_debug         - fix an injected bug (HumanEval-based)

Code tasks are verified by executing candidate code against hidden tests in an
isolated, time-limited subprocess (run_code). Execution is restricted to short
algorithmic snippets with a hard timeout; it is not a full security sandbox.
"""
from __future__ import annotations

import random
import re
import subprocess
import sys


def run_code(code: str, timeout: float = 5.0):
    """Run code in an isolated subprocess; return (ok, stdout, stderr)."""
    try:
        r = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return r.returncode == 0, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return False, "", "timeout"
    except Exception as e:  # noqa: BLE001 - report any execution failure
        return False, "", str(e)


def extract_code(text: str) -> str:
    """Extract the final Python code block from a response (or the raw text).

    CoT responses may quote intermediate/buggy code in earlier blocks; the
    answer is the last block, so take the last match.
    """
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    # Preserve leading indentation so a body-only completion can be re-attached
    # to the prompt/signature.
    return text.strip("\n")


# --------------------------------------------------------------------------- #
# Needle-in-a-haystack
# --------------------------------------------------------------------------- #
_FILLER = [
    "The market opened quietly and traders reviewed their notes.",
    "Rain fell steadily across the northern hills throughout the afternoon.",
    "A committee was formed to review the updated safety guidelines.",
    "The library extended its hours during the examination period.",
    "Ferries resumed service after the storm warning was lifted.",
    "Researchers published a survey of regional planting habits.",
    "The council approved repairs to the bridge over the old canal.",
    "Volunteers sorted donations at the community center on Saturday.",
]


def make_niah(limit=20, seed=0, n_sentences=120, depth=0.5):
    """Insert a numeric 'needle' into a long filler 'haystack' and ask for it."""
    rng = random.Random(seed)
    items = []
    for i in range(limit):
        code = str(rng.randint(100000, 999999))
        needle = f"The secret launch code is {code}."
        sents = [rng.choice(_FILLER) for _ in range(n_sentences)]
        sents.insert(int(n_sentences * depth), needle)
        haystack = " ".join(sents)
        question = (
            haystack
            + "\n\nQuestion: What is the secret launch code? "
            "Answer with only the six-digit number."
        )
        items.append(
            {
                "id": f"niah-{seed}-{i}",
                "category": "niah",
                "question": question,
                "gold": code,
                "meta": {
                    "source": "synthetic-niah",
                    "n_sentences": n_sentences,
                    "depth": depth,
                },
            }
        )
    return items


def niah_correct(pred_text: str, gold: str) -> bool:
    if not pred_text:
        return False
    nums = re.findall(r"\d{6}", pred_text)
    return gold in nums or gold in pred_text


# --------------------------------------------------------------------------- #
# Code comprehension (predict the output)
# --------------------------------------------------------------------------- #
_SNIPPETS = [
    "x = {a}\ny = x * {b} + {c}\nprint(y)",
    "s = 0\nfor i in range({n}):\n    s += i\nprint(s)",
    "a = [{a}, {b}, {c}]\nprint(sum(a))",
    "def f(n):\n    return n * n\nprint(f({a}))",
    "x = {a}\nif x % 2 == 0:\n    print('even')\nelse:\n    print('odd')",
    "a = {a}\nb = {b}\nprint(a // b)",
    "print(sorted([{a}, {b}, {c}])[0])",
    "t = ({a}, {b})\nprint(t[1] - t[0])",
]


def make_code_comprehension(limit=30, seed=0):
    """Generate deterministic snippets; ground truth = actual printed output."""
    rng = random.Random(seed)
    items = []
    i = 0
    attempts = 0
    while len(items) < limit and attempts < limit * 10:
        attempts += 1
        tmpl = rng.choice(_SNIPPETS)
        params = {
            "a": rng.randint(1, 20),
            "b": rng.randint(2, 9),
            "c": rng.randint(1, 15),
            "n": rng.randint(3, 12),
        }
        code = tmpl.format(**params)
        ok, out, _ = run_code(code)
        if not ok or not out.strip():
            continue
        gold = out.strip()
        question = (
            "What does the following Python code print?\n\n```python\n"
            + code
            + "\n```\n\nAnswer with only the exact output."
        )
        items.append(
            {
                "id": f"codecomp-{seed}-{i}",
                "category": "code_comprehension",
                "question": question,
                "gold": gold,
                "meta": {"source": "synthetic-codecomp"},
            }
        )
        i += 1
    return items


def comprehension_correct(pred_text: str, gold: str) -> bool:
    if pred_text is None:
        return False
    pred = pred_text.strip()
    gold = gold.strip()
    if pred == gold:
        return True
    # CoT responses include reasoning; accept the gold as the final line or a
    # clearly stated value (word-boundary), not an exact whole-response match.
    lines = [ln.strip() for ln in pred.splitlines() if ln.strip()]
    if lines and lines[-1] == gold:
        return True
    return bool(re.search(r"(?<!\w)" + re.escape(gold) + r"(?!\w)", pred))


# --------------------------------------------------------------------------- #
# Code creation (HumanEval) and code debugging (bug injection)
# --------------------------------------------------------------------------- #
def _humaneval_rows():
    from .datasets import _fetch_rows

    return _fetch_rows("openai/openai_humaneval", "openai_humaneval", "test", 164)


def load_code_creation(limit=30, seed=0):
    from .datasets import _sample

    rows = _sample(_humaneval_rows(), limit or 30, seed)
    items = []
    for row in rows:
        items.append(
            {
                "id": f"humaneval-{row['task_id']}",
                "category": "code_creation",
                "question": (
                    "Complete the following Python function. Return the full "
                    "function in a ```python code block.\n\n" + row["prompt"]
                ),
                "gold": None,
                "meta": {
                    "source": "openai_humaneval",
                    "prompt": row["prompt"],
                    "test": row["test"],
                    "entry_point": row["entry_point"],
                    "canonical_solution": row["canonical_solution"],
                },
            }
        )
    return items


def _inject_bug(code, rng):
    mutations = [
        (" + ", " - "),
        (" - ", " + "),
        (" * ", " + "),
        (" < ", " >= "),
        (" > ", " <= "),
        (" == ", " != "),
        (" <= ", " < "),
        (" and ", " or "),
    ]
    rng.shuffle(mutations)
    for old, new in mutations:
        if old in code:
            return code.replace(old, new, 1)
    return None


def _bug_variants(code):
    """All single-operator mutations of code (deterministic order)."""
    mutations = [
        (" + ", " - "),
        (" - ", " + "),
        (" * ", " + "),
        (" < ", " >= "),
        (" > ", " <= "),
        (" == ", " != "),
        (" <= ", " < "),
        (" >= ", " > "),
        (" != ", " == "),
        (" and ", " or "),
        (" or ", " and "),
    ]
    for old, new in mutations:
        if old in code:
            yield code.replace(old, new, 1)


def make_code_debug(limit=30, seed=0):
    """Inject a bug into a correct HumanEval solution; keep only bugs that
    actually fail the hidden tests (verified by execution)."""
    from .datasets import _sample

    rows = _sample(_humaneval_rows(), (limit or 30) * 4, seed)
    items = []
    for row in rows:
        if len(items) >= (limit or 30):
            break
        full_test = _invoked_test(row["test"], row["entry_point"])
        correct = row["prompt"] + row["canonical_solution"]
        ok, _, _ = run_code(correct + "\n" + full_test)
        if not ok:
            continue
        # Mutate only the solution body (not the docstring) and keep the first
        # mutation that actually fails the hidden tests.
        buggy = None
        for cand in _bug_variants(row["canonical_solution"]):
            full = row["prompt"] + cand
            ok_buggy, _, _ = run_code(full + "\n" + full_test)
            if not ok_buggy:
                buggy = full
                break
        if buggy is None:
            continue  # no mutation broke the tests
        items.append(
            {
                "id": f"humaneval-debug-{row['task_id']}",
                "category": "code_debug",
                "question": (
                    "The following Python function contains a bug. Fix it and "
                    "return the corrected full function in a ```python code "
                    "block.\n\n```python\n" + buggy + "\n```"
                ),
                "gold": None,
                "meta": {
                    "source": "humaneval-debug",
                    "test": row["test"],
                    "entry_point": row["entry_point"],
                    "prompt": row["prompt"],
                    "canonical_solution": row["canonical_solution"],
                },
            }
        )
    return items


def _invoked_test(test: str, entry_point: str) -> str:
    """HumanEval test fields define check() but may not invoke it; call it."""
    return test + "\ncheck(" + entry_point + ")\n"


def code_passes(item: dict, pred_text: str) -> bool:
    """Execute candidate code against the hidden tests (pass@1)."""
    code = extract_code(pred_text)
    if not code:
        return False
    meta = item["meta"]
    test = _invoked_test(meta["test"], meta["entry_point"])
    ok, _, _ = run_code(code + "\n" + test)
    if ok:
        return True
    # candidate may be just the body -> prepend the signature/docstring
    ok, _, _ = run_code(meta["prompt"] + code + "\n" + test)
    return ok


# --------------------------------------------------------------------------- #
# Hard code: APPS (competitive programming, stdin/stdout, difficulty tiers).
# HumanEval is near-ceiling; APPS interview/competition gives real headroom.
# --------------------------------------------------------------------------- #
def run_code_stdin(code: str, stdin: str, timeout: float = 5.0):
    try:
        r = subprocess.run(
            [sys.executable, "-I", "-c", code], input=stdin,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout,
        )
        return r.returncode == 0, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return False, "", "timeout"
    except Exception as e:  # noqa: BLE001
        return False, "", str(e)


def _apps_rows():
    import json
    from huggingface_hub import hf_hub_download

    p = hf_hub_download("codeparrot/apps", "test.jsonl", repo_type="dataset")
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def load_code_hard(limit=50, seed=0, difficulty=("interview", "competition")):
    import json
    from .datasets import _sample

    cand = []
    for r in _apps_rows():
        if r.get("difficulty") not in difficulty:
            continue
        if r.get("starter_code"):  # functional-style needs a different harness
            continue
        io = r.get("input_output")
        if not io:
            continue
        try:
            io = json.loads(io) if isinstance(io, str) else io
        except Exception:
            continue
        inputs, outputs = io.get("inputs"), io.get("outputs")
        if not inputs or not outputs or len(inputs) != len(outputs):
            continue
        cand.append((r, io))
    items = []
    for r, io in _sample(cand, limit or 50, seed):
        items.append(
            {
                "id": f"apps-{r['id']}",
                "category": "code_hard",
                "question": (
                    "Solve this programming problem. Write a complete Python "
                    "program that reads from standard input and writes to "
                    "standard output. Return the full program in a ```python "
                    "code block.\n\n" + r["question"]
                ),
                "gold": None,
                "meta": {
                    "source": "apps",
                    "difficulty": r["difficulty"],
                    "inputs": io["inputs"],
                    "outputs": io["outputs"],
                },
            }
        )
    return items


def apps_passes(item: dict, pred_text: str) -> bool:
    """pass@1: run candidate against up to 10 stdin/stdout test pairs."""
    code = extract_code(pred_text)
    if not code:
        return False
    meta = item["meta"]
    for inp, out in zip(meta["inputs"][:10], meta["outputs"][:10]):
        ok, stdout, _ = run_code_stdin(code, inp, timeout=5.0)
        if not ok or stdout.strip() != str(out).strip():
            return False
    return True


# --------------------------------------------------------------------------- #
# LiveCodeBench (code_generation_lite release_v6) — standard hard-code benchmark
# with a public leaderboard (closed + open models). stdin (atcoder) + functional
# (leetcode Solution class). Public tests plain JSON; private tests base64+zlib.
# --------------------------------------------------------------------------- #
def _lcb_decode_tests(s):
    import json
    import base64
    import zlib

    if not s:
        return []
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        return json.loads(zlib.decompress(base64.b64decode(s)).decode("utf-8"))
    except Exception:
        return []


def load_code_live(limit=50, seed=0, difficulty=("medium", "hard")):
    import json
    from huggingface_hub import hf_hub_download
    from .datasets import _sample

    p = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl",
                        repo_type="dataset")
    cand = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("difficulty") not in difficulty:
                continue
            tests = _lcb_decode_tests(r.get("public_test_cases")) + \
                _lcb_decode_tests(r.get("private_test_cases"))
            if not tests:
                continue
            cand.append((r, tests))
    items = []
    for r, tests in _sample(cand, limit or 50, seed):
        starter = r.get("starter_code") or ""
        q = ("Solve this programming problem. Write complete Python code. "
             "If a function/class signature is given, complete it; otherwise read "
             "from standard input and write to standard output. Return the full "
             "code in a ```python code block.\n\n" + r["question_content"])
        if starter:
            q += "\n\nStarter code:\n```python\n" + starter + "\n```"
        items.append(
            {
                "id": f"lcb-{r['question_id']}",
                "category": "code_live",
                "question": q,
                "gold": None,
                "meta": {
                    "source": "livecodebench",
                    "difficulty": r["difficulty"],
                    "platform": r["platform"],
                    "starter_code": starter,
                    "metadata": r.get("metadata") or {},
                    "tests": tests,
                },
            }
        )
    return items


_LCB_PRELUDE = (
    "from typing import *\nimport math, collections, itertools, functools, "
    "heapq, bisect, re, sys, json\n"
)


def _lcb_functional_pass(code, starter, func_name, inp, out, timeout=6.0):
    import json

    body = code if "class Solution" in code else (starter + "\n" + code)
    harness = _LCB_PRELUDE + body + "\n"
    harness += (
        "try:\n"
        "    _args = json.loads(" + repr(inp) + ")\n"
        "    _m = Solution()." + func_name + "\n"
        "    import inspect as _ins\n"
        "    _n = len(_ins.signature(_m).parameters)\n"
        "    _r = _m(*_args) if _n > 1 else _m(_args)\n"
        "    print(json.dumps(_r))\n"
        "except Exception as _e:\n"
        "    print('LCB_ERROR', repr(_e))\n"
    )
    ok, stdout, _ = run_code(harness, timeout=timeout)
    if not ok or stdout.startswith("LCB_ERROR"):
        return False
    try:
        return json.loads(stdout.strip()) == json.loads(out)
    except Exception:
        return stdout.strip() == str(out).strip()


def code_live_passes(item: dict, pred_text: str) -> bool:
    """pass@1 over up to 20 public+private tests (stdin or functional)."""
    code = extract_code(pred_text)
    if not code:
        return False
    meta = item["meta"]
    starter = meta.get("starter_code", "")
    md = meta.get("metadata") or {}
    if isinstance(md, str):
        import json
        try:
            md = json.loads(md)
        except Exception:
            md = {}
    func_name = md.get("func_name")
    for t in meta["tests"][:20]:
        inp, out = t.get("input", ""), t.get("output", "")
        if t.get("testtype") == "functional" and func_name:
            if not _lcb_functional_pass(code, starter, func_name, inp, out):
                return False
        else:
            full = (starter + "\n" if starter else "") + code
            ok, stdout, _ = run_code_stdin(full, inp, timeout=6.0)
            if not ok or stdout.strip() != str(out).strip():
                return False
    return True