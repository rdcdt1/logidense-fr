"""Symbolic Thinking v2: Live Inline SymPy-CAS Co-Processor & ThrashGuard (`cas_alu.py`).

Generalizes `symbolic_alu.py` (v1 integer/finite-set DSL) into a pretrained-native,
continuous symbolic reasoning co-processor for competition math, Olympiad physics,
and STEM derivations — with ZERO new vocabulary tokens and ZERO benchmark/gold access:

  1. **Live Inline `[CAS] <expr> =>` Evaluation (`~1-4 ms` via persistent isolated worker):**
     Whenever the model emits a line of the form:
         [CAS] <assignments_or_expression> =>
     the co-processor parses and evaluates `<expr>` in a persistent, AST-guarded SymPy/math
     session and injects the exact simplified result directly into `past_key_values`!
  2. **Full Math/Physics Coverage (fixes v1 `Fraction.denominator != 1` wall):**
     - Exact integers, rationals (`11/14`), floats (`14.0625 / 0.00390625 => 3600`), complex (`I`)
     - Symbolic algebra: `factor`, `expand`, `simplify`, `solve`, `linsolve`, `Eq`, `Poly`, `apart`, `together`
     - Calculus: `diff`, `integrate`, `limit`, `series`, `summation`, `product`
     - Number theory & combinatorics: `comb`, `perm`, `factorial`, `gcd`, `lcm`, `modinv`, `pow(a,b,m)`,
       `factorint`, `divisors`, `totient`, `isprime`, `crt`, `fibonacci`, `binomial`
     - Persistent multi-step variable bindings across `[CAS]` lines (`a = 4 + 16 + 8 => 28`, then `a * 2 => 56`)
  3. **Hard-Preemptable Windows-Safe Isolation (`PersistentCasWorker`):**
     Runs inside a persistent `python -I` subprocess (one-time ~0.5s SymPy import amortized across the
     entire benchmark; ~2 ms per inline `[CAS]` call; `proc.kill()` + clean respawn on any >1.5s hang).
  4. **Mid-Trace Semantic Thrash Detector (`ThrashGuard`):**
     Detects arithmetic/contradiction thrashing loops (e.g., `aime25-1` arguing `4+16+8=32` vs `28`
     32 times) and injects a clean `[CAS] ` verification pivot directly into `past_key_values`.
  5. **Unified KV-Cached Decoder (`generate_with_cas_alu`):**
     Works transparently on BOTH raw `Qwen3ForCausalLM` (`DynamicCache`) AND `LoopedQwen3`
     (`LoopedDynamicCache`, runtime `T=1/2/3`, `loop_cd_omega`). Bit-identical to standard decoding
     whenever `[CAS]` and `ThrashGuard` do not trigger.
"""
from __future__ import annotations

import ast
import collections
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from typing import Any

import torch
import torch.nn.functional as F

MAX_EXPR_CHARS = 512
MAX_RESULT_CHARS = 180
MAX_AST_DEPTH = 32
MAX_AST_NODES = 160
MAX_RANGE_LEN = 50_000
MAX_FACTORIAL_ARG = 2_000
MAX_UNMOD_EXP = 4_000

_FORBIDDEN_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint",
    "exit", "quit", "globals", "locals", "vars", "dir", "getattr", "setattr",
    "delattr", "hasattr", "type", "object", "super", "memoryview", "bytearray",
    "bytes", "os", "sys", "subprocess", "builtins",
})

_SAFE_FUNC_NAMES = frozenset({
    # Core algebra & calculus
    "Symbol", "symbols", "Rational", "Integer", "Float", "Eq", "Ne", "Lt", "Le", "Gt", "Ge",
    "simplify", "nsimplify", "expand", "factor", "collect", "cancel", "apart", "together",
    "radsimp", "trigsimp", "powsimp", "ratsimp", "combsimp", "gammasimp",
    "solve", "linsolve", "nonlinsolve", "nsolve", "solveset", "roots", "real_roots", "nroots", "Poly",
    "resultant", "discriminant", "cyclotomic_poly", "div", "groebner", "Interval", "S",
    "diff", "integrate", "limit", "series", "summation", "product", "Sum", "Product",
    "Matrix", "det", "eye", "zeros", "ones", "diag",
    "euler", "bernoulli", "harmonic",
    # Elementary & special functions
    "sqrt", "cbrt", "root", "exp", "log", "ln", "log10", "log2",
    "sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan", "atan2",
    "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "abs", "Abs", "sign", "floor", "ceiling", "ceil", "round", "re", "im", "conjugate", "arg",
    "min", "max", "Min", "Max", "sum", "prod", "N", "float", "int", "complex", "Fraction",
    # Number theory & combinatorics
    "gcd", "lcm", "igcd", "ilcm", "gcdex", "modinv", "mod_inverse", "pow",
    "factorial", "binomial", "comb", "perm", "fibonacci", "lucas", "catalan", "bell", "stirling",
    "factorint", "divisors", "divisor_count", "divisor_sigma", "totient", "isprime",
    "nextprime", "prevprime", "prime", "primerange", "crt", "isqrt", "Mod", "rem", "quo",
    # Iteration / container helpers
    "range", "len", "sorted", "list", "tuple", "set", "dict", "enumerate", "zip", "all", "any",
    "subs", "evalf",
    # Constants
    "pi", "E", "e", "I", "oo", "inf", "True", "False", "None",
})

_SAFE_METHODS = frozenset({
    "subs", "evalf", "n", "simplify", "expand", "factor", "doit", "as_numer_denom",
    "numerator", "denominator", "real", "imag", "conjugate", "det", "inv", "T",
    "transpose", "eigenvals", "rref", "coeff", "all_coeffs", "degree", "keys", "values", "items",
})

_UNICODE_SUBS = (
    ("−", "-"),
    ("–", "-"),
    ("×", "*"),
    ("·", "*"),
    ("÷", "/"),
    ("π", "pi"),
    ("∞", "oo"),
    ("≤", "<="),
    ("≥", ">="),
    ("≠", "!="),
    ("√", "sqrt"),
)

_CAS_LINE_RE = re.compile(r"^\s*(?:\[CAS\]|CAS:)\s*(.+)$", re.IGNORECASE)
_TOP_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?!=)(.+)$")
_BACKTRACK_RE = re.compile(
    r"\b(wait|actually|hold on|contradiction|let me check|let's check|let me re-?check|"
    r"let's re-?check|let's verify|oops|mistake|double[- ]check|try again|wait\s*[—–-])\b",
    re.IGNORECASE,
)


_SAFE_IMPORT_STMT_RE = re.compile(
    r"^(?:from\s+(?:sympy(?:\.[A-Za-z0-9_.]+)?|math|fractions|itertools)\s+import\s+[A-Za-z0-9_,\s*]+|"
    r"import\s+(?:sympy|math|fractions)(?:\s+as\s+[A-Za-z_][A-Za-z0-9_]*)?)$"
)
_FUNC_DEF_SHORTHAND_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*\)\s*=\s*(?!=)(.+)$"
)
_IMPLICIT_NUM_IDENT_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)([A-Za-z_][A-Za-z0-9_]*)")
_IMPLICIT_NUM_PAREN_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s*\(")


def _insert_implicit_mul(src: str) -> str:
    """Convert `5x` -> `5*x`, `3V` -> `3*V`, `2(x+1)` -> `2*(x+1)` while preserving `1.38e-23` / `1e5` / `0x...`."""
    def _rep_ident(m: re.Match[str]) -> str:
        num, ident = m.group(1), m.group(2)
        end = m.end()
        # Preserve scientific notation like `1.38e-23`, `1e+5`, `2e3`, and hex/bin/oct `0x10`
        if num == "0" and ident[0] in ("x", "X", "b", "B", "o", "O"):
            return m.group(0)
        if ident in ("e", "E") and end < len(src) and src[end] in ("+", "-"):
            return m.group(0)
        if re.fullmatch(r"[eE]\d+", ident):
            return m.group(0)
        return f"{num}*{ident}"

    out = _IMPLICIT_NUM_IDENT_RE.sub(_rep_ident, src)
    out = _IMPLICIT_NUM_PAREN_RE.sub(r"\1*(", out)
    return out


def _preprocess_math_expr(expr: str) -> str:
    """Normalize common math syntax (`^`, Unicode ops, implicit `5x`, `f(x) = ...`, harmless sympy imports)."""
    s = expr.strip()
    for u, a in _UNICODE_SUBS:
        s = s.replace(u, a)
    s = s.replace("^", "**")

    raw_stmts = _split_top_level_semicolons(s)
    defined_fns: dict[str, str] = {}  # fn_name -> arg_sig (stripped)
    cleaned: list[str] = []
    for st in raw_stmts:
        if _SAFE_IMPORT_STMT_RE.match(st):
            continue
        m_fn = _FUNC_DEF_SHORTHAND_RE.match(st)
        if m_fn and m_fn.group(1) not in _SAFE_FUNC_NAMES:
            fn_name = m_fn.group(1)
            fn_args = re.sub(r"\s+", "", m_fn.group(2))
            rhs = m_fn.group(3).strip()
            defined_fns[fn_name] = fn_args
            st = f"{fn_name} = {rhs}"
        else:
            # Replace `f(x)` calls matching a shorthand `f(x) = ...` definition in this line -> `f`
            for fn_name, fn_args in defined_fns.items():
                st = re.sub(
                    rf"\b{re.escape(fn_name)}\s*\(\s*{re.escape(fn_args)}\s*\)",
                    fn_name,
                    st,
                )
        st = _insert_implicit_mul(st)
        cleaned.append(st)

    return "; ".join(cleaned).strip()


def _split_top_level_semicolons(src: str) -> list[str]:
    """Split statements by top-level `;` respecting nested parentheses/brackets/braces."""
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    in_str: str | None = None
    esc = False
    for ch in src:
        if esc:
            buf.append(ch)
            esc = False
            continue
        if in_str:
            buf.append(ch)
            if ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"'):
            in_str = ch
            buf.append(ch)
        elif ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == ";" and depth == 0:
            seg = "".join(buf).strip()
            if seg:
                parts.append(seg)
            buf = []
        else:
            buf.append(ch)
    seg = "".join(buf).strip()
    if seg:
        parts.append(seg)
    return parts


def validate_cas_ast(code_src: str) -> tuple[bool, str]:
    """Strict AST safety & complexity check before any SymPy evaluation."""
    if not code_src or len(code_src) > MAX_EXPR_CHARS:
        return False, "expr_too_long_or_empty"
    try:
        tree = ast.parse(code_src, mode="exec")
    except SyntaxError as e:
        return False, f"syntax:{e.msg}"

    allowed_nodes = (
        ast.Module, ast.Expr, ast.Assign, ast.AugAssign,
        ast.Name, ast.Load, ast.Store, ast.Constant,
        ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
        ast.Call, ast.Attribute, ast.Subscript, ast.Slice,
        ast.Tuple, ast.List, ast.Set, ast.Dict,
        ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
        ast.keyword,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
        ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    )

    n_nodes = 0

    def _walk(node: ast.AST, depth: int) -> str | None:
        nonlocal n_nodes
        n_nodes += 1
        if depth > MAX_AST_DEPTH:
            return "ast_too_deep"
        if n_nodes > MAX_AST_NODES:
            return "ast_too_large"
        if not isinstance(node, allowed_nodes):
            return f"disallowed_node:{type(node).__name__}"
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in _FORBIDDEN_NAMES:
                return f"forbidden_name:{node.id}"
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in _SAFE_METHODS:
                return f"forbidden_attr:{node.attr}"
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > MAX_UNMOD_EXP:
                    return "exponent_too_large"
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fn = node.func.id
                if fn in _FORBIDDEN_NAMES or fn.startswith("_"):
                    return f"forbidden_call:{fn}"
                if fn == "factorial" and node.args and isinstance(node.args[0], ast.Constant):
                    if isinstance(node.args[0].value, int) and abs(node.args[0].value) > MAX_FACTORIAL_ARG:
                        return "factorial_too_large"
                if fn == "range" and node.args:
                    vals = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, int)]
                    if len(vals) == len(node.args):
                        if len(vals) == 1 and vals[0] > MAX_RANGE_LEN:
                            return "range_too_large"
                        if len(vals) >= 2 and abs(vals[1] - vals[0]) > MAX_RANGE_LEN:
                            return "range_too_large"
        for child in ast.iter_child_nodes(node):
            err = _walk(child, depth + 1)
            if err:
                return err
        return None

    err = _walk(tree, 0)
    if err:
        return False, err
    return True, "ok"


def _build_sympy_namespace() -> dict[str, Any]:
    """Construct the clean, rich SymPy + number-theory namespace."""
    import sympy as sp
    from fractions import Fraction
    from sympy.ntheory.modular import crt as sp_crt

    def _safe_range(*args: int) -> range:
        r = range(*args)
        if len(r) > MAX_RANGE_LEN:
            raise ValueError(f"range length {len(r)} > {MAX_RANGE_LEN}")
        return r

    def _safe_factorial(n: Any) -> Any:
        if isinstance(n, int) and (n < 0 or n > MAX_FACTORIAL_ARG):
            raise ValueError("factorial arg out of bounds")
        return sp.factorial(n)

    def _safe_prod(it: Any) -> Any:
        acc: Any = sp.Integer(1)
        cnt = 0
        for v in it:
            cnt += 1
            if cnt > MAX_RANGE_LEN:
                raise ValueError("prod too long")
            acc = acc * v
        return acc

    def _safe_modinv(a: Any, m: Any) -> int:
        return int(sp.mod_inverse(int(a), int(m)))

    def _safe_crt(moduli: Any, remainders: Any) -> Any:
        res = sp_crt([int(x) for x in moduli], [int(x) for x in remainders])
        return None if res is None else (int(res[0]), int(res[1]))

    def _safe_pow(a: Any, b: Any, m: Any = None) -> Any:
        if m is not None:
            return pow(int(a), int(b), int(m))
        if isinstance(b, (int, float)) and abs(b) > MAX_UNMOD_EXP:
            raise ValueError("exponent too large")
        return a ** b

    def _exact_div(a: Any, b: Any) -> Any:
        if isinstance(a, int) and isinstance(b, int) and not isinstance(a, bool) and not isinstance(b, bool):
            return sp.Rational(a, b)
        return a / b

    ns: dict[str, Any] = {
        "__builtins__": {},
        "_exact_div": _exact_div,
        # Core SymPy
        "Symbol": sp.Symbol,
        "symbols": sp.symbols,
        "Rational": sp.Rational,
        "Integer": sp.Integer,
        "Float": sp.Float,
        "Eq": sp.Eq,
        "Ne": sp.Ne,
        "Lt": sp.Lt,
        "Le": sp.Le,
        "Gt": sp.Gt,
        "Ge": sp.Ge,
        "simplify": sp.simplify,
        "nsimplify": sp.nsimplify,
        "expand": sp.expand,
        "factor": sp.factor,
        "collect": sp.collect,
        "cancel": sp.cancel,
        "apart": sp.apart,
        "together": sp.together,
        "radsimp": sp.radsimp,
        "trigsimp": sp.trigsimp,
        "powsimp": sp.powsimp,
        "ratsimp": sp.ratsimp,
        "combsimp": sp.combsimp,
        "gammasimp": sp.gammasimp,
        "solve": sp.solve,
        "linsolve": sp.linsolve,
        "nonlinsolve": sp.nonlinsolve,
        "nsolve": sp.nsolve,
        "solveset": sp.solveset,
        "roots": sp.roots,
        "real_roots": sp.real_roots,
        "nroots": sp.nroots,
        "Poly": sp.Poly,
        "resultant": sp.resultant,
        "discriminant": sp.discriminant,
        "cyclotomic_poly": sp.cyclotomic_poly,
        "div": sp.div,
        "groebner": sp.groebner,
        "Interval": sp.Interval,
        "S": sp.S,
        "euler": sp.euler,
        "bernoulli": sp.bernoulli,
        "harmonic": sp.harmonic,
        "diff": sp.diff,
        "integrate": sp.integrate,
        "limit": sp.limit,
        "series": sp.series,
        "summation": sp.summation,
        "product": sp.product,
        "Sum": sp.Sum,
        "Product": sp.Product,
        "Matrix": sp.Matrix,
        "det": lambda m: sp.Matrix(m).det(),
        "eye": sp.eye,
        "zeros": sp.zeros,
        "ones": sp.ones,
        "diag": sp.diag,
        # Elementary functions
        "sqrt": sp.sqrt,
        "cbrt": sp.cbrt,
        "root": sp.root,
        "exp": sp.exp,
        "log": sp.log,
        "ln": sp.log,
        "log10": lambda x: sp.log(x, 10),
        "log2": lambda x: sp.log(x, 2),
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "cot": sp.cot,
        "sec": sp.sec,
        "csc": sp.csc,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "atan2": sp.atan2,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
        "asinh": sp.asinh,
        "acosh": sp.acosh,
        "atanh": sp.atanh,
        "abs": abs,
        "Abs": sp.Abs,
        "sign": sp.sign,
        "floor": sp.floor,
        "ceiling": sp.ceiling,
        "ceil": sp.ceiling,
        "round": round,
        "re": sp.re,
        "im": sp.im,
        "conjugate": sp.conjugate,
        "arg": sp.arg,
        "min": min,
        "max": max,
        "Min": sp.Min,
        "Max": sp.Max,
        "sum": sum,
        "prod": _safe_prod,
        "N": sp.N,
        "float": float,
        "int": int,
        "complex": complex,
        "Fraction": Fraction,
        # Number theory & combinatorics
        "gcd": sp.gcd,
        "lcm": sp.lcm,
        "igcd": sp.igcd,
        "ilcm": sp.ilcm,
        "gcdex": sp.gcdex,
        "modinv": _safe_modinv,
        "mod_inverse": _safe_modinv,
        "pow": _safe_pow,
        "factorial": _safe_factorial,
        "binomial": sp.binomial,
        "comb": math.comb,
        "perm": math.perm,
        "fibonacci": sp.fibonacci,
        "lucas": sp.lucas,
        "catalan": sp.catalan,
        "bell": sp.bell,
        "factorint": sp.factorint,
        "divisors": sp.divisors,
        "divisor_count": sp.divisor_count,
        "divisor_sigma": sp.divisor_sigma,
        "totient": sp.totient,
        "isprime": sp.isprime,
        "nextprime": sp.nextprime,
        "prevprime": sp.prevprime,
        "prime": sp.prime,
        "primerange": lambda a, b=None: list(sp.primerange(a, b) if b is not None else sp.primerange(0, a)),
        "crt": _safe_crt,
        "isqrt": math.isqrt,
        "Mod": sp.Mod,
        "rem": sp.rem,
        "quo": sp.quo,
        # Helpers & constants
        "range": _safe_range,
        "len": len,
        "sorted": sorted,
        "list": list,
        "tuple": tuple,
        "set": set,
        "dict": dict,
        "enumerate": enumerate,
        "zip": zip,
        "all": all,
        "any": any,
        "pi": sp.pi,
        "E": sp.E,
        "e": sp.E,
        "I": sp.I,
        "oo": sp.oo,
        "inf": sp.oo,
        "True": True,
        "False": False,
        "None": None,
    }
    return ns


def _rewrite_exact_rationals(src: str) -> str:
    """Rewrite `/` -> `_exact_div` (preserving exact int rationals AND floats!) and `solve(a == b)` -> `Eq(a, b)`."""
    tree = ast.parse(src, mode="exec")

    class _CasMathTransformer(ast.NodeTransformer):
        def _eq_to_sympy(self, node: ast.AST) -> ast.AST:
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq) and len(node.comparators) == 1:
                return ast.Call(func=ast.Name(id="Eq", ctx=ast.Load()), args=[node.left, node.comparators[0]], keywords=[])
            if isinstance(node, (ast.List, ast.Tuple)):
                node.elts = [self._eq_to_sympy(e) for e in node.elts]  # type: ignore[misc]
            return node

        def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
            self.generic_visit(node)
            if isinstance(node.op, ast.Div):
                return ast.Call(
                    func=ast.Name(id="_exact_div", ctx=ast.Load()),
                    args=[node.left, node.right],
                    keywords=[],
                )
            return node

        def visit_Call(self, node: ast.Call) -> ast.AST:
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id in ("solve", "linsolve", "nonlinsolve") and node.args:
                node.args[0] = self._eq_to_sympy(node.args[0])  # type: ignore[assignment]
            return node

    new_tree = _CasMathTransformer().visit(tree)
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree)


def _auto_bind_free_symbols(code_src: str, env: dict[str, Any], builtins_ns: dict[str, Any]) -> list[str]:
    """Identify unbound symbolic variable names (excluding comprehension targets & called funcs) and bind as Symbols."""
    import sympy as sp

    tree = ast.parse(code_src, mode="exec")
    bound_targets: set[str] = set()
    called_funcs: set[str] = set()
    read_names: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound_targets.add(node.id)
        elif isinstance(node, ast.comprehension):
            for t in ast.walk(node.target):
                if isinstance(t, ast.Name):
                    bound_targets.add(t.id)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            called_funcs.add(node.func.id)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            read_names.add(node.id)

    added: list[str] = []
    for nm in sorted(read_names):
        if nm in env or nm in builtins_ns or nm in bound_targets or nm in called_funcs:
            continue
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,12}", nm):
            env[nm] = sp.Symbol(nm)
            added.append(nm)
    return added


def format_cas_result(val: Any) -> str:
    """Format any SymPy / Python result cleanly and compactly for KV-cache injection."""
    import sympy as sp

    if val is None:
        return "None"
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, int):
        s = str(val)
        return s if len(s) <= MAX_RESULT_CHARS else (s[:MAX_RESULT_CHARS] + "...")
    if isinstance(val, float):
        if not math.isfinite(val):
            return str(val)
        if val == 0.0:
            return "0"
        if abs(val) >= 0.5 and abs(val - round(val)) < 1e-11 * abs(val):
            return str(int(round(val)))
        return f"{val:.10g}"
    if isinstance(val, sp.Float):
        fv = float(val)
        if not math.isfinite(fv):
            return str(val)
        if fv == 0.0:
            return "0"
        if abs(fv) >= 0.5 and abs(fv - round(fv)) < 1e-11 * abs(fv):
            return str(int(round(fv)))
        return f"{fv:.10g}"
    if isinstance(val, sp.Integer):
        s = str(int(val))
        return s if len(s) <= MAX_RESULT_CHARS else (s[:MAX_RESULT_CHARS] + "...")
    if isinstance(val, sp.Rational):
        return f"{val.p}/{val.q}" if val.q != 1 else str(val.p)
    if isinstance(val, sp.Basic):
        s = str(val)
        return s if len(s) <= MAX_RESULT_CHARS else (s[:MAX_RESULT_CHARS] + "...")
    if isinstance(val, (list, tuple, set, dict)):
        if isinstance(val, dict):
            items = [f"{format_cas_result(k)}: {format_cas_result(v)}" for k, v in val.items()]
            s = "{" + ", ".join(items) + "}"
        elif isinstance(val, list):
            s = "[" + ", ".join(format_cas_result(x) for x in val) + "]"
        elif isinstance(val, tuple):
            s = "(" + ", ".join(format_cas_result(x) for x in val) + ")"
        else:
            s = "{" + ", ".join(format_cas_result(x) for x in sorted(val, key=str)) + "}"
        return s if len(s) <= MAX_RESULT_CHARS else (s[:MAX_RESULT_CHARS] + "...")
    s = str(val)
    return s if len(s) <= MAX_RESULT_CHARS else (s[:MAX_RESULT_CHARS] + "...")


class CasSession:
    """In-process persistent SymPy CAS session for one problem trace."""

    def __init__(self) -> None:
        self._builtins = _build_sympy_namespace()
        self.env: dict[str, Any] = {}
        self.history: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.env.clear()
        self.history.clear()

    def eval_line(self, raw_expr: str) -> dict[str, Any]:
        """Evaluate one `[CAS] <expr> =>` line with persistent variable bindings."""
        t0 = time.perf_counter()
        expr = _preprocess_math_expr(raw_expr)
        ok_ast, ast_msg = validate_cas_ast(expr)
        if not ok_ast:
            rec = {"ok": False, "result": "", "error": ast_msg, "ms": round((time.perf_counter() - t0) * 1000, 2)}
            self.history.append({"expr": raw_expr, **rec})
            return rec

        stmts = _split_top_level_semicolons(expr)
        if not stmts:
            return {"ok": False, "result": "", "error": "empty", "ms": 0.0}

        temp_symbols: list[str] = []
        last_val: Any = None
        try:
            # Auto-bind free symbolic variables (only temporarily if not assigned!)
            temp_symbols = _auto_bind_free_symbols(expr, self.env, self._builtins)
            ns = dict(self._builtins)
            ns.update(self.env)

            for st in stmts:
                rewritten = _rewrite_exact_rationals(st)
                m_asg = _TOP_ASSIGN_RE.match(st)
                if m_asg:
                    lhs_name = m_asg.group(1)
                    if lhs_name in _FORBIDDEN_NAMES or lhs_name.startswith("_"):
                        raise ValueError(f"forbidden var {lhs_name}")
                    exec(compile(rewritten, "<cas>", "exec"), ns, ns)
                    last_val = ns[lhs_name]
                    # Never let a variable assignment permanently shadow a callable CAS builtin (`prod`, `sum`, `solve`, ...)
                    if not (lhs_name in self._builtins and callable(self._builtins[lhs_name])):
                        self.env[lhs_name] = last_val
                    if lhs_name in temp_symbols:
                        temp_symbols.remove(lhs_name)
                else:
                    last_val = eval(compile(rewritten, "<cas>", "eval"), ns, ns)

            # Remove un-assigned temporary symbols so future lines aren't polluted
            for s_nm in temp_symbols:
                self.env.pop(s_nm, None)

            res_str = format_cas_result(last_val)
            rec = {"ok": True, "result": res_str, "error": "", "ms": round((time.perf_counter() - t0) * 1000, 2)}
            self.history.append({"expr": raw_expr, **rec})
            return rec
        except Exception as exc:
            for s_nm in temp_symbols:
                self.env.pop(s_nm, None)
            msg = f"{type(exc).__name__}: {str(exc)[:80]}"
            rec = {"ok": False, "result": "", "error": msg, "ms": round((time.perf_counter() - t0) * 1000, 2)}
            self.history.append({"expr": raw_expr, **rec})
            return rec


_WORKER_BOOTSTRAP = r"""
import json, sys, os
sys.path.insert(0, %r)
from cas_alu import CasSession
sess = CasSession()
sys.stdout.write(json.dumps({"ready": True}) + "\n")
sys.stdout.flush()
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    cmd = req.get("cmd")
    if cmd == "reset":
        sess.reset()
        sys.stdout.write(json.dumps({"ok": True}) + "\n")
    elif cmd == "eval":
        res = sess.eval_line(req.get("expr", ""))
        sys.stdout.write(json.dumps(res) + "\n")
    elif cmd == "quit":
        break
    sys.stdout.flush()
"""


class PersistentCasWorker:
    """Windows-safe isolated persistent `python -I` SymPy CAS worker with hard timeout preemption."""

    def __init__(self, timeout_s: float = 2.0) -> None:
        self.timeout_s = float(timeout_s)
        self._proc: subprocess.Popen[str] | None = None
        self._root = os.path.dirname(os.path.abspath(__file__))

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self.close()
        code = _WORKER_BOOTSTRAP % (self._root,)
        self._proc = subprocess.Popen(
            [sys.executable, "-I", "-u", "-c", code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        # Wait up to 30s for initial SymPy import (handles heavy WSL2 / post-model-load I/O)
        line = self._readline_timeout(30.0)
        if not line:
            self.close()
            raise RuntimeError("PersistentCasWorker failed to start")

    def _readline_timeout(self, timeout_s: float) -> str | None:
        assert self._proc is not None and self._proc.stdout is not None
        out_box: list[str | None] = [None]

        def _reader() -> None:
            try:
                out_box[0] = self._proc.stdout.readline()  # type: ignore[union-attr]
            except Exception:
                out_box[0] = None

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        th.join(timeout=timeout_s)
        if th.is_alive():
            return None
        return out_box[0]

    def reset(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            return
        try:
            assert self._proc.stdin is not None
            self._proc.stdin.write(json.dumps({"cmd": "reset"}) + "\n")
            self._proc.stdin.flush()
            if self._readline_timeout(self.timeout_s) is None:
                self.close()
        except Exception:
            self.close()

    def eval_line(self, expr: str) -> dict[str, Any]:
        # Pre-check AST in parent process (<0.1ms) before IPC
        pre = _preprocess_math_expr(expr)
        ok_ast, ast_msg = validate_cas_ast(pre)
        if not ok_ast:
            return {"ok": False, "result": "", "error": ast_msg, "ms": 0.0}
        try:
            self._ensure_started()
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(json.dumps({"cmd": "eval", "expr": expr}) + "\n")
            self._proc.stdin.flush()
            line = self._readline_timeout(self.timeout_s)
            if not line:
                # Hard preempt hung SymPy call and respawn cleanly next call
                self.close()
                return {"ok": False, "result": "", "error": f"timeout>{self.timeout_s:.1f}s", "ms": self.timeout_s * 1000}
            return json.loads(line)
        except Exception as exc:
            self.close()
            return {"ok": False, "result": "", "error": f"worker:{type(exc).__name__}", "ms": 0.0}

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
            except Exception:
                pass
            try:
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None

    def __enter__(self) -> PersistentCasWorker:
        self._ensure_started()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def check_cas_trigger(text_so_far: str) -> str | None:
    """Return `<expr>` iff `text_so_far` ends cleanly at `[CAS] <expr> =>` (or `=> `), else `None`."""
    if not text_so_far or "=>" not in text_so_far[-5:]:
        return None
    stripped = text_so_far.rstrip(" \t")
    if not stripped.endswith("=>"):
        return None
    nl_pos = stripped.rfind("\n")
    active_line = stripped[nl_pos + 1 : -2].strip()
    m = _CAS_LINE_RE.match(active_line)
    if not m:
        return None
    expr = m.group(1).strip()
    if not expr or "=>" in expr:
        return None
    return expr


class ThrashGuard:
    """Mid-trace semantic thrash / arithmetic-confusion loop detector (zero gold, zero prompt access).

    Detects two exact failure modes seen in `Base @ 4096t` AIME / MMLU-Pro traces:
      1. High backtrack/contradiction cue density (`>= min_backtracks` in the rolling window)
      2. Repeated normalized reasoning lines (`>= min_line_repeats` identical non-trivial lines)
    """

    def __init__(
        self,
        window_chars: int = 1600,
        min_backtracks: int = 7,
        min_line_repeats: int = 4,
        max_interventions: int = 2,
        cooldown_chars: int = 600,
        require_newline: bool = True,
    ) -> None:
        self.window_chars = int(window_chars)
        self.min_backtracks = int(min_backtracks)
        self.min_line_repeats = int(min_line_repeats)
        self.max_interventions = int(max_interventions)
        self.cooldown_chars = int(cooldown_chars)
        self.require_newline = bool(require_newline)
        self.interventions = 0
        self._last_fire_pos = -10**9

    def check(self, text_so_far: str) -> str | None:
        """Return a clean `[CAS]` pivot injection string if thrashing is detected, else `None`."""
        if self.interventions >= self.max_interventions:
            return None
        if len(text_so_far) < 500 or (len(text_so_far) - self._last_fire_pos) < self.cooldown_chars:
            return None
        # Never slice mid-equation or mid-sentence: wait for a clean newline boundary
        if self.require_newline and not text_so_far.endswith("\n"):
            return None
        # Never interrupt inside an open `[CAS]` line or fenced code block
        if text_so_far.count("```") % 2 == 1:
            return None
        last_line = text_so_far.rstrip("\n").rsplit("\n", 1)[-1]
        if "[CAS]" in last_line or "CAS:" in last_line:
            return None

        tail = text_so_far[-self.window_chars :]
        n_bt = len(_BACKTRACK_RE.findall(tail))

        norm_lines = [
            re.sub(r"\s+", " ", ln.strip().lower())
            for ln in tail.splitlines()
            if len(ln.strip()) >= 18
        ]
        max_rep = max(collections.Counter(norm_lines).values(), default=0)

        if n_bt >= self.min_backtracks or max_rep >= self.min_line_repeats:
            self.interventions += 1
            self._last_fire_pos = len(text_so_far)
            return "[Verify with CAS instead of repeating:]\n[CAS] "
        return None


def build_cas_messages(item: dict[str, Any], suite: str) -> list[dict[str, str]]:
    """Build zero-leakage Symbolic Thinking v2 (`[CAS] ... =>`) prompts for Lockbox V2 suites."""
    q = str(item.get("question") or item.get("prompt") or "").strip()

    cas_spec = (
        "You have a live inline SymPy Computer Algebra System (`[CAS]`). "
        "Think densely and symbolically — do NOT write verbose textbook paragraphs or do arithmetic/algebra by hand. "
        "Whenever you need to compute, simplify, factor, solve, integrate, differentiate, or check modular/combinatorial "
        "values, write a single line starting with `[CAS]` and ending with `=>`, and the exact value will appear right "
        "after `=>` (variables persist across lines). Example:\n"
        "[CAS] sol = solve(2*x + 5 - 17, x) => [6]\n"
        "[CAS] comb(6, 2) => 15\n"
    )

    if suite == "aime_24_25":
        sys_msg = (
            "You are an expert AIME competition mathematician. " + cas_spec +
            "Use `[CAS]` for all calculations (supports `solve`, `factor`, `expand`, `simplify`, `comb`, `factorial`, "
            "`pow(a,b,m)`, `modinv`, `crt`, `factorint`, `sum`, `prod`, `I`, `pi`, `sqrt`, `Rational`). "
            "End with the exact integer (0 to 999) inside \\boxed{<int>}."
        )
    elif suite == "olympiad_physics":
        sys_msg = (
            "You are an expert Olympiad physicist. " + cas_spec +
            "State the governing equations concisely, then use `[CAS]` for all symbolic manipulation and numerical "
            "substitution (`sqrt`, `pi`, `sin`, `cos`, `exp`, `log`, `N(expr, 6)`). "
            "End with the final numerical value in the requested units inside \\boxed{<number>}."
        )
    elif suite == "math_l5":
        sys_msg = (
            "You are an expert competition mathematician. " + cas_spec +
            "Keep your derivation ultra-compact using `[CAS]` for algebra, calculus, and arithmetic checks. "
            "End with your exact simplified answer inside \\boxed{...}."
        )
    elif suite == "mmlu_pro_stem":
        sys_msg = (
            "You are an expert STEM problem solver. " + cas_spec +
            "Use `[CAS]` for any numerical, algebraic, or formula computation so you never miscalculate. "
            "End with `The answer is (X)` where X is the single uppercase option letter."
        )
    elif suite == "frontier_v2":
        sys_msg = (
            "You are a precise symbolic reasoner. " + cas_spec +
            "Use `[CAS]` for arithmetic, modular, or set/combinatorial checks, and end with `=> ANS: <answer>`."
        )
    else:
        sys_msg = (
            "You are an expert problem solver. " + cas_spec +
            "Keep reasoning concise and verified with `[CAS]`."
        )

    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}]


_TOKEN_SET_CACHE: dict[int, tuple[frozenset[int], frozenset[int]]] = {}


def get_trigger_token_sets(tok: Any) -> tuple[frozenset[int], frozenset[int]]:
    """Precompute `(gt_token_ids, nl_token_ids)` once per tokenizer for O(1) integer trigger checks."""
    key = id(tok)
    cached = _TOKEN_SET_CACHE.get(key)
    if cached is not None:
        return cached
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    gt_ids: list[int] = []
    nl_ids: list[int] = []
    for tid in vocab.values():
        s = tok.decode([int(tid)], skip_special_tokens=True)
        if ">" in s:
            gt_ids.append(int(tid))
        if "\n" in s:
            nl_ids.append(int(tid))
    res = (frozenset(gt_ids), frozenset(nl_ids))
    _TOKEN_SET_CACHE[key] = res
    return res


def _sample_next_token(logits: torch.Tensor, temperature: float, top_p: float) -> torch.LongTensor:
    """Deterministic greedy (`temperature <= 0`) or nucleus sampling on `[1, vocab]` logits."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    probs = F.softmax(logits.float() / float(temperature), dim=-1)
    if 0.0 < top_p < 1.0:
        sp, si = torch.sort(probs, descending=True, dim=-1)
        csum = torch.cumsum(sp, dim=-1)
        mask_rm = (csum - sp) > top_p
        sp = sp.masked_fill(mask_rm, 0.0)
        sp = sp / sp.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        pick = torch.multinomial(sp, num_samples=1)
        return si.gather(-1, pick).squeeze(-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


@torch.no_grad()
def generate_with_cas_alu(
    model: Any,
    tok: Any,
    prompt_str: str,
    *,
    is_looped: bool = False,
    num_passes: int = 1,
    omega: float = 0.0,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 0.95,
    cas_backend: CasSession | PersistentCasWorker | None = None,
    reset_cas_session: bool = True,
    enable_cas: bool = True,
    enable_thrash_guard: bool = True,
    stop_on_thrash: bool = False,
    stop_strings: tuple[str, ...] = (),
    max_cas_calls: int = 24,
    cas_budget_nudge: bool = False,
    closing_nudge_frac: float = 0.0,
    use_cudagraph: bool = True,
    retroactive_damping: float = 0.0,
    retroactive_window: int = 96,
    shared_static_cache: Any = None,
    shared_cg_step: Any = None,
) -> dict[str, Any]:
    """Live KV-cached decoding with inline `[CAS] ... =>` SymPy injection + `ThrashGuard`.

    Supports BOTH raw `Qwen3ForCausalLM` (`DynamicCache`) AND `LoopedQwen3` (`LoopedDynamicCache`).
    When `enable_cas=False` and `enable_thrash_guard=False`, produces bit-exact standard decoding!
    """
    from transformers.cache_utils import DynamicCache

    t0 = time.time()
    model.eval()
    dev = next(model.parameters()).device

    if is_looped:
        from looped_qwen3 import LoopedDynamicCache, LoopedStaticCache

    enc = tok(prompt_str, return_tensors="pt", add_special_tokens=False).to(dev)
    input_ids: torch.LongTensor = enc["input_ids"]
    L0 = int(input_ids.shape[1])

    eos_raw = tok.eos_token_id
    if eos_raw is None:
        eos_set: set[int] = set()
    elif isinstance(eos_raw, int):
        eos_set = {int(eos_raw)}
    else:
        eos_set = {int(e) for e in eos_raw}

    # Initialize session & thrash guard
    owns_session = False
    if enable_cas:
        if cas_backend is None:
            cas_backend = CasSession()
            owns_session = True
        elif reset_cas_session:
            cas_backend.reset()
    guard = ThrashGuard() if enable_thrash_guard else None

    max_total_len = L0 + int(max_new_tokens) + 64
    pos_buf = torch.arange(max_total_len, device=dev, dtype=torch.long).unsqueeze(0)
    attn_buf = torch.ones((1, max_total_len), device=dev, dtype=torch.long)
    gt_ids, nl_ids = get_trigger_token_sets(tok)
    stop_last_chars = tuple({ss[-1] for ss in stop_strings if ss}) if stop_strings else ()

    # Use LoopedStaticCache + CUDAGraph on CUDA when is_looped=True (6.8x speedup: ~35 tok/s vs 5.2 tok/s!)
    # When `shared_static_cache` + `shared_cg_step` are supplied, reuse ONE static buffer + ONE CUDAGraph
    # across prompts (0 re-captures, 0 private CUDA Graph pool leaks, constant ~3.7 GB VRAM on RTX 4070!).
    cg_step_fn: Any = None
    owns_cg = False
    use_static = bool(
        is_looped and use_cudagraph and dev.type == "cuda" and hasattr(model, "create_cudagraph_decode_step")
    )
    if use_static:
        try:
            if (
                shared_static_cache is not None
                and shared_cg_step is not None
                and int(getattr(shared_static_cache, "max_cache_len", 0)) >= max_total_len
            ):
                cache = shared_static_cache
                for _c in [cache.main_cache] + list(cache.pass_caches):
                    for _lyr in getattr(_c, "layers", []):
                        if hasattr(_lyr, "cumulative_length"):
                            _lyr.cumulative_length.zero_()
                out0 = model(
                    input_ids=input_ids,
                    attention_mask=None,
                    position_ids=pos_buf[:, :L0],
                    past_key_values=cache,
                    use_cache=True,
                    num_passes=num_passes,
                    loop_cd_omega=omega,
                    logit_slice=slice(-1, None),
                    cache_position=pos_buf[0, :L0],
                )
                seq_len = L0
                next_logits = out0["logits"][:, -1, :]
                cg_step_fn = shared_cg_step
            else:
                cache = LoopedStaticCache(model.config, num_passes=num_passes, max_cache_len=max_total_len)
                seq_len = 0
                out0 = model(
                    input_ids=input_ids,
                    attention_mask=None,
                    position_ids=pos_buf[:, :L0],
                    past_key_values=cache,
                    use_cache=True,
                    num_passes=num_passes,
                    loop_cd_omega=omega,
                    logit_slice=slice(-1, None),
                    cache_position=pos_buf[0, :L0],
                )
                seq_len = L0
                next_logits = out0["logits"][:, -1, :]
                cg_step_fn = model.create_cudagraph_decode_step(
                    cache, batch_size=1, num_passes=num_passes, loop_cd_omega=omega
                )
                owns_cg = True
        except Exception:
            cg_step_fn = None
            use_static = False

    if not use_static:
        cache = (
            LoopedDynamicCache(model.config, num_passes=num_passes)
            if is_looped
            else DynamicCache(config=model.config)
        )
        seq_len = 0

    def _step_model(step_ids: torch.LongTensor) -> torch.Tensor:
        nonlocal cache, seq_len
        n_tok = int(step_ids.shape[1])
        if cg_step_fn is not None:
            logits = None
            for k_i in range(n_tok):
                logits = cg_step_fn(step_ids[:, k_i : k_i + 1], pos_buf[:, seq_len : seq_len + 1], seq_len)
                seq_len += 1
            assert logits is not None
            return logits
        pos_ids = pos_buf[:, seq_len : seq_len + n_tok]
        attn_mask = None if (n_tok == 1 and seq_len > 0) else attn_buf[:, : seq_len + n_tok]
        if is_looped:
            out = model(
                input_ids=step_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
                num_passes=num_passes,
                loop_cd_omega=omega,
                logit_slice=slice(-1, None),
            )
            cache = out["past_key_values"]
            logits = out["logits"][:, -1, :]
        else:
            out = model(
                input_ids=step_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            logits = out.logits[:, -1, :]
        seq_len += n_tok
        return logits

    if not use_static:
        next_logits = _step_model(input_ids)
    gen_ids: list[int] = []
    full_tok_ids: list[int] = input_ids[0].tolist() if (is_looped and retroactive_damping > 0.0) else []
    cas_calls = 0
    cas_ok = 0
    cas_err = 0
    cas_log: list[dict[str, Any]] = []
    retro_refinements = 0
    retro_kv_deltas: list[float] = []
    last_retro_pos = L0
    steps_used = 0
    stopped_by_thrash = False
    stopped_by_tag = ""
    closing_nudge_sent = False
    cas_budget_nudge_sent = False
    closing_nudge_step = int(max_new_tokens * float(closing_nudge_frac)) if float(closing_nudge_frac) > 0.0 else 0

    while steps_used < int(max_new_tokens):
        nxt_t = _sample_next_token(next_logits, temperature=temperature, top_p=top_p)
        nxt_id = int(nxt_t.item())
        gen_ids.append(nxt_id)
        if full_tok_ids:
            full_tok_ids.append(nxt_id)
        steps_used += 1
        if nxt_id in eos_set:
            break

        next_logits = _step_model(nxt_t.view(1, 1))
        is_gt = nxt_id in gt_ids
        is_nl = nxt_id in nl_ids

        # Optional clean stop-string boundary (only decode tail when last token could end a stop tag!)
        if stop_strings and (is_gt or not stop_last_chars or tok.decode([nxt_id], skip_special_tokens=True).endswith(stop_last_chars)):
            tail_s = tok.decode(gen_ids[-8:], skip_special_tokens=True)
            hit_stop = False
            for ss in stop_strings:
                if ss in tail_s:
                    stopped_by_tag = ss
                    hit_stop = True
                    break
            if hit_stop:
                break

        # Check live inline `[CAS] ... =>` trigger (O(1) integer lookup — 0 decode on 99% of tokens!)
        if enable_cas and cas_calls < max_cas_calls and is_gt:
            text_now = tok.decode(gen_ids, skip_special_tokens=True)
            expr = check_cas_trigger(text_now)
            if expr is not None:
                cas_calls += 1
                assert cas_backend is not None
                res = cas_backend.eval_line(expr)
                cas_log.append({"expr": expr, **res})
                if res["ok"]:
                    cas_ok += 1
                    inj_body = res["result"]
                else:
                    cas_err += 1
                    inj_body = f"ERR({res['error'][:48]})"
                trailing_sp = text_now.endswith((" ", "\t"))
                inj_str = ("" if trailing_sp else " ") + inj_body + "\n"
                if cas_budget_nudge and cas_calls >= max_cas_calls and not cas_budget_nudge_sent:
                    cas_budget_nudge_sent = True
                    inj_str += "[CAS budget reached — finalize concisely with your final answer now.]\n"
                inj_ids = tok.encode(inj_str, add_special_tokens=False)
                if inj_ids and steps_used < int(max_new_tokens):
                    keep = inj_ids[: max(1, int(max_new_tokens) - steps_used)]
                    gen_ids.extend(keep)
                    if full_tok_ids:
                        full_tok_ids.extend(keep)
                    steps_used += len(keep)
                    inj_t = torch.tensor([keep], dtype=torch.long, device=dev)
                    next_logits = _step_model(inj_t)
                    if is_looped and retroactive_damping > 0.0 and len(full_tok_ids) == seq_len:
                        from adaptive_reverse_inference import retroactive_refine_kv_chunk
                        c_start = max(L0, max(last_retro_pos, seq_len - int(retroactive_window)))
                        if seq_len - c_start >= 4:
                            chunk_t = torch.tensor([full_tok_ids[c_start:seq_len]], dtype=torch.long, device=dev)
                            rst = retroactive_refine_kv_chunk(
                                model, cache, chunk_t, c_start,
                                damping=float(retroactive_damping),
                                refine_layers=(model.cfg.core_start, model.num_layers),
                                current_seq_len=seq_len,
                            )
                            retro_refinements += 1
                            retro_kv_deltas.append(float(rst["mean_kv_delta"]))
                            last_retro_pos = seq_len
                continue

        # Optional single-shot closing nudge near token budget (only on newline boundary, if not yet boxed)
        if closing_nudge_step > 0 and not closing_nudge_sent and steps_used >= closing_nudge_step and is_nl:
            text_now = tok.decode(gen_ids, skip_special_tokens=True)
            if "\\boxed{" not in text_now and "The answer is (" not in text_now:
                closing_nudge_sent = True
                nudge_str = "\n[Approaching token limit — finalize the calculation concisely and give the exact final answer now.]\n"
                nudge_ids = tok.encode(nudge_str, add_special_tokens=False)
                if nudge_ids and steps_used + len(nudge_ids) < int(max_new_tokens):
                    gen_ids.extend(nudge_ids)
                    if full_tok_ids:
                        full_tok_ids.extend(nudge_ids)
                    steps_used += len(nudge_ids)
                    nudge_t = torch.tensor([nudge_ids], dtype=torch.long, device=dev)
                    next_logits = _step_model(nudge_t)
                    continue

        # Newline-aligned semantic ThrashGuard check (O(1) integer lookup on `\n` tokens!)
        if guard is not None and steps_used >= 120 and is_nl:
            text_now = tok.decode(gen_ids, skip_special_tokens=True)
            pivot = guard.check(text_now)
            if pivot is not None:
                if stop_on_thrash:
                    stopped_by_thrash = True
                    break
                piv_ids = tok.encode(pivot, add_special_tokens=False)
                if piv_ids and steps_used + len(piv_ids) < int(max_new_tokens):
                    gen_ids.extend(piv_ids)
                    if full_tok_ids:
                        full_tok_ids.extend(piv_ids)
                    steps_used += len(piv_ids)
                    piv_t = torch.tensor([piv_ids], dtype=torch.long, device=dev)
                    next_logits = _step_model(piv_t)

    text_final = tok.decode(gen_ids, skip_special_tokens=True).strip()
    if owns_session and isinstance(cas_backend, CasSession):
        cas_backend.reset()
    if owns_cg:
        del cg_step_fn
        del cache

    return {
        "text": text_final,
        "n_tokens": len(gen_ids),
        "cas_calls": cas_calls,
        "cas_ok": cas_ok,
        "cas_err": cas_err,
        "cas_log": cas_log,
        "retroactive_refinements": retro_refinements,
        "retroactive_kv_delta": round(sum(retro_kv_deltas) / max(1, len(retro_kv_deltas)), 4) if retro_kv_deltas else 0.0,
        "thrash_interventions": guard.interventions if guard is not None else 0,
        "stopped_by_thrash": stopped_by_thrash,
        "stopped_by_tag": stopped_by_tag,
        "cas_budget_nudge_sent": cas_budget_nudge_sent,
        "closing_nudge_sent": closing_nudge_sent,
        "elapsed_s": round(time.time() - t0, 2),
        "prompt_tokens": L0,
    }


@torch.no_grad()
def generate_batch_with_cas_alu(
    model: Any,
    tok: Any,
    prompt_strs: list[str],
    *,
    bs: int = 4,
    is_looped: bool = False,
    num_passes: int = 1,
    omega: float = 0.0,
    max_new_tokens: int = 1536,
    temperature: float = 0.0,
    top_p: float = 0.95,
    cas_backend: PersistentCasWorker | None = None,
    enable_cas: bool = True,
    enable_thrash_guard: bool = True,
    max_cas_calls: int = 16,
) -> list[dict[str, Any]]:
    """True lockstep batched `[CAS] ... =>` decoding (`bs=4-6`) using per-slot `CasSession` + queue injection!

    Delivers `3×–3.5×` rollout throughput over `bs=1` by amortizing fixed WDDM dispatch & weight reads
    across `bs` prompts in parallel while preserving exact per-prompt SymPy state and `ThrashGuard`.
    """
    from transformers.cache_utils import DynamicCache

    if not prompt_strs:
        return []
    if len(prompt_strs) == 1 or bs <= 1:
        return [
            generate_with_cas_alu(
                model=model, tok=tok, prompt_str=p, is_looped=is_looped,
                num_passes=num_passes, omega=omega, max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, cas_backend=cas_backend,
                enable_cas=enable_cas, enable_thrash_guard=enable_thrash_guard,
                max_cas_calls=max_cas_calls,
            )
            for p in prompt_strs
        ]

    model.eval()
    dev = next(model.parameters()).device
    if is_looped:
        from looped_qwen3 import LoopedDynamicCache

    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos_raw = tok.eos_token_id
    eos_set: set[int] = (
        set() if eos_raw is None else ({int(eos_raw)} if isinstance(eos_raw, int) else {int(e) for e in eos_raw})
    )
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (next(iter(eos_set)) if eos_set else 0))
    gt_ids, nl_ids = get_trigger_token_sets(tok)

    order = sorted(range(len(prompt_strs)), key=lambda i: len(prompt_strs[i]))
    results: list[dict[str, Any]] = [{} for _ in prompt_strs]

    for b0 in range(0, len(order), max(1, int(bs))):
        idxs = order[b0 : b0 + max(1, int(bs))]
        B = len(idxs)
        t_chunk = time.time()
        enc = tok(
            [prompt_strs[i] for i in idxs],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
            add_special_tokens=False,
        ).to(dev)
        in_ids: torch.LongTensor = enc["input_ids"]
        attn_mask: torch.Tensor = enc["attention_mask"]
        pos_ids = (attn_mask.long().cumsum(dim=-1) - 1).clamp(min=0)

        sessions = [CasSession() if enable_cas else None for _ in range(B)]
        guards = [ThrashGuard() if enable_thrash_guard else None for _ in range(B)]
        pending_q: list[collections.deque[int]] = [collections.deque() for _ in range(B)]
        gen_lists: list[list[int]] = [[] for _ in range(B)]
        cas_calls = [0] * B
        cas_ok = [0] * B
        cas_err = [0] * B
        cas_logs: list[list[dict[str, Any]]] = [[] for _ in range(B)]
        finished = [False] * B

        cache: Any = (
            LoopedDynamicCache(model.config, num_passes=num_passes)
            if is_looped
            else DynamicCache(config=model.config)
        )

        if is_looped:
            out = model(
                input_ids=in_ids, attention_mask=attn_mask, position_ids=pos_ids,
                past_key_values=cache, use_cache=True, num_passes=num_passes,
                loop_cd_omega=omega, logit_slice=slice(-1, None),
            )
            cache = out["past_key_values"]
            next_logits = out["logits"][:, -1, :]
        else:
            out = model(
                input_ids=in_ids, attention_mask=attn_mask, position_ids=pos_ids,
                past_key_values=cache, use_cache=True, logits_to_keep=1,
            )
            cache = out.past_key_values
            next_logits = out.logits[:, -1, :]

        cur_pos = pos_ids[:, -1:]
        cur_mask = attn_mask

        for _step in range(int(max_new_tokens)):
            sampled = _sample_next_token(next_logits, temperature=temperature, top_p=top_p).tolist()
            step_toks = [pad_id] * B
            any_forced = False

            for bi in range(B):
                if finished[bi]:
                    continue
                was_forced = bool(pending_q[bi])
                tid = pending_q[bi].popleft() if was_forced else int(sampled[bi])
                step_toks[bi] = tid
                gen_lists[bi].append(tid)
                if tid in eos_set:
                    finished[bi] = True
                    pending_q[bi].clear()
                    continue

                if was_forced or pending_q[bi]:
                    continue

                # O(1) integer trigger check for `[CAS] ... =>` and `ThrashGuard`
                if enable_cas and cas_calls[bi] < max_cas_calls and tid in gt_ids:
                    txt = tok.decode(gen_lists[bi], skip_special_tokens=True)
                    expr = check_cas_trigger(txt)
                    if expr is not None:
                        cas_calls[bi] += 1
                        sess = sessions[bi]
                        assert sess is not None
                        res = sess.eval_line(expr)
                        cas_logs[bi].append({"expr": expr, **res})
                        if res["ok"]:
                            cas_ok[bi] += 1
                            inj_body = res["result"]
                        else:
                            cas_err[bi] += 1
                            inj_body = f"ERR({res['error'][:48]})"
                        inj_str = ("" if txt.endswith((" ", "\t")) else " ") + inj_body + "\n"
                        for itok in tok.encode(inj_str, add_special_tokens=False):
                            pending_q[bi].append(int(itok))
                        continue

                g_bi = guards[bi]
                if g_bi is not None and len(gen_lists[bi]) >= 120 and tid in nl_ids:
                    txt = tok.decode(gen_lists[bi], skip_special_tokens=True)
                    piv = g_bi.check(txt)
                    if piv is not None:
                        for itok in tok.encode(piv, add_special_tokens=False):
                            pending_q[bi].append(int(itok))

            if all(finished):
                break

            nxt_tensor = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(-1)
            fin_mask = torch.tensor([0 if f else 1 for f in finished], dtype=torch.long, device=dev).unsqueeze(-1)
            cur_mask = torch.cat([cur_mask, fin_mask], dim=-1)
            cur_pos = cur_pos + fin_mask

            if is_looped:
                out = model(
                    input_ids=nxt_tensor, attention_mask=cur_mask, position_ids=cur_pos,
                    past_key_values=cache, use_cache=True, num_passes=num_passes,
                    loop_cd_omega=omega,
                )
                cache = out["past_key_values"]
                next_logits = out["logits"][:, -1, :]
            else:
                out = model(
                    input_ids=nxt_tensor, attention_mask=cur_mask, position_ids=cur_pos,
                    past_key_values=cache, use_cache=True, logits_to_keep=1,
                )
                cache = out.past_key_values
                next_logits = out.logits[:, -1, :]

        dt = round(time.time() - t_chunk, 2)
        for bi, orig_i in enumerate(idxs):
            txt_fin = tok.decode(gen_lists[bi], skip_special_tokens=True).strip()
            g_bi = guards[bi]
            results[orig_i] = {
                "text": txt_fin,
                "n_tokens": len(gen_lists[bi]),
                "cas_calls": cas_calls[bi],
                "cas_ok": cas_ok[bi],
                "cas_err": cas_err[bi],
                "cas_log": cas_logs[bi],
                "thrash_interventions": g_bi.interventions if g_bi is not None else 0,
                "stopped_by_thrash": False,
                "stopped_by_tag": "",
                "elapsed_s": dt,
                "prompt_tokens": int(attn_mask[bi].sum().item()),
            }
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results
