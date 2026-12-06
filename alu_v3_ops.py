"""Standalone Pure-Math Blind ALU v3 Operators (Zero Gold, Zero Prompt, Zero Z3).

Extends the deterministic symbolic calculator with exact integer number-theory,
combinatorics, and bounded bitwise operators needed for:
  - Code reverse-engineering (`code_invert_input`, `code_bytecode_reveng`):
      `MODINV(a, m)`, `POWMOD(a, e, m)`, `XOR(a, b)`, `BITAND(a, b)`, `BITOR(a, b)`,
      `SHL(a, k)`, `SHR(a, k)`, `ROTL(x, r, bits)`, `ROTR(x, r, bits)`
  - Olympiad number theory / combinatorics (`math_nt_recurrence`, `arith_inverse_crt`):
      `MODINV(a, m)`, `POWMOD(a, e, m)`, `COMB(n, k)`, `GCD(a, b)`, `LCM(a, b)`

Strict invariants:
  - Pure deterministic math functions of the model's own bound integer variables + literals.
  - Hard resource bounds (`MAX_ABS_INT = 10**15`, `MAX_EXP = 10**12`, `MAX_COMB_N = 60`,
    `MAX_SHIFT = 64`, `MAX_NODES = 128`) so evaluation always runs in <0.1 ms with zero DoS risk.
  - Zero access to prompts, tasks, gold answers, or external verifiers.
"""
from __future__ import annotations

import ast
import math
from typing import Any

MAX_ABS_INT = 10**15
MAX_EXP = 10**12
MAX_COMB_N = 60
MAX_SHIFT = 64
MAX_AST_NODES = 128

ALU_V3_FUNC_NAMES = frozenset({
    "MODINV", "POWMOD", "COMB", "GCD", "LCM", "ABS", "MIN", "MAX",
    "XOR", "BITAND", "BITOR", "SHL", "SHR", "ROTL", "ROTR",
})


def _check_int(x: Any) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise ValueError(f"expected int, got {type(x).__name__}")
    if abs(x) > MAX_ABS_INT:
        raise ValueError(f"int magnitude overflow: {x}")
    return x


def op_modinv(a: int, m: int) -> int:
    a, m = _check_int(a), _check_int(m)
    if m <= 1:
        raise ValueError(f"MODINV modulus must be > 1, got {m}")
    if math.gcd(a, m) != 1:
        raise ValueError(f"MODINV undefined: gcd({a}, {m}) != 1")
    return pow(a, -1, m)


def op_powmod(a: int, e: int, m: int) -> int:
    a, e, m = _check_int(a), _check_int(e), _check_int(m)
    if m <= 1:
        raise ValueError(f"POWMOD modulus must be > 1, got {m}")
    if e < 0 or e > MAX_EXP:
        raise ValueError(f"POWMOD exponent out of range [0, {MAX_EXP}]: {e}")
    return pow(a, e, m)


def op_comb(n: int, k: int) -> int:
    n, k = _check_int(n), _check_int(k)
    if n < 0 or n > MAX_COMB_N or k < 0 or k > n:
        raise ValueError(f"COMB out of safe range: ({n}, {k})")
    return _check_int(math.comb(n, k))


def op_gcd(*args: int) -> int:
    if len(args) < 2:
        raise ValueError("GCD requires >= 2 args")
    vals = [_check_int(x) for x in args]
    return math.gcd(*vals)


def op_lcm(*args: int) -> int:
    if len(args) < 2:
        raise ValueError("LCM requires >= 2 args")
    vals = [_check_int(x) for x in args]
    res = vals[0]
    for v in vals[1:]:
        if res == 0 or v == 0:
            res = 0
        else:
            res = abs(res * v) // math.gcd(res, v)
            _check_int(res)
    return res


def op_xor(a: int, b: int) -> int:
    return _check_int(_check_int(a) ^ _check_int(b))


def op_bitand(a: int, b: int) -> int:
    return _check_int(_check_int(a) & _check_int(b))


def op_bitor(a: int, b: int) -> int:
    return _check_int(_check_int(a) | _check_int(b))


def op_shl(a: int, k: int) -> int:
    a, k = _check_int(a), _check_int(k)
    if k < 0 or k > MAX_SHIFT:
        raise ValueError(f"SHL shift out of range [0, {MAX_SHIFT}]: {k}")
    return _check_int(a << k)


def op_shr(a: int, k: int) -> int:
    a, k = _check_int(a), _check_int(k)
    if k < 0 or k > MAX_SHIFT:
        raise ValueError(f"SHR shift out of range [0, {MAX_SHIFT}]: {k}")
    return _check_int(a >> k)


def op_rotl(x: int, r: int, bits: int) -> int:
    x, r, bits = _check_int(x), _check_int(r), _check_int(bits)
    if bits < 1 or bits > MAX_SHIFT:
        raise ValueError(f"ROTL bits out of range [1, {MAX_SHIFT}]: {bits}")
    mask = (1 << bits) - 1
    r = r % bits
    v = x & mask
    return _check_int((((v << r) & mask) | (v >> (bits - r))) & mask if r else v)


def op_rotr(x: int, r: int, bits: int) -> int:
    x, r, bits = _check_int(x), _check_int(r), _check_int(bits)
    if bits < 1 or bits > MAX_SHIFT:
        raise ValueError(f"ROTR bits out of range [1, {MAX_SHIFT}]: {bits}")
    return op_rotl(x, bits - (r % bits), bits)


_FUNCS = {
    "MODINV": op_modinv,
    "POWMOD": op_powmod,
    "COMB": op_comb,
    "GCD": op_gcd,
    "LCM": op_lcm,
    "ABS": lambda x: _check_int(abs(_check_int(x))),
    "MIN": lambda *xs: _check_int(min(_check_int(x) for x in xs)) if xs else (_ for _ in ()).throw(ValueError("empty MIN")),
    "MAX": lambda *xs: _check_int(max(_check_int(x) for x in xs)) if xs else (_ for _ in ()).throw(ValueError("empty MAX")),
    "XOR": op_xor,
    "BITAND": op_bitand,
    "BITOR": op_bitor,
    "SHL": op_shl,
    "SHR": op_shr,
    "ROTL": op_rotl,
    "ROTR": op_rotr,
}


def has_alu_v3_op(expr: str) -> bool:
    """Return True if expr uses any ALU v3 operator/function."""
    u = expr.upper()
    if any(fn + "(" in u for fn in ALU_V3_FUNC_NAMES):
        return True
    return any(sym in expr for sym in ("^", "<<", ">>", "&", "|", "//"))


def eval_alu_v3_expr(expr: str, env: dict[str, int]) -> int:
    """Safely evaluate an integer arithmetic/number-theory/bitwise expression.

    Supports `+`, `-`, `*`, `//`, `/`, `%`, `**` (bounded), `^`, `&`, `|`, `<<`, `>>`,
    plus `MODINV`, `POWMOD`, `COMB`, `GCD`, `LCM`, `XOR`, `BITAND`, `BITOR`,
    `SHL`, `SHR`, `ROTL`, `ROTR`, `ABS`, `MIN`, `MAX`.
    """
    s = expr.strip().replace("−", "-").replace("×", "*")
    if not s or len(s) > 256:
        raise ValueError("empty or oversized expr")
    tree = ast.parse(s, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise ValueError("AST node limit exceeded")

    def _ev(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise ValueError("non-int constant")
            return _check_int(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"unbound var: {node.id}")
            return _check_int(int(env[node.id]))
        if isinstance(node, ast.UnaryOp):
            v = _ev(node.operand)
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, ast.USub):
                return _check_int(-v)
            raise ValueError(f"unsupported unary op: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            l, r = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Add):
                return _check_int(l + r)
            if isinstance(node.op, ast.Sub):
                return _check_int(l - r)
            if isinstance(node.op, ast.Mult):
                return _check_int(l * r)
            if isinstance(node.op, (ast.FloorDiv, ast.Div)):
                if r == 0:
                    raise ValueError("division by zero")
                if isinstance(node.op, ast.Div) and (l % r != 0):
                    raise ValueError(f"non-exact division {l}/{r}")
                return _check_int(l // r)
            if isinstance(node.op, ast.Mod):
                if r == 0:
                    raise ValueError("mod by zero")
                return _check_int(l % r)
            if isinstance(node.op, ast.Pow):
                if r < 0 or r > 50 or (abs(l) > 1000 and r > 5):
                    raise ValueError(f"unsafe pow({l}, {r})")
                return _check_int(l ** r)
            if isinstance(node.op, ast.BitXor):
                return _check_int(l ^ r)
            if isinstance(node.op, ast.BitAnd):
                return _check_int(l & r)
            if isinstance(node.op, ast.BitOr):
                return _check_int(l | r)
            if isinstance(node.op, ast.LShift):
                return op_shl(l, r)
            if isinstance(node.op, ast.RShift):
                return op_shr(l, r)
            raise ValueError(f"unsupported binop: {type(node.op).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ValueError("invalid function call")
            fn_name = node.func.id.upper()
            fn = _FUNCS.get(fn_name)
            if fn is None:
                raise ValueError(f"unknown ALU v3 function: {node.func.id}")
            args = [_ev(a) for a in node.args]
            return _check_int(fn(*args))
        raise ValueError(f"unsupported AST node: {type(node).__name__}")

    # Must contain at least one operator or call (reject bare literals/vars)
    if isinstance(tree.body, (ast.Constant, ast.Name)):
        raise ValueError("bare literal/var without operation")
    return _ev(tree)


if __name__ == "__main__":
    # Exhaustive self-test
    env = {"M": 1024, "a": 17, "out": 214, "p": 257}
    assert eval_alu_v3_expr("MODINV(a, M)", env) == pow(17, -1, 1024)
    assert eval_alu_v3_expr("POWMOD(3, 1000000007, 257)", env) == pow(3, 1000000007, 257)
    assert eval_alu_v3_expr("COMB(20, 7) - COMB(8, 3) * COMB(12, 4)", env) == math.comb(20, 7) - math.comb(8, 3) * math.comb(12, 4)
    assert eval_alu_v3_expr("ROTR(ROTL(356, 3, 10), 3, 10)", env) == 356
    assert eval_alu_v3_expr("XOR(356, 173) ^ 173", env) == 356
    assert eval_alu_v3_expr("((out - 511) * MODINV(17, M)) % M", env) == ((214 - 511) * pow(17, -1, 1024)) % 1024
    # Reject unsafe/bare cases
    for bad in ("42", "a", "MODINV(2, 1024)", "COMB(1000, 500)", "1 << 200", "2 ** 100"):
        try:
            eval_alu_v3_expr(bad, env)
            raise AssertionError(f"should have rejected: {bad}")
        except ValueError:
            pass
    print("alu_v3_ops.py ALL TESTS PASSED (0 errors)")
