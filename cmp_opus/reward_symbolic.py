"""reward_symbolic.py - verifiable reward for LogiDense symbolic reasoning (RLVR / RFT).

Given a task record (from build_rlvr_tasks.py) and a model completion, this module
  1. splits the completion into the symbolic reasoning block and the NL answer
     (handles Qwen3.5 ``<think>...</think>`` and non-thinking Qwen3-Instruct output),
  2. parses the meta-token derivation (``metatoken_dict.py`` vocabulary),
  3. verifies it step by step - Z3 (``eval/symbolic.py``: ``entails``,
     ``verify_symbolic_chain``, ``gold_forward_chain``; plus a Z3 order model for
     ordering tasks) and exact rational recomputation for arithmetic / sets / paths,
  4. checks the NL answer against the gold, and that the answer is the one the
     symbols derived (answer <-> chain consistency = "the symbols were used"),
  5. scores format / compactness so that symbolic reasoning is the rewarded path
     and NL bypass (long English reasoning) is not.

Public API
    score(completion, task, truncated=None) -> RewardResult   (.reward + sub-scores)
    accept_for_rft(result) -> bool                            (STaR / RFT filter)
    trl_reward(prompts, completions, task_json, **kw) -> list[float]  (TRL GRPO hook)
    est_tokens(text) -> int                                   (shared length estimator)

Run ``python cmp_opus/reward_symbolic.py`` for the self-test.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import z3  # noqa: E402

from eval.symbolic import entails, gold_forward_chain, verify_symbolic_chain  # noqa: E402
from metatoken_dict import META, TOK  # noqa: E402

META_SET = frozenset(META)


def T(name: str) -> str:
    return TOK[name]


# --------------------------------------------------------------------------
# Reward weights (see design_rlvr_symbolic.md section 3). Max reward = 2.0.
# --------------------------------------------------------------------------
WEIGHTS = {
    "fmt": 0.15,             # well-formed symbolic block present (the gate)
    "correct": 1.00,         # x consistent x (0.5 + 0.5 valid_all) x (1 - halluc)
    "correct_inconsistent": 0.10,  # right NL answer the symbols did NOT derive
    "valid_all": 0.35,       # every step verifies + chain complete  (x (0.5+0.5 correct))
    "valid_frac": 0.20,      # fraction of verified steps (dense shaping, same scaling)
    "compact": 0.30,         # density / length / short NL tail
    "halluc": 0.80,          # penalty: non-premise edge, ungrounded number, unknown entity
    "trunc": 0.25,           # penalty: ran out of budget without an answer
    "bypass_correct": 0.20,  # NL-bypass branch: small credit for a correct answer ...
    "bypass_base": -0.20,    # ... on top of a negative base  -> bypass in [-0.45, 0.0]
}
CONSTS = {Fraction(0), Fraction(1), Fraction(2), Fraction(100)}  # implicit constants allowed
MIN_META = 3            # fewer meta-tokens than this = no symbolic block
MIN_DENSITY = 0.35      # below this the "symbols" are decoration on English prose
RFT_MIN_COMPACT = 0.6

# --------------------------------------------------------------------------
# Tokenisation helpers
# --------------------------------------------------------------------------
_TOK_RE = re.compile(r"<\|s_[a-z]+\|>|-?\d+/\d+|-?\d+(?:\.\d+)?|[A-Za-z_][A-Za-z0-9_]*|\S")
_NUM_RE = re.compile(r"-?\d+/\d+|-?\d+(?:\.\d+)?")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ANSWER_RE = re.compile(r"answer\s*(?:is)?\s*[:\uff1a]\s*([^\n]*)", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")


def tokenize(text: str) -> list[str]:
    return _TOK_RE.findall(text or "")


def mn(tok) -> str | None:
    """meta-token name ('<|s_add|>' -> 'add') or None."""
    return tok[4:-2] if tok in META_SET else None


def is_num(tok) -> bool:
    return tok is not None and bool(_NUM_RE.fullmatch(tok))


def is_ident(tok) -> bool:
    return tok is not None and bool(_IDENT_RE.fullmatch(tok))


def parse_num(tok: str) -> Fraction:
    if "/" in tok:
        a, b = tok.split("/")
        if int(b) == 0:
            raise EvalErr("zero denominator")
        return Fraction(int(a), int(b))
    return Fraction(tok)


def est_tokens(text: str) -> int:
    """Tokenizer-free length estimate shared by reward + generator (meta-token = 1)."""
    n = 0
    for t in tokenize(text):
        if t in META_SET:
            n += 1
        elif is_num(t):
            n += max(1, math.ceil(len(t) / 3))
        elif is_ident(t):
            n += max(1, math.ceil(len(t) / 4))
        else:
            n += 1
    return n


class EvalErr(Exception):
    pass


def match_close(toks, i):
    depth = 0
    for j in range(i, len(toks)):
        k = mn(toks[j])
        if k == "open":
            depth += 1
        elif k == "close":
            depth -= 1
            if depth == 0:
                return j
    raise EvalErr("unbalanced <|s_open|>")


def split_depth0(toks, sep_name):
    groups, cur, depth = [], [], 0
    for t in toks:
        k = mn(t)
        if k == "open":
            depth += 1
        elif k == "close":
            depth -= 1
        if k == sep_name and depth == 0:
            groups.append(cur)
            cur = []
        else:
            cur.append(t)
    groups.append(cur)
    return groups


def depth0_index(toks, names):
    depth = 0
    for i, t in enumerate(toks):
        k = mn(t)
        if k == "open":
            depth += 1
        elif k == "close":
            depth -= 1
        elif depth == 0 and k in names:
            return i
    return -1


# --------------------------------------------------------------------------
# Exact evaluator for meta-token expressions (numbers = Fraction, sets = frozenset)
# --------------------------------------------------------------------------
ADD_OPS = {"add", "sub", "union", "diff", "symdiff"}
MUL_OPS = {"mul", "div", "mod", "inter"}
FUNCS = {"min", "max", "gcd", "lcm", "sum", "prod"}
UNARY = {"neg", "abs", "sqrt", "card"}


def _num(v):
    if isinstance(v, bool) or not isinstance(v, Fraction):
        raise EvalErr(f"expected number, got {type(v).__name__}")
    return v


def _set(v):
    if not isinstance(v, frozenset):
        raise EvalErr(f"expected set, got {type(v).__name__}")
    return v


def _int(v):
    v = _num(v)
    if v.denominator != 1:
        raise EvalErr("expected integer")
    return int(v)


def binop(op, a, b):
    if op == "add":
        return _num(a) + _num(b)
    if op == "sub":
        return _num(a) - _num(b)
    if op == "mul":
        return _num(a) * _num(b)
    if op == "div":
        if _num(b) == 0:
            raise EvalErr("division by zero")
        return _num(a) / b
    if op == "mod":
        bi = _int(b)
        if bi == 0:
            raise EvalErr("mod by zero")
        return Fraction(_int(a) % bi)
    if op == "pow":
        e = _int(b)
        if abs(e) > 64 or abs(_num(a)) > 10 ** 12:
            raise EvalErr("pow too large")
        if a == 0 and e < 0:
            raise EvalErr("zero to negative power")
        return _num(a) ** e
    if op == "union":
        return _set(a) | _set(b)
    if op == "inter":
        return _set(a) & _set(b)
    if op == "diff":
        return _set(a) - _set(b)
    if op == "symdiff":
        return _set(a) ^ _set(b)
    raise EvalErr(f"unknown op {op}")


def unop(op, v):
    if op == "neg":
        return -_num(v)
    if op == "abs":
        return abs(_num(v))
    if op == "card":
        return Fraction(len(_set(v)))
    if op == "sqrt":
        v = _num(v)
        if v < 0:
            raise EvalErr("sqrt of negative")
        n, d = math.isqrt(v.numerator), math.isqrt(v.denominator)
        if n * n != v.numerator or d * d != v.denominator:
            raise EvalErr("non-exact sqrt")
        return Fraction(n, d)
    raise EvalErr(f"unknown unary {op}")


def func(op, args):
    if len(args) == 1 and isinstance(args[0], frozenset):
        args = list(args[0])
    if not args:
        raise EvalErr("empty argument list")
    if op == "min":
        return min(_num(a) for a in args)
    if op == "max":
        return max(_num(a) for a in args)
    if op == "sum":
        return sum((_num(a) for a in args), Fraction(0))
    if op == "prod":
        out = Fraction(1)
        for a in args:
            out *= _num(a)
        return out
    if op == "gcd":
        return Fraction(math.gcd(*[_int(a) for a in args]))
    if op == "lcm":
        return Fraction(math.lcm(*[_int(a) for a in args]))
    raise EvalErr(f"unknown func {op}")


class Parser:
    """Recursive-descent parser. Precedence (low->high): postfix card, add/sub/
    union/diff/symdiff, mul/div/mod/inter, pow, unary/func, primary."""

    def __init__(self, toks, engine, ground: bool, ungrounded: list):
        self.t = [x for x in toks if x.strip()]
        self.i = 0
        self.e = engine
        self.ground = ground
        self.ungrounded = ungrounded

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def nxt(self):
        tok = self.peek()
        self.i += 1
        return tok

    def parse(self):
        if not self.t:
            raise EvalErr("empty expression")
        v = self.expr()
        if self.i != len(self.t):
            raise EvalErr(f"trailing tokens {self.t[self.i:self.i + 3]}")
        return v

    def expr(self):
        v = self.term()
        while mn(self.peek()) in ADD_OPS:
            op = mn(self.nxt())
            v = binop(op, v, self.term())
        while mn(self.peek()) == "card":
            self.nxt()
            v = unop("card", v)
        return v

    def term(self):
        v = self.power()
        while mn(self.peek()) in MUL_OPS:
            op = mn(self.nxt())
            v = binop(op, v, self.power())
        return v

    def power(self):
        v = self.unary()
        if mn(self.peek()) == "pow":
            self.nxt()
            v = binop("pow", v, self.unary())
        return v

    def unary(self):
        k = mn(self.peek())
        if k in ("neg", "sub"):
            self.nxt()
            return unop("neg", self.unary())
        if k in UNARY:
            self.nxt()
            return unop(k, self.unary())
        if k in FUNCS:
            self.nxt()
            return func(k, self.arglist())
        return self.primary()

    def arglist(self):
        if mn(self.peek()) != "open":
            raise EvalErr("function needs <|s_open|>")
        j = match_close(self.t, self.i)
        inner = self.t[self.i + 1:j]
        self.i = j + 1
        return [Parser(g, self.e, self.ground, self.ungrounded).parse()
                for g in split_depth0(inner, "sep")]

    def primary(self):
        tok = self.nxt()
        if tok is None:
            raise EvalErr("unexpected end")
        k = mn(tok)
        if k == "set" and mn(self.peek()) == "open":
            return self.set_literal(force=True)
        if k == "empty":
            return frozenset()
        if k == "true":
            return True
        if k == "false":
            return False
        if k == "open":
            self.i -= 1
            return self.set_literal(force=False)
        if is_num(tok):
            v = parse_num(tok)
            if self.ground and v not in self.e.ground:
                self.ungrounded.append(tok)
            return v
        if is_ident(tok):
            v = self.e.lookup(tok)
            if v is None:
                raise EvalErr(f"unbound name {tok}")
            return v
        raise EvalErr(f"unexpected token {tok}")

    def set_literal(self, force):
        j = match_close(self.t, self.i)
        inner = self.t[self.i + 1:j]
        groups = split_depth0(inner, "sep")
        single_unbound = (len(inner) == 1 and is_ident(inner[0])
                          and self.e.lookup(inner[0]) is None)
        if force or not inner or len(groups) > 1 or single_unbound:
            self.i = j + 1
            elems = []
            for g in groups:
                g = [x for x in g if x.strip()]
                if not g:
                    continue
                if len(g) == 1 and is_ident(g[0]):
                    elems.append(g[0].lower())
                elif len(g) == 1 and is_num(g[0]):
                    elems.append(parse_num(g[0]))
                else:
                    elems.append(Parser(g, self.e, False, self.ungrounded).parse())
            return frozenset(elems)
        v = Parser(inner, self.e, self.ground, self.ungrounded).parse()
        self.i = j + 1
        return v


def values_equal(a, b, btoks=None):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or a == b and type(a) is type(b)
    if isinstance(a, Fraction) and isinstance(b, Fraction):
        if a == b:
            return True
        lit = [x for x in (btoks or []) if x.strip()]
        if len(lit) == 1 and re.fullmatch(r"-?\d+\.\d{1,4}", lit[0]):
            d = len(lit[0].split(".")[1])
            return round(float(a), d) == float(b)
        return False
    return a == b


LEAD = {"step", "given", "let", "define", "show", "check", "find", "because", "var",
        "goal", "assume", "case", "split", "qed"}
SKIP_CLAUSE = {"chain", "end", "edge", "impl", "query"}
COMPARE = {"lt": lambda a, b: a < b, "gt": lambda a, b: a > b,
           "leq": lambda a, b: a <= b, "geq": lambda a, b: a >= b,
           "neq": lambda a, b: a != b}


class Engine:
    """Executes ``name <|s_assign|> expr <|s_eq|> value`` statements, verifying
    each by exact recomputation and grounding every premise literal."""

    def __init__(self, ground_numbers=(), given_sets=None, universe=None):
        self.env: dict = {}
        self.ground = set(ground_numbers) | CONSTS
        self.given_sets = given_sets          # list[frozenset] or None
        self.universe = universe              # set[str] or None
        self.computed: list = []              # values produced by verified steps
        self.steps_total = 0
        self.steps_valid = 0
        self.hallucinated = False
        self.notes: list = []

    def lookup(self, name):
        return self.env.get(name.lower())

    def bind(self, name, value):
        self.env[name.lower()] = value
        if isinstance(value, Fraction):
            self.ground.add(value)

    def step(self, ok, note=None):
        self.steps_total += 1
        self.steps_valid += int(bool(ok))
        if not ok and note:
            self.notes.append(note)

    def eval(self, toks, ground):
        ung: list = []
        v = Parser(toks, self, ground, ung).parse()
        if ung:
            self.hallucinated = True
            raise EvalErr(f"ungrounded literal(s) {ung}")
        return v

    def _check_universe(self, v):
        if self.universe is not None and isinstance(v, frozenset):
            bad = [x for x in v if isinstance(x, str) and x not in self.universe]
            if bad:
                self.hallucinated = True
                self.notes.append(f"unknown element(s) {bad}")
                return False
        return True

    @staticmethod
    def _is_literal(toks):
        toks = [x for x in toks if x.strip()]
        if len(toks) == 1 and (is_num(toks[0]) or mn(toks[0]) == "empty"):
            return True
        if toks and mn(toks[0]) == "set":
            toks = toks[1:]
        if toks and mn(toks[0]) == "open":
            try:
                return match_close(toks, 0) == len(toks) - 1 and \
                    depth0_index(toks[1:-1], {"open"}) == -1 and \
                    all(is_ident(x) or is_num(x) or mn(x) == "sep" for x in toks[1:-1])
            except EvalErr:
                return False
        return False

    def run_clause(self, toks):
        toks = [x for x in toks if x.strip()]
        while toks and mn(toks[0]) in LEAD:
            toks = toks[1:]
        if not toks or any(mn(x) in SKIP_CLAUSE for x in toks):
            return
        ai = depth0_index(toks, {"assign"})
        if ai >= 0:
            names = [x for x in toks[:ai] if is_ident(x)]
            if not names:
                self.step(False, "assignment without a name")
                return
            self._run_rhs(names[-1], toks[ai + 1:])
            return
        if depth0_index(toks, {"eq"}) >= 0:
            parts = split_depth0(toks, "eq")
            p0 = [x for x in parts[0] if x.strip()]
            if len(p0) == 1 and is_ident(p0[0]) and self.lookup(p0[0]) is None:
                self._run_rhs(p0[0], [t for p in parts[1:] for t in (p + [T("eq")])][:-1])
                return
            self._run_parts(None, parts)
            return
        ci = depth0_index(toks, set(COMPARE) | {"in", "notin"})
        if ci >= 0:
            op = mn(toks[ci])
            try:
                lhs_t, rhs_t = toks[:ci], toks[ci + 1:]
                if op in ("in", "notin"):
                    lhs_t = [x for x in lhs_t if x.strip()]
                    lhs = (lhs_t[0].lower() if len(lhs_t) == 1 and is_ident(lhs_t[0])
                           and self.lookup(lhs_t[0]) is None else self.eval(lhs_t, True))
                    rhs = _set(self.eval(rhs_t, True))
                    ok = (lhs in rhs) if op == "in" else (lhs not in rhs)
                else:
                    ok = COMPARE[op](_num(self.eval(lhs_t, True)), _num(self.eval(rhs_t, True)))
                self.step(ok, f"false comparison {op}")
            except EvalErr as ex:
                self.step(False, f"comparison error: {ex}")

    def _run_rhs(self, name, rhs):
        parts = split_depth0(rhs, "eq")
        if len(parts) == 1:
            try:
                v = self.eval(parts[0], ground=True)
            except EvalErr as ex:
                self.step(False, f"{name}: {ex}")
                return
            if self._is_literal(parts[0]):
                ok = self._check_universe(v)
                if isinstance(v, frozenset) and self.given_sets is not None:
                    if v not in self.given_sets:
                        ok = False
                        self.notes.append(f"{name}: set does not match any given set")
                self.step(ok, None)
            else:
                self.computed.append(v)
                self.step(True)
            self.bind(name, v)
            return
        self._run_parts(name, parts)

    def _run_parts(self, name, parts):
        try:
            first = self.eval(parts[0], ground=True)
        except EvalErr as ex:
            self.step(False, f"{name or 'check'}: {ex}")
            # error-carried-forward: bind the model's stated value so later steps
            # are judged relative to its own claims
            if name is not None:
                try:
                    self.bind(name, Parser(parts[-1], self, False, []).parse())
                except EvalErr:
                    pass
            return
        ok, stated = True, first
        for p in parts[1:]:
            try:
                v = Parser(p, self, False, []).parse()
            except EvalErr:
                ok = False
                break
            stated = v
            if not values_equal(first, v, p):
                ok = False
        if not self._check_universe(stated) or not self._check_universe(first):
            ok = False
        self.step(ok, f"{name or 'check'}: stated value does not recompute")
        if ok:
            self.computed.append(first)
        if name is not None:
            self.bind(name, first if ok else stated)


# --------------------------------------------------------------------------
# Completion splitting / answer extraction
# --------------------------------------------------------------------------
def split_completion(text: str):
    """-> (reasoning, answer_section). Symbolic block = think channel (Qwen3.5)
    or everything up to the last <|s_qed|> / <|s_ans|> line."""
    text = text or ""
    if "</think>" in text:
        r, a = text.split("</think>", 1)
        return r.replace("<think>", ""), a
    text = text.replace("<think>", "")
    i = text.rfind(T("qed"))
    if i >= 0:
        j = i + len(T("qed"))
        return text[:j], text[j:]
    i = text.rfind(T("ans"))
    if i >= 0:
        nl = text.find("\n", i)
        j = len(text) if nl < 0 else nl
        r, a = text[:j], text[j:]
    else:
        r, a = text, ""
    ms = list(_ANSWER_RE.finditer(r))
    if ms:  # an NL 'Answer:' inside the reasoning region belongs to the answer
        a = r[ms[-1].start():] + a
        r = r[:ms[-1].start()]
    return r, a


def extract_nl_answer(text: str):
    ms = list(_ANSWER_RE.finditer(text or ""))
    if ms:
        return ms[-1].group(1).strip()
    bs = _BOXED_RE.findall(text or "")
    return bs[-1].strip() if bs else None


def reasoning_lines(reasoning: str):
    """Token lists per line, with the answer clause removed; plus answer tokens."""
    lines, ans = [], None
    for raw in (reasoning or "").split("\n"):
        toks = tokenize(raw)
        if not toks:
            continue
        names = [mn(t) for t in toks]
        if "ans" in names:
            k = len(names) - 1 - names[::-1].index("ans")
            tail = toks[k + 1:]
            for stop, tk in enumerate(tail):
                if mn(tk) in ("qed", "therefore") or tk == "\n":
                    tail = tail[:stop]
                    break
            ans = tail
            toks = toks[:names.index("ans")]
        toks = [T("sep") if mn(t) == "therefore" else t for t in toks]
        while toks and mn(toks[-1]) == "sep":
            toks = toks[:-1]
        if toks:
            lines.append(toks)
    return lines, ans


def find_runs(lines, op_names):
    """Maximal runs ``ident op ident op ident`` within a line -> list[list[str]]."""
    runs = []
    for toks in lines:
        toks = [t for t in toks if mn(t) != "node" and t.strip()]
        i = 0
        while i < len(toks):
            if is_ident(toks[i]) and i + 2 < len(toks) and mn(toks[i + 1]) in op_names \
                    and is_ident(toks[i + 2]):
                run, op = [toks[i]], mn(toks[i + 1])
                j = i + 1
                while j + 1 < len(toks) and mn(toks[j]) == op and is_ident(toks[j + 1]):
                    run.append(toks[j + 1])
                    j += 2
                runs.append((op, [r.lower() for r in run]))
                i = j
            else:
                i += 1
    return runs


# --------------------------------------------------------------------------
# Answer normalisation
# --------------------------------------------------------------------------
def _first_number(s):
    s = (s or "").replace(",", "").replace("$", "")
    m = re.search(r"-?\d+/\d+|-?\d+(?:\.\d+)?", s)
    return parse_num(m.group(0)) if m else None


def norm_answer(raw, atype, entities):
    """NL / gold answer string -> comparable value (None if unparseable/ambiguous)."""
    if raw is None:
        return None
    if isinstance(raw, (Fraction, frozenset, bool)):
        return raw
    s = str(raw).strip().strip("().").strip()
    ents = {e.lower() for e in entities}
    if atype == "number":
        try:
            return _first_number(s)
        except (EvalErr, ValueError, ZeroDivisionError):
            return None
    if atype == "yesno":
        w = re.findall(r"[A-Za-z]+", s.lower())
        for x in w:
            if x in ("yes", "true"):
                return True
            if x in ("no", "false"):
                return False
        return None
    found = []
    for x in _IDENT_RE.findall(s):
        if x.lower() in ents and x.lower() not in found:
            found.append(x.lower())
    if atype == "set":
        if not found and re.search(r"empty|none|nobody|no one|\u2205", s.lower()):
            return frozenset()
        return frozenset(found) if found else None
    return found[0] if len(found) == 1 else None     # term / name: exactly one


def sym_answer_value(ans_toks, engine, atype, entities):
    if not ans_toks:
        return None
    toks = [t for t in ans_toks if t.strip()]
    if len(toks) == 1 and mn(toks[0]) in ("true", "false"):
        return mn(toks[0]) == "true"
    if atype in ("term", "name", "yesno") and len(toks) == 1 and is_ident(toks[0]):
        return norm_answer(toks[0], atype, entities) if atype == "yesno" else toks[0].lower()
    try:
        return Parser(toks, engine, False, []).parse()
    except EvalErr:
        return norm_answer(" ".join(toks), atype, entities)


# --------------------------------------------------------------------------
# Family verifiers
# --------------------------------------------------------------------------
@dataclass
class FamilyCheck:
    steps_total: int = 0
    steps_valid: int = 0
    hallucinated: bool = False
    complete: bool = False
    derived: Any = None
    sym: Any = None
    notes: list = field(default_factory=list)


def _ground_numbers(task):
    nums = task.get("gold_meta", {}).get("numbers")
    if nums is None:
        nums = _NUM_RE.findall(task.get("prompt", ""))
    out = set()
    for n in nums:
        try:
            out.add(parse_num(str(n)))
        except (EvalErr, ValueError, ZeroDivisionError):
            pass
    return out


def check_engine_family(lines, ans_toks, task):
    gm = task.get("gold_meta", {})
    given_sets = None
    universe = None
    if task["family"] == "set":
        given_sets = [frozenset(x.lower() for x in v) for v in gm["given_sets"].values()]
        universe = {x.lower() for x in gm["universe"]}
    eng = Engine(_ground_numbers(task), given_sets, universe)
    for toks in lines:
        for clause in split_depth0(toks, "sep"):
            eng.run_clause(clause)
    fc = FamilyCheck(eng.steps_total, eng.steps_valid, eng.hallucinated,
                     notes=list(eng.notes))
    fc.sym = sym_answer_value(ans_toks, eng, task["answer_type"], task.get("entities", []))
    if isinstance(fc.sym, frozenset) and universe is not None:
        if any(isinstance(x, str) and x not in universe for x in fc.sym):
            fc.hallucinated = True
    if fc.sym is not None and any(values_equal(c, fc.sym) for c in eng.computed):
        fc.derived = fc.sym                      # the answer was produced by a checked step
    elif eng.computed:
        fc.derived = eng.computed[-1]
    fc.complete = fc.derived is not None and fc.sym is not None and \
        values_equal(fc.derived, fc.sym) and eng.steps_total >= gm.get("min_steps", 1)
    return fc, eng


def check_graph(lines, ans_toks, task):
    gm = task["gold_meta"]
    edges = {(a.lower(), b.lower()): Fraction(w) for a, b, w in gm["edges"]}
    nodes = {n.lower() for n in gm["nodes"]}
    src, dst = gm["source"].lower(), gm["target"].lower()
    fc, eng = check_engine_family(lines, ans_toks, task)
    path_costs = []
    for _, run in find_runs(lines, {"edge"}):
        ok_run = True
        for u, v in zip(run, run[1:]):
            fc.steps_total += 1
            if (u, v) in edges:
                fc.steps_valid += 1
            else:
                ok_run = False
                fc.notes.append(f"non-existent edge {u}->{v}")
                fc.hallucinated = True
        if any(x not in nodes for x in run):
            fc.hallucinated = True
        if ok_run and run[0] == src and run[-1] == dst:
            path_costs.append(sum(edges[(u, v)] for u, v in zip(run, run[1:])))
    fc.derived = min(path_costs) if path_costs else None
    fc.complete = bool(path_costs) and fc.sym is not None and values_equal(fc.derived, fc.sym)
    return fc


def check_logic(lines, ans_toks, task):
    gm = task["gold_meta"]
    facts = [(a, b) for a, b in gm["facts"]]
    fset = set(facts)
    terms = {x for f in facts for x in f} | {o for o in gm.get("options", [])}
    start = gm["start"]
    fc = FamilyCheck()
    stated = []
    for _, run in find_runs(lines, {"impl"}):
        for u, v in zip(run, run[1:]):
            fc.steps_total += 1
            if u not in terms or v not in terms:
                fc.hallucinated = True
                fc.notes.append(f"unknown term in {u}->{v}")
            elif (u, v) in fset:
                fc.steps_valid += 1
                stated.append((u, v))
                continue
            elif entails(facts, (u, v)):
                fc.notes.append(f"skipped hops {u}->{v} (entailed, not a premise)")
                continue
            else:
                fc.hallucinated = True
                fc.notes.append(f"hallucinated premise {u}->{v}")
    eng = Engine()
    fc.sym = sym_answer_value(ans_toks, eng, task["answer_type"], task.get("entities", []))

    def stated_path(target):
        if target == start:
            return []
        return gold_forward_chain(stated, start, target)

    kind = task["kind"]
    if kind == "which":
        endpoint = fc.sym if isinstance(fc.sym, str) else None
        if endpoint is None:
            runs = find_runs(lines, {"impl"})
            endpoint = runs[-1][1][-1] if runs else None
        path = stated_path(endpoint) if endpoint else None
        if path:
            ok, why = verify_symbolic_chain(facts, path, start, endpoint)
            fc.derived = endpoint if ok else None
            if not ok:
                fc.notes.append(why)
            fc.complete = ok and endpoint in gm["options"]
        return fc
    # yes/no
    target = gm["query"]
    path = stated_path(target)
    closure_stmt = None
    for toks in lines:
        ci = depth0_index(toks, {"notin", "in"})
        if ci > 0 and is_ident([x for x in toks[:ci] if x.strip()][-1]):
            try:
                closure_stmt = (mn(toks[ci]), [x for x in toks[:ci] if x.strip()][-1].lower(),
                                _set(Parser(toks[ci + 1:], eng, False, []).parse()))
            except EvalErr:
                fc.steps_total += 1
                fc.notes.append("unparseable closure statement")
    if path:
        ok, why = verify_symbolic_chain(facts, path, start, target)
        fc.derived = True if ok else None
        fc.complete = ok
        if not ok:
            fc.notes.append(why)
    elif closure_stmt is not None:
        _, elem, listed = closure_stmt
        listed = {x for x in listed if isinstance(x, str)}
        reach = {start}
        frontier = [start]
        while frontier:
            u = frontier.pop()
            for a, b in stated:
                if a == u and b not in reach:
                    reach.add(b)
                    frontier.append(b)
        true_closure = {start} | {b for b in terms if entails(facts, (start, b))} \
            if len(terms) <= 12 else _bfs_closure(facts, start)
        for x in listed:
            fc.steps_total += 1
            if x not in terms:
                fc.hallucinated = True
            elif x in reach:
                fc.steps_valid += 1
            else:
                fc.notes.append(f"closure member {x} not derived by stated edges")
        missing = true_closure - listed
        if missing:
            fc.steps_total += len(missing)
            fc.notes.append(f"closure incomplete, missing {sorted(missing)}")
        if elem == target:
            fc.derived = elem in listed
            # Z3 confirms the negative: facts & exists x (start(x) & ~target(x)) is SAT
            fc.complete = not missing and listed <= reach and \
                (elem in listed or not entails(facts, (start, target)))
    return fc


def _bfs_closure(facts, start):
    adj: dict = {}
    for a, b in facts:
        adj.setdefault(a, []).append(b)
    seen, st = {start}, [start]
    while st:
        u = st.pop()
        for v in adj.get(u, []):
            if v not in seen:
                seen.add(v)
                st.append(v)
    return seen


def check_ordering(lines, ans_toks, task):
    gm = task["gold_meta"]
    people = [p.lower() for p in gm["people"]]
    clues = [(a.lower(), b.lower()) for a, b in gm["clues"]]   # (ahead, behind)
    pos = {p: z3.Int(f"pos_{p}") for p in people}
    s = z3.Solver()
    s.add(z3.Distinct(*pos.values()))
    for p in people:
        s.add(pos[p] >= 1, pos[p] <= len(people))
    for a, b in clues:
        s.add(pos[a] < pos[b])
    fc = FamilyCheck()
    chains = []
    for op, run in find_runs(lines, {"gt", "lt"}):
        chains.append(run if op == "gt" else run[::-1])
    main = max(chains, key=len) if chains else []
    for a, b in zip(main, main[1:]):
        fc.steps_total += 1
        if a not in pos or b not in pos:
            fc.hallucinated = True
            fc.notes.append(f"unknown person in {a}>{b}")
            continue
        s.push()
        s.add(pos[a] >= pos[b])                 # negation of "a ahead of b"
        ok = s.check() == z3.unsat
        s.pop()
        fc.steps_valid += int(ok)
        if not ok:
            fc.notes.append(f"{a} ahead of {b} is not entailed by the clues")
    fc.sym = sym_answer_value(ans_toks, Engine(), "name", people)
    complete = sorted(main) == sorted(people)
    if complete:
        q = gm["question"]
        if q["type"] == "position":
            fc.derived = main[q["k"] - 1]
        elif q["type"] == "behind":
            i = main.index(q["ref"].lower())
            fc.derived = main[i + 1] if i + 1 < len(main) else None
        elif q["type"] == "ahead":
            i = main.index(q["ref"].lower())
            fc.derived = main[i - 1] if i > 0 else None
    else:
        fc.notes.append("order chain does not cover all people")
    fc.complete = complete and fc.steps_valid == fc.steps_total
    return fc


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
@dataclass
class RewardResult:
    reward: float
    correct: bool
    consistent: bool
    valid_all: bool
    valid_frac: float
    hallucinated: bool
    nl_bypass: bool
    truncated: bool
    compact: float
    density: float
    est_tokens: int
    steps_total: int
    steps_valid: int
    nl_answer: Any = None
    sym_answer: Any = None
    derived: Any = None
    notes: list = field(default_factory=list)

    def as_dict(self):
        d = asdict(self)
        for k in ("nl_answer", "sym_answer", "derived"):
            v = d[k]
            d[k] = sorted(map(str, v)) if isinstance(v, frozenset) else (
                str(v) if v is not None else None)
        return d


def _clip01(x):
    return max(0.0, min(1.0, x))


def _defined_names(reasoning_toks):
    out = set()
    for i, t in enumerate(reasoning_toks):
        if mn(t) == "assign":
            for j in range(i - 1, -1, -1):
                if is_ident(reasoning_toks[j]):
                    out.add(reasoning_toks[j].lower())
                    break
                if reasoning_toks[j] not in META_SET:
                    break
    return out


def score(completion: str, task: dict, truncated: bool | None = None) -> RewardResult:
    W = WEIGHTS
    atype = task["answer_type"]
    entities = task.get("entities", [])
    reasoning, answer_sec = split_completion(completion)
    rtoks = tokenize(reasoning)
    lines, ans_toks = reasoning_lines(reasoning)

    # --- density / compactness ------------------------------------------
    allowed = {e.lower() for e in entities} | _defined_names(rtoks)
    n_meta = n_prose = 0
    for t in rtoks:
        if t in META_SET:
            n_meta += 1
        elif is_ident(t) and len(t) > 1 and t.lower() not in allowed:
            n_prose += 1
    density = n_meta / max(1, n_meta + n_prose)
    est = est_tokens(reasoning)
    ref = task.get("ref_sym_est") or 0
    ratio = est / ref if ref else 1.0
    length_score = 1.0 if ratio <= 1.5 else _clip01(1 - (ratio - 1.5) / 2.5)
    tail_words = len(re.findall(r"[A-Za-z]+", answer_sec))
    tail_score = 1.0 if tail_words <= 40 else _clip01(1 - (tail_words - 40) / 80)
    compact = 0.5 * _clip01((density - 0.5) / 0.4) + 0.3 * length_score + 0.2 * tail_score

    # --- answers -----------------------------------------------------------
    nl_raw = extract_nl_answer(answer_sec) or extract_nl_answer(completion)
    nl = norm_answer(nl_raw, atype, entities)
    gold = norm_answer(task["gold"], atype, entities)
    correct = nl is not None and gold is not None and values_equal(gold, nl)

    # --- symbolic verification ------------------------------------------
    fam = task["family"]
    if fam in ("arith", "set"):
        fc, _ = check_engine_family(lines, ans_toks, task)
    elif fam == "graph":
        fc = check_graph(lines, ans_toks, task)
    elif fam == "logic":
        fc = check_logic(lines, ans_toks, task)
    elif fam == "ordering":
        fc = check_ordering(lines, ans_toks, task)
    else:
        raise ValueError(f"unknown family {fam}")

    has_ans = ans_toks is not None
    fmt = has_ans and n_meta >= MIN_META and fc.steps_total >= 1 and density >= MIN_DENSITY
    if truncated is None:
        truncated = nl_raw is None and not has_ans
    valid_frac = fc.steps_valid / fc.steps_total if fc.steps_total else 0.0
    valid_all = bool(fmt and fc.steps_total and fc.steps_valid == fc.steps_total
                     and fc.complete and not fc.hallucinated)
    consistent = bool(fmt and nl is not None and fc.sym is not None and values_equal(fc.sym, nl)
                      and fc.derived is not None and values_equal(fc.derived, fc.sym))
    halluc = bool(fc.hallucinated)

    if not fmt:
        r = W["bypass_base"] + W["bypass_correct"] * correct - W["trunc"] * truncated
    else:
        scale = 0.5 + 0.5 * correct
        r = (W["fmt"]
             + W["correct"] * correct * consistent * (0.5 + 0.5 * valid_all) * (1 - halluc)
             + W["correct_inconsistent"] * correct * (not consistent) * (1 - halluc)
             + scale * (W["valid_all"] * valid_all + W["valid_frac"] * valid_frac)
             + W["compact"] * compact
             - W["halluc"] * halluc
             - W["trunc"] * truncated)
    return RewardResult(
        reward=round(float(r), 4), correct=bool(correct), consistent=consistent,
        valid_all=valid_all, valid_frac=round(valid_frac, 3), hallucinated=halluc,
        nl_bypass=not fmt, truncated=bool(truncated), compact=round(compact, 3),
        density=round(density, 3), est_tokens=est, steps_total=fc.steps_total,
        steps_valid=fc.steps_valid, nl_answer=nl, sym_answer=fc.sym, derived=fc.derived,
        notes=fc.notes[:8])


def accept_for_rft(res: RewardResult) -> bool:
    """STaR/RFT filter: keep only correct, symbol-derived, fully verified, compact."""
    return (res.correct and res.consistent and res.valid_all and not res.hallucinated
            and not res.nl_bypass and not res.truncated and res.compact >= RFT_MIN_COMPACT)


def trl_reward(prompts, completions, task_json=None, **kwargs):
    """TRL GRPOTrainer reward_funcs hook. Dataset must carry a ``task_json`` column.
    IMPORTANT: completions must be decoded with skip_special_tokens=False, otherwise
    the meta-tokens (added as special tokens) are stripped before scoring."""
    out = []
    for c, tj in zip(completions, task_json):
        text = c if isinstance(c, str) else "".join(m.get("content", "") for m in c)
        task = json.loads(tj) if isinstance(tj, str) else tj
        try:
            out.append(score(text, task).reward)
        except Exception:  # never crash the trainer on a pathological sample
            out.append(WEIGHTS["bypass_base"] - WEIGHTS["trunc"])
    return out


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------
def _selftest():
    t = T
    results = []

    def run(name, comp, task, expect):
        r = score(comp, task)
        results.append((name, r))
        ok = expect(r)
        flag = "PASS" if ok else "FAIL"
        print(f"[{flag}] {name:42s} R={r.reward:+.3f} corr={int(r.correct)} cons={int(r.consistent)} "
              f"valid={int(r.valid_all)}({r.steps_valid}/{r.steps_total}) hal={int(r.hallucinated)} "
              f"byp={int(r.nl_bypass)} cmp={r.compact:.2f} rft={int(accept_for_rft(r))}"
              + (f"  notes={r.notes[:2]}" if r.notes and not ok else ""))
        assert ok, (name, r.as_dict())
        return r

    # ---- logic / which ---------------------------------------------------
    facts = [["vamo1", "keri2"], ["keri2", "dosu3"], ["dosu3", "lipa4"], ["lipa4", "tero5"],
             ["keri2", "bano6"], ["zuki7", "dosu3"], ["mola8", "nexi9"]]
    logic = {"family": "logic", "kind": "which", "answer_type": "term", "gold": "tero5",
             "entities": sorted({x for f in facts for x in f}),
             "gold_meta": {"facts": facts, "start": "vamo1",
                           "options": ["tero5", "zuki7", "nexi9", "mola8"]},
             "ref_sym_est": 30}
    good = (f"{t('chain')} vamo1 {t('impl')} keri2 {t('impl')} dosu3 {t('impl')} lipa4 "
            f"{t('impl')} tero5 {t('end')}\n{t('therefore')} {t('ans')} tero5 {t('qed')}\n"
            "Every vamo1 is ultimately a tero5. Answer: tero5")
    g = run("logic good chain", good, logic, lambda r: r.reward >= 1.9 and accept_for_rft(r))
    think = "<think>\n" + good.split("\nEvery")[0] + "\n</think>\n\nEvery vamo1 is a tero5. Answer: tero5"
    run("logic good chain (Qwen3.5 think channel)", think, logic,
        lambda r: abs(r.reward - g.reward) < 0.05 and accept_for_rft(r))
    halluc = (f"{t('chain')} vamo1 {t('impl')} lipa4 {t('impl')} tero5 {t('end')}\n"
              f"{t('therefore')} {t('ans')} tero5 {t('qed')}\nAnswer: tero5")
    halluc2 = (f"{t('chain')} vamo1 {t('impl')} zuki7 {t('impl')} dosu3 {t('impl')} lipa4 "
               f"{t('impl')} tero5 {t('end')}\n{t('therefore')} {t('ans')} tero5 {t('qed')}\nAnswer: tero5")
    bypass = ("Every vamo1 is a keri2, and every keri2 is a dosu3, so every vamo1 is a dosu3. "
              "Since every dosu3 is a lipa4 and every lipa4 is a tero5, it follows that every "
              "vamo1 is a tero5. Checking the options, tero5 is the right one. Answer: tero5")
    decor = (f"{t('chain')} Every vamo1 is a keri2 and then every keri2 is a dosu3 which means "
             f"that each one is also a lipa4 and finally a tero5 {t('end')} {t('ans')} tero5\nAnswer: tero5")
    wrong = (f"{t('chain')} vamo1 {t('impl')} keri2 {t('impl')} bano6 {t('end')}\n"
             f"{t('therefore')} {t('ans')} bano6 {t('qed')}\nAnswer: bano6")
    inconsistent = (f"{t('chain')} vamo1 {t('impl')} keri2 {t('impl')} bano6 {t('end')}\n"
                    f"{t('therefore')} {t('ans')} bano6 {t('qed')}\nAnswer: tero5")
    rb = run("logic NL bypass (correct answer)", bypass, logic,
             lambda r: r.nl_bypass and -0.25 < r.reward <= 0.0)
    run("logic symbols-as-decoration", decor, logic, lambda r: r.nl_bypass and r.reward <= 0.0)
    rh = run("logic hallucinated shortcut chain", halluc2, logic,
             lambda r: r.hallucinated and r.reward < rb.reward and not accept_for_rft(r))
    run("logic skipped-hop chain (entailed, not premise)", halluc, logic,
        lambda r: not r.valid_all and not r.hallucinated and r.reward < g.reward - 0.5)
    rw = run("logic wrong answer (valid prefix)", wrong, logic,
             lambda r: not r.correct and rb.reward < r.reward < g.reward - 1.0)
    run("logic right NL answer, symbols disagree", inconsistent, logic,
        lambda r: r.correct and not r.consistent and r.reward < rw.reward + 0.2)
    run("logic truncated NL", bypass[:150], logic, lambda r: r.truncated and r.reward <= -0.4)

    # ---- logic / yes-no (negative needs the exact closure) ------------------
    yn = dict(logic, kind="yesno", answer_type="yesno", gold="No",
              gold_meta={"facts": facts, "start": "keri2", "query": "zuki7"})
    no_good = (f"{t('chain')} keri2 {t('impl')} dosu3 {t('impl')} lipa4 {t('impl')} tero5 {t('end')}\n"
               f"{t('chain')} keri2 {t('impl')} bano6 {t('end')}\n"
               f"{t('check')} zuki7 {t('notin')} {t('open')} keri2 {t('sep')} dosu3 {t('sep')} lipa4 "
               f"{t('sep')} tero5 {t('sep')} bano6 {t('close')}\n"
               f"{t('therefore')} {t('ans')} {t('false')} {t('qed')}\nAnswer: No")
    run("logic yes/no negative with exact closure", no_good, yn,
        lambda r: r.correct and r.valid_all and accept_for_rft(r))
    no_lazy = (f"{t('check')} zuki7 {t('notin')} {t('open')} keri2 {t('sep')} dosu3 {t('close')}\n"
               f"{t('therefore')} {t('ans')} {t('false')} {t('qed')}\nAnswer: No")
    run("logic yes/no negative, guessed closure", no_lazy, yn,
        lambda r: r.correct and not r.valid_all and not accept_for_rft(r))

    # ---- arithmetic ------------------------------------------------------
    arith = {"family": "arith", "kind": "shop", "answer_type": "number", "gold": "276",
             "entities": [], "prompt": "", "ref_sym_est": 60,
             "gold_meta": {"numbers": ["260", "2", "40", "128", "76"], "min_steps": 3}}
    a_good = (f"{t('given')} {t('num')} eur {t('assign')} 260 {t('sep')} rate {t('assign')} 2 "
              f"{t('sep')} fee {t('assign')} 40\n"
              f"{t('step')} gross {t('assign')} eur {t('mul')} rate {t('eq')} 520\n"
              f"{t('step')} spent {t('assign')} fee {t('add')} 128 {t('add')} 76 {t('eq')} 244\n"
              f"{t('step')} rem {t('assign')} 520 {t('sub')} 244 {t('eq')} 276\n"
              f"{t('therefore')} {t('ans')} 276 {t('qed')}\nGreta keeps 276 credits. Answer: 276")
    ga = run("arith good derivation", a_good, arith, lambda r: r.reward >= 1.9 and accept_for_rft(r))
    a_badstep = a_good.replace(f"{t('eq')} 244", f"{t('eq')} 254").replace(
        f"520 {t('sub')} 244 {t('eq')} 276", f"520 {t('sub')} 254 {t('eq')} 266").replace(
        f"{t('ans')} 276", f"{t('ans')} 266").replace("276 credits. Answer: 276", "266. Answer: 266")
    run("arith arithmetic slip (error carried fwd)", a_badstep, arith,
        lambda r: not r.correct and not r.valid_all and 0 < r.steps_valid < r.steps_total)
    a_ungr = a_good.replace(f"fee {t('add')} 128", f"fee {t('add')} 30 {t('add')} 98")
    run("arith ungrounded (hallucinated) number", a_ungr, arith,
        lambda r: r.hallucinated and not accept_for_rft(r) and r.reward < 0.3)
    a_unused = (f"{t('given')} eur {t('assign')} 260 {t('sep')} fee {t('assign')} 40 "
                f"{t('therefore')} {t('ans')} 276 {t('qed')}\nAnswer: 276")
    run("arith answer not derived by symbols", a_unused, arith,
        lambda r: r.correct and not r.consistent and r.reward < ga.reward - 1.0)

    # ---- sets ------------------------------------------------------------
    sets = {"family": "set", "kind": "union_minus", "answer_type": "set", "gold": "Bri, Cal",
            "entities": ["Ana", "Bri", "Cal", "Dov", "Eli"], "ref_sym_est": 50,
            "gold_meta": {"universe": ["Ana", "Bri", "Cal", "Dov", "Eli"], "numbers": [],
                          "given_sets": {"A": ["Ana", "Bri"], "B": ["Cal", "Ana"], "C": ["Ana", "Dov"]},
                          "min_steps": 2}}
    s_good = (f"{t('given')} {t('set')} A {t('assign')} {t('open')} Ana {t('sep')} Bri {t('close')} "
              f"{t('sep')} B {t('assign')} {t('open')} Cal {t('sep')} Ana {t('close')} {t('sep')} "
              f"C {t('assign')} {t('open')} Ana {t('sep')} Dov {t('close')}\n"
              f"{t('step')} U {t('assign')} A {t('union')} B {t('eq')} {t('open')} Ana {t('sep')} Bri "
              f"{t('sep')} Cal {t('close')}\n"
              f"{t('step')} R {t('assign')} U {t('diff')} C {t('eq')} {t('open')} Bri {t('sep')} Cal {t('close')}\n"
              f"{t('therefore')} {t('ans')} R {t('qed')}\nThose are Bri and Cal. Answer: Bri, Cal")
    run("set good derivation", s_good, sets, lambda r: r.reward >= 1.9 and accept_for_rft(r))
    s_mis = s_good.replace(f"C {t('assign')} {t('open')} Ana {t('sep')} Dov",
                           f"C {t('assign')} {t('open')} Ana {t('sep')} Zed")
    run("set mistranscribed given (unknown elem)", s_mis, sets,
        lambda r: r.hallucinated and not accept_for_rft(r))

    # ---- graph -----------------------------------------------------------
    graph = {"family": "graph", "kind": "shortest", "answer_type": "number", "gold": "11",
             "entities": ["Oro", "Pell", "Quin", "Rask", "Sul"], "ref_sym_est": 70,
             "gold_meta": {"nodes": ["Oro", "Pell", "Quin", "Rask", "Sul"], "source": "Oro",
                           "target": "Sul", "numbers": ["4", "9", "3", "2", "6", "5"],
                           "edges": [["Oro", "Pell", 4], ["Pell", "Sul", 9], ["Oro", "Quin", 3],
                                     ["Quin", "Rask", 2], ["Rask", "Sul", 6], ["Quin", "Sul", 5 + 4]]}}
    g_good = (f"{t('chain')} Oro {t('edge')} Pell {t('edge')} Sul {t('end')}\n"
              f"{t('step')} c1 {t('assign')} 4 {t('add')} 9 {t('eq')} 13\n"
              f"{t('chain')} Oro {t('edge')} Quin {t('edge')} Rask {t('edge')} Sul {t('end')}\n"
              f"{t('step')} c2 {t('assign')} 3 {t('add')} 2 {t('add')} 6 {t('eq')} 11\n"
              f"{t('step')} best {t('assign')} {t('min')} {t('open')} c1 {t('sep')} c2 {t('close')} {t('eq')} 11\n"
              f"{t('therefore')} {t('ans')} 11 {t('qed')}\nThe fastest route takes 11 minutes. Answer: 11")
    run("graph good shortest path", g_good, graph, lambda r: r.reward >= 1.9 and accept_for_rft(r))
    g_fake = (f"{t('chain')} Oro {t('edge')} Rask {t('edge')} Sul {t('end')}\n"
              f"{t('step')} c {t('assign')} 3 {t('add')} 6 {t('eq')} 9\n"
              f"{t('therefore')} {t('ans')} 9 {t('qed')}\nAnswer: 9")
    run("graph invented edge", g_fake, graph, lambda r: r.hallucinated and r.reward < 0)

    # ---- ordering (Z3 order model) ---------------------------------------
    order = {"family": "ordering", "kind": "position", "answer_type": "name", "gold": "Cal",
             "entities": ["Ana", "Bri", "Cal", "Dov"], "ref_sym_est": 25,
             "gold_meta": {"people": ["Ana", "Bri", "Cal", "Dov"],
                           "clues": [["Bri", "Ana"], ["Ana", "Cal"], ["Cal", "Dov"], ["Bri", "Dov"]],
                           "question": {"type": "position", "k": 3}}}
    o_good = (f"{t('chain')} Bri {t('gt')} Ana {t('gt')} Cal {t('gt')} Dov {t('end')}\n"
              f"{t('query')} 3 {t('eq')} Cal\n{t('therefore')} {t('ans')} Cal {t('qed')}\n"
              "Cal finished third. Answer: Cal")
    run("ordering good (Z3-entailed order)", o_good, order,
        lambda r: r.reward >= 1.9 and accept_for_rft(r))
    o_bad = o_good.replace(f"Bri {t('gt')} Ana {t('gt')} Cal", f"Ana {t('gt')} Bri {t('gt')} Cal")
    run("ordering order contradicts clues", o_bad, order, lambda r: not r.valid_all)
    print(f"\nself-test: {len(results)} cases passed")


if __name__ == "__main__":
    _selftest()
