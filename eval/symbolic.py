"""Gate 1 symbolic reasoning: Z3 step-verifier for the formalizable logic task.

The generated ProntoQA-style logic ("Every X is a Y" chains) maps to monadic
first-order implications. We translate the premises/query to Z3, decide
entailment, and verify each symbolic inference step. Because terms are extracted
verbatim from the question (span-grounded), the translation is faithful by
construction for this task; open-domain NL->symbolic translation will need an
explicit back-translation faithfulness check (added in the pilot).
"""
from __future__ import annotations

import re

import z3

_FACT_RE = re.compile(r"Every (\w+) is a (\w+)\.")
_QUERY_RE = re.compile(r"Is every (\w+) a (\w+)\?")
_MC_QUERY_RE = re.compile(r"Every (\w+) is ultimately a subtype of which term\?")


def parse_logic(question: str):
    """Extract (premise pairs, query pair) verbatim from the question text."""
    facts = _FACT_RE.findall(question)
    m = _QUERY_RE.search(question)
    query = (m.group(1), m.group(2)) if m else None
    return facts, query


def parse_logic_mc(question: str):
    """Extract (premise pairs, start term) for the multiple-choice endpoint task."""
    facts = _FACT_RE.findall(question)
    m = _MC_QUERY_RE.search(question)
    start = m.group(1) if m else None
    return facts, start


def _build_solver(facts, negate_query=None):
    U = z3.DeclareSort("U")
    preds: dict = {}

    def P(t):
        if t not in preds:
            preds[t] = z3.Function(t, U, z3.BoolSort())
        return preds[t]

    s = z3.Solver()
    for (u, v) in facts:
        x = z3.Const(f"x_{u}_{v}", U)
        s.add(z3.ForAll([x], z3.Implies(P(u)(x), P(v)(x))))
    if negate_query is not None:
        a, b = negate_query
        x = z3.Const("xq", U)
        s.add(z3.Exists([x], z3.And(P(a)(x), z3.Not(P(b)(x)))))
    return s


def entails(facts, query) -> bool:
    """True iff `query` (a, b) is entailed by `facts` (Z3: facts & ~query unsat)."""
    if query is None:
        return False
    s = _build_solver(facts, negate_query=query)
    return s.check() == z3.unsat


def verify_step(premises, conclusion) -> bool:
    """Check a single symbolic inference: does `conclusion` follow from premises?"""
    return entails(premises, conclusion)


def verify_chain(facts, steps, query):
    """Verify a symbolic CoT: each step must follow from facts + prior steps,
    and the final step must establish the query. Returns (ok, bad_index)."""
    known = list(facts)
    for i, step in enumerate(steps):
        if not verify_step(known, step):
            return False, i
        known.append(step)
    return entails(known, query), len(steps)


def solve_logic(question: str):
    """Ground-truth solver for a binary logic item: returns 'A' (yes) / 'B' (no)."""
    facts, query = parse_logic(question)
    return "A" if entails(facts, query) else "B"


def solve_logic_mc(question: str, choices):
    """Ground-truth solver for the MC endpoint item: the entailed option letter."""
    facts, start = parse_logic_mc(question)
    if start is None:
        return None
    for letter, term in zip("ABCDEF", choices):
        if entails(facts, (start, term)):
            return letter
    return None


_CHAIN_STEP_RE = re.compile(r"(\w+)\s*(?:->|→)\s*(\w+)")
_ANSWER_RE = re.compile(r"answer\s*[:=]?\s*\(?\b([A-F])\b\)?", re.IGNORECASE)


def parse_symbolic_chain(text):
    """Parse a forward-chaining symbolic CoT into (steps, answer_letter)."""
    if not text:
        return [], None
    steps = _CHAIN_STEP_RE.findall(text)
    m = _ANSWER_RE.search(text)
    answer = m.group(1).upper() if m else None
    return steps, answer


def verify_symbolic_chain(facts, steps, start, answer_term):
    """Verify a forward-chain CoT for faithfulness + validity.

    Returns (ok, reason). Checks that every step is an actual given premise (no
    hallucinated edges), the chain starts at ``start`` and is connected, the
    final term equals ``answer_term``, and Z3 confirms the endpoint is entailed.
    """
    fact_set = set(facts)
    if not steps:
        return False, "empty chain"
    for (a, b) in steps:
        if (a, b) not in fact_set:
            return False, f"hallucinated premise {a}->{b}"
    if steps[0][0] != start:
        return False, "chain does not start at subject"
    for i in range(1, len(steps)):
        if steps[i][0] != steps[i - 1][1]:
            return False, "disconnected chain"
    if steps[-1][1] != answer_term:
        return False, "endpoint != answer term"
    if not entails(facts, (start, answer_term)):
        return False, "endpoint not entailed"
    return True, "ok"


def gold_forward_chain(facts, start, target):
    """BFS the real-premise graph for a path start->target; return edge list.

    Every edge is an actual given premise, so the resulting chain is faithful by
    construction. Returns None if the target is unreachable.
    """
    from collections import deque

    adj: dict = {}
    for a, b in facts:
        adj.setdefault(a, []).append(b)
    prev = {start: None}
    q = deque([start])
    while q:
        u = q.popleft()
        if u == target:
            break
        for v in adj.get(u, []):
            if v not in prev:
                prev[v] = u
                q.append(v)
    if target not in prev:
        return None
    path = []
    cur = target
    while prev[cur] is not None:
        path.append((prev[cur], cur))
        cur = prev[cur]
    path.reverse()
    return path