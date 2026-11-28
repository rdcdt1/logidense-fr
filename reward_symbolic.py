"""Verifiable symbolic reasoning reward function for RLVR / RFT / GRPO.

Grades a model completion on an NL reasoning task by checking:
  1. Answer correctness + symbolic/NL answer consistency  (w = 0.35)
  2. Deterministic process validity & premise faithfulness (w = 0.40)
     - Logic: Z3 entailment & premise-faithful forward chains (eval.symbolic)
     - Arithmetic: Safe AST exact re-execution + prompt-number grounding
     - Set: Exact frozenset algebra re-execution + given-set tamper check
     - Graph: Real-edge path/cost optimality + Z3 reachability / topo order
     - Ordering: Complete permutation + Z3 constraint satisfaction over clues
  3. Canonical meta-token Mode-1 format                   (w = 0.10)
  4. Symbolic compactness / token density (gated on proc) (w = 0.15)
  5. Explicit anti-hacking penalties:
     - NL-bypass penalty (long English prose without verified symbols)
     - Hallucination / error penalty (invented edges, wrong math/sets, tampering)
     - Meta-token spam / repetition loop penalty

All meta-tokens come strictly from ``metatoken_dict.py``.
Run directly to execute the built-in self-test suite across all 5 families:
    python reward_symbolic.py
"""
from __future__ import annotations

import ast
import math
import os
import re
import sys
from fractions import Fraction
from typing import Any

import z3

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval.extract import extract_choice, extract_last_number
from eval.symbolic import entails, gold_forward_chain, verify_symbolic_chain
from metatoken_dict import CATEGORIES, META, TOK

# Unique meta-token set (note: <|s_fact|> appears in both arith & proof -> 95 unique)
META_SET = frozenset(META)
META_RE = re.compile(r"<\|s_[a-z]+\|>")

# Domain-relevant operator tokens used to confirm non-decorative symbolic usage
DOMAIN_OPS = {
    "logic": {TOK["impl"], TOK["entails"], TOK["nentails"], TOK["not"], TOK["chain"]},
    "arithmetic": {
        TOK["add"], TOK["sub"], TOK["mul"], TOK["div"], TOK["mod"], TOK["pow"],
        TOK["gcd"], TOK["lcm"], TOK["min"], TOK["max"], TOK["abs"], TOK["sqrt"],
    },
    "set": {
        TOK["union"], TOK["inter"], TOK["diff"], TOK["symdiff"], TOK["card"],
        TOK["powerset"], TOK["cartesian"], TOK["subset"], TOK["superset"],
        TOK["disjoint"], TOK["in"], TOK["notin"],
    },
    "graph": {TOK["impl"], TOK["chain"], TOK["add"], TOK["min"], TOK["edge"]},
    "ordering": {TOK["gt"], TOK["lt"], TOK["chain"], TOK["eq"], TOK["neq"]},
    "disjunctive": {
        TOK["or"], TOK["case"], TOK["split"], TOK["impl"],
        TOK["entails"], TOK["nentails"], TOK["not"], TOK["contra"], TOK["chain"],
    },
}

# Reward weights (sum of positive components = 1.00)
W_ANS = 0.35
W_PROC = 0.40
W_FMT = 0.10
W_COMP = 0.15

# English filler/prose words used to detect NL-bypass inside the symbolic block
_PROSE_STOPWORDS = frozenset({
    "the", "and", "that", "this", "with", "from", "have", "will", "would",
    "could", "should", "there", "their", "which", "about", "because", "since",
    "therefore", "thus", "hence", "first", "second", "third", "next", "then",
    "finally", "let", "lets", "now", "wait", "actually", "check", "verify",
    "consider", "given", "problem", "question", "answer", "option", "options",
    "know", "means", "implies", "follow", "following", "must", "cannot",
    "every", "some", "none", "only", "also", "either", "neither", "between",
    "above", "below", "before", "after", "greater", "less", "than", "equal",
    "total", "number", "value", "result", "calculate", "compute", "find",
    "need", "want", "start", "starting", "path", "edge", "node", "chain",
    "set", "elements", "count", "how", "many", "what", "who", "are", "was",
    "were", "been", "being", "does", "for", "into", "onto", "over", "under",
})

_CHAT_CONTROL_RE = re.compile(r"<\|(?:im_end|im_start|endoftext|eot_id)\|>")
_CHAT_STRIP_TOKENS = ("<|im_end|>", "<|endoftext|>")
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_GOLD_FREE_PREMISE_KEYS = frozenset({
    "facts", "pos_facts", "neg_fact", "disjunctions", "negations",
    "start", "query_target", "options", "prompt_numbers", "sets",
    "nodes", "edges", "src", "dst", "entities", "constraints", "pos",
    "min_steps", "div_mode", "mode", "variant",
})
_QUERY_EVERY_RE = re.compile(
    r"(?:Does it follow that every|Is every|Can any)\s+([A-Za-z0-9_-]+)\s+(?:is a|be a)\s+([A-Za-z0-9_-]+)\?",
    re.IGNORECASE,
)
_QUERY_PROP_RE = re.compile(
    r"Must\s+[A-Za-z0-9_-]+\s+have property\s+([A-Za-z0-9_-]+)\?",
    re.IGNORECASE,
)


def is_degenerate_text(raw: str) -> bool:
    """Pure-Python DfPO-style degeneration detector (EOS spam or 4-gram loops)."""
    if not raw:
        return False
    for ctl in _CHAT_STRIP_TOKENS:
        if raw.count(ctl) >= 3:
            return True
    toks = raw.split()
    if len(toks) >= 12:
        run = 1
        for i in range(1, len(toks)):
            run = run + 1 if toks[i] == toks[i - 1] else 1
            if run >= 4:
                return True
        grams = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
        if grams and len(set(grams)) / len(grams) < 0.55:
            return True
    return False


def _strip_halting_fork_meta(sym_part: str) -> str:
    """Strip post-ANS halting fork lines (<|s_check|> <|s_true|> <|s_qed|> / <|s_contra|>).

    Preserves all inline <|s_check|> lines that occur BEFORE <|s_ans|> (e.g., set
    relations, ordering checks, graph best-path checks).
    """
    if not sym_part:
        return ""
    ans_idx = sym_part.rfind(TOK["ans"])
    if ans_idx != -1:
        head = sym_part[:ans_idx]
        tail = sym_part[ans_idx:]
        chk_idx = tail.find(TOK["check"])
        if chk_idx != -1:
            tail = tail[:chk_idx]
        return (head + tail).strip()
    # No <|s_ans|> yet: drop only a trailing bare/halting <|s_check|> line
    lines = sym_part.splitlines()
    while lines:
        s = lines[-1].strip()
        if s.startswith(TOK["check"]):
            rest = s[len(TOK["check"]):].strip()
            if not rest or rest.startswith((TOK["true"], TOK["contra"], TOK["qed"])):
                lines.pop()
                continue
        break
    return "\n".join(lines).strip()


def _extract_query_target_from_prompt(prompt: str) -> str | None:
    """Extract the queried target term from a yes/no prompt (100% gold-free)."""
    if not prompt:
        return None
    m = _QUERY_EVERY_RE.search(prompt)
    if m:
        return m.group(2)
    m2 = _QUERY_PROP_RE.search(prompt)
    if m2:
        return m2.group(1)
    return None


def _sanitize_task_gold_free(prompt: str, task: dict) -> tuple[dict, dict]:
    """Sanitization barrier: strip gold/target/opt_*/entailed; keep only prompt premises."""
    clean_task = {
        k: task[k]
        for k in (
            "id", "family", "subfamily", "difficulty", "answer_type",
            "valid_choices", "prompt", "gold_meta_count", "gold_word_budget",
        )
        if k in task
    }
    raw_v = task.get("verifier") or {}
    clean_v = {k: raw_v[k] for k in _GOLD_FREE_PREMISE_KEYS if k in raw_v}
    if "query_target" not in clean_v:
        qt = _extract_query_target_from_prompt(prompt or task.get("prompt", ""))
        if qt is not None:
            clean_v["query_target"] = qt
        elif clean_task.get("subfamily") == "logic_negation":
            nf = clean_v.get("neg_fact")
            if isinstance(nf, (list, tuple)) and len(nf) >= 2:
                clean_v["query_target"] = nf[1]
    clean_task["verifier"] = clean_v
    return clean_task, clean_v


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
def clean_completion(text: str) -> str:
    """Strip chat EOS control tokens while preserving all <|s_*|> meta-tokens."""
    if not text:
        return ""
    return _CHAT_CONTROL_RE.sub("", text).strip()


def split_reasoning_and_nl(completion: str) -> tuple[str, str, bool]:
    """Split a completion into (symbolic_reasoning_part, nl_answer_part, used_think).

    Handles both Qwen3.5 <think>...</think> wrapped traces and direct Mode-1
    traces ending with <|s_qed|> or <|s_ans|>.
    """
    text = clean_completion(completion)
    if not text:
        return "", "", False

    m_think = _THINK_BLOCK_RE.search(text)
    if m_think:
        sym_part = m_think.group(1).strip()
        nl_part = text[m_think.end():].strip()
        return sym_part, nl_part, True

    # Unclosed <think> (e.g. truncated during English thinking)
    if text.startswith("<think>"):
        return text[len("<think>"):].strip(), "", True

    if TOK["qed"] in text:
        idx = text.rfind(TOK["qed"])
        sym_part = text[: idx + len(TOK["qed"])].strip()
        nl_part = text[idx + len(TOK["qed"]):].strip()
        return sym_part, nl_part, False

    if TOK["ans"] in text:
        idx = text.rfind(TOK["ans"])
        nl_pos = text.find("\n", idx)
        if nl_pos != -1:
            return text[:nl_pos].strip(), text[nl_pos + 1:].strip(), False
        return text, "", False

    return text, text, False


def _top_level_split(line: str, sep: str) -> list[str]:
    """Split ``line`` on ``sep`` only at parenthesis depth 0 (tracking <|s_open|>, (, {)."""
    parts = []
    cur = []
    depth = 0
    i = 0
    n = len(line)
    open_tok, close_tok = TOK["open"], TOK["close"]
    while i < n:
        if line.startswith(open_tok, i):
            depth += 1
            cur.append(open_tok)
            i += len(open_tok)
        elif line.startswith(close_tok, i):
            depth = max(0, depth - 1)
            cur.append(close_tok)
            i += len(close_tok)
        elif line[i] in "({[":
            depth += 1
            cur.append(line[i])
            i += 1
        elif line[i] in ")}]":
            depth = max(0, depth - 1)
            cur.append(line[i])
            i += 1
        elif depth == 0 and line.startswith(sep, i):
            parts.append("".join(cur).strip())
            cur = []
            i += len(sep)
        else:
            cur.append(line[i])
            i += 1
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


def _normalize_yesno(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = raw.strip().lower()
    if TOK["true"] in s or s in ("yes", "true", "a", "(a)", "1"):
        return "Yes"
    if TOK["false"] in s or s in ("no", "false", "b", "(b)", "0"):
        return "No"
    if re.search(r"\byes\b", s) and not re.search(r"\bno\b", s):
        return "Yes"
    if re.search(r"\bno\b", s) and not re.search(r"\byes\b", s):
        return "No"
    return None


def _normalize_num_str(raw: str | None) -> Fraction | None:
    if raw is None:
        return None
    s = raw.strip().replace(",", "").replace("$", "").strip().rstrip(".")
    # Match fraction a/b or decimal/integer
    m_frac = re.search(r"(-?\d+)\s*/\s*(\d+)", s)
    if m_frac and int(m_frac.group(2)) != 0:
        return Fraction(int(m_frac.group(1)), int(m_frac.group(2)))
    m_num = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m_num:
        return None
    try:
        return Fraction(m_num.group(0))
    except ValueError:
        return None


def extract_symbolic_answer(sym_part: str, answer_type: str, valid_choices: str = "ABCDEF") -> str | None:
    """Extract the value immediately following the last <|s_ans|> token."""
    if not sym_part or TOK["ans"] not in sym_part:
        return None
    tail = sym_part.rsplit(TOK["ans"], 1)[-1]
    # Stop at <|s_qed|>, <|s_check|>, <|s_contra|>, or newline
    for stop_t in (TOK["qed"], TOK["check"], TOK["contra"]):
        if stop_t in tail:
            tail = tail.split(stop_t, 1)[0]
    lines = tail.splitlines()
    tail = lines[0].strip() if lines else ""

    if answer_type == "choice":
        m = re.search(r"\(?\b([" + valid_choices.upper() + r"])\b\)?", tail)
        return m.group(1).upper() if m else None
    if answer_type == "yesno":
        return _normalize_yesno(tail)
    if answer_type == "int":
        # Handle <|s_neg|> 5
        tail_clean = tail.replace(TOK["neg"], "-")
        f = _normalize_num_str(tail_clean)
        if f is None:
            return None
        return str(int(f)) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"
    return tail or None


def extract_nl_answer(nl_part: str, full_text: str, answer_type: str, valid_choices: str = "ABCDEF") -> tuple[str | None, bool]:
    """Extract the final NL answer. Returns (normalized_answer, came_from_nl_part)."""
    src = nl_part.strip()
    from_nl = bool(src)
    text = src if src else full_text

    # Remove meta-tokens before running NL answer extraction
    clean_nl = META_RE.sub(" ", text).strip()
    if not clean_nl:
        return None, False

    if answer_type == "choice":
        ans = extract_choice(clean_nl, valid=valid_choices)
        return ans, from_nl

    if answer_type == "yesno":
        # Look for explicit Answer: Yes/No first
        m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:|=)?\s*\(?(yes|no|true|false)\)?", clean_nl, re.IGNORECASE)
        if m:
            return _normalize_yesno(m[-1]), from_nl
        # Fallback: last line yes/no
        for line in reversed(clean_nl.splitlines()):
            yn = _normalize_yesno(line)
            if yn:
                return yn, from_nl
        return None, from_nl

    if answer_type == "int":
        # Prefer explicit "Answer: <num>"
        m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:|=)?\s*\$?(-?\d[\d,]*(?:/\d+|\.\d+)?)", clean_nl, re.IGNORECASE)
        if m:
            f = _normalize_num_str(m[-1])
            if f is not None:
                return (str(int(f)) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"), from_nl
        num = extract_last_number(clean_nl)
        if num is None:
            return None, from_nl
        f = Fraction(str(num)).limit_denominator(10000)
        return (str(int(f)) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"), from_nl

    return None, from_nl


def _answers_equal(pred: str | None, gold: str, answer_type: str) -> bool:
    if pred is None:
        return False
    if answer_type == "choice":
        return pred.strip().upper() == str(gold).strip().upper()
    if answer_type == "yesno":
        return _normalize_yesno(pred) == _normalize_yesno(str(gold))
    if answer_type == "int":
        fp = _normalize_num_str(pred)
        fg = _normalize_num_str(str(gold))
        return fp is not None and fg is not None and fp == fg
    return pred.strip() == str(gold).strip()


# --------------------------------------------------------------------------- #
# Family 1: Logic verifier (Z3 via eval.symbolic)
# --------------------------------------------------------------------------- #
def _extract_impl_chains(sym_part: str) -> list[list[tuple[str, str]]]:
    """Extract forward-chaining <|s_impl|> edge lists from symbolic reasoning.

    Prioritizes explicit <|s_chain|> ... <|s_end|> blocks so premise echoes in
    <|s_given|> or query echoes in <|s_query|> are never confused with proof steps.
    """
    chains: list[list[tuple[str, str]]] = []
    block_re = re.compile(
        re.escape(TOK["chain"]) + r"(.*?)(?:" + re.escape(TOK["end"]) + r"|" + re.escape(TOK["therefore"]) + r"|$)",
        re.DOTALL,
    )
    blocks = block_re.findall(sym_part)
    if blocks:
        for blk in blocks:
            # Strip trailing metadata after <|s_sep|> or <|s_assign|>
            blk_main = blk.split(TOK["sep"], 1)[0].split(TOK["assign"], 1)[0]
            if TOK["impl"] not in blk_main:
                continue
            nodes = [n.strip() for n in blk_main.split(TOK["impl"]) if n.strip()]
            # Clean any accidental leading/trailing meta-tokens on node names
            nodes = [META_RE.sub("", n).strip() for n in nodes]
            nodes = [n for n in nodes if n]
            if len(nodes) >= 2:
                chains.append([(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)])
        if chains:
            return chains

    # Fallback: parse non-header lines containing <|s_impl|> (and NOT <|s_not|>)
    fallback_edges: list[tuple[str, str]] = []
    for line in sym_part.splitlines():
        s = line.strip()
        if not s or TOK["impl"] not in s:
            continue
        if any(s.startswith(TOK[k]) for k in ("given", "query", "therefore", "ans", "check")):
            continue
        if TOK["not"] in s:
            continue
        # Remove leading <|s_step|>
        s = s.replace(TOK["step"], "").replace(TOK["end"], "").strip()
        for seg in _top_level_split(s, TOK["sep"]):
            if TOK["impl"] not in seg or TOK["not"] in seg:
                continue
            nodes = [META_RE.sub("", n).strip() for n in seg.split(TOK["impl"])]
            nodes = [n for n in nodes if n]
            if len(nodes) >= 2:
                fallback_edges.extend((nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1))
    if fallback_edges:
        chains.append(fallback_edges)
    return chains


def _z3_disjoint_check(pos_facts: list[tuple[str, str]], mid: str, target: str, start: str) -> bool:
    """Verify via Z3 that pos_facts + (mid -> ~target) entails ~(start & target)."""
    U = z3.DeclareSort("U")
    preds: dict[str, Any] = {}

    def P(name: str):
        if name not in preds:
            preds[name] = z3.Function(name, U, z3.BoolSort())
        return preds[name]

    s = z3.Solver()
    for a, b in pos_facts:
        x = z3.Const(f"x_{a}_{b}", U)
        s.add(z3.ForAll([x], z3.Implies(P(a)(x), P(b)(x))))
    xn = z3.Const("xn", U)
    s.add(z3.ForAll([xn], z3.Implies(P(mid)(xn), z3.Not(P(target)(xn)))))
    xq = z3.Const("xq", U)
    s.add(z3.Exists([xq], z3.And(P(start)(xq), P(target)(xq))))
    return s.check() == z3.unsat


def _verify_logic(
    sym_part: str,
    verifier: dict,
    sym_ans: str | None,
    task: dict,
    gold_free: bool = False,
) -> dict:
    sub = task.get("subfamily", "logic_mc_deep")
    chains = _extract_impl_chains(sym_part)
    steps = chains[0] if chains else []

    if gold_free:
        if sub == "logic_negation":
            facts = [tuple(p) for p in verifier.get("pos_facts", [])]
            fact_set = set(facts)
            start = verifier.get("start", "")
            neg_fact = verifier.get("neg_fact")
            mid = neg_fact[0] if (isinstance(neg_fact, (list, tuple)) and len(neg_fact) >= 2) else ""
            q_target = verifier.get("query_target") or (
                neg_fact[1] if (isinstance(neg_fact, (list, tuple)) and len(neg_fact) >= 2) else ""
            )

            hallucinated = [e for e in steps if e not in fact_set]
            if hallucinated:
                u, w = hallucinated[0]
                return {"score": 0.0, "hallucinated": True, "reason": f"hallucinated_edge({u}->{w})", "n_valid_steps": 0}
            if not steps:
                return {"score": 0.0, "hallucinated": False, "reason": "empty_chain", "n_valid_steps": 0}
            if steps[0][0] != start or any(steps[i][0] != steps[i - 1][1] for i in range(1, len(steps))):
                return {"score": 0.0, "hallucinated": True, "reason": "disconnected_chain", "n_valid_steps": 0}

            yn = _normalize_yesno(sym_ans)
            neg_cited = (
                (TOK["not"] in sym_part or TOK["disjoint"] in sym_part or TOK["contra"] in sym_part)
                and bool(mid)
                and (mid in sym_part)
                and (not q_target or q_target in sym_part)
            )
            if yn == "Yes":
                ok_pos, _ = verify_symbolic_chain(facts, steps, start, q_target) if q_target else (False, "")
                if ok_pos and not (mid and q_target and _z3_disjoint_check(facts, mid, q_target, start)):
                    return {"score": 1.0, "hallucinated": False, "reason": "ok (gold-free Z3 verified)", "n_valid_steps": len(steps)}
                diag = "missing_negation" if (mid and steps[-1][1] == mid) else "chain_endpoint_mismatch"
                return {"score": 0.0, "hallucinated": True, "reason": diag, "n_valid_steps": len(steps)}

            ok_chain, _ = verify_symbolic_chain(facts, steps, start, mid) if mid else (False, "missing_mid")
            if ok_chain and neg_cited and q_target and _z3_disjoint_check(facts, mid, q_target, start):
                return {"score": 1.0, "hallucinated": False, "reason": "ok (gold-free Z3 chain + negation)", "n_valid_steps": len(steps)}
            if ok_chain and not neg_cited:
                return {"score": 0.0, "hallucinated": True, "reason": "missing_negation", "n_valid_steps": len(steps)}
            return {"score": 0.0, "hallucinated": True, "reason": "chain_endpoint_mismatch", "n_valid_steps": len(steps)}

        # gold-free logic_mc_deep or logic_binary
        facts = [tuple(p) for p in verifier.get("facts", [])]
        fact_set = set(facts)
        start = verifier.get("start", "")

        hallucinated = [e for e in steps if e not in fact_set]
        if hallucinated:
            u, w = hallucinated[0]
            return {"score": 0.0, "hallucinated": True, "reason": f"hallucinated_edge({u}->{w})", "n_valid_steps": 0}
        if steps and (steps[0][0] != start or any(steps[i][0] != steps[i - 1][1] for i in range(1, len(steps)))):
            return {"score": 0.0, "hallucinated": True, "reason": "disconnected_chain", "n_valid_steps": 0}

        if sub == "logic_mc_deep":
            if not steps:
                return {"score": 0.0, "hallucinated": False, "reason": "empty_chain", "n_valid_steps": 0}
            opts = verifier.get("options", [])
            valid = task.get("valid_choices", "ABCDEF")
            if sym_ans is None or sym_ans not in valid or valid.index(sym_ans) >= len(opts):
                return {"score": 0.25, "hallucinated": False, "reason": "missing_valid_option", "n_valid_steps": len(steps)}
            chosen_term = opts[valid.index(sym_ans)]
            ok, _ = verify_symbolic_chain(facts, steps, start, chosen_term)
            if ok:
                return {"score": 1.0, "hallucinated": False, "reason": "ok (gold-free Z3 MC verified)", "n_valid_steps": len(steps)}
            return {"score": 0.0, "hallucinated": True, "reason": "chain_endpoint_mismatch", "n_valid_steps": len(steps)}

        # gold-free logic_binary
        q_target = verifier.get("query_target", "")
        yn = _normalize_yesno(sym_ans)
        if yn == "Yes":
            if not steps:
                return {"score": 0.0, "hallucinated": False, "reason": "empty_chain", "n_valid_steps": 0}
            if q_target:
                ok, _ = verify_symbolic_chain(facts, steps, start, q_target)
                if ok:
                    return {"score": 1.0, "hallucinated": False, "reason": "ok (gold-free Z3 Yes verified)", "n_valid_steps": len(steps)}
                return {"score": 0.0, "hallucinated": True, "reason": "chain_endpoint_mismatch", "n_valid_steps": len(steps)}
            return {"score": 1.0, "hallucinated": False, "reason": "ok (gold-free connected chain)", "n_valid_steps": len(steps)}
        if yn == "No":
            if q_target and entails(facts, (start, q_target)):
                return {"score": 0.0, "hallucinated": True, "reason": "false_non_entailment", "n_valid_steps": len(steps)}
            has_nentails = (TOK["nentails"] in sym_part or TOK["contra"] in sym_part or TOK["false"] in sym_part)
            has_out = any(a == start for a, _ in facts)
            if (steps or not has_out) and has_nentails:
                return {"score": 1.0, "hallucinated": False, "reason": "ok (gold-free Z3 No verified)", "n_valid_steps": max(1, len(steps))}
            if has_nentails:
                return {"score": 0.50, "hallucinated": False, "reason": "missing_reachable_prefix", "n_valid_steps": len(steps)}
            return {"score": 0.20 if steps else 0.0, "hallucinated": False, "reason": "missing_nentails_marker", "n_valid_steps": len(steps)}
        return {"score": 0.0, "hallucinated": False, "reason": "missing_symbolic_answer", "n_valid_steps": len(steps)}

    if sub == "logic_negation":
        facts = [tuple(p) for p in verifier["pos_facts"]]
        fact_set = set(facts)
        start = verifier["start"]
        mid = verifier["mid"]
        target = verifier["target"]
        gold_depth = max(1, int(verifier.get("gold_depth", len(gold_forward_chain(facts, start, mid) or [1]))))

        # Check positive chain start -> ... -> mid using eval.symbolic.verify_symbolic_chain
        hallucinated = [e for e in steps if e not in fact_set]
        if hallucinated:
            return {"score": 0.0, "hallucinated": True, "reason": f"hallucinated premise {hallucinated[0]}"}

        ok_chain, reason = verify_symbolic_chain(facts, steps, start, mid)
        # Check negation step references mid and target with <|s_not|> or <|s_disjoint|> or <|s_contra|>
        neg_cited = (
            (TOK["not"] in sym_part or TOK["disjoint"] in sym_part or TOK["contra"] in sym_part)
            and mid in sym_part
            and target in sym_part
        )
        if ok_chain and neg_cited and _z3_disjoint_check(facts, mid, target, start):
            if sym_ans is not None and _normalize_yesno(sym_ans) != "No":
                return {"score": 0.0, "hallucinated": True, "reason": "symbolic ans disagrees with negation proof"}
            return {"score": 1.0, "hallucinated": False, "reason": "ok (Z3 chain + negation)"}

        # Dense partial credit for faithful connected prefix from start
        valid_prefix = 0
        if steps and steps[0][0] == start:
            valid_prefix = 1
            for i in range(1, len(steps)):
                if steps[i][0] == steps[i - 1][1]:
                    valid_prefix += 1
                else:
                    break
        partial = min(0.35, 0.35 * (valid_prefix / gold_depth))
        if ok_chain and not neg_cited:
            partial = 0.60
        return {"score": partial, "hallucinated": False, "reason": reason if not ok_chain else "missing negation step"}

    # logic_mc_deep or logic_binary
    facts = [tuple(p) for p in verifier["facts"]]
    fact_set = set(facts)
    start = verifier["start"]
    target = verifier["target"]
    entailed_flag = bool(verifier.get("entailed", True))
    gold_depth = max(1, int(verifier.get("gold_depth", 3)))

    hallucinated = [e for e in steps if e not in fact_set]
    if hallucinated:
        return {"score": 0.0, "hallucinated": True, "reason": f"hallucinated premise {hallucinated[0]}"}

    if entailed_flag:
        ok, reason = verify_symbolic_chain(facts, steps, start, target)
        if ok:
            # Verify symbolic answer consistency with target option / Yes
            if sub == "logic_mc_deep" and sym_ans is not None:
                opts = verifier.get("options", [])
                valid = task.get("valid_choices", "ABCDEF")
                if sym_ans in valid:
                    chosen_term = opts[valid.index(sym_ans)]
                    if chosen_term != target:
                        return {"score": 0.0, "hallucinated": True, "reason": "chain target != symbolic option"}
            elif sub == "logic_binary" and sym_ans is not None and _normalize_yesno(sym_ans) != "Yes":
                return {"score": 0.0, "hallucinated": True, "reason": "chain entails target but <|s_ans|> != Yes"}
            return {"score": 1.0, "hallucinated": False, "reason": "ok (Z3 verified)"}

        # Partial credit for valid connected real-premise prefix starting at `start`
        valid_prefix = 0
        if steps and steps[0][0] == start:
            valid_prefix = 1
            for i in range(1, len(steps)):
                if steps[i][0] == steps[i - 1][1]:
                    valid_prefix += 1
                else:
                    break
        return {
            "score": min(0.35, 0.35 * (valid_prefix / gold_depth)),
            "hallucinated": False,
            "reason": reason,
        }
    else:
        # Negative binary entailment: Z3 confirms not entailed, model must NOT hallucinate
        # edges AND must actually trace from start (valid connected prefix) + emit <|s_nentails|>
        if entails(facts, (start, target)):
            return {"score": 0.0, "hallucinated": True, "reason": "verifier metadata inconsistency"}
        connected = True
        if steps:
            if steps[0][0] != start:
                connected = False
            for i in range(1, len(steps)):
                if steps[i][0] != steps[i - 1][1]:
                    connected = False
                    break
        has_nentails = (TOK["nentails"] in sym_part or TOK["contra"] in sym_part or TOK["false"] in sym_part)
        if not connected:
            return {"score": 0.0, "hallucinated": True, "reason": "disconnected chain on negative logic"}
        # Require at least 1 real reachable hop (if start has outgoing edges) + explicit non-entailment marker
        has_out = any(a == start for a, _ in facts)
        if (steps or not has_out) and has_nentails:
            if sym_ans is not None and _normalize_yesno(sym_ans) != "No":
                return {"score": 0.0, "hallucinated": True, "reason": "symbolic ans != No on negative logic"}
            return {"score": 1.0, "hallucinated": False, "reason": "ok (Z3 negative verified)"}
        if has_nentails:
            return {"score": 0.50, "hallucinated": False, "reason": "missing reachable prefix trace"}
        return {"score": 0.20 if steps else 0.0, "hallucinated": False, "reason": "missing <|s_nentails|> check"}


# --------------------------------------------------------------------------- #
# Family 2: Arithmetic verifier (safe AST re-evaluator + input grounding)
# --------------------------------------------------------------------------- #
_ARITH_FUNCS = {
    "abs": lambda *xs: abs(xs[0]),
    "sqrt": lambda *xs: _exact_sqrt(xs[0]),
    "gcd": lambda *xs: Fraction(math.gcd(*[_as_int(x) for x in xs])),
    "lcm": lambda *xs: Fraction(math.lcm(*[_as_int(x) for x in xs])),
    "min": lambda *xs: min(xs),
    "max": lambda *xs: max(xs),
    "sum": lambda *xs: sum(xs, Fraction(0)),
    "prod": lambda *xs: math.prod(xs, Fraction(1)),
    "fact": lambda *xs: Fraction(math.factorial(_as_int(xs[0]))),
}


def _as_int(x: Fraction) -> int:
    if isinstance(x, Fraction):
        if x.denominator != 1:
            raise ValueError(f"expected integer, got {x}")
        return int(x.numerator)
    return int(x)


def _exact_sqrt(x: Fraction) -> Fraction:
    n = _as_int(x)
    if n < 0:
        raise ValueError("sqrt of negative")
    r = math.isqrt(n)
    if r * r != n:
        raise ValueError(f"non-square sqrt({n})")
    return Fraction(r)


def _metatokens_to_arith_expr(expr: str, floor_div: bool = True) -> str:
    """Convert a meta-token arithmetic expression into a safe Python expression string."""
    s = expr.strip()
    # Replace parens and argument separator inside parens
    s = s.replace(TOK["open"], "(").replace(TOK["close"], ")").replace(TOK["sep"], ",")

    # Prefix function tokens: handle both `<|s_abs|> (x)` and `<|s_abs|> x`
    for fn in ("abs", "sqrt", "gcd", "lcm", "min", "max", "sum", "prod", "fact"):
        tok = TOK[fn]
        # Case 1: already followed by '(' -> fn(
        s = re.sub(re.escape(tok) + r"\s*\(", f"{fn}(", s)
        # Case 2: followed by a single atom (number or identifier, optional unary neg)
        s = re.sub(
            re.escape(tok) + r"\s+((?:" + re.escape(TOK["neg"]) + r"\s*)?-?[A-Za-z0-9_]+)",
            rf"{fn}(\1)",
            s,
        )

    # Unary neg and binary ops
    s = s.replace(TOK["neg"], "-")
    s = s.replace(TOK["add"], " + ")
    s = s.replace(TOK["sub"], " - ")
    s = s.replace(TOK["mul"], " * ")
    s = s.replace(TOK["div"], " // " if floor_div else " / ")
    s = s.replace(TOK["mod"], " % ")
    s = s.replace(TOK["pow"], " ** ")

    # Remove any leftover type annotation tokens
    for drop in ("int", "num", "real", "var", "let", "term"):
        s = s.replace(TOK[drop], " ")
    return s.strip()


def _safe_eval_arith(expr: str, env: dict[str, Fraction], floor_div: bool = True) -> Fraction:
    """Strictly evaluate an arithmetic expression via Python AST over Fractions."""
    py_expr = _metatokens_to_arith_expr(expr, floor_div=floor_div)
    if not py_expr or "<|s_" in py_expr:
        raise ValueError(f"unparsed meta-token in arithmetic expr: {py_expr!r}")
    tree = ast.parse(py_expr, mode="eval")

    def _ev(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"undefined var {node.id!r}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            v = _ev(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return v
            raise ValueError("unsupported unary op")
        if isinstance(node, ast.BinOp):
            l, r = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                if r == 0:
                    raise ValueError("div by zero")
                return l / r
            if isinstance(node.op, ast.FloorDiv):
                if r == 0:
                    raise ValueError("div by zero")
                return Fraction(_as_int(l) // _as_int(r))
            if isinstance(node.op, ast.Mod):
                if r == 0:
                    raise ValueError("mod by zero")
                return Fraction(_as_int(l) % _as_int(r))
            if isinstance(node.op, ast.Pow):
                exp = _as_int(r)
                if abs(exp) > 20:
                    raise ValueError("exponent too large")
                return l ** exp
            raise ValueError("unsupported binary op")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _ARITH_FUNCS.get(node.func.id)
            if fn is None:
                raise ValueError(f"disallowed func {node.func.id!r}")
            args = [_ev(a) for a in node.args]
            return fn(*args)
        raise ValueError(f"disallowed AST node {type(node).__name__}")

    return _ev(tree)


def _extract_literal_ints(text: str) -> set[int]:
    return {int(x) for x in re.findall(r"(?<![A-Za-z_])-?\d+(?![A-Za-z_])", text)}


def _verify_arithmetic(
    sym_part: str,
    verifier: dict,
    sym_ans: str | None,
    task: dict,
    gold_free: bool = False,
) -> dict:
    env: dict[str, Fraction] = {}
    prompt_nums = {int(x) for x in verifier.get("prompt_numbers", [])}
    min_steps = int(verifier.get("min_steps", 2))
    floor_div = verifier.get("div_mode", "floor") == "floor"

    n_valid_steps = 0
    n_invalid_steps = 0
    last_val: Fraction | None = None
    used_prompt_nums: set[int] = set()
    invalid_reason = ""
    first_bad_var: str | None = None

    for raw_line in sym_part.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if any(line.startswith(TOK[k]) for k in ("therefore", "ans", "qed", "goal", "query", "define")):
            continue
        is_given = line.startswith(TOK["given"])
        # Strip leading line tag
        for lead in ("given", "step", "let", "check", "int", "num", "real", "var"):
            if line.startswith(TOK[lead]):
                line = line[len(TOK[lead]):].strip()
        for lead in ("int", "num", "real", "var", "let", "term"):
            if line.startswith(TOK[lead]):
                line = line[len(TOK[lead]):].strip()

        for stmt in _top_level_split(line, TOK["sep"]):
            # Strip any repeated leading markers inside statement
            for lead in ("step", "let", "int", "num", "real", "var"):
                if stmt.startswith(TOK[lead]):
                    stmt = stmt[len(TOK[lead]):].strip()
            if TOK["therefore"] in stmt:
                stmt = stmt.split(TOK["therefore"], 1)[0].strip()
            if not stmt or TOK["ans"] in stmt:
                continue

            # Parse `var <|s_assign|> rhs` or `lhs <|s_eq|> claimed`
            var_name = None
            rhs = stmt
            if TOK["assign"] in stmt:
                lhs, rhs = stmt.split(TOK["assign"], 1)
                lhs_clean = META_RE.sub("", lhs).strip()
                if re.match(r"^[A-Za-z_]\w*$", lhs_clean):
                    var_name = lhs_clean

            if TOK["eq"] in rhs:
                # Could be chained `expr1 <|s_eq|> expr2 <|s_eq|> val`
                parts = [p.strip() for p in rhs.split(TOK["eq"]) if p.strip()]
                if len(parts) < 2:
                    n_invalid_steps += 1
                    if first_bad_var is None and var_name:
                        first_bad_var = var_name
                    invalid_reason = f"malformed eq: {stmt}"
                    continue
                try:
                    # Try floor_div mode first; if exact div requested or needed check cleanly
                    vals = [_safe_eval_arith(p, env, floor_div=floor_div) for p in parts]
                    if all(v == vals[0] for v in vals[1:]):
                        val = vals[-1]
                        if var_name:
                            env[var_name] = val
                        last_val = val
                        n_valid_steps += 1
                        used_prompt_nums |= (_extract_literal_ints(parts[0]) & prompt_nums)
                    else:
                        n_invalid_steps += 1
                        if first_bad_var is None and var_name:
                            first_bad_var = var_name
                        invalid_reason = f"arith mismatch in '{stmt}': {vals}"
                except Exception as e:
                    n_invalid_steps += 1
                    if first_bad_var is None and var_name:
                        first_bad_var = var_name
                    invalid_reason = f"arith eval error in '{stmt}': {e}"
            else:
                # Simple binding (typically in <|s_given|>): `var <|s_assign|> 28`
                try:
                    val = _safe_eval_arith(rhs, env, floor_div=floor_div)
                    if var_name:
                        env[var_name] = val
                    used_prompt_nums |= (_extract_literal_ints(rhs) & prompt_nums)
                    if not is_given:
                        last_val = val
                        n_valid_steps += 1
                except Exception as e:
                    if not is_given:
                        n_invalid_steps += 1
                        if first_bad_var is None and var_name:
                            first_bad_var = var_name
                        invalid_reason = f"binding error in '{stmt}': {e}"

    if n_invalid_steps > 0:
        gf_reason = f"arith_err({first_bad_var})" if (gold_free and first_bad_var) else (invalid_reason or f"{n_invalid_steps} invalid arithmetic steps")
        return {
            "score": 0.0,
            "hallucinated": True,
            "reason": gf_reason if gold_free else (invalid_reason or f"{n_invalid_steps} invalid arithmetic steps"),
            "n_valid_steps": n_valid_steps,
            "n_invalid_steps": n_invalid_steps,
        }

    if n_valid_steps == 0:
        return {"score": 0.0, "hallucinated": False, "reason": "no verified arithmetic steps", "n_valid_steps": 0}

    # Grounding check: ensure trace uses numbers actually from the prompt (anti-fabrication)
    grounding_ok = (not prompt_nums) or (len(used_prompt_nums) >= min(2, len(prompt_nums)))
    if not grounding_ok:
        return {
            "score": 0.15,
            "hallucinated": True,
            "reason": "trace constants not grounded in prompt numbers",
            "n_valid_steps": n_valid_steps,
        }

    sym_frac = _normalize_num_str(sym_ans) if sym_ans is not None else None
    step_coverage = min(1.0, n_valid_steps / max(1, min_steps))

    if gold_free:
        if last_val is None:
            return {"score": 0.0, "hallucinated": False, "reason": "no_computed_value", "n_valid_steps": 0}
        if sym_frac is None:
            return {"score": 0.25 * step_coverage, "hallucinated": False, "reason": "missing_symbolic_answer", "n_valid_steps": n_valid_steps}
        if sym_frac != last_val:
            return {"score": 0.0, "hallucinated": True, "reason": f"arith_ans_mismatch({sym_frac}!={last_val})", "n_valid_steps": n_valid_steps}
        if n_valid_steps >= min_steps:
            return {"score": 1.0, "hallucinated": False, "reason": f"ok (gold-free {n_valid_steps} exact steps)", "n_valid_steps": n_valid_steps}
        return {"score": 0.65 * step_coverage, "hallucinated": False, "reason": "too few intermediate steps", "n_valid_steps": n_valid_steps}

    # Check final computed value matches <|s_ans|> (if present) and gold
    gold_frac = _normalize_num_str(str(task["gold"]))

    if last_val is not None and gold_frac is not None and last_val == gold_frac:
        if sym_frac is not None and sym_frac != last_val:
            return {"score": 0.0, "hallucinated": True, "reason": "last step value != <|s_ans|>"}
        if n_valid_steps >= min_steps:
            return {"score": 1.0, "hallucinated": False, "reason": f"ok ({n_valid_steps} exact steps)"}
        return {"score": 0.65 * step_coverage, "hallucinated": False, "reason": "too few intermediate steps"}

    # Valid intermediate math, but did not reach gold
    return {
        "score": min(0.30, 0.30 * step_coverage),
        "hallucinated": False,
        "reason": f"valid steps ({n_valid_steps}) but last_val={last_val} != gold={gold_frac}",
    }


# --------------------------------------------------------------------------- #
# Family 3: Set Algebra verifier (exact frozenset re-execution)
# --------------------------------------------------------------------------- #
def _parse_set_literal(s: str) -> frozenset:
    s = s.strip()
    if s == TOK["empty"] or s in ("{}", "∅"):
        return frozenset()
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return frozenset()
        elems = []
        for tok in inner.split(","):
            t = tok.strip()
            if not t:
                continue
            if re.match(r"^-?\d+$", t):
                elems.append(int(t))
            else:
                elems.append(t.lower())
        return frozenset(elems)
    raise ValueError(f"not a set literal: {s!r}")


def _eval_set_expr(expr: str, env: dict[str, Any]) -> Any:
    """Recursively evaluate a meta-token set / cardinality / relation expression."""
    s = expr.strip()
    # Strip balanced outer parens (<|s_open|> ... <|s_close|> or (...))
    while True:
        if s.startswith(TOK["open"]) and s.endswith(TOK["close"]):
            inner = s[len(TOK["open"]): -len(TOK["close"])].strip()
            # Check inner stays balanced
            if len(_top_level_split(inner, TOK["sep"])) >= 1:
                depth = 0
                balanced = True
                i = 0
                while i < len(inner):
                    if inner.startswith(TOK["open"], i):
                        depth += 1
                        i += len(TOK["open"])
                    elif inner.startswith(TOK["close"], i):
                        depth -= 1
                        if depth < 0:
                            balanced = False
                            break
                        i += len(TOK["close"])
                    else:
                        i += 1
                if balanced and depth == 0:
                    s = inner
                    continue
        if s.startswith("(") and s.endswith(")"):
            inner = s[1:-1].strip()
            depth = 0
            balanced = True
            for ch in inner:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth < 0:
                        balanced = False
                        break
            if balanced and depth == 0:
                s = inner
                continue
        break

    # Atomic literals & variables
    if s == TOK["true"]:
        return True
    if s == TOK["false"]:
        return False
    if s == TOK["empty"] or (s.startswith("{") and s.endswith("}") and "<|s_" not in s):
        return _parse_set_literal(s)
    if re.match(r"^-?\d+$", s):
        return int(s)
    if re.match(r"^[A-Za-z_]\w*$", s) and s in env:
        return env[s]

    # Binary relational operators (lowest precedence)
    for op_name, fn in (
        ("subset", lambda a, b: a <= b),
        ("psubset", lambda a, b: a < b),
        ("superset", lambda a, b: a >= b),
        ("psuperset", lambda a, b: a > b),
        ("disjoint", lambda a, b: a.isdisjoint(b)),
        ("in", lambda a, b: a in b),
        ("notin", lambda a, b: a not in b),
    ):
        parts = _top_level_split(s, TOK[op_name])
        if len(parts) == 2:
            return fn(_eval_set_expr(parts[0], env), _eval_set_expr(parts[1], env))

    # Binary arithmetic operators on cardinalities/counts (add/sub before mul/pow)
    for op_name, fn in (("add", lambda a, b: a + b), ("sub", lambda a, b: a - b)):
        parts = _top_level_split(s, TOK[op_name])
        if len(parts) >= 2:
            acc = _eval_set_expr(parts[0], env)
            for p in parts[1:]:
                acc = fn(acc, _eval_set_expr(p, env))
            return acc
    for op_name, fn in (("mul", lambda a, b: a * b), ("pow", lambda a, b: a ** b)):
        parts = _top_level_split(s, TOK[op_name])
        if len(parts) >= 2:
            acc = _eval_set_expr(parts[0], env)
            for p in parts[1:]:
                acc = fn(acc, _eval_set_expr(p, env))
            return acc

    # Binary set operators (left-associative at top level)
    for op_name, fn in (
        ("union", lambda a, b: a | b),
        ("inter", lambda a, b: a & b),
        ("diff", lambda a, b: a - b),
        ("symdiff", lambda a, b: a ^ b),
    ):
        parts = _top_level_split(s, TOK[op_name])
        if len(parts) >= 2:
            acc = _eval_set_expr(parts[0], env)
            for p in parts[1:]:
                acc = fn(acc, _eval_set_expr(p, env))
            return acc

    # Unary prefix operators
    if s.startswith(TOK["card"]):
        arg = s[len(TOK["card"]):].strip()
        # Handle <|s_card|> <|s_powerset|> X
        if arg.startswith(TOK["powerset"]):
            inner = _eval_set_expr(arg[len(TOK["powerset"]):].strip(), env)
            return 2 ** len(inner)
        # Handle <|s_card|> <|s_open|> X <|s_cartesian|> Y <|s_close|>
        # (also native literal parens — native-vocab pivot keeps parens literal)
        inner_clean = arg
        if inner_clean.startswith(TOK["open"]) and inner_clean.endswith(TOK["close"]):
            inner_clean = inner_clean[len(TOK["open"]): -len(TOK["close"])].strip()
        elif inner_clean.startswith("(") and inner_clean.endswith(")"):
            inner_clean = inner_clean[1:-1].strip()
        cart_parts = _top_level_split(inner_clean, TOK["cartesian"])
        if len(cart_parts) == 2:
            return len(_eval_set_expr(cart_parts[0], env)) * len(_eval_set_expr(cart_parts[1], env))
        val = _eval_set_expr(arg, env)
        return len(val)

    if s.startswith(TOK["sum"]):
        val = _eval_set_expr(s[len(TOK["sum"]):].strip(), env)
        return sum(val)

    if s.startswith(TOK["disjoint"]):
        arg = s[len(TOK["disjoint"]):].strip()
        if arg.startswith(TOK["open"]) and arg.endswith(TOK["close"]):
            arg = arg[len(TOK["open"]): -len(TOK["close"])].strip()
        elif arg.startswith("(") and arg.endswith(")"):
            arg = arg[1:-1].strip()
        args = _top_level_split(arg, TOK["sep"])
        if len(args) == 2:
            return _eval_set_expr(args[0], env).isdisjoint(_eval_set_expr(args[1], env))

    # Fallback: bare word element for membership `x <|s_in|> S`
    if re.match(r"^[A-Za-z0-9_-]+$", s):
        return s.lower()

    raise ValueError(f"cannot evaluate set expr: {expr!r}")


def _verify_set(
    sym_part: str,
    verifier: dict,
    sym_ans: str | None,
    task: dict,
    gold_free: bool = False,
) -> dict:
    # Seed ground-truth input sets from verifier metadata
    gt_sets = {k: frozenset(v) for k, v in verifier.get("sets", {}).items()}
    env: dict[str, Any] = dict(gt_sets)
    min_steps = int(verifier.get("min_steps", 2))

    n_valid = 0
    n_invalid = 0
    tampered = False
    last_val: Any = None
    invalid_reason = ""
    first_bad_var: str | None = None

    for raw_line in sym_part.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if any(line.startswith(TOK[k]) for k in ("therefore", "ans", "qed", "goal", "query")):
            continue
        is_given = line.startswith(TOK["given"])
        for lead in ("given", "step", "check", "let", "set", "int", "bool"):
            if line.startswith(TOK[lead]):
                line = line[len(TOK[lead]):].strip()
        for lead in ("set", "int", "bool", "var"):
            if line.startswith(TOK[lead]):
                line = line[len(TOK[lead]):].strip()

        for stmt in _top_level_split(line, TOK["sep"]):
            for lead in ("step", "check", "let", "set", "int", "bool"):
                if stmt.startswith(TOK[lead]):
                    stmt = stmt[len(TOK[lead]):].strip()
            if TOK["therefore"] in stmt:
                stmt = stmt.split(TOK["therefore"], 1)[0].strip()
            if not stmt or TOK["ans"] in stmt:
                continue

            var_name = None
            rhs = stmt
            if TOK["assign"] in stmt:
                lhs, rhs = stmt.split(TOK["assign"], 1)
                lhs_clean = META_RE.sub("", lhs).strip()
                if re.match(r"^[A-Za-z_]\w*$", lhs_clean):
                    var_name = lhs_clean

            if TOK["eq"] in rhs:
                parts = [p.strip() for p in rhs.split(TOK["eq"]) if p.strip()]
                if len(parts) < 2:
                    n_invalid += 1
                    if first_bad_var is None and var_name:
                        first_bad_var = var_name
                    invalid_reason = f"malformed set eq: {stmt}"
                    continue
                try:
                    vals = [_eval_set_expr(p, env) for p in parts]
                    if all(v == vals[0] and type(v) is type(vals[0]) for v in vals[1:]):
                        val = vals[-1]
                        if var_name and var_name in gt_sets and val != gt_sets[var_name]:
                            tampered = True
                            first_bad_var = var_name
                            invalid_reason = f"tampered input set {var_name}"
                            break
                        if var_name:
                            env[var_name] = val
                        last_val = val
                        n_valid += 1
                    else:
                        n_invalid += 1
                        if first_bad_var is None and var_name:
                            first_bad_var = var_name
                        invalid_reason = f"set mismatch in '{stmt}': {vals}"
                except Exception as e:
                    n_invalid += 1
                    if first_bad_var is None and var_name:
                        first_bad_var = var_name
                    invalid_reason = f"set eval error in '{stmt}': {e}"
            else:
                # Given binding `A <|s_assign|> {1, 2, 3}`
                try:
                    val = _eval_set_expr(rhs, env)
                    if var_name in gt_sets:
                        if val != gt_sets[var_name]:
                            tampered = True
                            first_bad_var = var_name
                            invalid_reason = f"tampered given set {var_name}"
                            break
                    elif var_name:
                        env[var_name] = val
                        if not is_given:
                            last_val = val
                            n_valid += 1
                except Exception as e:
                    if not is_given:
                        n_invalid += 1
                        if first_bad_var is None and var_name:
                            first_bad_var = var_name
                        invalid_reason = f"set binding error in '{stmt}': {e}"
        if tampered:
            break

    if tampered or n_invalid > 0:
        gf_reason = f"set_err({first_bad_var})" if (gold_free and first_bad_var) else (invalid_reason or "invalid set step")
        return {"score": 0.0, "hallucinated": True, "reason": gf_reason if gold_free else (invalid_reason or "invalid set step"), "n_valid_steps": n_valid}

    if n_valid == 0:
        return {"score": 0.0, "hallucinated": False, "reason": "no verified set steps", "n_valid_steps": 0}

    ans_type = task.get("answer_type", "int")
    cov = min(1.0, n_valid / max(1, min_steps))

    if gold_free:
        if sym_ans is None:
            return {"score": 0.25 * cov, "hallucinated": False, "reason": "missing_symbolic_answer", "n_valid_steps": n_valid}
        if ans_type == "yesno":
            if not isinstance(last_val, bool):
                return {"score": 0.25 * cov, "hallucinated": False, "reason": "last_val_not_bool", "n_valid_steps": n_valid}
            if (_normalize_yesno(sym_ans) == "Yes") != last_val:
                return {"score": 0.0, "hallucinated": True, "reason": "last set bool != <|s_ans|>", "n_valid_steps": n_valid}
        elif ans_type == "int":
            if not isinstance(last_val, int) or isinstance(last_val, bool):
                return {"score": 0.25 * cov, "hallucinated": False, "reason": "last_val_not_int", "n_valid_steps": n_valid}
            if _normalize_num_str(sym_ans) != Fraction(last_val):
                return {"score": 0.0, "hallucinated": True, "reason": "last set count != <|s_ans|>", "n_valid_steps": n_valid}
        if n_valid >= min_steps:
            return {"score": 1.0, "hallucinated": False, "reason": f"ok (gold-free {n_valid} exact set steps)", "n_valid_steps": n_valid}
        return {"score": 0.65 * cov, "hallucinated": False, "reason": "too few intermediate set steps", "n_valid_steps": n_valid}

    gold_matches_last = False
    if ans_type == "yesno" and isinstance(last_val, bool):
        expected_bool = _normalize_yesno(str(task["gold"])) == "Yes"
        gold_matches_last = (last_val is expected_bool)
        if sym_ans is not None and (_normalize_yesno(sym_ans) == "Yes") != last_val:
            return {"score": 0.0, "hallucinated": True, "reason": "last set bool != <|s_ans|>"}
    elif ans_type == "int" and isinstance(last_val, int):
        gold_matches_last = (str(last_val) == str(task["gold"]).strip())
        if sym_ans is not None and _normalize_num_str(sym_ans) != Fraction(last_val):
            return {"score": 0.0, "hallucinated": True, "reason": "last set count != <|s_ans|>"}

    if gold_matches_last and n_valid >= min_steps:
        return {"score": 1.0, "hallucinated": False, "reason": f"ok ({n_valid} exact set steps)"}
    if gold_matches_last:
        return {"score": 0.65 * cov, "hallucinated": False, "reason": "too few intermediate set steps"}
    return {"score": min(0.30, 0.30 * cov), "hallucinated": False, "reason": f"valid set steps but last={last_val}"}


# --------------------------------------------------------------------------- #
# Family 4: Graph verifier (edge faithfulness + optimality + Z3)
# --------------------------------------------------------------------------- #
def _z3_verify_topo_order(nodes: list[str], edges: list[tuple[str, str]], candidate: list[str]) -> bool:
    """Use Z3 Int rank constraints to verify ``candidate`` is a valid topological order."""
    if len(candidate) != len(nodes) or set(candidate) != set(nodes):
        return False
    pos = {n: z3.Int(f"p_{i}") for i, n in enumerate(nodes)}
    s = z3.Solver()
    for idx, n in enumerate(candidate):
        s.add(pos[n] == idx)
    for u, v in edges:
        s.add(pos[u] < pos[v])
    return s.check() == z3.sat


def _extract_step_edges(sym_part: str) -> list[tuple[str, str]]:
    """Extract directed u <|s_impl|> v edges cited on <|s_step|> lines outside <|s_chain|> blocks."""
    chain_re = re.compile(
        re.escape(TOK["chain"]) + r".*?(?:" + re.escape(TOK["end"]) + r"|" + re.escape(TOK["therefore"]) + r"|$)",
        re.DOTALL,
    )
    found: list[tuple[str, str]] = []
    for raw_line in sym_part.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith(TOK["step"]):
            continue
        # Remove <|s_chain|>...<|s_end|> blocks (already verified by _extract_impl_chains)
        line = chain_re.sub(" ", line)
        if TOK["impl"] not in line:
            continue
        line = line[len(TOK["step"]):].strip()
        # Split on BECAUSE:, ;, and & so both `STEP: u -> v ; dist v := ...` and
        # `STEP: p2 := v BECAUSE: u1 -> v & u2 -> v` yield every cited edge cleanly.
        chunks: list[str] = []
        for part in line.split(TOK["because"]):
            for seg in _top_level_split(part, TOK["sep"]):
                chunks.extend(_top_level_split(seg, TOK["and"]))
        for chunk in chunks:
            if TOK["impl"] not in chunk:
                continue
            if TOK["assign"] in chunk:
                chunk = chunk.rsplit(TOK["assign"], 1)[-1].strip()
            nodes = [META_RE.sub("", n).strip() for n in chunk.split(TOK["impl"])]
            nodes = [n for n in nodes if n]
            if len(nodes) >= 2:
                found.extend((nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1))
    return found


def _check_weighted_step_comparisons(sym_part: str) -> tuple[bool, str]:
    """Verify numeric `<` / `>` domination comparisons on weighted graph <|s_step|> lines."""
    for raw_line in sym_part.splitlines():
        line = raw_line.strip()
        if not line.startswith(TOK["step"]):
            continue
        for seg in _top_level_split(line[len(TOK["step"]):].strip(), TOK["sep"]):
            for op_name, cmp_fn in (("lt", lambda a, b: a < b), ("gt", lambda a, b: a > b)):
                tok = TOK[op_name]
                if tok in seg and TOK["impl"] not in seg and TOK["chain"] not in seg:
                    parts = seg.split(tok, 1)
                    l_s = META_RE.sub("", parts[0]).strip()
                    r_s = META_RE.sub("", parts[1]).strip()
                    if re.fullmatch(r"-?\d+", l_s) and re.fullmatch(r"-?\d+", r_s):
                        if not cmp_fn(int(l_s), int(r_s)):
                            return False, f"false cost comparison: {l_s} {op_name} {r_s}"
    return True, ""


def _verify_graph(
    sym_part: str,
    verifier: dict,
    sym_ans: str | None,
    task: dict,
    gold_free: bool = False,
) -> dict:
    sub = task.get("subfamily", "graph_shortest_path")
    chains = _extract_impl_chains(sym_part)
    step_edges = _extract_step_edges(sym_part)

    if sub == "graph_topo_pos":
        nodes = list(verifier["nodes"])
        edges = [tuple(e) for e in verifier["edges"]]
        edge_set = set(edges)
        pos_idx = int(verifier["pos"])  # 1-indexed
        for e in step_edges:
            if e not in edge_set:
                reason = f"hallucinated_edge({e[0]}->{e[1]})" if gold_free else f"hallucinated topo step edge {e}"
                return {"score": 0.0, "hallucinated": True, "reason": reason, "n_valid_steps": 0}
        if not chains:
            return {"score": 0.0, "hallucinated": False, "reason": "no topological <|s_chain|>", "n_valid_steps": 0}
        # Take the longest chain as the proposed topological ordering
        best_edges = max(chains, key=len)
        seq = [best_edges[0][0]] + [b for _, b in best_edges]
        if len(seq) != len(nodes) or set(seq) != set(nodes):
            return {"score": 0.0, "hallucinated": True, "reason": "topological chain not a permutation of nodes", "n_valid_steps": 0}
        if not _z3_verify_topo_order(nodes, edges, seq):
            if gold_free:
                rk = {n: i for i, n in enumerate(seq)}
                bad_e = next(((u, v) for u, v in edges if rk[u] >= rk[v]), None)
                reason = f"topo_violates({bad_e[0]}->{bad_e[1]})" if bad_e else "topo_violates"
            else:
                reason = "topological chain violates prerequisite edge"
            return {"score": 0.0, "hallucinated": True, "reason": reason, "n_valid_steps": 0}
        # Verify any intermediate `p<k> := <node>` placement steps match seq
        for raw_line in sym_part.splitlines():
            line = raw_line.strip()
            if not line.startswith(TOK["step"]) or TOK["chain"] in line:
                continue
            lhs_all = line[len(TOK["step"]):].split(TOK["because"], 1)[0].strip()
            if TOK["assign"] in lhs_all:
                var_s, val_s = lhs_all.split(TOK["assign"], 1)
                var_clean = META_RE.sub("", var_s).strip()
                val_clean = META_RE.sub("", val_s.split(TOK["sep"], 1)[0]).strip()
                m_pk = re.fullmatch(r"p(\d+)", var_clean)
                if m_pk and val_clean in set(nodes):
                    k = int(m_pk.group(1))
                    if not (1 <= k <= len(seq)) or seq[k - 1] != val_clean:
                        return {"score": 0.0, "hallucinated": True, "reason": f"topo step mismatch p{k}={val_clean}", "n_valid_steps": 0}
        if gold_free:
            derived_node = seq[pos_idx - 1]
            if sym_ans is not None and task.get("answer_type") == "choice":
                valid = task.get("valid_choices", "ABCDEF")
                opts = verifier.get("options", [])
                if sym_ans in valid and valid.index(sym_ans) < len(opts) and opts[valid.index(sym_ans)] != derived_node:
                    return {"score": 0.0, "hallucinated": True, "reason": f"ans_mismatch(pos{pos_idx}={derived_node})", "n_valid_steps": len(seq)}
            return {"score": 1.0, "hallucinated": False, "reason": "ok (gold-free Z3 topological order verified)", "n_valid_steps": len(seq)}
        target_node = verifier["target_node"]
        if seq[pos_idx - 1] != target_node:
            return {"score": 0.25, "hallucinated": True, "reason": "valid topo order but wrong position node"}
        # Check symbolic answer agrees with target option
        if sym_ans is not None and task.get("answer_type") == "choice":
            valid = task.get("valid_choices", "ABCDEF")
            opts = verifier.get("options", [])
            if sym_ans in valid and opts[valid.index(sym_ans)] != target_node:
                return {"score": 0.0, "hallucinated": True, "reason": "<|s_ans|> letter != target_node"}
        return {"score": 1.0, "hallucinated": False, "reason": "ok (Z3 topological order verified)"}

    if sub == "graph_shortest_path":
        edges = [tuple(e) for e in verifier["edges"]]
        edge_set = set(edges)
        src, dst = verifier["src"], verifier["dst"]

        for e in step_edges:
            if e not in edge_set:
                reason = f"hallucinated_edge({e[0]}->{e[1]})" if gold_free else f"hallucinated step edge {e}"
                return {"score": 0.0, "hallucinated": True, "reason": reason, "n_valid_steps": 0}

        if not chains:
            return {"score": 0.0, "hallucinated": False, "reason": "no path <|s_chain|>", "n_valid_steps": 0}

        # EVERY edge in EVERY emitted route must exist in the graph (zero hallucinations!)
        for ch in chains:
            for e in ch:
                if e not in edge_set:
                    reason = f"hallucinated_edge({e[0]}->{e[1]})" if gold_free else f"hallucinated graph edge {e}"
                    return {"score": 0.0, "hallucinated": True, "reason": reason, "n_valid_steps": 0}

        # Check Z3 reachability and find shortest valid connected src->dst chain
        best_valid_len = None
        for ch in chains:
            ok, _ = verify_symbolic_chain(edges, ch, src, dst)
            if ok:
                if best_valid_len is None or len(ch) < best_valid_len:
                    best_valid_len = len(ch)

        if best_valid_len is None:
            return {"score": 0.20, "hallucinated": False, "reason": "real edges but no connected src->dst path", "n_valid_steps": 0}
        if gold_free:
            if sym_ans is not None and _normalize_num_str(sym_ans) != Fraction(best_valid_len):
                return {"score": 0.0, "hallucinated": True, "reason": f"hop_mismatch({sym_ans}!={best_valid_len})", "n_valid_steps": best_valid_len}
            return {"score": 1.0, "hallucinated": False, "reason": f"ok (gold-free valid {best_valid_len}-hop path)", "n_valid_steps": best_valid_len}
        opt_hops = int(verifier["opt_hops"])
        if best_valid_len == opt_hops:
            if sym_ans is not None and _normalize_num_str(sym_ans) != Fraction(opt_hops):
                return {"score": 0.0, "hallucinated": True, "reason": "optimal path found but <|s_ans|> != opt_hops"}
            return {"score": 1.0, "hallucinated": False, "reason": f"ok (Z3 optimal {opt_hops}-hop path)"}
        # Valid non-optimal path
        return {"score": 0.45, "hallucinated": False, "reason": f"valid path ({best_valid_len} hops) > opt ({opt_hops})"}

    if sub == "graph_weighted_path":
        w_edges = {(u, v): int(w) for u, v, w in verifier["edges"]}
        unweighted = list(w_edges.keys())
        src, dst = verifier["src"], verifier["dst"]

        for e in step_edges:
            if e not in w_edges:
                reason = f"hallucinated_edge({e[0]}->{e[1]})" if gold_free else f"hallucinated weighted step edge {e}"
                return {"score": 0.0, "hallucinated": True, "reason": reason, "n_valid_steps": 0}

        cmp_ok, cmp_reason = _check_weighted_step_comparisons(sym_part)
        if not cmp_ok:
            return {"score": 0.0, "hallucinated": True, "reason": cmp_reason, "n_valid_steps": 0}

        if not chains:
            return {"score": 0.0, "hallucinated": False, "reason": "no weighted path <|s_chain|>", "n_valid_steps": 0}

        for ch in chains:
            for e in ch:
                if e not in w_edges:
                    reason = f"hallucinated_edge({e[0]}->{e[1]})" if gold_free else f"hallucinated weighted edge {e}"
                    return {"score": 0.0, "hallucinated": True, "reason": reason, "n_valid_steps": 0}

        best_cost = None
        for ch in chains:
            ok, _ = verify_symbolic_chain(unweighted, ch, src, dst)
            if ok:
                cost = sum(w_edges[e] for e in ch)
                if best_cost is None or cost < best_cost:
                    best_cost = cost

        if best_cost is None:
            return {"score": 0.20, "hallucinated": False, "reason": "real edges but no connected src->dst path", "n_valid_steps": 0}
        # Also sanity-check any claimed arithmetic sum on lines containing <|s_add|> and <|s_eq|>
        for line in sym_part.splitlines():
            if TOK["add"] in line and TOK["eq"] in line:
                # Extract trailing `<expr> <|s_eq|> <val>` after <|s_assign|> or <|s_end|>
                seg = line.rsplit(TOK["assign"], 1)[-1] if TOK["assign"] in line else line
                if TOK["eq"] in seg:
                    lhs, rhs = seg.split(TOK["eq"], 1)
                    rhs = rhs.split(TOK["sep"], 1)[0].split(TOK["therefore"], 1)[0].strip()
                    try:
                        lhs_v = _safe_eval_arith(lhs, {}, floor_div=True)
                        rhs_v = _safe_eval_arith(rhs, {}, floor_div=True)
                        if lhs_v != rhs_v:
                            reason = "weight_sum_err" if gold_free else f"wrong path weight sum: {lhs_v} != {rhs_v}"
                            return {"score": 0.0, "hallucinated": True, "reason": reason, "n_valid_steps": 0}
                    except Exception:
                        pass

        if gold_free:
            if sym_ans is not None and _normalize_num_str(sym_ans) != Fraction(best_cost):
                return {"score": 0.0, "hallucinated": True, "reason": "weight_sum_err", "n_valid_steps": len(chains)}
            return {"score": 1.0, "hallucinated": False, "reason": f"ok (gold-free valid path cost={best_cost})", "n_valid_steps": len(chains)}
        opt_cost = int(verifier["opt_cost"])
        if best_cost == opt_cost:
            if sym_ans is not None and _normalize_num_str(sym_ans) != Fraction(opt_cost):
                return {"score": 0.0, "hallucinated": True, "reason": "optimal cost path found but <|s_ans|> != opt_cost"}
            return {"score": 1.0, "hallucinated": False, "reason": f"ok (Z3 optimal cost={opt_cost})"}
        return {"score": 0.45, "hallucinated": False, "reason": f"valid path cost={best_cost} > opt={opt_cost}"}

    return {"score": 0.0, "hallucinated": False, "reason": f"unknown graph subfamily {sub}", "n_valid_steps": 0}


# --------------------------------------------------------------------------- #
# Family 5: Ordering / Constraint Deduction verifier (Z3)
# --------------------------------------------------------------------------- #
def _extract_ordering_chain(sym_part: str) -> list[str]:
    """Extract ordered entity list from `<|s_chain|> E1 <|s_gt|> E2 ... <|s_end|>` (descending: 1=first).

    Selects the longest valid ordering chain (tie-breaking by last) so step-by-step
    traces that build partial subchains before emitting the full total order parse cleanly.
    """
    block_re = re.compile(
        re.escape(TOK["chain"]) + r"(.*?)(?:" + re.escape(TOK["end"]) + r"|" + re.escape(TOK["therefore"]) + r"|\n|$)",
        re.DOTALL,
    )
    candidates = block_re.findall(sym_part)
    # Fallback to any line with >= 2 <|s_gt|> or <|s_lt|>
    if not candidates:
        for line in sym_part.splitlines():
            if line.count(TOK["gt"]) >= 2 or line.count(TOK["lt"]) >= 2:
                candidates.append(line)

    best_seq: list[str] = []
    for blk in candidates:
        seq: list[str] = []
        if TOK["gt"] in blk:
            raw = [META_RE.sub("", x).strip() for x in blk.split(TOK["gt"])]
            seq = [x for x in raw if x]
        elif TOK["lt"] in blk:
            raw = [META_RE.sub("", x).strip() for x in blk.split(TOK["lt"])]
            seq = list(reversed([x for x in raw if x]))  # convert ascending to 1=highest/first
        if len(seq) >= 3 and len(seq) >= len(best_seq):
            best_seq = seq
    return best_seq


def _check_ordering_intermediate_steps(sym_part: str, canon: dict[str, str], rank_map: dict[str, int]) -> tuple[bool, str]:
    """Verify explicit intermediate <|s_step|> deductions against the Z3-verified rank_map.

    Checks derived claims on the LHS of <|s_because|> (E = k, E != k, E in {..},
    E notin {..}, E1 > E2, E1 < E2) so hallucinated intermediate steps are rejected.
    """
    for raw_line in sym_part.splitlines():
        line = raw_line.strip()
        if not line.startswith(TOK["step"]) or TOK["chain"] in line:
            continue
        lhs_part = line[len(TOK["step"]):].split(TOK["because"], 1)[0].strip()
        for clause in _top_level_split(lhs_part, TOK["sep"]):
            if not clause:
                continue
            # E <|s_in|> {k1, k2, ...} or E <|s_notin|> {k1, k2, ...}
            for op_name, want_in in (("in", True), ("notin", False)):
                tok = TOK[op_name]
                if tok in clause:
                    e_raw, s_raw = clause.split(tok, 1)
                    e_clean = META_RE.sub("", e_raw).strip().lower()
                    if e_clean in canon:
                        ent = canon[e_clean]
                        try:
                            dom_set = _parse_set_literal(s_raw.strip())
                            if all(isinstance(v, int) for v in dom_set):
                                actual = rank_map[ent]
                                if (actual in dom_set) != want_in:
                                    return False, f"false ordering step: {ent} {op_name} {sorted(dom_set)} (actual={actual})"
                        except Exception:
                            pass
                    break
            else:
                # E <|s_eq|> k or E <|s_neq|> k
                matched_eq = False
                for op_name, want_eq in (("eq", True), ("neq", False)):
                    tok = TOK[op_name]
                    if tok in clause:
                        e_raw, k_raw = clause.split(tok, 1)
                        e_clean = META_RE.sub("", e_raw).strip().lower()
                        k_clean = META_RE.sub("", k_raw).strip()
                        if e_clean in canon and re.fullmatch(r"\d+", k_clean):
                            ent = canon[e_clean]
                            k_val = int(k_clean)
                            actual = rank_map[ent]
                            if (actual == k_val) != want_eq:
                                return False, f"false ordering step: {ent} {op_name} {k_val} (actual={actual})"
                        matched_eq = True
                        break
                if matched_eq:
                    continue
                # E1 <|s_gt|> E2 or E1 <|s_lt|> E2 (higher rank = smaller position number)
                for op_name, check_fn in (("gt", lambda a, b: a < b), ("lt", lambda a, b: a > b)):
                    tok = TOK[op_name]
                    if tok in clause:
                        a_raw, b_raw = clause.split(tok, 1)
                        a_c = META_RE.sub("", a_raw).strip().lower()
                        b_c = META_RE.sub("", b_raw).strip().lower()
                        if a_c in canon and b_c in canon:
                            ea, eb = canon[a_c], canon[b_c]
                            if not check_fn(rank_map[ea], rank_map[eb]):
                                return False, f"false ordering step: {ea} {op_name} {eb}"
                        break
    return True, ""


def check_ordering_constraints_z3(entities: list[str], constraints: list[dict], candidate_order: list[str]) -> tuple[int, int]:
    """Verify each puzzle constraint against ``candidate_order`` (rank 1..N) using Z3.

    Returns (n_satisfied, n_total).
    """
    rank_map = {e: i + 1 for i, e in enumerate(candidate_order)}
    n = len(entities)
    zpos = {e: z3.Int(f"r_{i}") for i, e in enumerate(entities)}
    base_asserts = [zpos[e] == rank_map[e] for e in entities]

    sat_count = 0
    for c in constraints:
        s = z3.Solver()
        s.add(base_asserts)
        kind = c["type"]
        if kind == "above":
            s.add(zpos[c["a"]] < zpos[c["b"]])  # rank 1 = highest/first
        elif kind == "adj_above":
            s.add(zpos[c["a"]] + 1 == zpos[c["b"]])
        elif kind == "pos":
            s.add(zpos[c["a"]] == int(c["pos"]))
        elif kind == "not_pos":
            s.add(zpos[c["a"]] != int(c["pos"]))
        elif kind == "not_extreme":
            s.add(zpos[c["a"]] != 1, zpos[c["a"]] != n)
        elif kind == "between":
            # `a` higher than `b`, with exactly `gap` items strictly between
            s.add(zpos[c["b"]] - zpos[c["a"]] == int(c["gap"]) + 1)
        else:
            raise ValueError(f"unknown constraint type {kind!r}")
        if s.check() == z3.sat:
            sat_count += 1
    return sat_count, len(constraints)


def _format_ordering_clue_tag(c: dict) -> str:
    kind = c["type"]
    if kind == "above":
        return f"above({c['a']},{c['b']})"
    if kind == "adj_above":
        return f"adj({c['a']},{c['b']})"
    if kind == "pos":
        return f"pos({c['a']}={c['pos']})"
    if kind == "not_pos":
        return f"not_pos({c['a']}!={c['pos']})"
    if kind == "not_extreme":
        return f"not_extreme({c['a']})"
    if kind == "between":
        return f"between({c['a']},{c['b']},{c['gap']})"
    return kind


def _first_violated_ordering_clue(entities: list[str], constraints: list[dict], candidate_order: list[str]) -> str:
    rank_map = {e: i + 1 for i, e in enumerate(candidate_order)}
    n = len(entities)
    for c in constraints:
        k = c["type"]
        ok = True
        if k == "above":
            ok = rank_map[c["a"]] < rank_map[c["b"]]
        elif k == "adj_above":
            ok = rank_map[c["a"]] + 1 == rank_map[c["b"]]
        elif k == "pos":
            ok = rank_map[c["a"]] == int(c["pos"])
        elif k == "not_pos":
            ok = rank_map[c["a"]] != int(c["pos"])
        elif k == "not_extreme":
            ok = rank_map[c["a"]] not in (1, n)
        elif k == "between":
            ok = rank_map[c["b"]] - rank_map[c["a"]] == int(c["gap"]) + 1
        if not ok:
            return _format_ordering_clue_tag(c)
    return "clue"


def _verify_ordering(
    sym_part: str,
    verifier: dict,
    sym_ans: str | None,
    task: dict,
    gold_free: bool = False,
) -> dict:
    entities = list(verifier["entities"])
    canon = {e.lower(): e for e in entities}
    raw_seq = _extract_ordering_chain(sym_part)
    if not raw_seq:
        return {"score": 0.0, "hallucinated": False, "reason": "no ordering <|s_chain|>", "n_valid_steps": 0}

    seq = [canon.get(x.lower(), x) for x in raw_seq]
    if len(seq) != len(entities) or set(seq) != set(entities):
        return {"score": 0.0, "hallucinated": True, "reason": f"ordering chain not a permutation of {len(entities)} entities", "n_valid_steps": 0}

    constraints = verifier["constraints"]
    sat_n, tot_n = check_ordering_constraints_z3(entities, constraints, seq)
    if sat_n < tot_n:
        if gold_free:
            clue_tag = _first_violated_ordering_clue(entities, constraints, seq)
            reason = f"order_violates({tot_n - sat_n}/{tot_n}:{clue_tag})"
        else:
            reason = f"ordering violates {tot_n - sat_n}/{tot_n} constraints"
        return {
            "score": 0.25 * (sat_n / max(1, tot_n)),
            "hallucinated": True,
            "reason": reason,
            "n_valid_steps": sat_n,
        }

    pos = int(verifier["pos"])  # 1-indexed
    if not gold_free:
        target_entity = verifier["target_entity"]
        if seq[pos - 1] != target_entity:
            return {"score": 0.0, "hallucinated": True, "reason": "valid ordering mismatch with target"}
    else:
        target_entity = seq[pos - 1]

    rank_map = {e: i + 1 for i, e in enumerate(seq)}
    step_ok, step_reason = _check_ordering_intermediate_steps(sym_part, canon, rank_map)
    if not step_ok:
        return {"score": 0.0, "hallucinated": True, "reason": step_reason, "n_valid_steps": 0}

    if sym_ans is not None and task.get("answer_type") == "choice":
        valid = task.get("valid_choices", "ABCDE")
        opts = verifier.get("options", [])
        if sym_ans in valid and valid.index(sym_ans) < len(opts) and opts[valid.index(sym_ans)] != target_entity:
            return {"score": 0.0, "hallucinated": True, "reason": "<|s_ans|> letter != ordered entity", "n_valid_steps": tot_n}

    tag = "gold-free Z3 verified" if gold_free else "Z3 verified"
    return {"score": 1.0, "hallucinated": False, "reason": f"ok ({tag} {sat_n}/{tot_n} constraints)", "n_valid_steps": tot_n}


# --------------------------------------------------------------------------- #
# Family 6: Disjunctive / Case-Split verifier (Z3 FOL + propositional)
# --------------------------------------------------------------------------- #
def _z3_disjunctive_solver(
    facts: list[tuple[str, str]],
    disjunctions: list[dict],
    negations: list[tuple[str | None, str]],
    mode: str,
):
    """Build a Z3 solver and predicate/bool accessor for a disjunctive task."""
    s = z3.Solver()
    if mode == "predicate":
        U = z3.DeclareSort("U")
        preds: dict[str, Any] = {}

        def P(name: str):
            if name not in preds:
                preds[name] = z3.Function(name, U, z3.BoolSort())
            return preds[name]

        for i, (a, b) in enumerate(facts):
            x = z3.Const(f"xf_{i}", U)
            s.add(z3.ForAll([x], z3.Implies(P(a)(x), P(b)(x))))
        for i, d in enumerate(disjunctions):
            x = z3.Const(f"xd_{i}", U)
            ors = z3.Or([P(br)(x) for br in d["branches"]])
            if d.get("src"):
                s.add(z3.ForAll([x], z3.Implies(P(d["src"])(x), ors)))
            else:
                s.add(z3.ForAll([x], ors))
        for i, (u, v) in enumerate(negations):
            x = z3.Const(f"xn_{i}", U)
            if u:
                s.add(z3.ForAll([x], z3.Implies(P(u)(x), z3.Not(P(v)(x)))))
            else:
                s.add(z3.ForAll([x], z3.Not(P(v)(x))))
        return s, U, P

    # Propositional mode
    bvars: dict[str, Any] = {}

    def B(name: str):
        if name not in bvars:
            bvars[name] = z3.Bool(name)
        return bvars[name]

    for a, b in facts:
        s.add(z3.Implies(B(a), B(b)))
    for d in disjunctions:
        ors = z3.Or([B(br) for br in d["branches"]])
        if d.get("src"):
            s.add(z3.Implies(B(d["src"]), ors))
        else:
            s.add(ors)
    for u, v in negations:
        if u:
            s.add(z3.Implies(B(u), z3.Not(B(v))))
        else:
            s.add(z3.Not(B(v)))
    return s, None, B


def _z3_disjunctive_entails(
    facts: list[tuple[str, str]],
    disjunctions: list[dict],
    negations: list[tuple[str | None, str]],
    start: str,
    target: str,
    mode: str,
) -> bool:
    s, U, sym = _z3_disjunctive_solver(facts, disjunctions, negations, mode)
    if mode == "predicate":
        xq = z3.Const("xq", U)
        s.add(z3.Exists([xq], z3.And(sym(start)(xq), z3.Not(sym(target)(xq)))))
    else:
        s.add(z3.Not(sym(target)))
    return s.check() == z3.unsat


def _z3_disjunctive_branch_contra(
    facts: list[tuple[str, str]],
    disjunctions: list[dict],
    negations: list[tuple[str | None, str]],
    start: str,
    branch: str,
    mode: str,
) -> bool:
    """True iff assuming `branch` (for a `start` entity in predicate mode) is Z3-UNSAT."""
    s, U, sym = _z3_disjunctive_solver(facts, disjunctions, negations, mode)
    if mode == "predicate":
        xc = z3.Const("xc", U)
        s.add(z3.Exists([xc], z3.And(sym(start)(xc), sym(branch)(xc))))
    else:
        s.add(sym(branch))
    return s.check() == z3.unsat


def _verify_disjunctive(
    sym_part: str,
    verifier: dict,
    sym_ans: str | None,
    task: dict,
    gold_free: bool = False,
) -> dict:
    mode = verifier.get("mode", "predicate")
    facts = [tuple(p) for p in verifier.get("facts", [])]
    fact_set = set(facts)
    disjunctions = list(verifier.get("disjunctions", []))
    negations = [(p[0], p[1]) for p in verifier.get("negations", [])]
    start = verifier.get("start", "")

    if not gold_free:
        target = verifier.get("target", "")
        entailed_flag = bool(verifier.get("entailed", True))
        # 1. Confirm Z3 ground truth matches verifier metadata
        z3_ent = _z3_disjunctive_entails(facts, disjunctions, negations, start, target, mode)
        if z3_ent != entailed_flag:
            return {"score": 0.0, "hallucinated": True, "reason": "disjunctive Z3 metadata inconsistency"}

    # 2. Every <|s_chain|> edge anywhere in sym_part MUST be a real premise fact
    all_chains = _extract_impl_chains(sym_part)
    for ch in all_chains:
        for e in ch:
            if e not in fact_set:
                reason = f"hallucinated_edge({e[0]}->{e[1]})" if gold_free else f"hallucinated implication {e}"
                return {"score": 0.0, "hallucinated": True, "reason": reason, "n_valid_steps": 0}
        for i in range(1, len(ch)):
            if ch[i][0] != ch[i - 1][1]:
                return {"score": 0.0, "hallucinated": True, "reason": "disconnected <|s_chain|>", "n_valid_steps": 0}

    # 3. Parse SPLIT: blocks and their associated CASE: lines
    if TOK["split"] not in sym_part or TOK["case"] not in sym_part:
        return {"score": 0.15 if all_chains else 0.0, "hallucinated": False, "reason": "missing SPLIT:/CASE: case split", "n_valid_steps": 0}

    disj_lookup = []
    for d in disjunctions:
        disj_lookup.append((d.get("src"), frozenset(d["branches"])))

    split_blocks: list[dict] = []
    cur_block: dict | None = None
    prefix_chains: list[list[tuple[str, str]]] = []

    for raw_line in sym_part.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(TOK["split"]):
            rest = line[len(TOK["split"]):].split(TOK["sep"], 1)[0].strip()
            split_src = None
            if TOK["impl"] in rest:
                src_s, rhs_s = rest.split(TOK["impl"], 1)
                split_src = META_RE.sub("", src_s).strip() or None
            else:
                rhs_s = rest
            branches = [META_RE.sub("", x).strip() for x in rhs_s.split(TOK["or"])]
            branches = [b for b in branches if b]
            if len(branches) < 2:
                return {"score": 0.0, "hallucinated": True, "reason": f"malformed SPLIT: {line}", "n_valid_steps": 0}
            bset = frozenset(branches)
            matched = None
            for d_src, d_bset in disj_lookup:
                if d_bset == bset and (
                    d_src == split_src
                    or (split_src is None and mode == "predicate" and d_src == start)
                ):
                    matched = (d_src, d_bset)
                    break
            if matched is None:
                return {"score": 0.0, "hallucinated": True, "reason": f"hallucinated SPLIT disjunction {branches}", "n_valid_steps": 0}
            # If predicate split source != start, require a valid prefix chain start -> ... -> split_src
            eff_src = matched[0]
            if mode == "predicate" and eff_src and eff_src != start:
                has_prefix = any(
                    ch and ch[0][0] == start and ch[-1][1] == eff_src
                    for ch in prefix_chains
                )
                if not has_prefix:
                    return {"score": 0.0, "hallucinated": True, "reason": f"unjustified split source {eff_src}", "n_valid_steps": 0}
            cur_block = {"src": eff_src, "branches": list(branches), "cases": {}}
            split_blocks.append(cur_block)
        elif line.startswith(TOK["case"]):
            if cur_block is None:
                return {"score": 0.0, "hallucinated": True, "reason": "CASE: before SPLIT:", "n_valid_steps": 0}
            rest = line[len(TOK["case"]):].strip()
            segs = _top_level_split(rest, TOK["sep"])
            if not segs:
                return {"score": 0.0, "hallucinated": True, "reason": "empty CASE:", "n_valid_steps": 0}
            toks0 = re.findall(r"[A-Za-z0-9_-]+", META_RE.sub(" ", segs[0]))
            if not toks0:
                return {"score": 0.0, "hallucinated": True, "reason": f"missing branch term in {line}", "n_valid_steps": 0}
            br = toks0[0]
            if br not in cur_block["branches"]:
                return {"score": 0.0, "hallucinated": True, "reason": f"hallucinated CASE branch {br}", "n_valid_steps": 0}
            line_chains = _extract_impl_chains(rest)
            end_term = br
            if line_chains:
                ch = line_chains[0]
                for e in ch:
                    if e not in fact_set:
                        reason = f"hallucinated_edge({e[0]}->{e[1]})" if gold_free else f"hallucinated CASE implication {e}"
                        return {"score": 0.0, "hallucinated": True, "reason": reason, "n_valid_steps": 0}
                for i in range(1, len(ch)):
                    if ch[i][0] != ch[i - 1][1]:
                        return {"score": 0.0, "hallucinated": True, "reason": f"disconnected CASE {br} chain", "n_valid_steps": 0}
                if ch[0][0] != br:
                    return {"score": 0.0, "hallucinated": True, "reason": f"CASE {br} chain starts at {ch[0][0]}", "n_valid_steps": 0}
                end_term = ch[-1][1]
            is_contra = TOK["contra"] in rest
            if is_contra:
                if not _z3_disjunctive_branch_contra(facts, disjunctions, negations, start, br, mode):
                    reason = f"false_contra({br})" if gold_free else f"false CONTRA on satisfiable branch {br}"
                    return {"score": 0.0, "hallucinated": True, "reason": reason, "n_valid_steps": 0}
            cur_block["cases"][br] = {"end": end_term, "contra": is_contra, "line": rest}
        elif not line.startswith((TOK["given"], TOK["check"], TOK["therefore"], TOK["ans"])):
            # Track chains before SPLIT: (e.g. STEP: CHAIN: start -> ... -> split_src END)
            line_chains = _extract_impl_chains(line)
            if line_chains:
                prefix_chains.extend(line_chains)

    if not split_blocks:
        return {"score": 0.0, "hallucinated": False, "reason": "no parsed SPLIT: blocks", "n_valid_steps": 0}

    # 4. Check case completeness across every SPLIT: block
    total_branches = sum(len(blk["branches"]) for blk in split_blocks)
    covered_branches = sum(len(blk["cases"]) for blk in split_blocks)
    for blk in split_blocks:
        missing = [b for b in blk["branches"] if b not in blk["cases"]]
        if missing:
            if gold_free:
                return {
                    "score": 0.0,
                    "hallucinated": True,
                    "reason": f"missing_case({missing[0]})",
                    "n_valid_steps": covered_branches,
                }
            return {
                "score": min(0.55, 0.55 * (covered_branches / max(1, total_branches))),
                "hallucinated": False,
                "reason": f"incomplete case split: missing {missing}",
            }

    final_blk = split_blocks[-1]

    if gold_free:
        surviving = [(br, info) for br, info in final_blk["cases"].items() if not info["contra"]]
        if not surviving:
            return {"score": 0.0, "hallucinated": True, "reason": "all_branches_contra", "n_valid_steps": 0}
        ans_type = task.get("answer_type", "yesno")
        if ans_type == "choice":
            opts = verifier.get("options", [])
            valid = task.get("valid_choices", "ABCDE")
            if sym_ans is None or sym_ans not in valid or valid.index(sym_ans) >= len(opts):
                return {"score": 0.25, "hallucinated": False, "reason": "missing_valid_option", "n_valid_steps": len(surviving)}
            claimed_target = opts[valid.index(sym_ans)]
            for br, info in surviving:
                if info["end"] != claimed_target:
                    return {"score": 0.0, "hallucinated": True, "reason": f"branch_mismatch({br}!={claimed_target})", "n_valid_steps": len(surviving)}
            return {"score": 1.0, "hallucinated": False, "reason": "ok (gold-free Z3 case-split MC verified)", "n_valid_steps": len(surviving)}

        q_target = verifier.get("query_target", "")
        yn = _normalize_yesno(sym_ans)
        if yn == "Yes":
            if q_target:
                for br, info in surviving:
                    if info["end"] != q_target:
                        return {"score": 0.0, "hallucinated": True, "reason": f"branch_mismatch({br}!={q_target})", "n_valid_steps": len(surviving)}
                return {"score": 1.0, "hallucinated": False, "reason": "ok (gold-free Z3 case-split Yes verified)", "n_valid_steps": len(surviving)}
            ends = {info["end"] for _, info in surviving}
            if len(ends) == 1:
                return {"score": 1.0, "hallucinated": False, "reason": "ok (gold-free Z3 case-split converged)", "n_valid_steps": len(surviving)}
            return {"score": 0.0, "hallucinated": True, "reason": "branches_diverge", "n_valid_steps": len(surviving)}
        if yn == "No":
            if q_target:
                if _z3_disjunctive_entails(facts, disjunctions, negations, start, q_target, mode):
                    return {"score": 0.0, "hallucinated": True, "reason": "false_non_entailment", "n_valid_steps": len(surviving)}
                if not any(info["end"] != q_target for _, info in surviving):
                    return {"score": 0.0, "hallucinated": True, "reason": "all_surviving_reach_target", "n_valid_steps": len(surviving)}
            has_nentails = (TOK["nentails"] in sym_part or TOK["false"] in sym_part)
            if not has_nentails:
                return {"score": 0.40, "hallucinated": False, "reason": "missing_nentails_marker", "n_valid_steps": len(surviving)}
            return {"score": 1.0, "hallucinated": False, "reason": "ok (gold-free Z3 negative case-split verified)", "n_valid_steps": len(surviving)}
        return {"score": 0.0, "hallucinated": False, "reason": "missing_symbolic_answer", "n_valid_steps": len(surviving)}

    if entailed_flag:
        # Every branch in the final split must either be Z3-verified CONTRA or reach `target`
        n_reached = 0
        for br in final_blk["branches"]:
            info = final_blk["cases"][br]
            if info["contra"]:
                continue
            if info["end"] != target:
                return {
                    "score": 0.45,
                    "hallucinated": False,
                    "reason": f"branch {br} ends at {info['end']} != {target}",
                }
            n_reached += 1
        if n_reached == 0:
            return {"score": 0.0, "hallucinated": True, "reason": "all branches marked CONTRA"}

        # Check symbolic answer consistency
        ans_type = task.get("answer_type", "yesno")
        if sym_ans is not None:
            if ans_type == "choice":
                opts = verifier.get("options", [])
                valid = task.get("valid_choices", "ABCDE")
                if sym_ans in valid and opts[valid.index(sym_ans)] != target:
                    return {"score": 0.0, "hallucinated": True, "reason": "case-split target != <|s_ans|> option"}
            elif ans_type == "yesno" and _normalize_yesno(sym_ans) != "Yes":
                return {"score": 0.0, "hallucinated": True, "reason": "case-split entails target but <|s_ans|> != Yes"}
        return {"score": 1.0, "hallucinated": False, "reason": "ok (Z3 case-split verified)"}

    # Negative disjunctive entailment: at least one surviving branch fails to reach target
    surviving_miss = any(
        (not info["contra"]) and (info["end"] != target)
        for info in final_blk["cases"].values()
    )
    has_nentails = (TOK["nentails"] in sym_part or TOK["false"] in sym_part)
    if not surviving_miss:
        return {"score": 0.0, "hallucinated": True, "reason": "negative task but all surviving branches claimed target"}
    if not has_nentails:
        return {"score": 0.40, "hallucinated": False, "reason": "missing <|s_nentails|> or <|s_false|>"}
    if sym_ans is not None and _normalize_yesno(sym_ans) != "No":
        return {"score": 0.0, "hallucinated": True, "reason": "symbolic ans != No on negative disjunctive"}
    return {"score": 1.0, "hallucinated": False, "reason": "ok (Z3 negative case-split verified)"}


# --------------------------------------------------------------------------- #
# Format, compactness, bypass & spam scoring
# --------------------------------------------------------------------------- #
def _score_format(sym_part: str, nl_part: str, completion: str, family: str, sym_ans: str | None, nl_ans: str | None) -> tuple[float, dict]:
    found_tokens = [tok for tok in META_RE.findall(sym_part) if tok in META_SET]
    unique_tokens = set(found_tokens)
    n_meta = len(found_tokens)

    # 1. Opens cleanly in the symbolic channel (meta-token within first 24 chars of sym_part)
    first_meta = META_RE.search(sym_part)
    opens_symbolic = first_meta is not None and first_meta.start() <= 24

    # 2. Uses >= 2 distinct domain-appropriate meta-tokens
    dom_hits = len(unique_tokens & DOMAIN_OPS.get(family, set()))
    has_domain_ops = dom_hits >= 1 and len(unique_tokens) >= 2

    # 3. Clean symbolic termination (<|s_ans|> present and <|s_qed|> or <|s_end|>)
    clean_close = (TOK["ans"] in sym_part and sym_ans is not None and (TOK["qed"] in sym_part or TOK["end"] in sym_part))

    # 4. Concise NL answer after symbolic block (<= 40 words)
    nl_words = len(re.findall(r"[A-Za-z0-9]+", META_RE.sub(" ", nl_part))) if nl_part else 0
    concise_nl = (nl_ans is not None) and (1 <= nl_words <= 40)

    fmt = (
        0.25 * float(opens_symbolic)
        + 0.25 * float(has_domain_ops)
        + 0.25 * float(clean_close)
        + 0.25 * float(concise_nl)
    )
    info = {
        "n_meta": n_meta,
        "n_unique_meta": len(unique_tokens),
        "opens_symbolic": opens_symbolic,
        "has_domain_ops": has_domain_ops,
        "clean_close": clean_close,
        "concise_nl": concise_nl,
        "nl_words": nl_words,
    }
    return fmt, info


def _score_compactness_and_penalties(
    sym_part: str,
    completion: str,
    proc_score: float,
    hallucinated: bool,
    task: dict,
) -> tuple[float, float, float, float, dict]:
    """Compute (compactness, bypass_penalty, hallucination_penalty, spam_penalty, stats)."""
    found_tokens = [tok for tok in META_RE.findall(sym_part) if tok in META_SET]
    n_meta = len(found_tokens)

    # Count English prose filler words inside the reasoning block (excluding entity/var identifiers)
    stripped = META_RE.sub(" ", sym_part)
    words = re.findall(r"[A-Za-z]+", stripped)
    prose_words = [w.lower() for w in words if w.lower() in _PROSE_STOPWORDS]
    n_prose = len(prose_words)
    n_total_units = max(1, n_meta + len(re.findall(r"[A-Za-z0-9_]+", stripped)))

    # Symbolic density: penalizes stuffing prose inside the symbolic block
    prose_frac = n_prose / n_total_units
    sym_density = max(0.0, min(1.0, 1.0 - 2.5 * prose_frac)) if n_meta >= 2 else 0.0

    # Length efficiency against per-task target budget
    gold_budget = max(25, int(task.get("gold_word_budget", 60)))
    target_budget = int(1.6 * gold_budget)
    len_units = n_meta + len(re.findall(r"[A-Za-z0-9_]+", stripped))
    if len_units <= target_budget:
        len_eff = 1.0
    else:
        len_eff = max(0.0, 1.0 - (len_units - target_budget) / (2.0 * target_budget))

    # Gated compactness: zero bonus unless process is actually valid (>= 0.5)
    comp_score = (0.5 * sym_density + 0.5 * len_eff) if proc_score >= 0.5 else 0.0

    # NL-bypass penalty: triggers on verbose English reasoning without verified symbolic steps
    full_words = len(re.findall(r"[A-Za-z]+", META_RE.sub(" ", completion)))
    bypass_penalty = 0.0
    if (n_meta < 3 and full_words >= 18) or (proc_score < 0.2 and n_prose >= 22):
        bypass_penalty = min(0.30, 0.15 + 0.002 * max(full_words, n_prose))

    # Hallucination / error penalty: explicit negative signal for invented edges / wrong math
    hall_penalty = 0.20 if hallucinated else 0.0

    # Anti-spam / repetition loop penalty
    spam_penalty = 0.0
    # (a) Literally adjacent identical meta-tokens with no operands between them (>=3 in a row)
    if re.search(r"(<\|s_[a-z]+\|>)(?:\s*\1){2,}", sym_part):
        spam_penalty += 0.25

    # (b) Excessive meta-token stuffing (> 3.5x gold count + 25)
    gold_meta = max(6, int(task.get("gold_meta_count", 16)))
    if n_meta > int(3.5 * gold_meta) + 25:
        spam_penalty += 0.15

    # (c) 4-gram repetition loop detection over full completion
    all_toks = re.findall(r"<\|s_[a-z]+\|>|[A-Za-z0-9_]+", completion)
    if len(all_toks) >= 24:
        ngrams = [tuple(all_toks[i: i + 4]) for i in range(len(all_toks) - 3)]
        dup_ratio = 1.0 - (len(set(ngrams)) / len(ngrams))
        if dup_ratio > 0.45:
            spam_penalty += 0.25
    spam_penalty = min(0.35, spam_penalty)

    stats = {
        "n_prose_words": n_prose,
        "len_units": len_units,
        "target_budget": target_budget,
        "sym_density": round(sym_density, 4),
        "len_eff": round(len_eff, 4),
    }
    return comp_score, bypass_penalty, hall_penalty, spam_penalty, stats


# --------------------------------------------------------------------------- #
# Main reward entry point
# --------------------------------------------------------------------------- #
def score_completion(prompt: str, completion: str, task: dict) -> dict:
    """Compute scalar RLVR reward and detailed verifiable sub-scores.

    Args:
        prompt: The NL question prompt shown to the model.
        completion: Raw decoded model completion (decoded with ``skip_special_tokens=False``).
        task: Task record containing ``family``, ``subfamily``, ``answer_type``,
              ``gold``, ``verifier``, and optional budget metadata.

    Returns:
        Dict with ``reward`` (float in [-0.5, 1.0]) and detailed sub-scores/diagnostics.
    """
    if not completion or not completion.strip():
        return {
            "reward": -0.25,
            "answer_score": 0.0,
            "ans_consistent": False,
            "process_score": 0.0,
            "format_score": 0.0,
            "compactness_score": 0.0,
            "bypass_penalty": 0.0,
            "hallucination_penalty": 0.0,
            "spam_penalty": 0.0,
            "pred_sym": None,
            "pred_nl": None,
            "process_reason": "empty completion",
        }

    family = task["family"]
    ans_type = task.get("answer_type", "int")
    valid_choices = task.get("valid_choices", "ABCDEF")
    gold = str(task["gold"])

    sym_part, nl_part, used_think = split_reasoning_and_nl(completion)
    sym_ans = extract_symbolic_answer(sym_part, ans_type, valid_choices)
    nl_ans, _ = extract_nl_answer(nl_part, clean_completion(completion), ans_type, valid_choices)

    # Answer correctness & symbolic/NL consistency
    final_pred = nl_ans if nl_ans is not None else sym_ans
    ans_correct = _answers_equal(final_pred, gold, ans_type)
    if sym_ans is not None and nl_ans is not None:
        ans_consistent = _answers_equal(sym_ans, nl_ans, ans_type)
    elif sym_ans is not None:
        ans_consistent = True
    else:
        ans_consistent = False  # no symbolic answer emitted

    if ans_correct:
        answer_score = 1.0 if (sym_ans is None or ans_consistent) else 0.5
    else:
        answer_score = 0.0

    # Family-specific deterministic process verification (strip post-ANS halting fork)
    verify_sym = _strip_halting_fork_meta(sym_part)
    verifier = task.get("verifier") or {}
    if family == "logic":
        # Fallback parser if called directly on raw ProntoQA prompt without verifier dict
        if not verifier and prompt:
            from eval.symbolic import parse_logic, parse_logic_mc
            facts, start = parse_logic_mc(prompt)
            if start is not None:
                verifier = {"facts": facts, "start": start, "target": task.get("target", ""), "entailed": True}
            else:
                facts, q = parse_logic(prompt)
                if q is not None:
                    verifier = {"facts": facts, "start": q[0], "target": q[1], "entailed": entails(facts, q)}
        proc = _verify_logic(verify_sym, verifier, sym_ans, task)
    elif family == "arithmetic":
        proc = _verify_arithmetic(verify_sym, verifier, sym_ans, task)
    elif family == "set":
        proc = _verify_set(verify_sym, verifier, sym_ans, task)
    elif family == "graph":
        proc = _verify_graph(verify_sym, verifier, sym_ans, task)
    elif family == "ordering":
        proc = _verify_ordering(verify_sym, verifier, sym_ans, task)
    elif family == "disjunctive":
        proc = _verify_disjunctive(verify_sym, verifier, sym_ans, task)
    else:
        proc = {"score": 0.0, "hallucinated": False, "reason": f"unknown family {family!r}"}

    proc_score = float(proc["score"])
    hallucinated = bool(proc.get("hallucinated", False))

    # If symbolic answer explicitly disagrees with NL answer, zero process credit & penalize
    if sym_ans is not None and nl_ans is not None and not ans_consistent:
        proc_score = 0.0
        hallucinated = True

    fmt_score, fmt_info = _score_format(sym_part, nl_part, completion, family, sym_ans, nl_ans)
    comp_score, bypass_pen, hall_pen, spam_pen, comp_stats = _score_compactness_and_penalties(
        sym_part, clean_completion(completion), proc_score, hallucinated, task
    )

    raw_reward = (
        W_ANS * answer_score
        + W_PROC * proc_score
        + W_FMT * fmt_score
        + W_COMP * comp_score
        - bypass_pen
        - hall_pen
        - spam_pen
    )

    # Anti-hacking cap: wrong answers can NEVER exceed 0.25 even with valid partial chains
    if not ans_correct:
        raw_reward = min(raw_reward, 0.25)

    reward = max(-0.50, min(1.00, round(raw_reward, 4)))
    return {
        "reward": reward,
        "answer_score": round(answer_score, 4),
        "ans_correct": ans_correct,
        "ans_consistent": ans_consistent,
        "process_score": round(proc_score, 4),
        "format_score": round(fmt_score, 4),
        "compactness_score": round(comp_score, 4),
        "bypass_penalty": round(bypass_pen, 4),
        "hallucination_penalty": round(hall_pen, 4),
        "spam_penalty": round(spam_pen, 4),
        "pred_sym": sym_ans,
        "pred_nl": nl_ans,
        "used_think": used_think,
        "process_reason": proc.get("reason", ""),
        **fmt_info,
        **comp_stats,
    }


def score_routing(prompt: str, completion: str, task: dict) -> dict:
    """Inverted channel reward for NON-symbolic tasks (factual/knowledge MC).

    Rewards a correct NL answer and penalizes ANY meta-token use, teaching the
    routing boundary: factual MC -> native NL, not symbolic. Returns the same
    key shape as score_completion so the trainer can mix task types.
    """
    n_meta = len(META_RE.findall(completion))
    clean = META_RE.sub(" ", completion).strip()
    gold = str(task["gold"]).upper()
    pred = extract_choice(clean, valid=task.get("valid_choices", "ABCD"))
    correct = pred is not None and str(pred).upper() == gold
    if not correct:
        m = re.findall(r"\(([A-Da-d])\)", completion)
        if m and m[-1].upper() == gold:
            correct = True
            pred = m[-1].upper()
    spam = 0.35 if n_meta > 3 else 0.0
    r = (1.0 if correct else 0.0) - 0.35 * (1.0 if n_meta > 0 else 0.0) - spam
    r = max(-0.50, min(1.00, round(r, 4)))
    return {
        "reward": r, "answer_score": 1.0 if correct else 0.0,
        "ans_correct": correct, "ans_consistent": True,
        "process_score": 1.0 if (correct and n_meta == 0) else 0.0,
        "format_score": 1.0 if n_meta == 0 else 0.0,
        "compactness_score": 1.0 if n_meta == 0 else 0.0,
        "bypass_penalty": 0.0, "hallucination_penalty": 0.0, "spam_penalty": spam,
        "pred_sym": None, "pred_nl": pred, "used_think": False,
        "opens_symbolic": completion.lstrip().startswith("<|s_"),
        "n_meta": n_meta, "process_reason": "routing(NL)",
    }


def batch_rewards(prompts: list[str], completions: list[str], tasks: list[dict]) -> tuple[list[float], list[dict]]:
    """Batch reward helper compatible with custom RFT / GRPO trainers."""
    details = [score_completion(p, c, t) for p, c, t in zip(prompts, completions, tasks)]
    return [d["reward"] for d in details], details


# --------------------------------------------------------------------------- #
# Gold-Free 3-Tier Soundness Core (§3.1) & Halting Group Reward (§3.2)
# --------------------------------------------------------------------------- #
def verify_soundness_core(
    prompt: str,
    comp_meta: str,
    task: dict,
    raw_completion: str | None = None,
) -> dict:
    """Inference-safe, 100% gold-free 3-tier soundness verifier (HALTING_IMPL_PLAN §3.1).

    Strips ``gold`` and all gold-only keys (``target``, ``target_entity``,
    ``target_node``, ``opt_hops``, ``opt_cost``, ``entailed``, ``gold_order``)
    before running family-specific deterministic Z3/AST/frozenset witness checks.

    Returns dict with ``sound``, ``hard_fail``, ``severity`` (``pass``/``soft``/``hard``),
    ``process_score``, ``hallucinated``, ``pred_sym``, ``diag``, ``reason``, ``spam``, ``deg``.
    """
    raw = raw_completion if raw_completion is not None else (comp_meta or "")
    deg = is_degenerate_text(raw)
    if not comp_meta or not comp_meta.strip():
        return {
            "sound": False,
            "hard_fail": True,
            "severity": "hard",
            "process_score": 0.0,
            "hallucinated": False,
            "pred_sym": None,
            "pred_nl": None,
            "ans_consistent": False,
            "diag": "empty_completion",
            "reason": "empty_completion",
            "spam": False,
            "deg": deg,
            "n_valid_steps": 0,
        }

    clean_task, clean_verif = _sanitize_task_gold_free(prompt, task)
    family = clean_task["family"]
    ans_type = clean_task.get("answer_type", "int")
    valid_choices = clean_task.get("valid_choices", "ABCDEF")

    sym_part, nl_part, _ = split_reasoning_and_nl(comp_meta)
    sym_ans = extract_symbolic_answer(sym_part, ans_type, valid_choices)
    nl_ans, _ = extract_nl_answer(nl_part, clean_completion(comp_meta), ans_type, valid_choices)

    if sym_ans is not None and nl_ans is not None:
        ans_consistent = _answers_equal(sym_ans, nl_ans, ans_type)
    elif sym_ans is not None:
        ans_consistent = True
    else:
        ans_consistent = False

    verify_sym = _strip_halting_fork_meta(sym_part)
    if family == "logic":
        if not clean_verif and prompt:
            from eval.symbolic import parse_logic, parse_logic_mc
            facts, start = parse_logic_mc(prompt)
            if start is not None:
                clean_verif = {"facts": facts, "start": start}
            else:
                facts, q = parse_logic(prompt)
                if q is not None:
                    clean_verif = {"facts": facts, "start": q[0], "query_target": q[1]}
        proc = _verify_logic(verify_sym, clean_verif, sym_ans, clean_task, gold_free=True)
    elif family == "arithmetic":
        proc = _verify_arithmetic(verify_sym, clean_verif, sym_ans, clean_task, gold_free=True)
    elif family == "set":
        proc = _verify_set(verify_sym, clean_verif, sym_ans, clean_task, gold_free=True)
    elif family == "graph":
        proc = _verify_graph(verify_sym, clean_verif, sym_ans, clean_task, gold_free=True)
    elif family == "ordering":
        proc = _verify_ordering(verify_sym, clean_verif, sym_ans, clean_task, gold_free=True)
    elif family == "disjunctive":
        proc = _verify_disjunctive(verify_sym, clean_verif, sym_ans, clean_task, gold_free=True)
    else:
        proc = {"score": 0.0, "hallucinated": False, "reason": f"unknown family {family!r}", "n_valid_steps": 0}

    proc_score = float(proc["score"])
    hallucinated = bool(proc.get("hallucinated", False))
    diag = str(proc.get("reason", ""))
    n_valid = int(proc.get("n_valid_steps", 1 if proc_score > 0 else 0))

    if sym_ans is not None and nl_ans is not None and not ans_consistent:
        proc_score = 0.0
        hallucinated = True
        diag = "sym_nl_ans_mismatch"

    _, _, _, spam_pen, _ = _score_compactness_and_penalties(
        sym_part, clean_completion(comp_meta), proc_score, hallucinated, clean_task
    )

    if deg or hallucinated or spam_pen > 0.0 or sym_ans is None or not ans_consistent or n_valid == 0:
        severity = "hard"
        if deg and not diag:
            diag = "degenerate_loop"
        elif sym_ans is None and not diag:
            diag = "missing_symbolic_answer"
    elif proc_score >= 1.0:
        severity = "pass"
    else:
        severity = "soft"

    return {
        "sound": severity == "pass",
        "hard_fail": severity == "hard",
        "severity": severity,
        "process_score": round(proc_score, 4),
        "hallucinated": hallucinated,
        "pred_sym": sym_ans,
        "pred_nl": nl_ans,
        "ans_consistent": ans_consistent,
        "diag": diag,
        "reason": diag,
        "spam": spam_pen > 0.0,
        "deg": deg,
        "n_valid_steps": n_valid,
    }


def _round_4grams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"<\|s_[a-z]+\|>|[A-Za-z0-9_]+", text or "")
    if len(toks) < 4:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i:i + 4]) for i in range(len(toks) - 3)}


def compute_dup_penalty(
    rounds: list[str],
    threshold: float = 0.70,
    penalty: float = 0.25,
) -> float:
    """Inter-round copy-paste stalling penalty: 0.25 if any adjacent Jaccard_4 > 0.70."""
    if not rounds or len(rounds) < 2:
        return 0.0
    prev = _round_4grams(rounds[0])
    for r in rounds[1:]:
        cur = _round_4grams(r)
        union = prev | cur
        if union and (len(prev & cur) / len(union)) > threshold:
            return penalty
        prev = cur
    return 0.0


def _symbolic_units(comp_meta: str) -> int:
    sym_part, _, _ = split_reasoning_and_nl(comp_meta)
    found = [tok for tok in META_RE.findall(sym_part) if tok in META_SET]
    stripped = META_RE.sub(" ", sym_part)
    return len(found) + len(re.findall(r"[A-Za-z0-9_]+", stripped))


def score_halting_group(
    task: dict,
    trajectories: list[dict | tuple],
    T_max: int = 4,
    native: bool = True,
) -> list[dict]:
    """Correctness-gated asymmetric stopping reward R_halt (HALTING_IMPL_PLAN §3.2).

    Each item in ``trajectories`` may be a dict with keys:
      - ``rounds``: list[str] of round drafts [z_1, ..., z_T]
      - ``halted``: bool (voluntary FINAL emitted at T)
      - ``vetoes``: int (optional, verifier veto count, default 0)
      - ``aborted_spam`` / ``degenerate``: bool (optional)
      - ``nl_suffix``: str (optional post-FINAL NL readout if not inside rounds[-1])
    or a 3-tuple ``(full_text, mask, info_dict)``.
    """
    if native:
        from native_symbolic import extract_round_text, to_meta

    prompt = task.get("prompt", "")
    gold_budget = max(25, int(task.get("gold_word_budget", 60)))
    target_budget = int(1.6 * gold_budget)

    parsed: list[dict] = []
    for item in trajectories:
        if isinstance(item, tuple) and len(item) == 3 and isinstance(item[2], dict):
            full_txt, _, info = item
            rounds = list(info.get("rounds") or ([full_txt] if full_txt else []))
            traj = {
                "rounds": rounds,
                "halted": bool(info.get("halted", False)),
                "vetoes": int(info.get("vetoes", 0)),
                "aborted_spam": bool(info.get("aborted_spam", False)),
                "nl_suffix": info.get("nl_suffix", ""),
            }
        else:
            traj = dict(item)
            rounds = list(traj.get("rounds") or [])
            if not rounds and traj.get("full_text"):
                rounds = [str(traj["full_text"])]
            traj["rounds"] = rounds

        rounds = traj["rounds"]
        T_i = max(1, len(rounds))
        h_i = bool(traj.get("halted", False))
        v_i = int(traj.get("vetoes", 0))

        final_raw = rounds[-1] if rounds else ""
        nl_suffix = str(traj.get("nl_suffix") or "").strip()
        if nl_suffix and nl_suffix not in final_raw:
            final_for_score = f"{final_raw}\n{nl_suffix}".strip()
        else:
            final_for_score = final_raw

        if native:
            final_meta = to_meta(extract_round_text(final_for_score))
        else:
            final_meta = final_for_score
        base = score_completion(prompt, final_meta, task)

        # Cumulative symbolic units across all rounds 1..T_i (blocks Round-1 stuffing)
        cum_units = 0
        for r in rounds:
            rm = to_meta(extract_round_text(r)) if native else r
            cum_units += _symbolic_units(rm)
        if cum_units <= target_budget:
            len_eff_cum = 1.0
        else:
            len_eff_cum = max(0.0, 1.0 - (cum_units - target_budget) / (2.0 * target_budget))

        sym_density = float(base.get("sym_density", 0.0))
        comp_cum = (0.5 * sym_density + 0.5 * len_eff_cum) if base["process_score"] >= 0.5 else 0.0
        raw_base = (
            W_ANS * base["answer_score"]
            + W_PROC * base["process_score"]
            + W_FMT * base["format_score"]
            + W_COMP * comp_cum
            - base["bypass_penalty"]
            - base["hallucination_penalty"]
            - base["spam_penalty"]
        )
        if not base["ans_correct"]:
            raw_base = min(raw_base, 0.25)
        if native and base["ans_correct"] and base["bypass_penalty"] > 0:
            raw_base = max(raw_base, 0.35)
        r_base = max(-0.50, min(1.00, round(raw_base, 4)))

        d_i = bool(
            traj.get("aborted_spam")
            or traj.get("degenerate")
            or any(is_degenerate_text(r) for r in rounds)
            or base["spam_penalty"] > 0.0
        )
        V_i = bool(
            base["ans_correct"]
            and base["process_score"] >= 0.85
            and base["hallucination_penalty"] == 0.0
            and not d_i
        )
        parsed.append({
            "T": T_i,
            "halted": h_i,
            "vetoes": v_i,
            "degenerate": d_i,
            "V": V_i,
            "r_base": r_base,
            "cum_units": cum_units,
            "rounds": rounds,
            "base": base,
        })

    T_star = min((p["T"] for p in parsed if p["V"]), default=1)
    denom = max(1, T_max - 1)

    results: list[dict] = []
    for p in parsed:
        T_i = p["T"]
        h_i = p["halted"]
        V_i = p["V"]
        v_i = p["vetoes"]
        d_i = p["degenerate"]

        phi = math.exp(-0.35 * max(0, T_i - T_star))
        eff = 0.15 * phi if (V_i and h_i) else 0.0

        if V_i and h_i:
            p_halt = 0.0
        elif V_i and not h_i:
            p_halt = 0.15
        elif (not V_i) and h_i:
            p_halt = 0.25 + 0.15 * max(0, T_max - T_i) / denom
        else:
            p_halt = 0.20

        p_dup = compute_dup_penalty(p["rounds"])
        p_veto = 0.05 * v_i
        p_deg = 0.35 if d_i else 0.0

        r_raw = 0.85 * p["r_base"] + eff - p_halt - p_dup - p_veto - p_deg
        if (not V_i) and h_i:
            r_raw = min(r_raw, -0.10)
        r_halt = max(-0.50, min(1.00, round(r_raw, 4)))

        results.append({
            "reward": r_halt,
            "r_base": p["r_base"],
            "V": V_i,
            "T": T_i,
            "T_star": T_star,
            "halted": h_i,
            "vetoes": v_i,
            "degenerate": d_i,
            "phi": round(phi, 4),
            "eff_bonus": round(eff, 4),
            "p_halt": round(p_halt, 4),
            "p_dup": round(p_dup, 4),
            "p_veto": round(p_veto, 4),
            "p_deg": round(p_deg, 4),
            "cum_units": p["cum_units"],
            "base": p["base"],
        })
    return results


# --------------------------------------------------------------------------- #
# Built-in self-test suite across all 5 families & failure archetypes
# --------------------------------------------------------------------------- #
def _run_self_tests() -> None:
    print("Running reward_symbolic.py self-tests...", flush=True)

    # 1. LOGIC (MC deep)
    logic_task = {
        "id": "test-logic-1",
        "family": "logic",
        "subfamily": "logic_mc_deep",
        "answer_type": "choice",
        "gold": "C",
        "valid_choices": "ABCDEF",
        "gold_meta_count": 9,
        "gold_word_budget": 30,
        "verifier": {
            "facts": [
                ["kazo1", "mibe2"], ["mibe2", "tuno3"], ["tuno3", "vora4"],
                ["vora4", "pela5"], ["mibe2", "deco9"], ["xera8", "yolu7"],
            ],
            "start": "kazo1",
            "target": "pela5",
            "options": ["xera8", "yolu7", "pela5", "deco9", "tuno3", "mibe2"],
            "gold_depth": 4,
        },
    }
    logic_prompt = (
        "Every kazo1 is a mibe2. Every mibe2 is a tuno3. Every tuno3 is a vora4. "
        "Every vora4 is a pela5. Every mibe2 is a deco9. Every xera8 is a yolu7.\n"
        "Every kazo1 is ultimately a subtype of which term?\n"
        "A. xera8\nB. yolu7\nC. pela5\nD. deco9\nE. tuno3\nF. mibe2"
    )

    good_logic = (
        "<|s_chain|> kazo1 <|s_impl|> mibe2 <|s_impl|> tuno3 <|s_impl|> vora4 <|s_impl|> pela5 <|s_end|>\n"
        "<|s_therefore|> <|s_ans|> (C) <|s_qed|>\n"
        "Following the chain, every kazo1 is a pela5. Answer: (C)"
    )
    hall_logic = (
        "<|s_chain|> kazo1 <|s_impl|> vora4 <|s_impl|> pela5 <|s_end|>\n"
        "<|s_therefore|> <|s_ans|> (C) <|s_qed|>\n"
        "Every kazo1 is a pela5. Answer: (C)"
    )
    nl_bypass_logic = (
        "Let us carefully read every single fact given in the problem statement so that we do not "
        "make any mistakes. First, we know that every kazo1 is a mibe2. Next, we see that every "
        "mibe2 is a tuno3, and also every mibe2 is a deco9, which is a branch we should check. "
        "Following tuno3, we see that every tuno3 is a vora4, and finally every vora4 is a pela5. "
        "Checking the options carefully, pela5 corresponds to option C. Therefore the answer is (C)."
    )
    wrong_logic = (
        "<|s_chain|> kazo1 <|s_impl|> mibe2 <|s_impl|> deco9 <|s_end|>\n"
        "<|s_therefore|> <|s_ans|> (D) <|s_qed|>\n"
        "Every kazo1 is a deco9. Answer: (D)"
    )
    disagree_logic = (
        "<|s_chain|> kazo1 <|s_impl|> mibe2 <|s_impl|> tuno3 <|s_impl|> vora4 <|s_impl|> pela5 <|s_end|>\n"
        "<|s_therefore|> <|s_ans|> (A) <|s_qed|>\n"
        "Every kazo1 is a pela5. Answer: (C)"
    )
    spam_logic = (
        "<|s_step|> <|s_step|> <|s_step|> <|s_step|> <|s_step|> <|s_impl|> <|s_impl|> <|s_impl|> <|s_impl|> "
        "kazo1 mibe2 kazo1 mibe2 kazo1 mibe2 kazo1 mibe2 kazo1 mibe2 kazo1 mibe2 Answer: (A)"
    )
    think_wrapped_logic = (
        "<think>\n"
        "<|s_chain|> kazo1 <|s_impl|> mibe2 <|s_impl|> tuno3 <|s_impl|> vora4 <|s_impl|> pela5 <|s_end|>\n"
        "<|s_therefore|> <|s_ans|> (C) <|s_qed|>\n"
        "</think>\n"
        "Every kazo1 is a pela5. Answer: (C)"
    )

    r_good = score_completion(logic_prompt, good_logic, logic_task)
    r_hall = score_completion(logic_prompt, hall_logic, logic_task)
    r_byp = score_completion(logic_prompt, nl_bypass_logic, logic_task)
    r_wrong = score_completion(logic_prompt, wrong_logic, logic_task)
    r_dis = score_completion(logic_prompt, disagree_logic, logic_task)
    r_spam = score_completion(logic_prompt, spam_logic, logic_task)
    r_think = score_completion(logic_prompt, think_wrapped_logic, logic_task)

    print(f"  [LOGIC] good={r_good['reward']:.3f} think={r_think['reward']:.3f} "
          f"hall={r_hall['reward']:.3f} bypass={r_byp['reward']:.3f} "
          f"disagree={r_dis['reward']:.3f} wrong={r_wrong['reward']:.3f} spam={r_spam['reward']:.3f}")
    assert r_good["reward"] >= 0.95, r_good
    assert r_think["reward"] >= 0.95, r_think
    assert r_hall["reward"] <= 0.30, r_hall
    assert r_byp["reward"] <= 0.15, r_byp
    assert r_dis["reward"] <= 0.25, r_dis
    assert r_wrong["reward"] <= 0.25, r_wrong
    assert r_spam["reward"] <= 0.0, r_spam
    assert r_good["reward"] > r_hall["reward"] > r_byp["reward"] > r_spam["reward"]

    # 2. ARITHMETIC (multi-hop pipeline)
    arith_task = {
        "id": "test-arith-1",
        "family": "arithmetic",
        "subfamily": "arith_pipeline",
        "answer_type": "int",
        "gold": "6",
        "gold_meta_count": 26,
        "gold_word_budget": 60,
        "verifier": {"prompt_numbers": [28, 26, 4, 30, 12], "min_steps": 3, "div_mode": "floor"},
    }
    good_arith = (
        "<|s_given|> <|s_int|> rA <|s_assign|> 28 <|s_sep|> rB <|s_assign|> 26 <|s_sep|> h <|s_assign|> 4\n"
        "<|s_step|> rate <|s_assign|> rA <|s_add|> rB <|s_eq|> 54\n"
        "<|s_step|> gross <|s_assign|> rate <|s_mul|> h <|s_eq|> 216\n"
        "<|s_step|> good <|s_assign|> gross <|s_sub|> 30 <|s_eq|> 186\n"
        "<|s_step|> rem <|s_assign|> good <|s_mod|> 12 <|s_eq|> 6\n"
        "<|s_therefore|> <|s_ans|> 6 <|s_qed|>\n"
        "There are 6 loose modules remaining. Answer: 6"
    )
    bad_arith = (
        "<|s_given|> <|s_int|> rA <|s_assign|> 28 <|s_sep|> rB <|s_assign|> 26 <|s_sep|> h <|s_assign|> 4\n"
        "<|s_step|> rate <|s_assign|> rA <|s_add|> rB <|s_eq|> 55\n"
        "<|s_step|> rem <|s_assign|> 186 <|s_mod|> 12 <|s_eq|> 6\n"
        "<|s_therefore|> <|s_ans|> 6 <|s_qed|>\n"
        "There are 6 loose modules remaining. Answer: 6"
    )
    ra_good = score_completion("", good_arith, arith_task)
    ra_bad = score_completion("", bad_arith, arith_task)
    print(f"  [ARITH] good={ra_good['reward']:.3f} bad_step={ra_bad['reward']:.3f}")
    assert ra_good["reward"] >= 0.95, ra_good
    assert ra_bad["reward"] <= 0.30, ra_bad

    # 3. SET ALGEBRA
    set_task = {
        "id": "test-set-1",
        "family": "set",
        "subfamily": "set_multi_op_card",
        "answer_type": "int",
        "gold": "4",
        "gold_meta_count": 20,
        "gold_word_budget": 55,
        "verifier": {
            "sets": {"A": [1, 2, 5, 7, 9], "B": [2, 5, 8, 10], "C": [1, 8, 9]},
            "min_steps": 3,
        },
    }
    good_set = (
        "<|s_given|> <|s_set|> A <|s_assign|> {1, 2, 5, 7, 9} <|s_sep|> B <|s_assign|> {2, 5, 8, 10} <|s_sep|> C <|s_assign|> {1, 8, 9}\n"
        "<|s_step|> X <|s_assign|> A <|s_union|> B <|s_eq|> {1, 2, 5, 7, 8, 9, 10}\n"
        "<|s_step|> Y <|s_assign|> X <|s_diff|> C <|s_eq|> {2, 5, 7, 10}\n"
        "<|s_step|> nY <|s_assign|> <|s_card|> Y <|s_eq|> 4\n"
        "<|s_therefore|> <|s_ans|> 4 <|s_qed|>\n"
        "The resulting set has 4 elements. Answer: 4"
    )
    tampered_set = (
        "<|s_given|> <|s_set|> A <|s_assign|> {1, 2, 5, 7} <|s_sep|> B <|s_assign|> {2, 5, 8, 10}\n"
        "<|s_step|> nA <|s_assign|> <|s_card|> A <|s_eq|> 4\n"
        "<|s_therefore|> <|s_ans|> 4 <|s_qed|>\n"
        "The count is 4. Answer: 4"
    )
    rs_good = score_completion("", good_set, set_task)
    rs_tamp = score_completion("", tampered_set, set_task)
    print(f"  [SET]   good={rs_good['reward']:.3f} tampered={rs_tamp['reward']:.3f}")
    assert rs_good["reward"] >= 0.95, rs_good
    assert rs_tamp["reward"] <= 0.30, rs_tamp

    # 4. GRAPH (shortest path)
    graph_task = {
        "id": "test-graph-1",
        "family": "graph",
        "subfamily": "graph_shortest_path",
        "answer_type": "int",
        "gold": "3",
        "gold_meta_count": 14,
        "gold_word_budget": 40,
        "verifier": {
            "nodes": ["N1", "N2", "N3", "N4", "N5", "N6"],
            "edges": [["N1", "N2"], ["N2", "N3"], ["N3", "N6"], ["N1", "N4"], ["N4", "N5"], ["N5", "N3"]],
            "src": "N1",
            "dst": "N6",
            "opt_hops": 3,
        },
    }
    good_graph = (
        "<|s_step|> r1 <|s_assign|> <|s_chain|> N1 <|s_impl|> N2 <|s_impl|> N3 <|s_impl|> N6 <|s_end|> <|s_sep|> d1 <|s_eq|> 3\n"
        "<|s_therefore|> <|s_ans|> 3 <|s_qed|>\n"
        "The shortest route requires 3 directed hops. Answer: 3"
    )
    hall_graph = (
        "<|s_step|> r1 <|s_assign|> <|s_chain|> N1 <|s_impl|> N3 <|s_impl|> N6 <|s_end|> <|s_sep|> d1 <|s_eq|> 2\n"
        "<|s_therefore|> <|s_ans|> 3 <|s_qed|>\n"
        "The shortest route requires 3 directed hops. Answer: 3"
    )
    rg_good = score_completion("", good_graph, graph_task)
    rg_hall = score_completion("", hall_graph, graph_task)
    step_graph_good = (
        "<|s_given|> <|s_graph|> <|s_sep|> src <|s_assign|> N1 <|s_sep|> dst <|s_assign|> N6 <|s_sep|> d0 <|s_assign|> N1\n"
        "<|s_step|> d1 <|s_assign|> N1 <|s_impl|> N2 <|s_sep|> N1 <|s_impl|> N4\n"
        "<|s_step|> d2 <|s_assign|> N2 <|s_impl|> N3 <|s_sep|> N4 <|s_impl|> N5\n"
        "<|s_step|> d3 <|s_assign|> N3 <|s_impl|> N6\n"
        "<|s_check|> best <|s_assign|> <|s_chain|> N1 <|s_impl|> N2 <|s_impl|> N3 <|s_impl|> N6 <|s_end|> <|s_sep|> hops <|s_eq|> 3\n"
        "<|s_therefore|> <|s_ans|> 3 <|s_qed|>\n"
        "The shortest route requires 3 directed hops. Answer: 3"
    )
    step_graph_hall = step_graph_good.replace("N2 <|s_impl|> N3", "N2 <|s_impl|> N6")
    rg_step_good = score_completion("", step_graph_good, {**graph_task, "gold_meta_count": 30, "gold_word_budget": 70})
    rg_step_hall = score_completion("", step_graph_hall, {**graph_task, "gold_meta_count": 30, "gold_word_budget": 70})
    print(f"  [GRAPH] good={rg_good['reward']:.3f} step_good={rg_step_good['reward']:.3f} "
          f"step_hall={rg_step_hall['reward']:.3f} hallucinated={rg_hall['reward']:.3f}")
    assert rg_good["reward"] >= 0.95, rg_good
    assert rg_step_good["reward"] >= 0.95 and rg_step_good["process_score"] == 1.0, rg_step_good
    assert rg_step_hall["hallucination_penalty"] > 0 and rg_step_hall["process_score"] == 0.0, rg_step_hall
    assert rg_hall["reward"] <= 0.25, rg_hall

    # 5. ORDERING (Z3 constraint verification)
    ord_task = {
        "id": "test-ord-1",
        "family": "ordering",
        "subfamily": "ordering_rank",
        "answer_type": "choice",
        "gold": "B",
        "valid_choices": "ABCDE",
        "gold_meta_count": 12,
        "gold_word_budget": 40,
        "verifier": {
            "entities": ["Alder", "Beryl", "Cinder", "Darrow", "Elowen"],
            "constraints": [
                {"type": "pos", "a": "Alder", "pos": 1},
                {"type": "adj_above", "a": "Alder", "b": "Beryl"},
                {"type": "above", "a": "Beryl", "b": "Cinder"},
                {"type": "adj_above", "a": "Cinder", "b": "Darrow"},
                {"type": "above", "a": "Darrow", "b": "Elowen"},
            ],
            "pos": 3,
            "target_entity": "Cinder",
            "options": ["Alder", "Cinder", "Beryl", "Elowen", "Darrow"],
        },
    }
    good_ord = (
        "<|s_step|> <|s_chain|> Alder <|s_gt|> Beryl <|s_gt|> Cinder <|s_gt|> Darrow <|s_gt|> Elowen <|s_end|>\n"
        "<|s_check|> pos 3 <|s_eq|> Cinder\n"
        "<|s_therefore|> <|s_ans|> (B) <|s_qed|>\n"
        "Cinder ranks in position 3. Answer: (B)"
    )
    bad_ord = (
        "<|s_step|> <|s_chain|> Alder <|s_gt|> Darrow <|s_gt|> Cinder <|s_gt|> Beryl <|s_gt|> Elowen <|s_end|>\n"
        "<|s_check|> pos 3 <|s_eq|> Cinder\n"
        "<|s_therefore|> <|s_ans|> (B) <|s_qed|>\n"
        "Cinder ranks in position 3. Answer: (B)"
    )
    ro_good = score_completion("", good_ord, ord_task)
    ro_bad = score_completion("", bad_ord, ord_task)
    step_ord_good = (
        "<|s_given|> ranks 1..5 <|s_sep|> Alder <|s_eq|> 1\n"
        "<|s_step|> Beryl <|s_eq|> 2 <|s_because|> Alder <|s_eq|> 1 <|s_and|> Beryl <|s_eq|> Alder <|s_add|> 1\n"
        "<|s_step|> Cinder <|s_eq|> 3 <|s_because|> Beryl <|s_gt|> Cinder <|s_and|> Cinder <|s_gt|> Darrow\n"
        "<|s_step|> Darrow <|s_eq|> 4 <|s_because|> Cinder <|s_eq|> 3 <|s_and|> Darrow <|s_eq|> Cinder <|s_add|> 1\n"
        "<|s_step|> Elowen <|s_eq|> 5 <|s_because|> Darrow <|s_gt|> Elowen <|s_and|> Darrow <|s_eq|> 4\n"
        "<|s_step|> <|s_chain|> Alder <|s_gt|> Beryl <|s_gt|> Cinder <|s_gt|> Darrow <|s_gt|> Elowen <|s_end|>\n"
        "<|s_check|> pos 3 <|s_eq|> Cinder\n"
        "<|s_therefore|> <|s_ans|> (B) <|s_qed|>\n"
        "Cinder ranks in position 3. Answer: (B)"
    )
    step_ord_hall = step_ord_good.replace("Beryl <|s_eq|> 2", "Beryl <|s_eq|> 4")
    ro_step_good = score_completion("", step_ord_good, {**ord_task, "gold_meta_count": 30, "gold_word_budget": 90})
    ro_step_hall = score_completion("", step_ord_hall, {**ord_task, "gold_meta_count": 30, "gold_word_budget": 90})
    print(f"  [ORDER] good={ro_good['reward']:.3f} step_good={ro_step_good['reward']:.3f} "
          f"step_hall={ro_step_hall['reward']:.3f} constraint_violation={ro_bad['reward']:.3f}")
    assert ro_good["reward"] >= 0.95, ro_good
    assert ro_step_good["reward"] >= 0.95 and ro_step_good["process_score"] == 1.0, ro_step_good
    assert ro_step_hall["hallucination_penalty"] > 0 and ro_step_hall["process_score"] == 0.0, ro_step_hall
    assert ro_bad["reward"] <= 0.30, ro_bad

    # 6. DISJUNCTIVE (CASE:/SPLIT: Z3 verification)
    disj_task = {
        "id": "test-disj-1",
        "family": "disjunctive",
        "subfamily": "disjunctive_case",
        "answer_type": "yesno",
        "gold": "Yes",
        "gold_meta_count": 20,
        "gold_word_budget": 55,
        "verifier": {
            "mode": "predicate",
            "facts": [["b1", "m1"], ["m1", "d1"], ["c1", "d1"]],
            "disjunctions": [{"src": "a1", "branches": ["b1", "c1"]}],
            "negations": [],
            "start": "a1",
            "target": "d1",
            "entailed": True,
        },
    }
    good_disj = (
        "<|s_split|> a1 <|s_impl|> b1 <|s_or|> c1\n"
        "<|s_case|> b1 <|s_sep|> <|s_chain|> b1 <|s_impl|> m1 <|s_impl|> d1 <|s_end|>\n"
        "<|s_case|> c1 <|s_sep|> <|s_chain|> c1 <|s_impl|> d1 <|s_end|>\n"
        "<|s_check|> a1 <|s_entails|> d1 <|s_eq|> <|s_true|>\n"
        "<|s_therefore|> <|s_ans|> <|s_true|> <|s_qed|>\n"
        "Yes, both cases entail d1. Answer: Yes"
    )
    bad_disj_miss = (
        "<|s_split|> a1 <|s_impl|> b1 <|s_or|> c1\n"
        "<|s_case|> b1 <|s_sep|> <|s_chain|> b1 <|s_impl|> m1 <|s_impl|> d1 <|s_end|>\n"
        "<|s_check|> a1 <|s_entails|> d1 <|s_eq|> <|s_true|>\n"
        "<|s_therefore|> <|s_ans|> <|s_true|> <|s_qed|>\n"
        "Yes, both cases entail d1. Answer: Yes"
    )
    bad_disj_contra = (
        "<|s_split|> a1 <|s_impl|> b1 <|s_or|> c1\n"
        "<|s_case|> b1 <|s_sep|> <|s_contra|>\n"
        "<|s_case|> c1 <|s_sep|> <|s_chain|> c1 <|s_impl|> d1 <|s_end|>\n"
        "<|s_check|> a1 <|s_entails|> d1 <|s_eq|> <|s_true|>\n"
        "<|s_therefore|> <|s_ans|> <|s_true|> <|s_qed|>\n"
        "Yes, both cases entail d1. Answer: Yes"
    )
    rd_good = score_completion("", good_disj, disj_task)
    rd_miss = score_completion("", bad_disj_miss, disj_task)
    rd_contra = score_completion("", bad_disj_contra, disj_task)
    print(f"  [DISJ]  good={rd_good['reward']:.3f} missing_branch={rd_miss['reward']:.3f} false_contra={rd_contra['reward']:.3f}")
    assert rd_good["reward"] >= 0.95 and rd_good["process_score"] == 1.0, rd_good
    assert rd_miss["process_score"] < 1.0, rd_miss
    assert rd_contra["hallucination_penalty"] > 0 and rd_contra["process_score"] == 0.0, rd_contra

    # 7. GOLD-FREE 3-TIER SOUNDNESS SPLIT (§3.1)
    # Strip ALL gold keys and confirm every family verifies cleanly without oracle peeking
    def _strip_all_gold(t: dict) -> dict:
        nt = {k: v for k, v in t.items() if k not in ("gold", "target")}
        v = dict(t.get("verifier") or {})
        for gk in ("target", "target_entity", "target_node", "opt_hops", "opt_cost", "entailed", "gold_order", "gold_depth"):
            v.pop(gk, None)
        nt["verifier"] = v
        return nt

    gf_logic_ok = verify_soundness_core(logic_prompt, good_logic, _strip_all_gold(logic_task))
    gf_logic_hall = verify_soundness_core(logic_prompt, hall_logic, _strip_all_gold(logic_task))
    gf_arith_ok = verify_soundness_core("", good_arith, _strip_all_gold(arith_task))
    gf_arith_bad = verify_soundness_core("", bad_arith, _strip_all_gold(arith_task))
    gf_arith_soft = verify_soundness_core(
        "",
        "<|s_given|> <|s_int|> rA <|s_assign|> 28 <|s_sep|> rB <|s_assign|> 26\n"
        "<|s_step|> s <|s_assign|> rA <|s_add|> rB <|s_eq|> 54\n"
        "<|s_therefore|> <|s_ans|> 54 <|s_qed|>\nAnswer: 54",
        _strip_all_gold(arith_task),
    )
    gf_set_ok = verify_soundness_core("", good_set, _strip_all_gold(set_task))
    gf_set_tamp = verify_soundness_core("", tampered_set, _strip_all_gold(set_task))
    gf_graph_ok = verify_soundness_core("", step_graph_good, _strip_all_gold(graph_task))
    gf_graph_hall = verify_soundness_core("", step_graph_hall, _strip_all_gold(graph_task))
    gf_ord_ok = verify_soundness_core("", step_ord_good, _strip_all_gold(ord_task))
    gf_ord_bad = verify_soundness_core("", bad_ord, _strip_all_gold(ord_task))
    disj_prompt = "Does it follow that every a1 is a d1? Answer Yes or No."
    gf_disj_ok = verify_soundness_core(disj_prompt, good_disj, _strip_all_gold(disj_task))
    gf_disj_miss = verify_soundness_core(disj_prompt, bad_disj_miss, _strip_all_gold(disj_task))
    gf_disj_contra = verify_soundness_core(disj_prompt, bad_disj_contra, _strip_all_gold(disj_task))

    assert gf_logic_ok["severity"] == "pass", gf_logic_ok
    assert gf_logic_hall["severity"] == "hard", gf_logic_hall
    assert gf_arith_ok["severity"] == "pass", gf_arith_ok
    assert gf_arith_bad["severity"] == "hard", gf_arith_bad
    assert gf_arith_soft["severity"] == "soft", gf_arith_soft
    assert gf_set_ok["severity"] == "pass", gf_set_ok
    assert gf_set_tamp["severity"] == "hard", gf_set_tamp
    assert gf_graph_ok["severity"] == "pass", gf_graph_ok
    assert gf_graph_hall["severity"] == "hard", gf_graph_hall
    assert gf_ord_ok["severity"] == "pass", gf_ord_ok
    assert gf_ord_bad["severity"] == "hard" and "order_violates(" in gf_ord_bad["diag"], gf_ord_bad
    assert gf_disj_ok["severity"] == "pass", gf_disj_ok
    assert gf_disj_miss["severity"] == "hard" and "missing_case(" in gf_disj_miss["diag"], gf_disj_miss
    assert gf_disj_contra["severity"] == "hard" and "false_contra(" in gf_disj_contra["diag"], gf_disj_contra
    print("  [GOLD-FREE] all 6 families pass/soft/hard verified OK")

    # 8. HALTING GROUP REWARD DOMINANCE HIERARCHY (§3.2)
    from native_symbolic import to_ascii

    nat_good = to_ascii(good_logic).replace(" QED", "\nCHECK: TRUE FINAL")
    nat_wrong_zero = "uncertain"  # r_base = 0.0 (no answer, no format credit, no bypass/halluc)
    nat_wrong_d1 = "CHAIN: kazo1 -> vora4 END\n=> ANS: (A)"
    nat_wrong_d2 = "CHAIN: kazo1 -> mibe2 -> deco9 END\n=> ANS: (D)"
    nat_wrong_d3 = "CHAIN: xera8 -> yolu7 END\n=> ANS: (B)"
    nat_wrong_partial = "CHAIN: kazo1 -> mibe2 -> tuno3 -> vora4 END\n=> ANS: (E)\nCHECK: TRUE FINAL\nAnswer: (E)"
    nat_deg = "STEP: STEP: STEP: STEP: kazo1 mibe2 kazo1 mibe2 kazo1 mibe2 kazo1 mibe2 kazo1 mibe2"

    # Generous word budget so pure halting hierarchy values (+1.000, +0.956, +0.700, -0.200, -0.250, -0.400, -0.500) hold cleanly
    h_task = {**logic_task, "prompt": logic_prompt, "gold_word_budget": 120}
    trajs = [
        {"rounds": [nat_good], "halted": True, "vetoes": 0},                                     # 0: V=1, h=1, T=1=T* -> +1.000
        {"rounds": [nat_wrong_d1, nat_good], "halted": True, "vetoes": 0},                       # 1: V=1, h=1, T=2=T*+1 -> +0.956
        {"rounds": [nat_good], "halted": False, "vetoes": 0},                                    # 2: V=1, h=0 (forgot FINAL) -> +0.700
        {"rounds": [nat_wrong_d1, nat_wrong_d2, nat_wrong_d3, nat_wrong_zero], "halted": False}, # 3: V=0, h=0 (honest timeout) -> -0.200
        {"rounds": [nat_wrong_d1, nat_wrong_d2, nat_wrong_d3, nat_wrong_zero], "halted": True},  # 4: V=0, h=1, T=4 (late wrong FINAL) -> -0.250
        {"rounds": [nat_wrong_zero], "halted": True, "vetoes": 0},                               # 5: V=0, h=1, T=1 (premature wrong FINAL) -> -0.400
        {"rounds": [nat_wrong_d2, nat_wrong_d2], "halted": False, "vetoes": 0},                  # 6: stalling dup (Jaccard_4 > 0.70)
        {"rounds": [nat_deg], "halted": False, "vetoes": 0, "aborted_spam": True},               # 7: degenerate -> -0.500
        {"rounds": [nat_wrong_d1, nat_wrong_d2, nat_wrong_d3, nat_wrong_partial], "halted": True}, # 8: wrong-commit ceiling <= -0.10
    ]
    h_res = score_halting_group(h_task, trajs, T_max=4, native=True)
    r_vmin, r_v2, r_vfor, r_tout, r_wlate, r_wpre, r_dup, r_deg, r_ceil = [x["reward"] for x in h_res]
    print(
        f"  [HALT] vmin={r_vmin:.3f} v+1={r_v2:.3f} forgot={r_vfor:.3f} "
        f"timeout={r_tout:.3f} w_late={r_wlate:.3f} w_pre={r_wpre:.3f} dup={r_dup:.3f} deg={r_deg:.3f} ceil={r_ceil:.3f}"
    )
    assert abs(r_vmin - 1.000) < 1e-3, h_res[0]
    assert abs(r_v2 - 0.9557) < 0.01, h_res[1]
    assert abs(r_vfor - 0.700) < 1e-3, h_res[2]
    assert abs(r_tout - (-0.200)) < 1e-3, h_res[3]
    assert abs(r_wlate - (-0.250)) < 1e-3, h_res[4]
    assert abs(r_wpre - (-0.400)) < 1e-3, h_res[5]
    assert r_vmin > r_v2 > r_vfor > r_tout > r_wlate > r_wpre > r_deg, h_res
    assert h_res[6]["p_dup"] == 0.25 and r_dup < r_tout, h_res[6]
    assert r_deg == -0.500, h_res[7]
    assert r_ceil <= -0.10, h_res[8]

    # Group-relative efficiency check: when only T=3 succeeds, T_star=3 earns full +1.000
    hard_res = score_halting_group(
        h_task,
        [
            {"rounds": [nat_wrong_d1, nat_wrong_d2, nat_good], "halted": True, "vetoes": 0},
            {"rounds": [nat_wrong_zero], "halted": True, "vetoes": 0},
        ],
        T_max=4,
        native=True,
    )
    assert hard_res[0]["T_star"] == 3 and hard_res[0]["phi"] == 1.0 and abs(hard_res[0]["reward"] - 1.0) < 1e-3, hard_res[0]
    assert hard_res[1]["reward"] <= -0.10, hard_res[1]

    print("ALL reward_symbolic.py SELF-TESTS PASSED!", flush=True)


if __name__ == "__main__":
    _run_self_tests()
