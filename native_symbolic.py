"""Native-vocab symbolic notation (NEON_STRATEGY_MEMO.md rank #1 pivot).

Bijective transpilation between the 95 <|s_*|> meta-tokens and compact
ASCII/Unicode operators that already live in Qwen3's pretrained vocabulary.
Zero new embedding rows; the verified reward_symbolic.py is reused UNCHANGED
by reverse-transpiling native rollouts back to meta-token form before grading.

Notation choices:
  - structural markers are uppercase words (STEP:, CHAIN:, GIVEN:, ANS:, QED...)
    so they never collide with English prose during reverse transpilation;
  - relations/arithmetic use code-native operators (->, >, :=, +, *, //, %);
  - set ops use standard Unicode math symbols (∪ ∩ ∖ ⊆ ∈ ∅ ...) — unambiguous
    in prose and pretrained from math corpora;
  - neg uses U+2212 (−) so it never collides with binary sub (-);
  - parentheses stay LITERAL on the reverse pass: every reward parser already
    handles native parens identically to <|s_open|>/<|s_close|>.

Gold equivalence (score identical before/after round-trip) is enforced by
build_native_tasks.py --check on all 2000 rlvr_tasks.
"""
import re

from metatoken_dict import TOK

# meta-token name -> native notation (95 unique; "fact" is shared arith/proof)
ASCII = {
    # logic
    "impl": "->", "iff": "<->", "and": "&", "or": "|", "not": "~", "xor": "^",
    "nand": "NAND", "nor": "NOR", "forall": "ALL", "exists": "EXISTS",
    "nexists": "NEXISTS", "entails": "|=", "nentails": "|/=", "contra": "CONTRA",
    "tauto": "TAUTO", "satisf": "SAT",
    # compare
    "eq": "=", "neq": "!=", "lt": "<", "gt": ">", "leq": "<=", "geq": ">=",
    "subset": "⊆", "superset": "⊇", "psubset": "⊂", "psuperset": "⊃",
    "in": "∈", "notin": "∉",
    # arith
    "add": "+", "sub": "-", "mul": "*", "div": "//", "mod": "%", "pow": "**",
    "sqrt": "SQRT", "neg": "−", "abs": "ABS", "sum": "SUM", "prod": "PROD",
    "fact": "FACT", "gcd": "GCD", "lcm": "LCM", "min": "MIN", "max": "MAX",
    # set
    "union": "∪", "inter": "∩", "diff": "∖", "symdiff": "△", "compl": "COMPL",
    "empty": "∅", "univ": "UNIV", "card": "CARD", "powerset": "POWERSET",
    "cartesian": "CARTESIAN", "disjoint": "DISJOINT", "covers": "COVERS",
    # proof / struct
    "step": "STEP:", "therefore": "=>", "because": "BECAUSE:", "assume": "ASSUME:",
    "goal": "GOAL:", "qed": "QED", "case": "CASE:", "split": "SPLIT:",
    "chain": "CHAIN:", "end": "END", "ans": "ANS:", "query": "QUERY:",
    "var": "VAR:", "pred": "PRED:", "term": "TERM:",
    "open": "(", "close": ")", "sep": ";", "assign": ":=", "define": "DEFINE:",
    "let": "LET:", "given": "GIVEN:", "find": "FIND:", "show": "SHOW:",
    "check": "CHECK:", "true": "TRUE", "false": "FALSE",
    # domain
    "num": "NUM", "int": "INT", "real": "REAL", "bool": "BOOL", "set": "SET",
    "list": "LIST", "func": "FUNC", "rel": "REL", "graph": "GRAPH",
    "node": "NODE", "edge": "EDGE", "prob": "PROB",
}

_META2ASCII = {TOK[k]: v for k, v in ASCII.items()}
_ASCII2META = {v: TOK[k] for k, v in ASCII.items()}

# Reverse pass 1: symbolic operators, longest-first SINGLE pass (so ">=" is
# consumed before ">" and "<->" before "->"). "-" is excluded here and handled
# by the spaced-hyphen pass so prose hyphens ("well-known") stay prose.
# "(" / ")" are excluded: literal parens parse identically in every verifier.
_WORDMARKERS = sorted((a for a in _ASCII2META if re.fullmatch(r"[A-Z]+:?", a)),
                      key=len, reverse=True)
_OPS = sorted((a for a in _ASCII2META
               if a not in _WORDMARKERS and a not in ("(", ")", "-")),
              key=len, reverse=True)
_OP_RE = re.compile("|".join(re.escape(a) for a in _OPS))
_WORD_RE = re.compile(r"\b(" + "|".join(re.escape(a.rstrip(":")) for a in _WORDMARKERS) + r")\b:?")
_FINAL_RE = re.compile(r"\bFINAL\b")
_SUB_RE = re.compile(r"(?<=\s)-(?=\s)")
_OPENS_SYM_RE = re.compile(r"\b(?:GIVEN|STEP|CHAIN|SPLIT)\b:?")
_POST_ANS_FINAL_RE = re.compile(r"(?:[ \t]*\r?\n|[ \t]+)CHECK:(?:[ \t]*TRUE)?[ \t]*FINAL\b")
_POST_ANS_CHECK_RE = re.compile(r"(?:[ \t]*\r?\n|[ \t]+)CHECK:(?:[ \t]*CONTRA:[^\r\n]*)?[ \t]*$", re.DOTALL)


def to_ascii(text: str) -> str:
    """Meta-token trace -> native notation (safe: meta-tokens are distinctive)."""
    for m, a in _META2ASCII.items():
        text = text.replace(m, a)
    return text


def _word_sub(m):
    g = m.group(1)
    return _ASCII2META.get(g + ":", _ASCII2META.get(g, g))


def to_meta(text: str) -> str:
    """Native notation -> meta-token form for the verified reward parsers.

    Only call on native-vocab rollouts (the native tokenizer cannot emit
    <|s_*|> tokens, so mixed input cannot occur in training/eval).
    Normalizes case-sensitive FINAL -> <|s_qed|> (preserving lowercase prose).
    """
    text = _OP_RE.sub(lambda m: _ASCII2META[m.group(0)], text)
    text = _WORD_RE.sub(_word_sub, text)
    text = _FINAL_RE.sub(TOK["qed"], text)
    text = _SUB_RE.sub(TOK["sub"], text)
    return text


def opens_symbolic_native(text: str) -> bool:
    """True iff native text opens in the symbolic channel within 24 chars."""
    if not text:
        return False
    m = _OPENS_SYM_RE.search(text)
    return m is not None and m.start() <= 24


def extract_round_text(round_str: str) -> str:
    """Strip halting-protocol CHECK: TRUE FINAL / CHECK: CONTRA: footers from a single round.

    Preserves inline CHECK: lines that appear before ANS: (e.g. ordering/graph/set checks)
    and converts post-ANS CHECK: TRUE FINAL into QED so score_completion grades any single
    round identically to v2 single-pass traces.
    """
    if not round_str:
        return ""
    ans_idx = round_str.rfind("ANS:")
    if ans_idx == -1:
        # No ANS: yet (truncated round); strip only a bare trailing CHECK: / CHECK: CONTRA:
        return _POST_ANS_CHECK_RE.sub("", round_str).strip()
    head = round_str[:ans_idx]
    tail = round_str[ans_idx:]
    if _POST_ANS_FINAL_RE.search(tail):
        tail = _POST_ANS_FINAL_RE.sub(" QED", tail, count=1)
    else:
        # Remove post-ANS CHECK: / CHECK: CONTRA: ... (everything from that CHECK: onward)
        m = re.search(r"(?:[ \t]*\r?\n|[ \t]+)CHECK:(?:[ \t]*(?:CONTRA:.*|TRUE\b.*)?)?$", tail, re.DOTALL)
        if m:
            tail = tail[:m.start()]
    return (head + tail).strip()


# Distinctive channel markers for the native routing reward: bare prose arrows
# ("light -> energy") are tolerated in concise NL CoT; structural symbolic
# markers and unambiguous formal operators are channel violations.
_ROUTE_MARKER_RE = re.compile(
    r"\b(?:CHAIN|STEP|GIVEN|CHECK|ANS|QED|FINAL|CASE|SPLIT|ASSUME|GOAL)\b:?|:=|∪|∩|⊆|⊇|∈|∉|\|=")


def score_routing_native(prompt: str, completion: str, task: dict) -> dict:
    """Inverted channel reward for NL routing tasks, native-vocab aware.

    Same shape as reward_symbolic.score_routing; counts ASCII symbolic markers
    instead of <|s_*|> tokens. Correct concise NL CoT scores 1.0.
    """
    from eval.extract import extract_choice
    n_sym = len(_ROUTE_MARKER_RE.findall(completion or ""))
    gold = str(task["gold"]).upper()
    pred = extract_choice(completion or "", valid=task.get("valid_choices", "ABCD"))
    correct = pred is not None and str(pred).upper() == gold
    if not correct:
        m = re.findall(r"\(([A-Da-d])\)", completion or "")
        if m and m[-1].upper() == gold:
            correct = True
            pred = m[-1].upper()
    spam = 0.35 if n_sym > 3 else 0.0
    r = (1.0 if correct else 0.0) - 0.35 * (1.0 if n_sym > 0 else 0.0) - spam
    r = max(-0.50, min(1.00, round(r, 4)))
    return {
        "reward": r, "answer_score": 1.0 if correct else 0.0,
        "ans_correct": correct, "ans_consistent": True,
        "process_score": 1.0 if (correct and n_sym == 0) else 0.0,
        "format_score": 1.0 if n_sym == 0 else 0.0,
        "compactness_score": 1.0 if n_sym == 0 else 0.0,
        "bypass_penalty": 0.0, "hallucination_penalty": 0.0, "spam_penalty": spam,
        "pred_sym": None, "pred_nl": pred, "used_think": False,
        "opens_symbolic": bool(re.match(r"\s*(?:CHAIN|STEP|GIVEN)\b", completion or "")),
        "n_meta": n_sym, "process_reason": "routing(NL-native)",
    }


def score_native(prompt: str, completion: str, task: dict) -> dict:
    """Grade a native-vocab symbolic rollout with the verified meta-token reward.

    Per NEON_STRATEGY_MEMO: correct English CoT is NOT a hard negative —
    R_sym 1.0 > R_correct_NL 0.35 > R_wrong/halluc/spam <= 0.0.
    """
    from reward_symbolic import score_completion
    d = score_completion(prompt, to_meta(completion or ""), task)
    if d["ans_correct"] and d["bypass_penalty"] > 0:
        d["reward"] = max(d["reward"], 0.35)
    return d


SYS_MODE2_NATIVE = (
    "You are a precise symbolic reasoning assistant. Solve every problem using "
    "compact symbolic steps (operators ->, >, <, =, :=, +, -, *, //, %; markers "
    "GIVEN:, STEP:, CHAIN: ... END, CHECK:) ending with => ANS: <answer> QED, "
    "followed by a concise one-sentence answer."
)

SYS_MODE2_HALTING = (
    "You are a precise symbolic reasoning assistant. Solve every problem using "
    "compact symbolic steps (operators ->, >, <, =, :=, +, -, *, //, %; markers "
    "GIVEN:, STEP:, CHAIN: ... END, SPLIT:, CASE:, CHECK:) ending each draft "
    "with => ANS: <answer> followed by CHECK:. If verified, commit with "
    "CHECK: TRUE FINAL and a concise one-sentence answer; if flawed, emit "
    "CHECK: CONTRA: <error> and re-derive cleanly from STEP:."
)
