"""Prompt templates for the eval modes.

Gate 0 uses ``direct`` and ``cot``. ``symbolic`` is scaffolded for Gate 1
(dense symbolic CoT) and is intentionally not used for the baselines.
"""
from __future__ import annotations

SYSTEM = "You are a careful, precise reasoning assistant."

MODES = ("direct", "cot", "symbolic")


def _choice_block(item: dict) -> str:
    choices = item.get("choices") or []
    valid = item.get("valid", "ABCD")
    return "\n".join(f"{L}. {c}" for L, c in zip(valid, choices))


def build_messages(item: dict, mode: str) -> list[dict]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    cat = item["category"]
    q = item["question"]

    if cat in ("niah", "code_comprehension", "code_creation", "code_debug", "code_hard", "code_live"):
        user = (
            q
            if mode != "cot"
            else q + "\n\nThink step by step before your final answer."
        )
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]

    if cat in ("comparative", "negation", "disjunctive"):
        opts = _choice_block(item)
        if mode == "direct":
            user = f"{q}\n{opts}\n\nAnswer with the letter only."
        elif mode == "cot":
            user = (f"{q}\n{opts}\n\nThink step by step, then give the final answer "
                    "as a single letter.")
        else:  # symbolic
            if cat == "comparative":
                user = (f"{q}\n{opts}\n\nSolve by chaining the comparisons. Output ONLY "
                        "the chain, one per line as 'a > b', using only given facts that "
                        "extend the chain from the subject. No prose. End with "
                        "'Answer: A' for Yes or 'Answer: B' for No.")
            elif cat == "negation":
                user = (f"{q}\n{opts}\n\nSolve by forward chaining then applying the "
                        "negation. Output ONLY the chain, one implication per line as "
                        "'a -> b', then the relevant 'No X is a Y' premise. No prose. "
                        "End with 'Answer: A' for Yes or 'Answer: B' for No.")
            else:  # disjunctive (OOD probe)
                user = (f"{q}\n{opts}\n\nReason carefully about the possibilities, then "
                        "give the final answer as a single letter.")
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]

    if cat in ("mmlu_pro", "logiqa"):
        opts = _choice_block(item)
        if mode == "direct":
            user = f"{q}\n{opts}\n\nAnswer with the letter only."
        elif mode == "cot":
            user = (f"{q}\n{opts}\n\nThink step by step, then give the final answer "
                    "as a single letter.")
        else:
            user = (f"{q}\n{opts}\n\nReason carefully, then give the final answer "
                    "as a single letter.")
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]

    if cat == "mbpp":
        user = (f"Write a Python function to solve this task:\n{q}\n\n"
                "Return only the function in a ```python code block.")
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]

    if cat == "bbh":
        if mode == "direct":
            user = f"{q}\n\nAnswer with the option letter only."
        else:
            user = (f"{q}\n\nThink step by step, then give the final answer as the "
                    "option letter in parentheses, e.g. (A).")
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]

    if cat == "math_bench":
        if mode == "direct":
            user = f"{q}\n\nSolve this and give only the final answer in \\boxed{{}}."
        else:
            user = f"{q}\n\nThink step by step, then give the final answer in \\boxed{{}}."
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]

    if cat == "arc":
        opts = _choice_block(item)
        if mode == "direct":
            user = f"{q}\n{opts}\n\nAnswer with the letter only."
        else:
            user = (f"{q}\n{opts}\n\nThink step by step, then give the final answer "
                    "as a single letter.")
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]

    if cat == "arith":
        from .diverse_tasks import ARITH_PROMPT

        user = ARITH_PROMPT.format(q=q)
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]

    if cat == "math":
        if mode == "direct":
            user = f"{q}\n\nGive only the final numeric answer."
        elif mode == "cot":
            user = (
                f"{q}\n\nThink step by step. "
                "Put the final numeric answer after ####."
            )
        else:  # symbolic
            user = (
                f"{q}\n\nReason in a dense symbolic notation (one inference per "
                "line, citing premises). Then give the final numeric answer "
                "after ####."
            )
    else:  # logic / general multiple choice
        opts = _choice_block(item)
        if mode == "direct":
            user = f"{q}\n{opts}\n\nAnswer with the letter only."
        elif mode == "cot":
            user = (
                f"{q}\n{opts}\n\nThink step by step, then give the final answer "
                "as a single letter."
            )
        else:  # symbolic
            if "which term" in q:
                user = (
                    f"{q}\n{opts}\n\n"
                    "Solve by forward chaining. Output ONLY the chain, one "
                    "implication per line as 'term -> next', using only given "
                    "premises that extend the chain from the subject term. No "
                    "prose and no listing of all the facts. Stop at a term that "
                    "is in the options, then give its letter.\n\n"
                    "Example:\n"
                    "Facts: Every a is a b. Every b is a c. Every x is a y.\n"
                    "Question: Every a is ultimately a subtype of which term?\n"
                    "A. c\nB. y\nC. x\nD. b\n"
                    "a -> b\nb -> c\nAnswer: A\n\n"
                    "Now solve the given problem in the same compact format."
                )
            else:
                user = (
                    f"{q}\n{opts}\n\n"
                    "Solve by forward chaining from the subject term. Output ONLY "
                    "the chain, one implication per line as 'term -> next', using "
                    "only given premises that extend the chain. No prose. Then "
                    "decide: if the chain reaches the queried term answer Yes, "
                    "otherwise No. End with 'Answer: A' for Yes or 'Answer: B' for No."
                )

    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]