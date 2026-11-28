"""3-tier gold-free soundness verifier for the verify->refine halting loop (HALTING_IMPL_PLAN §1.3 & §3.1).

severity:
  pass = full valid faithful chain under prompt premises only -> HALT/COMMIT
  soft = plausible answer, 0 hallucinations, non-degenerate, consistent, >=1 valid step,
         failing only soft checks (n_valid < min_steps, missing optional marker) -> COMMIT, DO NOT REFINE
  hard = degenerate OR hallucinated OR spam OR missing symbolic answer OR inconsistent
         OR 0 valid steps -> REFINE only these.

Uses ``reward_symbolic.verify_soundness_core`` which enforces a strict sanitization barrier
stripping ``gold`` and all gold-only verifier keys before running Z3/AST/frozenset checks.
"""
from native_symbolic import extract_round_text, to_meta
from reward_symbolic import verify_soundness_core


def verify_soundness(prompt, completion, task, native=True):
    raw = completion or ""
    if native:
        comp_meta = to_meta(extract_round_text(raw))
    else:
        comp_meta = raw
    return verify_soundness_core(prompt, comp_meta, task, raw_completion=raw)
