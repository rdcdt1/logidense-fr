"""Blind Two-Stage `CodeNow` Prose-Cap Controller (`code_prose_guard.py`).

Prevents verbal-planning truncation on competitive programming prompts without altering
model weights or touching fast-finishing problems:
  1. Stage A runs normal batched generation up to `prose_cap` tokens (default `640`,
     reusing exact `B=2` `CUDAGraph` decoding).
  2. Any rollout that already emitted EOS (`nt < prose_cap - 2`) returns untouched (bit-exact!).
  3. Any rollout that hit `prose_cap`:
       - If it already opened a ```` ```python ```` (or ```` ``` ````) block, Stage B continues
         seamlessly from `prompt + raw_a` for up to `max_new - prose_cap` tokens.
       - If it has NOT yet opened a code fence (verbal planning rampage), injects the clean
         phase-transition cue `CODE_PHASE_BRIDGE` (`\\n\\nNow implement the complete Python solution:\\n```python\\n`)
         and runs Stage B so `Exec-K8` ALWAYS receives executable Python code to test against
         prompt-only public samples!
"""
from __future__ import annotations

import re
from typing import Any, Callable

CODE_PHASE_BRIDGE = "\n\nNow implement the complete, fast Python 3 solution:\n```python\n"
_OPEN_FENCE_RE = re.compile(r"```(?:python|py)?\b", re.IGNORECASE)


def needs_code_bridge(raw_stage_a: str, n_tokens: int, prose_cap: int) -> str:
    """Classify Stage-A rollout into `'done'`, `'continue_code'`, or `'inject_bridge'`."""
    if int(n_tokens) < max(1, int(prose_cap) - 2):
        return "done"
    if _OPEN_FENCE_RE.search(raw_stage_a or ""):
        # Already opened a fence: check if an unclosed fence is still being written
        n_fences = len(re.findall(r"```", raw_stage_a or ""))
        if n_fences % 2 == 1:
            return "continue_code"
        return "done"
    return "inject_bridge"


def generate_code_with_prose_cap(
    gen_batch_fn: Callable[[list[str], int], tuple[list[str], list[int]]],
    prompt_strs: list[str],
    *,
    max_new: int = 2048,
    prose_cap: int = 640,
    bridge_text: str = CODE_PHASE_BRIDGE,
) -> tuple[list[str], list[int], dict[str, int]]:
    """Run two-stage blind `CodeNow` generation using any batched `gen_batch_fn(prompts, cap)`.

    Returns `(final_texts, total_tokens, stats)` where `stats` tracks `done_stage_a`,
    `continued_code`, and `bridged_prose`.
    """
    n = len(prompt_strs)
    if n == 0:
        return [], [], {"done_stage_a": 0, "continued_code": 0, "bridged_prose": 0}
    if prose_cap <= 0 or prose_cap >= max_new:
        outs, lens = gen_batch_fn(prompt_strs, int(max_new))
        return outs, lens, {"done_stage_a": n, "continued_code": 0, "bridged_prose": 0}

    outs_a, lens_a = gen_batch_fn(prompt_strs, int(prose_cap))
    final_outs = list(outs_a)
    final_lens = list(lens_a)

    stage_b_idxs: list[int] = []
    stage_b_prompts: list[str] = []
    stage_b_prefixes: list[str] = []
    stats = {"done_stage_a": 0, "continued_code": 0, "bridged_prose": 0}

    for i, (p_s, raw_a, nt_a) in enumerate(zip(prompt_strs, outs_a, lens_a)):
        action = needs_code_bridge(raw_a, nt_a, prose_cap)
        if action == "done":
            stats["done_stage_a"] += 1
            continue
        if action == "continue_code":
            stats["continued_code"] += 1
            prefix = raw_a
        else:
            stats["bridged_prose"] += 1
            prefix = raw_a.rstrip() + bridge_text
        stage_b_idxs.append(i)
        stage_b_prompts.append(p_s + prefix)
        stage_b_prefixes.append(prefix)

    rem_cap = max(64, int(max_new) - int(prose_cap))
    if stage_b_idxs:
        outs_b, lens_b = gen_batch_fn(stage_b_prompts, rem_cap)
        for idx, pref, raw_b, nt_b in zip(stage_b_idxs, stage_b_prefixes, outs_b, lens_b):
            final_outs[idx] = pref + raw_b
            final_lens[idx] = int(final_lens[idx]) + int(nt_b)

    return final_outs, final_lens, stats
