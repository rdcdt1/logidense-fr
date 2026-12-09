"""Outer Conclusion-Block Carry-Over Loop with Persistent Inline SymPy-CAS Memory (`epoch_cas_loop.py`).

Implements context-compacting multi-epoch reasoning designed for 8 GB GPUs (RTX 4070):
  - Instead of one giant unbroken 4k–16k token KV cache (which slows attention and lets
    earlier hallucinations like `4+16+8=30` poison later tokens even after `[CAS] => 28`),
    reasoning proceeds in bounded epochs (e.g. `epoch_max_new = 1536` tokens each).
  - Between Epoch `e` and Epoch `e+1`:
      1. **100% of Epoch `e`'s scratch work and KV cache are discarded** (flat VRAM forever!).
      2. **ONLY two compact, structured artifacts carry forward:**
         - `[VERIFIED CAS MEMORY]`: exact deduplicated `[CAS] expr => result` facts computed
           by SymPy (zero hallucination, and ALL bound variables stay live in `cas_backend`!).
         - `[CARRIED CONCLUSION]`: compact `<CONCLUSION>` block (~120–220 tokens) explicitly
           separating `VERIFIED`, `HYPOTHESES`, `DEAD_ENDS`, and `NEXT_SUBGOAL`.
  - **Adaptive Progress-Based Halting (no tight arbitrary token wall):**
      - Halts in Epoch 1 immediately when a clean final answer is reached (`0` extra overhead!).
      - If `ThrashGuard` fires mid-epoch (`stop_on_thrash=True`), immediately closes the poisoned
        epoch, compacts verified facts, wipes the poisoned KV cache, and resumes cleanly in Epoch `e+1`!
      - Halts automatically if `max_stagnant` consecutive epochs add neither a new verified `[CAS]`
        fact nor a meaningfully new `<CONCLUSION>` (preventing infinite spinning).

Works seamlessly with BOTH raw `Qwen3ForCausalLM` (`DynamicCache`) AND `LoopedQwen3`
(`LoopedDynamicCache`, `Base-Looped` / `Lever 3C` at `T=1/2/3`, `omega`), with zero gold/verifier access.
"""
from __future__ import annotations

import re
import time
from typing import Any

from cas_alu import CasSession, PersistentCasWorker, generate_with_cas_alu
from eval_frontier_hard import _format_chat

_CONCLUSION_RE = re.compile(r"<CONCLUSION>(.*?)</CONCLUSION>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_CONCLUSION_RE = re.compile(r"<CONCLUSION>(.*)$", re.DOTALL | re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9_]+")
_MMLU_ANS_RE = re.compile(
    r"(?:the\s+answer\s+is\s*\(?([A-J])\)?|\\boxed\{\s*\(?([A-J])\)?\s*\}|(?:^|\n)\s*answer\s*[:=]\s*\(?([A-J])\)?\b)",
    re.IGNORECASE,
)


def extract_conclusion_block(text: str) -> str | None:
    """Extract `<CONCLUSION>...</CONCLUSION>` (or unclosed `<CONCLUSION>...`) cleanly."""
    if not text:
        return None
    ms = _CONCLUSION_RE.findall(text)
    if ms:
        body = ms[-1].strip()
        return body if body else None
    m = _UNCLOSED_CONCLUSION_RE.search(text)
    if m:
        body = m.group(1).strip()
        return body if body else None
    return None


def has_clean_final_answer(text: str, suite: str) -> tuple[bool, str]:
    """Strictly syntax/format-only check (ZERO gold access) for whether an epoch produced a final answer."""
    from eval.datasets import _extract_boxed

    if not text or not text.strip():
        return False, ""
    if suite == "aime_24_25":
        bx = _extract_boxed(text)
        if bx is None:
            return False, ""
        cleaned = bx.strip().replace("$", "").replace(",", "").replace(" ", "")
        m = re.fullmatch(r"0*(\d{1,3})(?:\.0+)?", cleaned)
        if m and 0 <= int(m.group(1)) <= 999:
            return True, str(int(m.group(1)))
        return False, ""
    if suite in ("olympiad_physics", "math_l5"):
        bx = _extract_boxed(text)
        if bx is not None and bx.strip():
            return True, bx.strip()
        return False, ""
    if suite == "mmlu_pro_stem":
        m = _MMLU_ANS_RE.search(text)
        if m:
            let = next((g for g in m.groups() if g), "")
            if let:
                return True, let.upper()
        return False, ""
    if suite == "frontier_v2":
        m = re.search(r"=>\s*ANS:\s*([^\r\n]+)", text, re.IGNORECASE)
        if m and m.group(1).strip():
            return True, m.group(1).strip()
        return False, ""
    bx = _extract_boxed(text)
    if bx is not None and bx.strip():
        return True, bx.strip()
    return False, ""


def jaccard_similarity(a: str, b: str) -> float:
    """Normalized word-set Jaccard similarity for adaptive stagnation detection."""
    sa = set(_WORD_RE.findall((a or "").lower()))
    sb = set(_WORD_RE.findall((b or "").lower()))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb)) / float(len(sa | sb))


def _suite_answer_format(suite: str) -> str:
    if suite == "aime_24_25":
        return "exact integer (0 to 999) inside \\boxed{<int>}"
    if suite == "olympiad_physics":
        return "final numerical answer in the requested units inside \\boxed{<number>}"
    if suite == "math_l5":
        return "exact simplified answer inside \\boxed{...}"
    if suite == "mmlu_pro_stem":
        return "`The answer is (X)` where X is the single uppercase option letter"
    if suite == "frontier_v2":
        return "`=> ANS: <answer>`"
    return "final answer inside \\boxed{...}"


def build_epoch_messages(
    item: dict[str, Any],
    suite: str,
    *,
    epoch_idx: int,
    max_epochs: int,
    prior_conclusion: str = "",
    verified_cas_facts: list[str] | None = None,
) -> list[dict[str, str]]:
    """Build fresh-KV messages for Outer Reasoning Epoch `epoch_idx` carrying ONLY verified state."""
    q = str(item.get("question") or item.get("prompt") or "").strip()
    ans_fmt = _suite_answer_format(suite)
    facts = verified_cas_facts or []

    sys_msg = (
        "You are an expert mathematical and scientific problem solver with a live inline SymPy CAS (`[CAS]`). "
        "Write compact symbolic steps — do NOT ramble or do multi-step arithmetic/algebra by hand. "
        "Whenever computing, simplifying, factoring, solving, integrating, or checking combinatorics/mod arithmetic, "
        "write a single line `[CAS] <expr> =>` and the exact result appears immediately (variables persist across epochs). "
        "Example:\n"
        "[CAS] sol = solve(2*x + 5 == 17, x) => [6]\n"
        "[CAS] comb(6, 2) => 15\n\n"
        f"You are on Reasoning Epoch {epoch_idx}/{max_epochs} with a fresh scratchpad:\n"
        f"- If you solve the problem completely, output the {ans_fmt} and stop.\n"
        "- If the problem still needs another stage, stop cleanly with a concise checkpoint block:\n"
        "<CONCLUSION>\n"
        "- VERIFIED: key proven facts/equations\n"
        "- HYPOTHESES: unverified claims to check\n"
        "- DEAD_ENDS: approaches ruled out (do not repeat)\n"
        "- NEXT_SUBGOAL: exact next step to solve\n"
        "</CONCLUSION>"
    )

    if epoch_idx == 1 or (not prior_conclusion and not facts):
        user_msg = q
    else:
        sections: list[str] = [f"Problem:\n{q}"]
        if facts:
            fact_lines = "\n".join(f"  {f}" for f in facts[-16:])
            sections.append(
                "Verified [CAS] Memory from prior epochs (100% exact; bound variables remain live in [CAS]):\n"
                + fact_lines
            )
        if prior_conclusion:
            sections.append(f"Carried <CONCLUSION> from Epoch {epoch_idx - 1}:\n{prior_conclusion}")
        sections.append(
            f"Prior scratch work and dead ends have been cleared. Continue directly from this verified state "
            f"(do NOT redo solved steps or repeat dead ends). Use `[CAS] ... =>` for calculations and finish with the {ans_fmt}."
        )
        user_msg = "\n\n".join(sections)

    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_compaction_messages(
    item: dict[str, Any],
    epoch_idx: int,
    epoch_text: str,
    prior_conclusion: str,
    verified_cas_facts: list[str],
    stopped_by_thrash: bool,
) -> list[dict[str, str]]:
    """Build a short fresh-KV compaction call (~220 tokens) when an epoch hits budget or thrash without `<CONCLUSION>`."""
    q = str(item.get("question") or item.get("prompt") or "").strip()
    tail = epoch_text[-2200:].strip()
    sys_msg = (
        "Compress the scratchpad progress below into ONE ultra-concise `<CONCLUSION>` block (<= 160 words) so the next "
        "fresh epoch can continue cleanly without repeating work or loops. Output ONLY:\n"
        "<CONCLUSION>\n"
        "- VERIFIED: only rock-solid equations/numbers (especially from [CAS])\n"
        "- HYPOTHESES: tentative claims not yet proven\n"
        "- DEAD_ENDS: loops, contradictions, or failed paths to avoid\n"
        "- NEXT_SUBGOAL: concrete next calculation or step\n"
        "</CONCLUSION>"
    )
    parts = [f"Problem:\n{q[:1200]}"]
    if prior_conclusion:
        parts.append(f"Previous Conclusion:\n{prior_conclusion[:800]}")
    if verified_cas_facts:
        parts.append("Verified [CAS] Results:\n" + "\n".join(verified_cas_facts[-12:]))
    note = " (interrupted due to repetition/thrash — discard the loop and keep only verified state!)" if stopped_by_thrash else ""
    parts.append(f"Epoch {epoch_idx} Scratchpad Tail{note}:\n{tail}")
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": "\n\n".join(parts)}]


def _fallback_conclusion(epoch_text: str, verified_cas_facts: list[str], prior_conclusion: str) -> str:
    """Deterministic fallback conclusion if compaction output is empty."""
    lines: list[str] = []
    if verified_cas_facts:
        lines.append("- VERIFIED: " + "; ".join(verified_cas_facts[-6:]))
    elif prior_conclusion:
        lines.append(prior_conclusion[:400])
    tail_lines = [ln.strip() for ln in epoch_text.splitlines() if ln.strip()][-3:]
    if tail_lines:
        lines.append("- NEXT_SUBGOAL: Continue cleanly from: " + " | ".join(tail_lines)[:240])
    return "\n".join(lines) if lines else "- NEXT_SUBGOAL: Try a fresh concise symbolic setup with [CAS]."


def run_epoch_cas_loop(
    model: Any,
    tok: Any,
    item: dict[str, Any],
    suite: str,
    *,
    is_looped: bool = False,
    num_passes: int = 1,
    omega: float = 0.0,
    max_epochs: int = 4,
    epoch_max_new: int = 1536,
    summary_max_new: int = 220,
    max_stagnant: int = 2,
    temperature: float = 0.0,
    top_p: float = 0.95,
    disable_thinking: bool = False,
    cas_backend: CasSession | PersistentCasWorker | None = None,
    enable_cas: bool = True,
    enable_thrash_guard: bool = True,
    max_cas_calls_per_epoch: int = 18,
    retroactive_damping: float = 0.0,
) -> dict[str, Any]:
    """Execute Outer Conclusion-Block Carry-Over Loop across bounded fresh-KV epochs with persistent `[CAS]` memory."""
    t0 = time.time()
    owns_session = False
    if enable_cas and cas_backend is None:
        cas_backend = CasSession()
        owns_session = True
    elif enable_cas and cas_backend is not None:
        cas_backend.reset()

    verified_facts: list[str] = []
    verified_fact_set: set[str] = set()
    prior_conclusion = ""
    conclusions: list[str] = []
    epoch_logs: list[dict[str, Any]] = []

    total_tokens = 0
    peak_epoch_tokens = 0
    total_cas_calls = 0
    total_cas_ok = 0
    total_cas_err = 0
    total_thrash_resets = 0
    total_retro_refinements = 0
    stagnant_epochs = 0
    halt_reason = "max_epochs"
    best_text = ""
    best_ans = ""

    for ep in range(1, max(1, int(max_epochs)) + 1):
        msgs = build_epoch_messages(
            item,
            suite,
            epoch_idx=ep,
            max_epochs=max_epochs,
            prior_conclusion=prior_conclusion,
            verified_cas_facts=verified_facts,
        )
        p_str = _format_chat(tok, msgs, disable_thinking=disable_thinking)

        gen = generate_with_cas_alu(
            model=model,
            tok=tok,
            prompt_str=p_str,
            is_looped=is_looped,
            num_passes=num_passes,
            omega=omega,
            max_new_tokens=epoch_max_new,
            temperature=temperature,
            top_p=top_p,
            cas_backend=cas_backend,
            reset_cas_session=False,  # Session already reset once at problem start; keep vars alive across epochs!
            enable_cas=enable_cas,
            enable_thrash_guard=enable_thrash_guard,
            stop_on_thrash=True,  # Wipe poisoned KV cache cleanly instead of continuing in thrash!
            stop_strings=("</CONCLUSION>",),
            max_cas_calls=max_cas_calls_per_epoch,
            retroactive_damping=retroactive_damping,
        )

        ep_text = str(gen["text"])
        ep_toks = int(gen["n_tokens"])
        total_tokens += ep_toks
        peak_epoch_tokens = max(peak_epoch_tokens, ep_toks)
        total_cas_calls += int(gen["cas_calls"])
        total_cas_ok += int(gen["cas_ok"])
        total_cas_err += int(gen["cas_err"])
        total_retro_refinements += int(gen.get("retroactive_refinements", 0))
        stopped_thrash = bool(gen.get("stopped_by_thrash", False))
        if stopped_thrash:
            total_thrash_resets += 1

        # Harvest ALL exact succeeded `[CAS]` facts from this epoch into verified cross-epoch memory
        new_facts_ep = 0
        for rec in gen.get("cas_log", []):
            if rec.get("ok") and rec.get("result"):
                f_str = f"[CAS] {rec['expr']} => {rec['result']}"
                if f_str not in verified_fact_set:
                    verified_fact_set.add(f_str)
                    verified_facts.append(f_str)
                    new_facts_ep += 1

        has_ans, ans_val = has_clean_final_answer(ep_text, suite)
        ep_conc = extract_conclusion_block(ep_text)

        epoch_logs.append({
            "epoch": ep,
            "n_tokens": ep_toks,
            "cas_calls": int(gen["cas_calls"]),
            "cas_ok": int(gen["cas_ok"]),
            "new_verified_facts": new_facts_ep,
            "stopped_by_thrash": stopped_thrash,
            "stopped_by_tag": str(gen.get("stopped_by_tag", "")),
            "has_final_answer": has_ans,
            "extracted_ans": ans_val,
            "elapsed_s": float(gen["elapsed_s"]),
        })

        best_text = ep_text
        if has_ans and not stopped_thrash:
            best_ans = ans_val
            halt_reason = "solved"
            break

        if ep >= int(max_epochs):
            halt_reason = "max_epochs"
            break

        # Compact Epoch `ep` into a tiny `<CONCLUSION>` block, then discard all scratch work + KV cache!
        if ep_conc:
            new_conc = ep_conc
        else:
            c_msgs = build_compaction_messages(
                item, ep, ep_text, prior_conclusion, verified_facts, stopped_thrash
            )
            c_str = _format_chat(tok, c_msgs, disable_thinking=disable_thinking)
            c_gen = generate_with_cas_alu(
                model=model,
                tok=tok,
                prompt_str=c_str,
                is_looped=is_looped,
                num_passes=num_passes,
                omega=omega,
                max_new_tokens=summary_max_new,
                temperature=0.0,
                cas_backend=None,
                enable_cas=False,
                enable_thrash_guard=False,
                stop_strings=("</CONCLUSION>",),
            )
            total_tokens += int(c_gen["n_tokens"])
            new_conc = extract_conclusion_block(str(c_gen["text"])) or str(c_gen["text"]).strip()
            if not new_conc:
                new_conc = _fallback_conclusion(ep_text, verified_facts, prior_conclusion)

        # Adaptive progress check: prevent spinning if 2 consecutive epochs add no new verified info
        sim = jaccard_similarity(prior_conclusion, new_conc) if prior_conclusion else 0.0
        if new_facts_ep == 0 and prior_conclusion and sim >= 0.78:
            stagnant_epochs += 1
        else:
            stagnant_epochs = 0

        conclusions.append(new_conc)
        prior_conclusion = new_conc

        if stagnant_epochs >= int(max_stagnant):
            halt_reason = "stagnant"
            break

    if owns_session and isinstance(cas_backend, CasSession):
        cas_backend.reset()

    return {
        "text": best_text,
        "extracted_ans": best_ans,
        "epochs_used": len(epoch_logs),
        "halt_reason": halt_reason,
        "n_tokens": total_tokens,
        "peak_epoch_tokens": peak_epoch_tokens,
        "cas_calls": total_cas_calls,
        "cas_ok": total_cas_ok,
        "cas_err": total_cas_err,
        "thrash_resets": total_thrash_resets,
        "retroactive_refinements": total_retro_refinements,
        "verified_cas_facts": verified_facts,
        "conclusions": conclusions,
        "epoch_logs": epoch_logs,
        "elapsed_s": round(time.time() - t0, 2),
    }
