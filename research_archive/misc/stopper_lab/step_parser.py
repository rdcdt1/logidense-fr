"""Exact step segmentation, anti-leakage footer stripping, and per-step Z3/AST labeling.

Supports all 6 LogiDense families (14 subfamilies) plus OOD/free-form reasoning
(e.g., BBH). Imports verifier primitives read-only from the parent repo without
modifying any active training files.
"""
from __future__ import annotations

import os
import re
import sys
from fractions import Fraction
from typing import Any

import z3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval.symbolic import entails, verify_symbolic_chain
from native_symbolic import extract_round_text, score_native, to_meta
from reward_symbolic import (
    META_RE,
    TOK,
    _answers_equal,
    _check_ordering_intermediate_steps,
    _check_weighted_step_comparisons,
    _eval_set_expr,
    _extract_impl_chains,
    _extract_ordering_chain,
    _extract_step_edges,
    _normalize_num_str,
    _normalize_yesno,
    _parse_set_literal,
    _safe_eval_arith,
    _sanitize_task_gold_free,
    _top_level_split,
    _z3_disjoint_check,
    _z3_disjunctive_branch_contra,
    _z3_verify_topo_order,
    check_ordering_constraints_z3,
    extract_symbolic_answer,
    is_degenerate_text,
)
from verify_soundness import verify_soundness

STEP_TYPE_TO_ID = {
    "GIVEN": 0,
    "STEP": 1,
    "SPLIT": 2,
    "CASE": 3,
    "CHAIN": 4,
    "INLINE_CHECK": 5,
    "ANS": 6,
    "HALT_CHECK": 7,
    "OTHER": 8,
}
NUM_STEP_TYPES = len(STEP_TYPE_TO_ID)

ACTION_STOP = 0
ACTION_CONTINUE = 1
ACTION_ABSTAIN = 2

_POST_ANS_CHECK_FOOTER_RE = re.compile(
    r"(?:[ \t]*\r?\n|[ \t]+)CHECK:(?:[ \t]*(?:TRUE\b|CONTRA:|FINAL\b).*)?$",
    re.DOTALL,
)
_BARE_TRAILING_CHECK_RE = re.compile(
    r"(?:[ \t]*\r?\n|[ \t]+)CHECK:[ \t]*(?:TRUE\b.*|CONTRA:.*|FINAL\b.*)?$",
    re.DOTALL,
)
_QED_TRAILER_RE = re.compile(r"[ \t]*\bQED\b.*$", re.DOTALL)


# --------------------------------------------------------------------------- #
# Anti-leakage footer stripping & step / premise segmentation
# --------------------------------------------------------------------------- #
def strip_post_check_footer(round_text: str) -> tuple[str, int]:
    """Strip post-ANS `CHECK: TRUE FINAL` / `CHECK: CONTRA: ...` and NL suffix.

    CRITICAL ANTI-LEAKAGE GUARD: The stopper must NEVER see `TRUE FINAL` or
    `CONTRA: <diag>` (nor the post-FINAL NL answer sentence) when scoring a draft.
    Returns ``(clean_draft, end_char_idx)`` where ``round_text[:end_char_idx]``
    equals the unstripped prefix up to the draft boundary.
    """
    if not round_text:
        return "", 0

    text = round_text
    ans_idx = text.rfind("ANS:")
    if ans_idx != -1:
        tail = text[ans_idx:]
        m_chk = _POST_ANS_CHECK_FOOTER_RE.search(tail)
        if m_chk:
            cut = ans_idx + m_chk.start()
            draft = text[:cut].rstrip()
            return draft, len(draft)
        # Also stop right at the end of the `=> ANS: ...` line (before any NL sentence)
        nl_pos = tail.find("\n")
        if nl_pos != -1:
            after_nl = tail[nl_pos + 1:].lstrip()
            # If the line after ANS: is CHECK: or NL prose (not symbolic), cut before it
            if not re.match(r"^(?:GIVEN|STEP|SPLIT|CASE|CHAIN)\b", after_nl):
                cut = ans_idx + nl_pos
                draft = text[:cut].rstrip()
                return draft, len(draft)
        m_qed = _QED_TRAILER_RE.search(tail)
        if m_qed:
            cut = ans_idx + m_qed.start()
            draft = text[:cut].rstrip()
            return draft, len(draft)
        draft = text.rstrip()
        return draft, len(draft)

    m_bare = _BARE_TRAILING_CHECK_RE.search(text)
    if m_bare:
        draft = text[:m_bare.start()].rstrip()
        return draft, len(draft)
    draft = text.rstrip()
    return draft, len(draft)


def _classify_step_line(line: str, seen_ans: bool) -> str:
    s = line.strip()
    if not s:
        return "OTHER"
    if s.startswith("GIVEN:"):
        return "GIVEN"
    if s.startswith("STEP:"):
        return "STEP"
    if s.startswith("SPLIT:"):
        return "SPLIT"
    if s.startswith("CASE:"):
        return "CASE"
    if s.startswith("CHAIN:"):
        return "CHAIN"
    if s.startswith("=>") or s.startswith("ANS:") or re.search(r"(?:^|\s)=>.*\bANS:", s):
        return "ANS"
    if s.startswith("CHECK:"):
        return "HALT_CHECK" if seen_ans else "INLINE_CHECK"
    if "ANS:" in s:
        return "ANS"
    return "OTHER"


def parse_round_steps(round_text: str, strip_footer: bool = True, max_steps: int = 48) -> list[dict[str, Any]]:
    """Segment a single round draft into typed step spans with exact char offsets."""
    draft = strip_post_check_footer(round_text)[0] if strip_footer else (round_text or "")
    if not draft.strip():
        return []

    raw_spans: list[tuple[int, int, str]] = []
    pos = 0
    for line in draft.splitlines(keepends=True):
        ln_strip = line.strip()
        if ln_strip:
            l_start = pos + line.find(ln_strip)
            l_end = l_start + len(ln_strip)
            raw_spans.append((l_start, l_end, ln_strip))
        pos += len(line)

    # Free-form OOD prose fallback (e.g., single-paragraph BBH CoT): split into sentences
    if len(raw_spans) == 1 and len(raw_spans[0][2]) > 220:
        base_start, _, full_s = raw_spans[0]
        sent_spans: list[tuple[int, int, str]] = []
        for m in re.finditer(r"[^.!?\n]+(?:[.!?]+|$)", full_s):
            chunk = m.group(0).strip()
            if chunk:
                s0 = base_start + m.start() + m.group(0).find(chunk)
                sent_spans.append((s0, s0 + len(chunk), chunk))
        if len(sent_spans) >= 2:
            raw_spans = sent_spans

    steps: list[dict[str, Any]] = []
    seen_ans = False
    for idx, (c0, c1, txt) in enumerate(raw_spans[:max_steps]):
        stype = _classify_step_line(txt, seen_ans)
        if stype == "ANS":
            seen_ans = True
        steps.append({
            "step_idx": idx,
            "char_start": c0,
            "char_end": c1,
            "text": txt,
            "step_type": stype,
            "step_type_id": STEP_TYPE_TO_ID[stype],
            "is_post_ans": seen_ans and stype != "ANS",
        })
    return steps


def parse_prompt_segments(prompt_text: str, max_segments: int = 32) -> list[dict[str, Any]]:
    """Split user prompt into premise/clue/option spans for prompt-attending stoppers (B1)."""
    if not prompt_text or not prompt_text.strip():
        return []
    raw_chunks: list[tuple[int, int, str]] = []
    pos = 0
    for line in prompt_text.splitlines(keepends=True):
        stripped = line.strip()
        if not stripped:
            pos += len(line)
            continue
        line_base = pos + line.find(stripped)
        if len(stripped) > 140 and not re.match(r"^[A-F][.)]\s", stripped):
            for m in re.finditer(r"[^.!?\n]+(?:[.!?]+|$)", stripped):
                seg = m.group(0).strip()
                if seg:
                    s0 = line_base + m.start() + m.group(0).find(seg)
                    raw_chunks.append((s0, s0 + len(seg), seg))
        else:
            raw_chunks.append((line_base, line_base + len(stripped), stripped))
        pos += len(line)

    # Merge tiny trailing fragments or compress if > max_segments
    if len(raw_chunks) > max_segments:
        stride = (len(raw_chunks) + max_segments - 1) // max_segments
        merged = []
        for i in range(0, len(raw_chunks), stride):
            grp = raw_chunks[i : i + stride]
            c0, c1 = grp[0][0], grp[-1][1]
            merged.append((c0, c1, prompt_text[c0:c1].strip()))
        raw_chunks = merged[:max_segments]

    return [
        {"seg_idx": i, "char_start": c0, "char_end": c1, "text": t}
        for i, (c0, c1, t) in enumerate(raw_chunks)
    ]


def align_spans_to_tokens(
    full_text: str,
    spans: list[dict[str, Any]],
    tok,
    char_offset: int = 0,
    total_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """Map character spans inside ``full_text`` to inclusive-exclusive token ranges."""
    if not spans:
        return []
    try:
        enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        n_tok = len(enc["input_ids"])
    except Exception:
        # Fallback if a slow tokenizer lacks return_offsets_mapping
        ids = tok(full_text, add_special_tokens=False)["input_ids"]
        n_tok = len(ids)
        offsets = []
        cursor = 0
        for tid in ids:
            piece = tok.decode([tid], skip_special_tokens=False)
            ln = max(1, len(piece))
            offsets.append((cursor, min(len(full_text), cursor + ln)))
            cursor = min(len(full_text), cursor + ln)

    if total_tokens is not None:
        n_tok = min(n_tok, total_tokens)
        offsets = offsets[:n_tok]
    if n_tok == 0:
        return [{**sp, "tok_start": 0, "tok_end": 0} for sp in spans]

    aligned = []
    for sp in spans:
        cs = sp["char_start"] + char_offset
        ce = sp["char_end"] + char_offset
        ts = None
        te = None
        for idx, (o0, o1) in enumerate(offsets):
            if o1 <= cs:
                continue
            if o0 >= ce:
                break
            if ts is None:
                ts = idx
            te = idx + 1
        if ts is None:
            # Clamp to nearest token boundary
            ts = min(n_tok - 1, max(0, next((i for i, (o0, _) in enumerate(offsets) if o0 >= cs), n_tok - 1)))
            te = min(n_tok, ts + 1)
        aligned.append({**sp, "tok_start": int(ts), "tok_end": int(max(ts + 1, te))})
    return aligned


# --------------------------------------------------------------------------- #
# Family-specific per-step Z3 / AST / frozenset labelers
# --------------------------------------------------------------------------- #
_ORDERING_SOLVE_CACHE: dict[str, dict[str, int] | None] = {}


def _solve_ordering_rank_map(task: dict) -> dict[str, int] | None:
    """Solve prompt ordering constraints via Z3 (100% gold-free) to get unique rank_map."""
    tid = str(task.get("id") or "")
    if tid and tid in _ORDERING_SOLVE_CACHE:
        return _ORDERING_SOLVE_CACHE[tid]

    v = task.get("verifier") or {}
    entities = list(v.get("entities") or [])
    constraints = list(v.get("constraints") or [])
    if not entities or not constraints:
        return None

    n = len(entities)
    zpos = {e: z3.Int(f"ord_{i}") for i, e in enumerate(entities)}
    s = z3.Solver()
    s.add(z3.Distinct(*[zpos[e] for e in entities]))
    for e in entities:
        s.add(zpos[e] >= 1, zpos[e] <= n)
    for c in constraints:
        k = c["type"]
        if k == "above":
            s.add(zpos[c["a"]] < zpos[c["b"]])
        elif k == "adj_above":
            s.add(zpos[c["a"]] + 1 == zpos[c["b"]])
        elif k == "pos":
            s.add(zpos[c["a"]] == int(c["pos"]))
        elif k == "not_pos":
            s.add(zpos[c["a"]] != int(c["pos"]))
        elif k == "not_extreme":
            s.add(zpos[c["a"]] != 1, zpos[c["a"]] != n)
        elif k == "between":
            s.add(zpos[c["b"]] - zpos[c["a"]] == int(c["gap"]) + 1)

    rmap = None
    if s.check() == z3.sat:
        m = s.model()
        rmap = {e: int(m[zpos[e]].as_long()) for e in entities}
    if tid:
        _ORDERING_SOLVE_CACHE[tid] = rmap
    return rmap


def _label_steps_arithmetic(steps: list[dict], task: dict, gold_aware: bool) -> tuple[list[int], list[str]]:
    v = task.get("verifier") or {}
    floor_div = v.get("div_mode", "floor") == "floor"
    prompt_nums = {int(x) for x in v.get("prompt_numbers", [])}
    gold_frac = _normalize_num_str(str(task["gold"])) if (gold_aware and "gold" in task) else None
    env: dict[str, Fraction] = {}
    last_val: Fraction | None = None
    valids: list[int] = []
    reasons: list[str] = []

    for sp in steps:
        stype = sp["step_type"]
        line_meta = to_meta(sp["text"]).strip()
        if stype == "ANS":
            sym_ans = extract_symbolic_answer(line_meta, task.get("answer_type", "int"), task.get("valid_choices", "ABCDEF"))
            sym_f = _normalize_num_str(sym_ans) if sym_ans is not None else None
            if sym_f is None:
                valids.append(0)
                reasons.append("missing_ans")
            elif last_val is not None and sym_f != last_val:
                valids.append(0)
                reasons.append(f"ans_mismatch({sym_f}!={last_val})")
            elif gold_frac is not None and sym_f != gold_frac:
                valids.append(0)
                reasons.append(f"wrong_gold({sym_f}!={gold_frac})")
            else:
                valids.append(1)
                reasons.append("ok")
            continue

        if stype not in ("GIVEN", "STEP", "INLINE_CHECK"):
            valids.append(1)
            reasons.append("ok")
            continue

        is_given = stype == "GIVEN"
        line = line_meta
        for lead in ("given", "step", "let", "check", "int", "num", "real", "var"):
            if line.startswith(TOK[lead]):
                line = line[len(TOK[lead]):].strip()
        for lead in ("int", "num", "real", "var", "let", "term"):
            if line.startswith(TOK[lead]):
                line = line[len(TOK[lead]):].strip()

        step_ok = True
        step_reason = "ok"
        for stmt in _top_level_split(line, TOK["sep"]):
            for lead in ("step", "let", "int", "num", "real", "var"):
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
                lhs_c = META_RE.sub("", lhs).strip()
                if re.match(r"^[A-Za-z_]\w*$", lhs_c):
                    var_name = lhs_c

            if TOK["eq"] in rhs:
                parts = [p.strip() for p in rhs.split(TOK["eq"]) if p.strip()]
                if len(parts) < 2:
                    step_ok = False
                    step_reason = "malformed_eq"
                    continue
                try:
                    vals = [_safe_eval_arith(p, env, floor_div=floor_div) for p in parts]
                    if all(x == vals[0] for x in vals[1:]):
                        val = vals[-1]
                        if var_name:
                            env[var_name] = val
                        last_val = val
                    else:
                        step_ok = False
                        step_reason = f"arith_err({var_name or 'eq'})"
                        # Propagate claimed RHS so downstream locally valid steps don't crash
                        if var_name:
                            env[var_name] = vals[-1]
                        last_val = vals[-1]
                except Exception as e:
                    step_ok = False
                    step_reason = f"arith_eval_err({var_name or str(e)[:24]})"
                    # Still try to parse literal claimed RHS
                    try:
                        claimed = _safe_eval_arith(parts[-1], env, floor_div=floor_div)
                        if var_name:
                            env[var_name] = claimed
                        last_val = claimed
                    except Exception:
                        pass
            else:
                try:
                    val = _safe_eval_arith(rhs, env, floor_div=floor_div)
                    if is_given and prompt_nums and int(val) not in prompt_nums and val == int(val):
                        # Only flag if prompt_nums exists and value seems fabricated? Keep tolerant for derived givens
                        pass
                    if var_name:
                        env[var_name] = val
                    if not is_given:
                        last_val = val
                except Exception:
                    if not is_given:
                        step_ok = False
                        step_reason = f"binding_err({var_name or 'stmt'})"
        valids.append(1 if step_ok else 0)
        reasons.append(step_reason)
    return valids, reasons


def _label_steps_set(steps: list[dict], task: dict, gold_aware: bool) -> tuple[list[int], list[str]]:
    v = task.get("verifier") or {}
    gt_sets = {k: frozenset(val) for k, val in (v.get("sets") or {}).items()}
    env: dict[str, Any] = dict(gt_sets)
    ans_type = task.get("answer_type", "int")
    gold_str = str(task["gold"]).strip() if (gold_aware and "gold" in task) else None
    last_val: Any = None
    valids: list[int] = []
    reasons: list[str] = []

    for sp in steps:
        stype = sp["step_type"]
        line_meta = to_meta(sp["text"]).strip()
        if stype == "ANS":
            sym_ans = extract_symbolic_answer(line_meta, ans_type, task.get("valid_choices", "ABCDEF"))
            ok = sym_ans is not None
            rsn = "ok"
            if not ok:
                rsn = "missing_ans"
            elif ans_type == "yesno" and isinstance(last_val, bool):
                if (_normalize_yesno(sym_ans) == "Yes") != last_val:
                    ok, rsn = False, "ans_mismatch"
                elif gold_str is not None and _normalize_yesno(sym_ans) != _normalize_yesno(gold_str):
                    ok, rsn = False, "wrong_gold"
            elif ans_type == "int" and isinstance(last_val, int) and not isinstance(last_val, bool):
                if _normalize_num_str(sym_ans) != Fraction(last_val):
                    ok, rsn = False, "ans_mismatch"
                elif gold_str is not None and _normalize_num_str(sym_ans) != _normalize_num_str(gold_str):
                    ok, rsn = False, "wrong_gold"
            elif gold_str is not None and not _answers_equal(sym_ans, gold_str, ans_type):
                ok, rsn = False, "wrong_gold"
            valids.append(1 if ok else 0)
            reasons.append(rsn)
            continue

        if stype not in ("GIVEN", "STEP", "INLINE_CHECK"):
            valids.append(1)
            reasons.append("ok")
            continue

        is_given = stype == "GIVEN"
        line = line_meta
        for lead in ("given", "step", "check", "let", "set", "int", "bool"):
            if line.startswith(TOK[lead]):
                line = line[len(TOK[lead]):].strip()
        for lead in ("set", "int", "bool", "var"):
            if line.startswith(TOK[lead]):
                line = line[len(TOK[lead]):].strip()

        step_ok = True
        step_reason = "ok"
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
                lhs_c = META_RE.sub("", lhs).strip()
                if re.match(r"^[A-Za-z_]\w*$", lhs_c):
                    var_name = lhs_c

            if TOK["eq"] in rhs:
                parts = [p.strip() for p in rhs.split(TOK["eq"]) if p.strip()]
                if len(parts) < 2:
                    step_ok, step_reason = False, "malformed_set_eq"
                    continue
                try:
                    vals = [_eval_set_expr(p, env) for p in parts]
                    if all(x == vals[0] and type(x) is type(vals[0]) for x in vals[1:]):
                        val = vals[-1]
                        if var_name and var_name in gt_sets and val != gt_sets[var_name]:
                            step_ok, step_reason = False, f"tampered_set({var_name})"
                        if var_name:
                            env[var_name] = val
                        last_val = val
                    else:
                        step_ok, step_reason = False, f"set_err({var_name or 'check'})"
                        if var_name:
                            env[var_name] = vals[-1]
                        last_val = vals[-1]
                except Exception:
                    step_ok, step_reason = False, f"set_eval_err({var_name or 'stmt'})"
            else:
                try:
                    val = _eval_set_expr(rhs, env)
                    if var_name in gt_sets and val != gt_sets[var_name]:
                        step_ok, step_reason = False, f"tampered_given({var_name})"
                    elif var_name:
                        env[var_name] = val
                        if not is_given:
                            last_val = val
                except Exception:
                    if not is_given:
                        step_ok, step_reason = False, "set_bind_err"
        valids.append(1 if step_ok else 0)
        reasons.append(step_reason)
    return valids, reasons


def _label_steps_graph(steps: list[dict], task: dict, gold_aware: bool) -> tuple[list[int], list[str]]:
    v = task.get("verifier") or {}
    sub = task.get("subfamily", "graph_shortest_path")
    src = v.get("src", "")
    dst = v.get("dst", "")
    nodes = list(v.get("nodes") or [])
    if sub == "graph_weighted_path":
        w_edges = {(u, w_v): int(w) for u, w_v, w in v.get("edges", [])}
        edge_set = set(w_edges.keys())
    else:
        w_edges = {}
        edge_set = {tuple(e) for e in v.get("edges", [])}

    unweighted = list(edge_set)
    valids: list[int] = []
    reasons: list[str] = []
    seen_topo_seq: list[str] | None = None
    placed_nodes: list[str] = []

    for sp in steps:
        stype = sp["step_type"]
        line_meta = to_meta(sp["text"]).strip()
        ok = True
        rsn = "ok"

        if stype == "ANS":
            sym_ans = extract_symbolic_answer(line_meta, task.get("answer_type", "int"), task.get("valid_choices", "ABCDEF"))
            if sym_ans is None:
                ok, rsn = False, "missing_ans"
            elif gold_aware and "gold" in task and not _answers_equal(sym_ans, str(task["gold"]), task.get("answer_type", "int")):
                ok, rsn = False, "wrong_gold"
            valids.append(1 if ok else 0)
            reasons.append(rsn)
            continue

        # Check step-level edges & explicit CHAIN: blocks on this line
        line_step_edges = _extract_step_edges(line_meta)
        line_chains = _extract_impl_chains(line_meta) if TOK["chain"] in line_meta else []
        for e in line_step_edges:
            if e not in edge_set:
                ok, rsn = False, f"hallucinated_edge({e[0]}->{e[1]})"
                break

        if ok and sub == "graph_topo_pos":
            # Check placement line `p<k> := <node>` prerequisite order against already-placed nodes
            if line_meta.startswith(TOK["step"]) and TOK["chain"] not in line_meta:
                lhs_all = line_meta[len(TOK["step"]):].split(TOK["because"], 1)[0].strip()
                if TOK["assign"] in lhs_all:
                    vs, vals = lhs_all.split(TOK["assign"], 1)
                    vc = META_RE.sub("", vs).strip()
                    valc = META_RE.sub("", vals.split(TOK["sep"], 1)[0]).strip()
                    if re.fullmatch(r"p\d+", vc) and valc in set(nodes):
                        # Every prerequisite u -> valc must already appear in placed_nodes
                        missing_pre = [u for (u, tgt) in edge_set if tgt == valc and u not in placed_nodes]
                        if missing_pre:
                            ok, rsn = False, f"topo_prereq({missing_pre[0]}->{valc})"
                        placed_nodes.append(valc)
            if ok and line_chains:
                best_e = max(line_chains, key=len)
                seq = [best_e[0][0]] + [b for _, b in best_e]
                seen_topo_seq = seq
                if len(seq) != len(nodes) or set(seq) != set(nodes):
                    ok, rsn = False, "topo_not_perm"
                elif not _z3_verify_topo_order(nodes, unweighted, seq):
                    ok, rsn = False, "topo_violates"
            elif ok and stype == "INLINE_CHECK" and seen_topo_seq:
                pos_idx = int(v.get("pos", 1))
                if 1 <= pos_idx <= len(seen_topo_seq):
                    expected_node = seen_topo_seq[pos_idx - 1]
                    if expected_node not in sp["text"]:
                        ok, rsn = False, "topo_pos_check_err"

        elif ok and sub in ("graph_shortest_path", "graph_weighted_path"):
            for ch in line_chains:
                bad = next((e for e in ch if e not in edge_set), None)
                if bad is not None:
                    ok, rsn = False, f"hallucinated_edge({bad[0]}->{bad[1]})"
                    break
                if stype == "INLINE_CHECK":
                    c_ok, _ = verify_symbolic_chain(unweighted, ch, src, dst)
                    if not c_ok:
                        ok, rsn = False, "disconnected_best_path"
                        break
            if ok and sub == "graph_weighted_path":
                cmp_ok, cmp_rsn = _check_weighted_step_comparisons(line_meta)
                if not cmp_ok:
                    ok, rsn = False, cmp_rsn
                if ok and TOK["add"] in line_meta and TOK["eq"] in line_meta:
                    seg = line_meta.rsplit(TOK["assign"], 1)[-1] if TOK["assign"] in line_meta else line_meta
                    if TOK["eq"] in seg:
                        lhs, rhs = seg.split(TOK["eq"], 1)
                        rhs = rhs.split(TOK["sep"], 1)[0].split(TOK["therefore"], 1)[0].strip()
                        try:
                            if _safe_eval_arith(lhs, {}, floor_div=True) != _safe_eval_arith(rhs, {}, floor_div=True):
                                ok, rsn = False, "weight_sum_err"
                        except Exception:
                            pass
                if ok and stype == "INLINE_CHECK" and line_chains:
                    c_ok, _ = verify_symbolic_chain(unweighted, line_chains[0], src, dst)
                    if c_ok:
                        true_cost = sum(w_edges[e] for e in line_chains[0])
                        nums = [int(x) for x in re.findall(r"(?<![A-Za-z_-])\d+(?![A-Za-z_-])", sp["text"])]
                        if nums and nums[-1] != true_cost:
                            ok, rsn = False, "weight_sum_err"
        valids.append(1 if ok else 0)
        reasons.append(rsn)
    return valids, reasons


def _label_steps_ordering(steps: list[dict], task: dict, gold_aware: bool) -> tuple[list[int], list[str]]:
    v = task.get("verifier") or {}
    entities = list(v.get("entities") or [])
    constraints = list(v.get("constraints") or [])
    canon = {e.lower(): e for e in entities}
    true_rmap = _solve_ordering_rank_map(task)
    pos_idx = int(v.get("pos", 1))
    valids: list[int] = []
    reasons: list[str] = []
    seen_seq: list[str] | None = None

    for sp in steps:
        stype = sp["step_type"]
        line_meta = to_meta(sp["text"]).strip()
        ok = True
        rsn = "ok"

        if stype == "ANS":
            sym_ans = extract_symbolic_answer(line_meta, task.get("answer_type", "choice"), task.get("valid_choices", "ABCDE"))
            if sym_ans is None:
                ok, rsn = False, "missing_ans"
            elif gold_aware and "gold" in task and not _answers_equal(sym_ans, str(task["gold"]), "choice"):
                ok, rsn = False, "wrong_gold"
            elif seen_seq and len(seen_seq) == len(entities) and 1 <= pos_idx <= len(seen_seq):
                opts = v.get("options", [])
                vc = task.get("valid_choices", "ABCDE")
                if sym_ans in vc and vc.index(sym_ans) < len(opts) and opts[vc.index(sym_ans)] != seen_seq[pos_idx - 1]:
                    ok, rsn = False, "ans_order_mismatch"
            valids.append(1 if ok else 0)
            reasons.append(rsn)
            continue

        if TOK["chain"] in line_meta:
            raw_seq = _extract_ordering_chain(line_meta)
            seq = [canon.get(x.lower(), x) for x in raw_seq]
            seen_seq = seq
            if len(seq) != len(entities) or set(seq) != set(entities):
                ok, rsn = False, "order_not_perm"
            else:
                sat_n, tot_n = check_ordering_constraints_z3(entities, constraints, seq)
                if sat_n < tot_n:
                    ok, rsn = False, f"order_violates({tot_n - sat_n}/{tot_n})"
        elif stype == "STEP" and true_rmap is not None:
            s_ok, s_rsn = _check_ordering_intermediate_steps(line_meta, canon, true_rmap)
            if not s_ok:
                ok, rsn = False, s_rsn
        elif stype == "GIVEN" and true_rmap is not None:
            # Verify any `Entity = k` in GIVEN against true_rmap
            for m in re.finditer(r"([A-Za-z][A-Za-z0-9_-]*)\s*=\s*(\d+)", sp["text"]):
                ent_k = m.group(1).lower()
                if ent_k in canon and true_rmap[canon[ent_k]] != int(m.group(2)):
                    ok, rsn = False, f"bad_given({canon[ent_k]})"
                    break
        elif stype == "INLINE_CHECK" and true_rmap is not None:
            m = re.search(r"pos\s+(\d+)\s*=\s*([A-Za-z][A-Za-z0-9_-]*)", sp["text"], re.IGNORECASE)
            if m and m.group(2).lower() in canon:
                ent = canon[m.group(2).lower()]
                if true_rmap[ent] != int(m.group(1)):
                    ok, rsn = False, f"bad_pos_check({ent})"
        valids.append(1 if ok else 0)
        reasons.append(rsn)
    return valids, reasons


def _label_steps_logic(steps: list[dict], task: dict, gold_aware: bool) -> tuple[list[int], list[str]]:
    v = task.get("verifier") or {}
    sub = task.get("subfamily", "logic_mc_deep")
    facts = [tuple(p) for p in (v.get("pos_facts") if sub == "logic_negation" else v.get("facts", []))]
    fact_set = set(facts)
    start = v.get("start", "")
    neg_fact = v.get("neg_fact")
    mid = neg_fact[0] if (isinstance(neg_fact, (list, tuple)) and len(neg_fact) >= 2) else v.get("mid", "")
    q_target = v.get("query_target") or (neg_fact[1] if (isinstance(neg_fact, (list, tuple)) and len(neg_fact) >= 2) else v.get("target", ""))

    valids: list[int] = []
    reasons: list[str] = []
    saw_neg = False
    last_chain: list[tuple[str, str]] = []

    for sp in steps:
        stype = sp["step_type"]
        line_meta = to_meta(sp["text"]).strip()
        ok = True
        rsn = "ok"

        line_chains = _extract_impl_chains(line_meta)
        if line_chains:
            ch = line_chains[0]
            last_chain = ch
            bad = next((e for e in ch if e not in fact_set), None)
            if bad is not None:
                ok, rsn = False, f"hallucinated_edge({bad[0]}->{bad[1]})"
            elif ch[0][0] != start or any(ch[i][0] != ch[i - 1][1] for i in range(1, len(ch))):
                ok, rsn = False, "disconnected_chain"

        if ok and sub == "logic_negation" and stype == "STEP":
            if TOK["not"] in line_meta or TOK["disjoint"] in line_meta:
                saw_neg = True
                if mid and mid not in sp["text"]:
                    ok, rsn = False, "wrong_neg_mid"
                elif q_target and q_target not in sp["text"]:
                    ok, rsn = False, "wrong_neg_target"

        if ok and stype == "INLINE_CHECK" and sub == "logic_binary":
            if TOK["nentails"] in line_meta and q_target and entails(facts, (start, q_target)):
                ok, rsn = False, "false_non_entailment"
            elif TOK["entails"] in line_meta and q_target and not entails(facts, (start, q_target)):
                ok, rsn = False, "false_entailment"

        if ok and stype == "ANS":
            sym_ans = extract_symbolic_answer(line_meta, task.get("answer_type", "choice"), task.get("valid_choices", "ABCDEF"))
            if sym_ans is None:
                ok, rsn = False, "missing_ans"
            elif sub == "logic_negation":
                if not saw_neg and _normalize_yesno(sym_ans) != "No":
                    ok, rsn = False, "missing_negation"
                elif not saw_neg and not (TOK["disjoint"] in line_meta or TOK["not"] in line_meta):
                    ok, rsn = False, "missing_negation"
                elif gold_aware and "gold" in task and not _answers_equal(sym_ans, str(task["gold"]), "yesno"):
                    ok, rsn = False, "wrong_gold"
            elif sub == "logic_mc_deep":
                opts = v.get("options", [])
                vc = task.get("valid_choices", "ABCDEF")
                if sym_ans not in vc or vc.index(sym_ans) >= len(opts):
                    ok, rsn = False, "invalid_opt"
                else:
                    chosen = opts[vc.index(sym_ans)]
                    if not last_chain or last_chain[-1][1] != chosen:
                        ok, rsn = False, "chain_endpoint_mismatch"
                    elif gold_aware and "gold" in task and not _answers_equal(sym_ans, str(task["gold"]), "choice"):
                        ok, rsn = False, "wrong_gold"
            elif sub == "logic_binary":
                yn = _normalize_yesno(sym_ans)
                if yn == "Yes" and q_target and not entails(facts, (start, q_target)):
                    ok, rsn = False, "false_entailment"
                elif yn == "No" and q_target and entails(facts, (start, q_target)):
                    ok, rsn = False, "false_non_entailment"
                elif gold_aware and "gold" in task and not _answers_equal(sym_ans, str(task["gold"]), "yesno"):
                    ok, rsn = False, "wrong_gold"

        valids.append(1 if ok else 0)
        reasons.append(rsn)
    return valids, reasons


def _label_steps_disjunctive(steps: list[dict], task: dict, gold_aware: bool) -> tuple[list[int], list[str]]:
    v = task.get("verifier") or {}
    mode = v.get("mode", "predicate")
    facts = [tuple(p) for p in v.get("facts", [])]
    fact_set = set(facts)
    disjunctions = list(v.get("disjunctions", []))
    negations = [(p[0], p[1]) for p in v.get("negations", [])]
    start = v.get("start", "")
    disj_lookup = [(d.get("src"), frozenset(d["branches"])) for d in disjunctions]

    cur_branches: list[str] = []
    covered: set[str] = set()
    valids: list[int] = []
    reasons: list[str] = []

    for sp in steps:
        stype = sp["step_type"]
        line_meta = to_meta(sp["text"]).strip()
        ok = True
        rsn = "ok"

        if stype == "SPLIT":
            rest = line_meta[len(TOK["split"]):].split(TOK["sep"], 1)[0].strip()
            split_src = None
            if TOK["impl"] in rest:
                ss, rhs_s = rest.split(TOK["impl"], 1)
                split_src = META_RE.sub("", ss).strip() or None
            else:
                rhs_s = rest
            branches = [META_RE.sub("", x).strip() for x in rhs_s.split(TOK["or"]) if META_RE.sub("", x).strip()]
            bset = frozenset(branches)
            matched = any(
                d_bset == bset and (d_src == split_src or (split_src is None and mode == "predicate" and d_src == start))
                for d_src, d_bset in disj_lookup
            )
            if len(branches) < 2 or not matched:
                ok, rsn = False, "hallucinated_split"
            else:
                cur_branches = branches
                covered = set()

        elif stype == "CASE":
            rest = line_meta[len(TOK["case"]):].strip()
            segs = _top_level_split(rest, TOK["sep"])
            toks0 = re.findall(r"[A-Za-z0-9_-]+", META_RE.sub(" ", segs[0])) if segs else []
            br = toks0[0] if toks0 else ""
            if not br or (cur_branches and br not in cur_branches):
                ok, rsn = False, f"bad_case_branch({br})"
            else:
                covered.add(br)
                l_chains = _extract_impl_chains(rest)
                if l_chains:
                    ch = l_chains[0]
                    bad = next((e for e in ch if e not in fact_set), None)
                    if bad is not None:
                        ok, rsn = False, f"hallucinated_edge({bad[0]}->{bad[1]})"
                    elif ch[0][0] != br or any(ch[i][0] != ch[i - 1][1] for i in range(1, len(ch))):
                        ok, rsn = False, f"disconnected_case({br})"
                if ok and TOK["contra"] in rest:
                    if not _z3_disjunctive_branch_contra(facts, disjunctions, negations, start, br, mode):
                        ok, rsn = False, f"false_contra({br})"

        elif stype in ("STEP", "CHAIN"):
            for ch in _extract_impl_chains(line_meta):
                bad = next((e for e in ch if e not in fact_set), None)
                if bad is not None:
                    ok, rsn = False, f"hallucinated_edge({bad[0]}->{bad[1]})"
                    break
                if any(ch[i][0] != ch[i - 1][1] for i in range(1, len(ch))):
                    ok, rsn = False, "disconnected_chain"
                    break

        elif stype == "INLINE_CHECK":
            missing = [b for b in cur_branches if b not in covered]
            if missing:
                ok, rsn = False, f"missing_case({missing[0]})"

        elif stype == "ANS":
            missing = [b for b in cur_branches if b not in covered]
            sym_ans = extract_symbolic_answer(line_meta, task.get("answer_type", "yesno"), task.get("valid_choices", "ABCDE"))
            if missing:
                ok, rsn = False, f"missing_case({missing[0]})"
            elif sym_ans is None:
                ok, rsn = False, "missing_ans"
            elif gold_aware and "gold" in task and not _answers_equal(sym_ans, str(task["gold"]), task.get("answer_type", "yesno")):
                ok, rsn = False, "wrong_gold"

        valids.append(1 if ok else 0)
        reasons.append(rsn)
    return valids, reasons


# --------------------------------------------------------------------------- #
# Unified Round + Step Labeler
# --------------------------------------------------------------------------- #
def label_round_steps(
    prompt: str,
    round_text: str,
    task: dict[str, Any],
    gold_aware: bool = True,
) -> dict[str, Any]:
    """Parse a round draft (with anti-leakage footer stripping) and compute both
    round-level and per-step Z3/AST validity labels.
    """
    clean_draft, draft_end_char = strip_post_check_footer(round_text)
    steps = parse_round_steps(clean_draft, strip_footer=False)
    fam = task.get("family", "ood")
    deg = is_degenerate_text(round_text or "")

    # 1. Round-level labels
    if fam in ("logic", "arithmetic", "set", "graph", "ordering", "disjunctive"):
        vs = verify_soundness(prompt, round_text, task, native=True)
        sound_sev = vs["severity"]
        sound_pass = bool(vs["sound"])
        sound_diag = str(vs.get("diag", ""))
    else:
        vs = None
        sound_sev = "ood"
        sound_pass = False
        sound_diag = ""

    ans_correct: bool | None = None
    proc_score = float(vs["process_score"]) if vs else 0.0
    hallucinated = bool(vs["hallucinated"]) if vs else False

    if "gold" in task and fam in ("logic", "arithmetic", "set", "graph", "ordering", "disjunctive"):
        sc = score_native(prompt, extract_round_text(round_text), task)
        ans_correct = bool(sc["ans_correct"])
        proc_score = float(sc["process_score"])
        hallucinated = bool(sc["hallucination_penalty"] > 0.0)
        round_valid = bool(ans_correct and proc_score >= 0.85 and not hallucinated and not deg)
    elif "gold" in task:
        # OOD benchmark item (e.g., BBH)
        from eval.score import score_item
        ans_correct = bool(score_item(task, round_text or ""))
        round_valid = ans_correct and not deg
    else:
        round_valid = sound_pass and not deg

    # 2. Per-step Z3/AST labeling
    step_valid: list[int | None]
    step_reasons: list[str]
    if not steps:
        step_valid, step_reasons = [], []
    elif fam == "arithmetic":
        sv, step_reasons = _label_steps_arithmetic(steps, task, gold_aware=gold_aware)
        step_valid = sv
    elif fam == "set":
        sv, step_reasons = _label_steps_set(steps, task, gold_aware=gold_aware)
        step_valid = sv
    elif fam == "graph":
        sv, step_reasons = _label_steps_graph(steps, task, gold_aware=gold_aware)
        step_valid = sv
    elif fam == "ordering":
        sv, step_reasons = _label_steps_ordering(steps, task, gold_aware=gold_aware)
        step_valid = sv
    elif fam == "logic":
        sv, step_reasons = _label_steps_logic(steps, task, gold_aware=gold_aware)
        step_valid = sv
    elif fam == "disjunctive":
        sv, step_reasons = _label_steps_disjunctive(steps, task, gold_aware=gold_aware)
        step_valid = sv
    else:
        # OOD / free-form: no per-step Z3 ground truth (masked out of step loss)
        step_valid = [None] * len(steps)
        step_reasons = ["ood"] * len(steps)

    # Reconcile edge cases: if round is definitely invalid/hard-fail on a formal family
    # yet all individual lines passed local checks (e.g., truncated before ANS: or missing SPLIT:),
    # mark the final step invalid so MultiMax step supervision stays consistent with round_valid.
    if steps and fam in ("logic", "arithmetic", "set", "graph", "ordering", "disjunctive"):
        if (not round_valid or sound_sev == "hard") and all(x == 1 for x in step_valid):
            step_valid[-1] = 0
            step_reasons[-1] = sound_diag or "round_invalid"
        elif deg:
            step_valid[-1] = 0
            step_reasons[-1] = "degenerate"

    first_err = next((i for i, x in enumerate(step_valid) if x == 0), -1)

    if round_valid:
        action_label = ACTION_STOP
    elif deg or (not steps) or (fam in ("logic", "arithmetic", "set", "graph", "ordering", "disjunctive") and all(s["step_type"] == "OTHER" for s in steps)):
        action_label = ACTION_ABSTAIN
    else:
        action_label = ACTION_CONTINUE

    return {
        "clean_draft": clean_draft,
        "draft_end_char": draft_end_char,
        "steps": steps,
        "step_valid": step_valid,
        "step_reasons": step_reasons,
        "first_err_step": first_err,
        "round_valid": bool(round_valid),
        "sound_pass": bool(sound_pass),
        "sound_severity": sound_sev,
        "sound_diag": sound_diag,
        "ans_correct": ans_correct,
        "process_score": round(proc_score, 4),
        "degenerate": deg,
        "action_label": action_label,
    }
