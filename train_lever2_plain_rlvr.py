"""Lever 2: Zero-SFT Plain-CoT Online RLVR with 2-Turn Execution-Grounded Repair (`train_lever2_plain_rlvr.py`).

Directly solves the two ceilings discovered across Super-V4, V5 Mega, and Lever 1:
  1. ZERO Stage H0 SFT + Dual KL Trust-Region Anchor (`kl_step=0.08` to round-start policy +
     `kl_base=0.02` to frozen base) — mathematically prevents the `KL=51.6` SFT forgetting
     that dropped `v5_mega` on `physics_hard` (`50% -> 26.7%`).
  2. 100% Natural Plain-CoT Training (ZERO Mode-2 tags!) across 6 zero-contamination procedural
     families from `data/rlvr_v5_mega_tasks.jsonl` (`rlvr_train` ONLY):
       - `code_algo_from_io_spec`     (18%, 14 hidden tests in `python -I`)
       - `code_optimize_complexity`   (18%, 8 equiv + 4 timed 0.30s stress tests)
       - `code_bug_localize_patch_v2` (16%, 8 hard multi-bug algorithmic kernels, 12 tests)
       - `code_mod_spec`              (14%, 6 regression + 8 mod tests)
       - `math_nt_recurrence`         (17%, Olympiad NT / Vieta / lattice / Diophantine / recurrences)
       - `frontier_v2`                (17%, 5 adversarial symbolic families in Plain-CoT)
  3. 2-Turn Execution-Grounded Repair RLVR:
       - Turn 1 (`K=4`, `bs=4`, `use_cache=True`): Fresh-KV Plain-CoT rollouts.
       - Turn 2 (ONLY for failing code tasks): Runs failed Turn-1 code against ONLY
         `public_examples`/`public_tests` (zero hidden test leakage!) in `python -I`, builds a
         Fresh-KV debugging prompt with the exact traceback/assertion diff, generates `K_rep=2`
         repairs, and reinforces genuine `FAIL -> 100% PASS` debugging flips via SimPO + GRPO!

Usage:
  python -u train_lever2_plain_rlvr.py --tiny-smoke
  python -u train_lever2_plain_rlvr.py --resume adapters/native_mg_halt_v4_super/final --out adapters/native_mg_halt_lever2_plain --rounds 3 --tasks-per-round 80
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.6")

from verify_v6_stdin_algo import (
    V6_STDIN_ALGO_SUBFAMILIES,
    grade_v6_stdin_plain,
    run_v6_public_feedback,
)
from verify_v7_math_physics import (
    V7_MATH_PHYSICS_SUBFAMILIES,
    grade_v7_math_physics_plain,
)

CODE_SUBFAMS = (
    "code_algo_from_io_spec",
    "code_optimize_complexity",
    "code_bug_localize_patch_v2",
    "code_mod_spec",
)
ALL_REPAIR_CODE_SUBFAMS = frozenset(CODE_SUBFAMS) | V6_STDIN_ALGO_SUBFAMILIES
FRONTIER_SUBFAMS = (
    "ordering_csp_hard",
    "graph_waypoint_wsp",
    "arith_inverse_crt",
    "set_inclusion_exclusion",
    "disjunctive_nested_sat",
)
CURRICULUM_WEIGHTS: dict[str, float] = {
    "code_algo_from_io_spec": 0.18,
    "code_optimize_complexity": 0.18,
    "code_bug_localize_patch_v2": 0.16,
    "code_mod_spec": 0.14,
    "math_nt_recurrence": 0.17,
    "frontier_v2": 0.17,
}

SYS_CODE_PLAIN = (
    "You are an expert software engineer and competitive programmer. Think step by step "
    "about edge cases, invariants, and time complexity, then return clean complete Python "
    "code inside a ```python ... ``` block."
)
SYS_REPAIR_PLAIN = (
    "You are an expert software debugger and algorithm engineer. Diagnose the exact root "
    "cause of the sandbox failure shown below, fix all bugs/edge cases cleanly, and return "
    "the complete corrected Python code inside a ```python ... ``` block."
)
SYS_MATH_PLAIN = (
    "You are a careful, precise mathematical reasoning assistant. Solve step by step and "
    "put your final exact integer answer inside \\boxed{...}."
)
SYS_V7_PLAIN = (
    "You are a careful, precise mathematics and physics reasoning assistant. Solve step by step and "
    "put your final exact simplified answer inside \\boxed{...}."
)
SYS_FRONTIER_PLAIN = (
    "You are a careful, precise reasoning assistant. Think step by step and end with "
    "=> ANS: <answer>."
)

_MODE2_SUFFIX_RE = re.compile(
    r"\n+(?:Output your symbolic design trace|Output a brief symbolic plan|"
    r"Output `GIVEN:`|Summarize your surgical plan briefly with GIVEN:|"
    r"Use Fermat's Little Theorem and modular exponentiation in symbolic form|"
    r"Compute symbolically with binomial coefficients|"
    r"Solve symbolically using modular inverse|"
    r"Use the geometric closed form with|"
    r"End with `=> ANS: <int>` and `CHECK: TRUE FINAL`\.).*$",
    re.DOTALL | re.IGNORECASE,
)


def clean_plain_prompt(task: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    """Strip Mode-2 symbolic formatting instructions and build pure natural Plain-CoT messages."""
    sf = str(task.get("subfamily", ""))
    raw_p = str(task["prompt"]).strip()
    body = _MODE2_SUFFIX_RE.sub("", raw_p).strip()

    if sf in V6_STDIN_ALGO_SUBFAMILIES:
        user = (
            f"{body}\n\nThink step by step about the optimal algorithm, edge cases, and time complexity, "
            f"then return the complete Python 3 `stdin/stdout` solution inside a ```python ... ``` block."
        )
        return user, [{"role": "system", "content": SYS_CODE_PLAIN}, {"role": "user", "content": user}]
    if sf in CODE_SUBFAMS:
        user = (
            f"{body}\n\nThink step by step about edge cases and time complexity, "
            f"then return the complete Python code inside a ```python ... ``` block."
        )
        return user, [{"role": "system", "content": SYS_CODE_PLAIN}, {"role": "user", "content": user}]
    if sf in V7_MATH_PHYSICS_SUBFAMILIES:
        return body, [{"role": "system", "content": SYS_V7_PLAIN}, {"role": "user", "content": body}]
    if sf == "math_nt_recurrence":
        user = f"{body}\n\nSolve step by step and put your final exact integer answer inside \\boxed{{...}}."
        return user, [{"role": "system", "content": SYS_MATH_PLAIN}, {"role": "user", "content": user}]
    # frontier_v2 (already pure natural English!)
    return body, [{"role": "system", "content": SYS_FRONTIER_PLAIN}, {"role": "user", "content": body}]


def grade_plain_rollout(task: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Grade a free-form Plain-CoT rollout strictly by execution / mathematical truth (zero Mode-2 format tax!)."""
    from build_frontier_v2_tasks import grade_frontier_v2
    from eval.code_tasks import extract_code
    from eval.datasets import _extract_boxed
    from eval.extract import extract_last_number
    from train_native_rlvr import is_degenerate
    from verify_code_reveng_mod import _run_test_suite_subprocess
    from verify_v5_code_algo import _run_timed_complexity_suite

    raw = (raw_text or "").strip()
    if not raw or is_degenerate(raw):
        return {"ans_ok": False, "reward": -0.50, "reason": "degenerate", "code": "", "degen": True}

    sf = str(task.get("subfamily", ""))
    v = task.get("verifier") or {}
    # Gentle conciseness bonus to preserve Super-V4's fluff-free reasoning
    n_words = len(raw.split())
    concise_bonus = 0.05 if n_words <= 420 else 0.0

    if sf in V6_STDIN_ALGO_SUBFAMILIES:
        code = extract_code(raw)
        if not code.strip():
            return {"ans_ok": False, "reward": -0.25, "reason": "missing_code_block", "code": "", "degen": False}
        g6 = grade_v6_stdin_plain(task, raw, total_timeout=5.0)
        if g6["correct"]:
            return {
                "ans_ok": True,
                "reward": round(1.0 + concise_bonus, 4),
                "reason": f"v6_pass({g6['passed']}/{g6['total']},dt={g6['max_dt']:.3f}s)",
                "code": code,
                "degen": False,
            }
        frac = g6["passed"] / max(1, g6["total"])
        rew = round(0.45 * frac - 0.15, 4) if g6["passed"] > 0 else -0.25
        return {
            "ans_ok": False,
            "reward": rew,
            "reason": f"v6_{g6['error_kind']}({g6['passed']}/{g6['total']})",
            "code": code,
            "degen": False,
        }

    if sf in CODE_SUBFAMS:
        code = extract_code(raw)
        if not code or ("def " not in code and "class " not in code):
            return {"ans_ok": False, "reward": -0.25, "reason": "missing_code_block", "code": "", "degen": False}

        if sf in ("code_algo_from_io_spec", "code_bug_localize_patch_v2"):
            tests = list(v.get("hidden_tests") or [])
            p, tot, err = _run_test_suite_subprocess(code, tests, timeout=3.0)
            if tot > 0 and p == tot:
                return {"ans_ok": True, "reward": round(1.0 + concise_bonus, 4), "reason": f"pass({p}/{tot})", "code": code, "degen": False}
            ratio = p / max(1, tot)
            rew = round(0.45 * ratio - 0.15, 4) if p > 0 else -0.25
            return {"ans_ok": False, "reward": rew, "reason": f"fail({p}/{tot},{err[:70]})", "code": code, "degen": False}

        if sf == "code_optimize_complexity":
            eq_t = list(v.get("equiv_tests") or [])
            st_t = list(v.get("stress_tests") or [])
            budget = float(v.get("stress_budget_s", 0.30))
            eq_ok, eq_tot, st_ok, st_tot, max_dt, err = _run_timed_complexity_suite(
                code, eq_t, st_t, stress_budget_s=budget, total_timeout=3.0,
            )
            if eq_tot > 0 and st_tot > 0 and eq_ok == eq_tot and st_ok == st_tot:
                return {"ans_ok": True, "reward": round(1.0 + concise_bonus, 4), "reason": f"opt_pass(dt={max_dt:.3f}s)", "code": code, "degen": False}
            if eq_tot > 0 and eq_ok == eq_tot:
                rew = round(0.25 + 0.30 * (st_ok / max(1, st_tot)), 4)
                return {"ans_ok": False, "reward": rew, "reason": f"slow({st_ok}/{st_tot},{err[:60]})", "code": code, "degen": False}
            return {"ans_ok": False, "reward": round(0.15 * (eq_ok / max(1, eq_tot)) - 0.20, 4), "reason": f"eq_fail({eq_ok}/{eq_tot},{err[:60]})", "code": code, "degen": False}

        if sf == "code_mod_spec":
            reg_t = list(v.get("regression_tests") or [])
            mod_t = list(v.get("mod_tests") or [])
            r_ok, r_tot, r_err = _run_test_suite_subprocess(code, reg_t, timeout=3.0)
            m_ok, m_tot, m_err = _run_test_suite_subprocess(code, mod_t, timeout=3.0)
            if r_tot > 0 and m_tot > 0 and r_ok == r_tot and m_ok == m_tot:
                return {"ans_ok": True, "reward": round(1.0 + concise_bonus, 4), "reason": f"mod_pass({r_ok}/{r_tot},{m_ok}/{m_tot})", "code": code, "degen": False}
            if r_tot > 0 and r_ok == r_tot:
                rew = round(0.25 + 0.35 * (m_ok / max(1, m_tot)), 4)
                return {"ans_ok": False, "reward": rew, "reason": f"mod_partial({m_ok}/{m_tot},{m_err[:60]})", "code": code, "degen": False}
            return {"ans_ok": False, "reward": round(0.15 * (r_ok / max(1, r_tot)) - 0.20, 4), "reason": f"reg_fail({r_ok}/{r_tot},{r_err[:60]})", "code": code, "degen": False}

    if sf in V7_MATH_PHYSICS_SUBFAMILIES:
        g7 = grade_v7_math_physics_plain(task, raw)
        return {
            "ans_ok": bool(g7["ans_ok"]),
            "reward": float(g7["reward"]),
            "reason": str(g7["reason"]),
            "code": "",
            "degen": bool(g7["degen"]),
        }

    if sf == "math_nt_recurrence":
        gold_i = int(task["gold"])
        cand_s = _extract_boxed(raw)
        pred_i: int | None = None
        if cand_s is not None:
            m = re.search(r"-?\d+", cand_s.replace(",", ""))
            if m:
                pred_i = int(m.group(0))
        if pred_i is None:
            m2 = re.search(r"(?:=>\s*)?ANS:\s*(-?\d+)", raw)
            if m2:
                pred_i = int(m2.group(1))
        if pred_i is None:
            num = extract_last_number(raw)
            if num is not None and float(num).is_integer():
                pred_i = int(num)
        ok = (pred_i is not None and pred_i == gold_i)
        return {
            "ans_ok": ok,
            "reward": round((1.0 + concise_bonus) if ok else -0.15, 4),
            "reason": "math_exact" if ok else f"pred={pred_i}!=gold={gold_i}",
            "code": "",
            "degen": False,
        }

    # Frontier-Hard v2 in Plain-CoT
    g = grade_frontier_v2(task, raw)
    ok = bool(g.get("ans_correct", False))
    return {
        "ans_ok": ok,
        "reward": round((1.0 + concise_bonus) if ok else -0.15, 4),
        "reason": "fv2_exact" if ok else f"fv2_wrong({g.get('ans_key', '')})",
        "code": "",
        "degen": False,
    }


def run_public_sandbox_feedback(task: dict[str, Any], code: str) -> str:
    """Run candidate code strictly against PUBLIC prompt examples only (ZERO hidden tests!)."""
    if str(task.get("subfamily", "")) in V6_STDIN_ALGO_SUBFAMILIES:
        if not code.strip():
            return "Missing complete Python 3 stdin/stdout solution inside ```python ... ``` code block."
        _, fb = run_v6_public_feedback(task, f"```python\n{code}\n```")
        return fb

    from verify_code_reveng_mod import _run_test_suite_subprocess, check_code_ast_safety

    if not code or ("def " not in code and "class " not in code):
        return "Missing complete Python function/class inside ```python ... ``` code block."
    safe, why = check_code_ast_safety(code)
    if not safe:
        return f"Syntax or safety check failed: {why}"
    v = task.get("verifier") or {}
    pub = list(v.get("public_examples") or v.get("public_tests") or [])
    if pub:
        p, tot, err = _run_test_suite_subprocess(code, pub, timeout=2.5)
        if p < tot:
            return f"Failed public example tests ({p}/{tot} passed). First failure: {err[:180]}"
        if task.get("subfamily") == "code_optimize_complexity":
            return (
                f"Passed {p}/{tot} small public examples, but failed performance/stress requirements "
                f"(exceeded 0.30s time budget on large inputs — optimize the time complexity!)."
            )
        return (
            f"Passed {p}/{tot} basic public examples, but failed hidden edge-case or randomized tests "
            f"(check boundary conditions, empty inputs, negative numbers, ties, and invariants!)."
        )
    return "Failed hidden unit tests — carefully check all edge cases and specification details."


def sample_round_pool(
    train_rows: list[dict[str, Any]],
    cap: int,
    seed: int,
    v6_weight: float = 0.0,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    v6_by_sf: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in train_rows:
        sf = str(r.get("subfamily", ""))
        if sf in V6_STDIN_ALGO_SUBFAMILIES:
            v6_by_sf[sf].append(r)
        elif sf in CODE_SUBFAMS or sf == "math_nt_recurrence":
            by_bucket[sf].append(r)
        elif sf in FRONTIER_SUBFAMS:
            by_bucket["frontier_v2"].append(r)

    pool: list[dict[str, Any]] = []
    eff_v6 = float(v6_weight) if v6_by_sf else 0.0
    n_v6 = int(round(cap * eff_v6)) if eff_v6 > 0.0 else 0
    if n_v6 > 0 and v6_by_sf:
        sfs = sorted(v6_by_sf.keys())
        per_sf = max(1, n_v6 // len(sfs))
        v6_take: list[dict[str, Any]] = []
        for sf in sfs:
            grp = list(v6_by_sf[sf])
            rng.shuffle(grp)
            v6_take.extend(grp[: min(per_sf, len(grp))])
        # Top up remainder round-robin across families
        rem = n_v6 - len(v6_take)
        if rem > 0:
            extra = []
            for sf in sfs:
                grp = list(v6_by_sf[sf])
                rng.shuffle(grp)
                extra.extend(grp[per_sf : per_sf + 2])
            rng.shuffle(extra)
            v6_take.extend(extra[:rem])
        pool.extend(v6_take[:n_v6])

    rem_cap = max(0, cap - len(pool))
    if rem_cap > 0:
        taken_ids = {id(x) for x in pool}
        for bk, w in CURRICULUM_WEIGHTS.items():
            grp = list(by_bucket.get(bk, []))
            if not grp:
                continue
            rng.shuffle(grp)
            n_take = max(1, int(round(rem_cap * w)))
            picked = grp[: min(n_take, len(grp))]
            pool.extend(picked)
            taken_ids.update(id(x) for x in picked)
        # Top up any integer-rounding shortfall cleanly
        if len(pool) < cap:
            leftover = [x for bk in CURRICULUM_WEIGHTS for x in by_bucket.get(bk, []) if id(x) not in taken_ids]
            rng.shuffle(leftover)
            pool.extend(leftover[: cap - len(pool)])
    rng.shuffle(pool)
    return pool[:cap]


def encode_seq(tok, prompt_str: str, response_str: str, max_len: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    p_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    r_ids = tok(response_str + (tok.eos_token or ""), add_special_tokens=False)["input_ids"]
    if len(p_ids) >= max_len - 16 or not r_ids:
        return None
    full = (p_ids + r_ids)[:max_len]
    resp_len = len(full) - len(p_ids)
    if resp_len < 4:
        return None
    ids = torch.tensor(full, dtype=torch.long)
    mask = torch.zeros(len(full) - 1, dtype=torch.float32)
    mask[len(p_ids) - 1 :] = 1.0
    return ids, mask


def main():
    ap = argparse.ArgumentParser(description="Lever 2: Zero-SFT Plain-CoT 2-Turn Execution-Repair RLVR")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--resume", default=os.path.join(ROOT, "adapters", "native_mg_halt_v4_super", "final"))
    ap.add_argument("--tasks", default=os.path.join(ROOT, "data", "rlvr_v5_mega_tasks.jsonl"))
    ap.add_argument("--v6-stdin-data", default=None, help="Optional procedural V6 stdin/stdout competitive algo JSONL to mix in")
    ap.add_argument("--v6-weight", type=float, default=0.55, help="Fraction of each round allocated to V6 stdin/stdout tasks when --v6-stdin-data is set")
    ap.add_argument("--out", default=os.path.join(ROOT, "adapters", "native_mg_halt_lever2_plain"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tasks-per-round", type=int, default=80)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--k-repair", type=int, default=2)
    ap.add_argument("--max-repair-tasks", type=int, default=28)
    ap.add_argument("--rollout-bs", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=640)
    ap.add_argument("--max-len", type=int, default=1408)
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--lr", type=float, default=1.5e-6)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--kl-step-beta", type=float, default=0.08, help="Trust-region KL anchor to round-start policy (prevents forgetting!)")
    ap.add_argument("--kl-base-beta", type=float, default=0.02, help="Light KL anchor to frozen base")
    ap.add_argument("--lam-pref", type=float, default=0.50, help="SimPO preference pair weight")
    ap.add_argument("--simpo-beta", type=float, default=2.0)
    ap.add_argument("--simpo-gamma", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_lever2.log"

    def log(msg: str):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(msg + "\n")

    # Load model FIRST (Windows safetensors safety + win_nommap_loader!)
    from train_halting import _chunked_lm_logps, load_tiny_smoke_model
    from train_native_rlvr import kl_k3, load_native_model, make_opt, masked_mean, save_ckpt

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
        args.rounds = 1
        args.tasks_per_round = 6
        args.K = 2
        args.k_repair = 1
        args.max_repair_tasks = 2
        args.rollout_bs = 2
        args.max_new = 24
        args.grad_accum = 2
    else:
        from win_nommap_loader import windows_nommap_safetensors
        with windows_nommap_safetensors():
            model, tok = load_native_model(
                args.model, adapter_dir=args.resume, lora_r=16, load_in_4bit=True,
                target_modules="all-linear" if "3.5" in args.model else None,
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    dev = next(model.parameters()).device
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    all_rows = [json.loads(l) for l in open(args.tasks, encoding="utf-8")]
    train_rows = [r for r in all_rows if r.get("split") == "rlvr_train"]
    v6_w = 0.0
    if args.v6_stdin_data:
        v6_rows = [json.loads(l) for l in open(args.v6_stdin_data, encoding="utf-8")]
        v6_tr = [r for r in v6_rows if r.get("split") == "rlvr_train"]
        train_rows.extend(v6_tr)
        v6_w = float(args.v6_weight)
        log(f"[lever2] Loaded V6 stdin/stdout pool: {len(v6_tr)} train tasks from {args.v6_stdin_data} (weight={v6_w:.2f})")
    log(
        f"[lever2] Ready: resume={args.resume}, out={args.out}, train_pool={len(train_rows)}, "
        f"rounds={args.rounds}, tasks/rd={args.tasks_per_round}, K={args.K}, k_rep={args.k_repair}, "
        f"lr={args.lr}, kl_step={args.kl_step_beta}, kl_base={args.kl_base_beta}, tiny_smoke={args.tiny_smoke}"
    )

    def _set_eval_cache(enabled: bool):
        if enabled:
            model.eval()
            if hasattr(model, "gradient_checkpointing_disable"):
                try:
                    model.gradient_checkpointing_disable()
                except Exception:
                    pass
        else:
            model.train()
            if hasattr(model, "gradient_checkpointing_enable"):
                try:
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
                except Exception:
                    try:
                        model.gradient_checkpointing_enable()
                    except Exception:
                        pass
        if hasattr(model, "config"):
            model.config.use_cache = enabled
        if hasattr(model, "base_model") and hasattr(model.base_model, "config"):
            model.base_model.config.use_cache = enabled

    @torch.no_grad()
    def generate_batch(p_strs: list[str], temp: float, max_new: int, tag: str) -> list[str]:
        if not p_strs:
            return []
        _set_eval_cache(True)
        indexed = sorted(enumerate(p_strs), key=lambda x: len(x[1]))
        outs = [""] * len(p_strs)
        bs = max(1, args.rollout_bs)
        t_g = time.time()
        done = 0
        for b0 in range(0, len(indexed), bs):
            chunk = indexed[b0 : b0 + bs]
            enc = tok(
                [s for _, s in chunk], return_tensors="pt", padding=True,
                truncation=True, max_length=min(2048, args.max_len + 256), add_special_tokens=False,
            ).to(dev)
            in_len = int(enc["input_ids"].shape[1])
            gen_kw: dict[str, Any] = dict(
                max_new_tokens=max_new, use_cache=True,
                pad_token_id=pad_id, eos_token_id=tok.eos_token_id,
            )
            if temp > 0.0:
                gen_kw.update(do_sample=True, temperature=float(temp), top_p=0.95)
            else:
                gen_kw.update(do_sample=False)
            out_ids = model.generate(**enc, **gen_kw)
            for ri, (orig_i, _) in enumerate(chunk):
                outs[orig_i] = tok.decode(out_ids[ri, in_len:], skip_special_tokens=True).strip()
            done += len(chunk)
            del enc, out_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        log(f"  [{tag}] generated {done} rollouts in {(time.time()-t_g)/60:.1f}m")
        return outs

    opt = make_opt(model, args.lr)
    tel_path = out_dir / "telemetry_lever2.jsonl"

    for rd in range(1, args.rounds + 1):
        t_rd = time.time()
        pool = sample_round_pool(train_rows, args.tasks_per_round, seed=args.seed + rd * 997, v6_weight=v6_w)
        dist = collections.Counter(r.get("subfamily") for r in pool)
        log(f"\n==================== [Lever2 Round {rd}/{args.rounds}] n={len(pool)} ====================")
        log(f"[r{rd}] dist={dict(sorted(dist.items()))}")

        # --- Turn 1: K fresh Plain-CoT rollouts per task (batched bs=4!) ---
        clean_users: list[str] = []
        p_strs_t1: list[str] = []
        for task in pool:
            u_txt, msgs = clean_plain_prompt(task)
            clean_users.append(u_txt)
            p_strs_t1.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

        t1_flat_prompts: list[str] = []
        for p in p_strs_t1:
            t1_flat_prompts.extend([p] * args.K)
        torch.manual_seed(args.seed + rd * 131)
        t1_outs = generate_batch(t1_flat_prompts, temp=args.temp, max_new=args.max_new, tag=f"r{rd}:t1")

        # Score all Turn 1 rollouts
        t1_groups: list[list[dict[str, Any]]] = []
        sf_stats: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])  # [n_tasks, n_any_win, n_total_ok]
        t1_winners = 0
        t1_degen = 0
        update_units: list[dict[str, Any]] = []  # {"prompt": str, "win": str, "lose": str | None, "adv": float, "kind": str}
        repair_candidates: list[tuple[int, dict[str, Any], str]] = []  # (task_idx, failed_t1_rec, pub_fb)

        for ti, task in enumerate(pool):
            sf = str(task.get("subfamily", ""))
            grp = []
            for k in range(args.K):
                raw = t1_outs[ti * args.K + k]
                sc = grade_plain_rollout(task, raw)
                sc["raw"] = raw
                grp.append(sc)
                if sc["degen"]:
                    t1_degen += 1
            t1_groups.append(grp)
            wins = [g for g in grp if g["ans_ok"]]
            loses = [g for g in grp if not g["ans_ok"]]
            sf_stats[sf][0] += 1
            sf_stats[sf][1] += int(bool(wins))
            sf_stats[sf][2] += len(wins)
            if wins:
                t1_winners += 1
                best_w = max(wins, key=lambda x: x["reward"])
                rews = [g["reward"] for g in grp]
                mean_r = sum(rews) / len(rews)
                std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rews) / len(rews)) + 1e-4
                adv = max(0.30, min(1.50, (best_w["reward"] - mean_r) / std_r))
                worst_l = min(loses, key=lambda x: x["reward"]) if loses else None
                update_units.append({
                    "prompt": p_strs_t1[ti],
                    "win": best_w["raw"],
                    "lose": worst_l["raw"] if worst_l is not None else None,
                    "adv": adv,
                    "kind": "t1",
                    "sf": sf,
                })
            # Queue coding tasks that had at least one non-passing rollout for Turn-2 Grounded Execution Repair!
            if sf in ALL_REPAIR_CODE_SUBFAMS and loses and len(repair_candidates) < args.max_repair_tasks:
                # Prioritize tasks where Turn 1 had NO winners yet, or pick a non-degenerate failing attempt
                pick_fail = max(loses, key=lambda x: (not x["degen"], bool(x["code"]), x["reward"]))
                pub_fb = run_public_sandbox_feedback(task, pick_fail["code"])
                repair_candidates.append((ti, pick_fail, pub_fb))

        # --- Turn 2: Batched Fresh-KV Execution-Grounded Repair on Failed Code Tasks! ---
        t2_flips = 0
        t2_pairs = 0
        if repair_candidates and args.k_repair > 0:
            t2_prompts_per_item: list[str] = []
            t2_flat_prompts: list[str] = []
            for ti, fail_rec, pub_fb in repair_candidates:
                rep_user = (
                    f"{clean_users[ti]}\n\n---\n"
                    f"A previous Python attempt failed verification:\n"
                    f"```python\n{(fail_rec['code'] or fail_rec['raw'][:1200])[:3200]}\n```\n\n"
                    f"Sandbox feedback:\n{pub_fb}\n\n"
                    f"Diagnose the exact bug or complexity bottleneck, fix it cleanly, and return "
                    f"the complete corrected Python code inside a ```python ... ``` block."
                )
                rep_msgs = [{"role": "system", "content": SYS_REPAIR_PLAIN}, {"role": "user", "content": rep_user}]
                rp_str = tok.apply_chat_template(rep_msgs, tokenize=False, add_generation_prompt=True)
                t2_prompts_per_item.append(rp_str)
                t2_flat_prompts.extend([rp_str] * args.k_repair)

            torch.manual_seed(args.seed + rd * 509 + 7)
            t2_outs = generate_batch(t2_flat_prompts, temp=0.65, max_new=args.max_new, tag=f"r{rd}:t2_repair")

            for ri, (ti, fail_rec, _pub_fb) in enumerate(repair_candidates):
                task = pool[ti]
                rp_str = t2_prompts_per_item[ri]
                r_grp = []
                for k in range(args.k_repair):
                    raw_r = t2_outs[ri * args.k_repair + k]
                    sc_r = grade_plain_rollout(task, raw_r)
                    sc_r["raw"] = raw_r
                    r_grp.append(sc_r)
                r_wins = [g for g in r_grp if g["ans_ok"]]
                r_loses = [g for g in r_grp if not g["ans_ok"]]
                if r_wins:
                    t2_flips += 1
                    best_rw = max(r_wins, key=lambda x: x["reward"])
                    # Hard negative = failing Turn-2 attempt OR the original buggy Turn-1 attempt!
                    hard_lose = min(r_loses, key=lambda x: x["reward"])["raw"] if r_loses else fail_rec["raw"]
                    t2_pairs += 1
                    update_units.append({
                        "prompt": rp_str,
                        "win": best_rw["raw"],
                        "lose": hard_lose,
                        "adv": 1.25,  # Extra debugging-flip reinforcement!
                        "kind": "t2_repair",
                        "sf": str(task.get("subfamily", "")),
                    })

        n_t1_pairs = sum(1 for u in update_units if u["kind"] == "t1" and u["lose"] is not None)
        log(
            f"[r{rd}] rollout+grade summary: t1_winners={t1_winners}/{len(pool)} (t1_pairs={n_t1_pairs}, degen={t1_degen}) | "
            f"t2_repair_flips={t2_flips}/{len(repair_candidates)} (t2_pairs={t2_pairs}) | total_units={len(update_units)}"
        )
        for sf, (nt, nw, nk) in sorted(sf_stats.items()):
            log(f"    {sf:28s}: oracle@{args.K}={nw}/{nt} ({100*nw/max(1,nt):5.1f}%), pass_rate={nk}/{nt*args.K} ({100*nk/max(1,nt*args.K):5.1f}%)")

        # --- Anti-Forgetting Dual-KL Reference Cache (Computed BEFORE any gradient update!) ---
        encoded_units: list[dict[str, Any]] = []
        if update_units:
            _set_eval_cache(True)
            with torch.no_grad():
                for u in update_units:
                    ew = encode_seq(tok, u["prompt"], u["win"], args.max_len)
                    if ew is None:
                        continue
                    w_ids, w_mask = ew
                    w_ids_d = w_ids.unsqueeze(0).to(dev)
                    w_old_lp, _, _ = _chunked_lm_logps(model, w_ids_d)
                    w_old_lp_cpu = w_old_lp.detach().to(dtype=torch.float16, device="cpu")
                    w_base_lp_cpu = None
                    if args.kl_base_beta > 0:
                        with model.disable_adapter():
                            w_base_lp, _, _ = _chunked_lm_logps(model, w_ids_d)
                            w_base_lp_cpu = w_base_lp.detach().to(dtype=torch.float16, device="cpu")
                    del w_ids_d, w_old_lp

                    l_pack = None
                    if u["lose"] is not None:
                        el = encode_seq(tok, u["prompt"], u["lose"], args.max_len)
                        if el is not None:
                            l_pack = el
                    encoded_units.append({
                        "w_ids": w_ids, "w_mask": w_mask,
                        "w_old_lp": w_old_lp_cpu, "w_base_lp": w_base_lp_cpu,
                        "l_pack": l_pack, "adv": u["adv"], "kind": u["kind"],
                    })
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # --- Chunked Gradient Update (GRPO Advantage NLL + SimPO + Dual KL Trust Region) ---
        rng_u = random.Random(args.seed + rd * 37)
        rng_u.shuffle(encoded_units)
        _set_eval_cache(False)
        opt.zero_grad()

        steps_done = 0
        micro = 0
        kl_step_sum = 0.0
        kl_base_sum = 0.0
        simpo_sum = 0.0
        simpo_n = 0
        loss_sum = 0.0
        t_upd = time.time()

        for eu in encoded_units:
            w_ids = eu["w_ids"].unsqueeze(0).to(dev)
            w_mask = eu["w_mask"].unsqueeze(0).to(dev)
            w_old_lp = eu["w_old_lp"].to(device=dev, dtype=torch.float32)

            w_lp, _, _ = _chunked_lm_logps(model, w_ids)
            mean_w_lp = masked_mean(w_lp, w_mask)
            pg_loss = -float(eu["adv"]) * mean_w_lp
            kl_s = kl_k3(w_lp, w_old_lp, w_mask)
            loss = pg_loss + args.kl_step_beta * kl_s
            kl_step_sum += float(kl_s.item())

            if args.kl_base_beta > 0 and eu["w_base_lp"] is not None:
                w_base_lp = eu["w_base_lp"].to(device=dev, dtype=torch.float32)
                kl_b = kl_k3(w_lp, w_base_lp, w_mask)
                loss = loss + args.kl_base_beta * kl_b
                kl_base_sum += float(kl_b.item())
                del w_base_lp

            if args.lam_pref > 0 and eu["l_pack"] is not None:
                l_ids_t, l_mask_t = eu["l_pack"]
                l_ids = l_ids_t.unsqueeze(0).to(dev)
                l_mask = l_mask_t.unsqueeze(0).to(dev)
                l_lp, _, _ = _chunked_lm_logps(model, l_ids)
                mean_l_lp = masked_mean(l_lp, l_mask)
                margin = args.simpo_beta * (mean_w_lp - mean_l_lp) - args.simpo_gamma
                sp_loss = F.softplus(-margin)
                loss = loss + args.lam_pref * sp_loss
                simpo_sum += float(sp_loss.item())
                simpo_n += 1
                del l_ids, l_mask, l_lp, mean_l_lp, sp_loss

            (loss / args.grad_accum).backward()
            loss_sum += float(loss.item())
            del w_ids, w_mask, w_old_lp, w_lp, mean_w_lp, pg_loss, kl_s, loss
            micro += 1

            if micro % args.grad_accum == 0 or micro == len(encoded_units):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                steps_done += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        n_u = max(1, len(encoded_units))
        mean_kl_s = kl_step_sum / n_u
        mean_kl_b = kl_base_sum / n_u
        mean_sp = simpo_sum / max(1, simpo_n)
        peak_vram = (torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
        log(
            f"[r{rd}] update done: steps={steps_done}, units={len(encoded_units)}, "
            f"mean_loss={loss_sum/n_u:.4f}, kl_step={mean_kl_s:.4f}, kl_base={mean_kl_b:.4f}, "
            f"simpo={mean_sp:.4f}, peak_alloc={peak_vram:.2f}GiB, upd_time={(time.time()-t_upd):.1f}s, "
            f"round_time={(time.time()-t_rd)/60:.1f}m"
        )

        # Save per-round checkpoint cleanly
        ckpt_dir = out_dir / f"round{rd}"
        save_ckpt(model, tok, str(ckpt_dir))
        rec = {
            "round": rd, "n_tasks": len(pool), "t1_winners": t1_winners,
            "t2_candidates": len(repair_candidates), "t2_flips": t2_flips,
            "units": len(encoded_units), "steps": steps_done,
            "kl_step": round(mean_kl_s, 4), "kl_base": round(mean_kl_b, 4),
            "simpo": round(mean_sp, 4), "peak_alloc_gib": round(peak_vram, 2),
            "round_min": round((time.time() - t_rd) / 60.0, 1),
            "subfamily_oracle": {k: round(v[1] / max(1, v[0]), 4) for k, v in sorted(sf_stats.items())},
        }
        with open(tel_path, "a", encoding="utf-8") as tf:
            tf.write(json.dumps(rec) + "\n")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    save_ckpt(model, tok, str(out_dir / "final"))
    log(f"\n[lever2] ALL {args.rounds} ROUNDS COMPLETE -> {out_dir / 'final'}")


if __name__ == "__main__":
    main()
