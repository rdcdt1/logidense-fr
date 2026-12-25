# TASK — Design a training method that makes a small model ACTUALLY reason in symbols

You are a frontier reasoning model (Gemini). Solve a concrete ML research problem
and produce an implementable design + code. Repo: `C:\Users\Iphone\logidense-fr`.
Read the referenced files. Be rigorous and concrete — output code/specs we can run,
not vague advice.

## The problem (verified experimentally)

We train small models to reason in a **dense symbolic internal CoT** using 96 new
meta-tokens (e.g. `<|s_impl|>`, `<|s_add|>`, `<|s_eq|>`, `<|s_ans|>`; full list in
`metatoken_dict.py`). Goal: NL question -> symbolic reasoning -> NL answer, with
benchmark gains and no catastrophic forgetting.

**What we found:**
1. **Mode-1 SFT** (NL question -> symbolic CoT -> NL answer, the frontier corpus
   `data/teacher_mode1_merged.jsonl`, 10500 verified traces) on Qwen3.5-4B:
   training loss falls to ~0.01 (memorized), the base stays robust (BBH 80->70,
   disjunctive 85->85, n=20), BUT at inference the model **reasons in plain English,
   not symbols**. A raw-output probe on held-out symbolic-logic items: 0/6 produce
   the requested `<|s_impl|>` chain + `<|s_ans|>`; the model echoes facts in NL and
   gets truncated. **The symbols are memorized decoration, not the reasoning
   mechanism.** This is the core failure.
2. **Mode-2 SFT** (symbolic-framed input -> symbolic output, `build_metatoken_traces.py`)
   on SmolLM3-3B MLP-only LoRA: **100% held-out symbolic skill** — the format IS
   learned when trained directly. But SmolLM3 is SFT-fragile (mode-1 frontier corpus
   caused catastrophic bleed: BBH 60->32, MATH 52->2, code 60->4).
3. So: mode-2 teaches the symbolic format but isn't NL-in/NL-out; mode-1 is
   NL-in/NL-out but doesn't make the model use symbols. Strong bases (Qwen3.5,
   Qwen3-4B) resist bleed; weak bases (SmolLM3) bleed.

## Your job

Design a method that makes a **robust base (Qwen3-4B or Qwen3.5-4B)** actually
**use the symbolic meta-tokens to reason** on **NL questions**, yielding benchmark
gains without bleed. Prefer **RLVR / rejection-sampling FT (STaR/RFT)** over plain
SFT imitation (which we proved insufficient). Consider:

- A **reward function** that rewards *valid, faithful, correct* symbolic reasoning:
  Z3-verified chain validity (`eval/symbolic.py`: `entails`, `verify_symbolic_chain`,
  `gold_forward_chain`), answer correctness, AND a format/compactness term that makes
  symbolic reasoning the rewarded path (penalize bypassing symbols with long NL).
- **Trace/task design** where symbolic reasoning is the *efficient/necessary* path
  (so the model can't shortcut in NL): e.g. long implication chains, multi-hop
  arithmetic, set/graph reasoning where NL is verbose but symbols are compact.
- A **curriculum**: mode-2 format acquisition first, then bridge to NL-in/NL-out
  (mode-1) while *keeping* the symbolic reasoning rewarded.
- Whether to train the new-token embeddings + MLP-only LoRA (our isolation approach)
  vs full LoRA, to avoid bleed.

## Deliverables (write these files)

1. `design_rlvr_symbolic.md` — the method: objective, reward spec (exact terms +
   weights), training algorithm (GRPO/RFT/STaR choice + why), curriculum, base/LoRA
   choice, and how it fixes the "symbols memorized but not used" failure. Address
   the mode-1 vs mode-2 gap explicitly.
2. `reward_symbolic.py` — a runnable reward function: given a prompt + model
   completion, parse the symbolic chain, verify with `eval/symbolic.py` (Z3) and/or
   exact recompute, check the answer, and return a scalar reward (+ sub-scores).
   Include a format/compactness component. Make it importable + self-tested on a few
   example completions (good chain, hallucinated chain, NL-bypass, wrong answer).
3. `build_rlvr_tasks.py` — a generator of NL-question tasks whose ground truth is
   Z3/exact-verifiable and where symbolic reasoning is the compact path (fresh
   entities/numbers, contamination-guarded via `build_mode1_traces.fingerprint_set`/
   `is_contaminated`). Output `data/rlvr_tasks.jsonl` (prompt + verifiable gold +
   metadata). Aim ~2000 tasks across logic/arithmetic/set/graph/ordering.
4. A short `run_rlvr_plan.md` — how to wire the reward + tasks into a trainer
   (TRL GRPO or a custom RFT loop), on our hardware (local 8GB / Kaggle T4 / Modal
   A10), with the meta-token hooks from `train_metatoken.py`.

## Constraints
- Use the EXISTING dictionary (`metatoken_dict.py`) and verification (`eval/symbolic.py`).
- No benchmark contamination (BBH/MATH/MMLU-Pro/code/ARC). Fresh instances only.
- Keep it implementable on 8-24GB GPUs. Prefer RFT/STaR if GRPO is too heavy.
- Be concrete: real code, exact reward weights, runnable generators. Test your code.

Read first: `metatoken_dict.py`, `eval/symbolic.py`, `build_metatoken_traces.py`,
`build_mode1_traces.py`, `train_metatoken.py`, and a few rows of
`data/teacher_mode1_merged.jsonl`. Then design + implement + self-test.