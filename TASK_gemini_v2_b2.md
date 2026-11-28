# TASK — Gemini v2 batch 2: deeper & broader (additive, new seed)

You are Gemini, slot GEMINI-v2-b2. First read `TASK_gemini_v2.md` (the v2 spec:
142-token dictionary, families, verification, coverage rules) and
`metatoken_dict_v2.py` + `data/dict_v2_proposal.md`. Reuse the v2 generator
`build_teacher_mode1_v2.py` machinery. This batch is ADDITIVE to v2 batch 1.

## Differences from v2 batch 1
- **Seed:** `7778` (batch 1 used 7777). New randomness, no overlap.
- **Output:** `data/teacher_mode1_v2_b2.jsonl` (+ report
  `data/teacher_mode1_v2_b2_report.md`, script `build_teacher_mode1_v2_b2.py`).
  Do NOT touch `teacher_mode1_v2.jsonl` (batch 1) or any v1 files.
- **Target:** **+5000 verified traces** (v2 total → ~10k). Quality over count.
- Use real `<|s_name|>` tokens from the 142 v2 dictionary.

## Emphasis (deeper, harder, broader)
1. **Harder code_control** — nested loops, multi-function call chains, recursion
   with memoization, 2-D grid traversal, off-by-one bug counterfactuals
   (`error`/`cause`/`counterfact`), state tracking across swaps. Execution-verified.
2. **Harder seq_ops** — multi-stage pipelines (partition→filter→map→sort→slice→
   concat), Dyck languages with multiple bracket types, shuffle-tracking with 4–6
   objects, group-by aggregations. Exact-verified.
3. **Harder temporal** — multi-interval scheduling with overlaps, timezone/units
   conversion, recurring events (`next`/`repeat`), date spans across month boundaries.
4. **Harder mathx** — hypergeometric + conditional expectation, floor/log sums,
   linear & quadratic recurrences, binomial identities. SymPy/brute-force verified.
5. **Harder grid_transform (ARC)** — compose 2–3 transforms (rotate+reflect+subst),
   per-object rules, crop+tile+scale, rule induction from 3 demo pairs. Execution-verified.
6. **Harder spatial_navigate** — multi-leg paths with turns, relative position,
   bounding-box area, Manhattan vs Euclidean. Simulation-verified.
7. **Harder causal** — chains of causes, preemption, means/side-effect intentionality,
   counterfactual dependence. Structural-model verified.
8. **Harder meta_mc** — multi-attribute table reasoning, formula recall+subst,
   conjunctive concept induction, 6–10 option elimination.
9. **v1 replay (~30%)** — harder multi-hop arithmetic, logic, number_theory, graph,
   sets, ordering, comparison (fresh instances).

## Guards & coverage (same as v2 spec)
- Natural varied NL; fresh names/numbers; compact CoT (~15–70 meta-tokens); faithful
  verifiable steps; answers end `Answer: (X)`/`Answer: <value>` matching `meta.gold`.
- **Verify every trace**; drop failures. **Contamination guard** vs benchmarks;
  **dedup against v2 batch 1** (`teacher_mode1_v2.jsonl`) AND v1 batches
  (`teacher_mode1_agy/gemini/gemini_b2.jsonl`). Drop matches; report counts.
- **Coverage:** keep every new operator ≥300 occurrences across ≥2 families; report
  per-operator counts. Use §4.3 conventions; keep `if`≠`impl`, `state`≠`assign`.
- Same JSONL schema + exact system message; `meta.verified=true`.

Do not train or evaluate models. Generate data + report + script only. Print a
concise summary + the three deliverable paths when done.