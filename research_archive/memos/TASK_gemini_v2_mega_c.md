# TASK — Gemini v2 MEGA batch C: HARD / DEEP variant (depth, not breadth)

Read `TASK_gemini_v2_mega.md` and follow its structure (the ~43 task types, 142-token
v2 dictionary, real `<|s_name|>` tokens, per-type verification, contamination guard,
chunked resumable generation, exact schema + system message, `meta.verified=true`).

**This batch's purpose is DEPTH/HARDNESS.** mega and mega_b already cover breadth at
easy→hard spread. mega_c pushes the **hard / very-hard ceiling**: deeper multi-hop
chains, competition-level problems, more distractors, longer compositions. Every
instance should be genuinely challenging (still solvable + verifiable), NOT easy
filler. Aim for the difficulty of BBH-hard / MATH Level 4–5 / AIME-style / non-trivial
code, while staying inside the v2 dictionary.

## Overrides (use these)
- **Seed:** `7781`.
- **Corpus:** `data/teacher_mode1_v2_mega_c.jsonl`
- **Report:** `data/teacher_mode1_v2_mega_c_report.md`
- **Script:** `build_teacher_mode1_v2_mega_c.py`
- **Do NOT write** `teacher_mode1_v2_mega.jsonl` or `_mega_b.jsonl` (other models'
  files). **Dedup against** mega, mega_b, `teacher_mode1_v2.jsonl`, `_v2_b2`, and the
  v1 batches so this adds genuinely new, harder instances.
- **Target:** ~12000–15000 verified HARD traces across the task types.

## Hardness emphasis per domain (make these genuinely deep)
- **logic**: 6–10 hop implication chains with many distractor premises; nested
  quantifiers; propositional puzzles with 5–8 variables; subtle fallacies.
- **quant_arith / number_theory**: 5–8 step compound problems; CRT + modular powers;
  constrained combinatorics; olympiad-style number theory; multi-stage work-rate/mixing.
- **probability / conditional_expectation**: multi-draw without replacement, compound
  conditioning, expectation over partitioned cases, binomial identities.
- **algebra / sequences**: nested function composition, non-trivial recurrences,
  floor/log sums, systems of equations, sequence pattern induction.
- **code_control / code_debugging**: nested loops + recursion + memoization,
  multi-function call chains, 2-D grid traversal/DP, subtle off-by-one/aliasing bugs
  with counterfactual fixes; predict output of 15–30 line programs.
- **seq_ops**: 5+ stage pipelines, multi-bracket-type Dyck depth, 5–7 object shuffle
  tracking, nested group-by aggregations.
- **grid_transform / rule_induction (ARC)**: compose 3–4 transforms, per-object
  conditional rules, induction from 3–4 demo pairs, crop+tile+scale+recolor combos.
- **spatial_navigate / mental_rotation**: 5+ leg paths with turns, relative frames,
  3-D coordinates, bounding-box/area reasoning, composite rotations.
- **causal**: 3–4 link cause chains, preemption, overdetermination, means/side-effect
  intentionality with confounders, counterfactual dependence.
- **temporal / scheduling**: multi-interval overlaps, recurring events with exceptions,
  timezone/unit conversion, tight constraint scheduling.
- **table_reasoning / meta_mc**: multi-attribute joins, multi-criteria ranking,
  formula recall + multi-step substitution, 8–10 option elimination.

## Quality & guards (same as mega spec)
- Natural varied NL; fresh entities/numbers; compact CoT (~15–70 meta-tokens, harder
  items may use the upper range); faithful verifiable steps; answers end
  `Answer: (X)`/`Answer: <value>` matching `meta.gold`.
- **Verify every trace** by the appropriate method (Z3 / exact / execution / simulation
  / datetime / structural model / unique-option). Hard items MUST still verify — drop
  any that don't. Difficulty is not an excuse for unverifiable traces.
- **Contamination guard** vs BBH/MATH/MMLU-Pro/code/ARC (+disjunctive): hard *types*
  mirror benchmarks but every instance freshly generated; NO copied/paraphrased items.
- Keep every new operator ≥300 occurrences across ≥2 types; report per-operator counts.
- Report a **difficulty distribution** (e.g. hop-count / step-count stats) showing this
  batch is genuinely harder than mega/mega_b.

Generate in chunks of ~1000, flush + resumable. Generate data + report + script only.
Do not train or evaluate models. Print a concise summary + paths when done.