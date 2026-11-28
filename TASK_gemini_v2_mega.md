# TASK — Gemini v2 MEGA batch: MAXIMUM DIVERSITY of reasoning task types

You are Gemini. Generate a large, **maximally diverse** v2 mode-1 corpus in one run.
The priority is **breadth of reasoning task TYPES and question structures**, not
volume in a few families. Read `TASK_gemini_v2.md`, `metatoken_dict_v2.py` (142
tokens), `data/dict_v2_proposal.md` (meanings + §4.3 conventions), and reuse
`build_teacher_mode1_v2.py`. Traces come from a **Python generator you write once**;
scale by parameter, generate in chunks.

## Target & output
- **Target: ~12000–15000 verified traces spread across ~30 distinct task types**
  (~400–500 each). Diversity first: every type below should be represented; do not
  let a few easy families dominate. Quality over raw count.
- **Seed:** `7779`. **Output:** `data/teacher_mode1_v2_mega.jsonl`
  (+ report `data/teacher_mode1_v2_mega_report.md`, script `build_teacher_mode1_v2_mega.py`).
- Do NOT touch existing files (`teacher_mode1_v2.jsonl`, `_v2_b2`, or any v1).

## Reliable large-scale generation
Write ONE deterministic generator (seed 7779). **Generate in chunks of ~1000,
flush to disk after each chunk, and make it resumable** (skip written ids on
restart). If an execution window is too short, save progress and re-run to resume
until the target is reached. Verify final on-disk count + validity. Track
per-operator occurrences (every new operator ≥300 across ≥2 families).

## The ~30 task types (cover ALL; vary operators + structure within each)

**Deductive / propositional logic**
1. syllogism_chains — implication chains w/ distractors (impl/chain/entails).
2. formal_fallacies — valid vs invalid syllogisms (entails/nentails/forall/exists).
3. boolean_expressions — evaluate nested and/or/not/xor (and/or/not/true/false).
4. web_of_lies — truth/lie negation chains (not/iff/chain).
5. propositional_satisfiability — satisfiable/contradiction (satisf/contra/nexists).
6. contrapositive — infer contrapositive/converse validity (impl/not/entails).

**Ordering / ranking / scheduling**
7. logical_deduction — ordinal slots ("third from left") (lt/gt/pos/index/satisf).
8. comparison_ranking — superlatives, second-X, median (lt/gt/min/max/sort).
9. scheduling — assign events to slots under constraints (assign/interval/check/satisf).

**Quantitative arithmetic**
10. multistep_arithmetic — 4–6 step nested arithmetic (add/sub/mul/div/neg/abs).
11. work_rate — combined rates, two-phase jobs (div/mul/add/sub).
12. mixing_blend — weighted mixtures, concentrations (mul/div/add/unit).
13. percent_discount — compound %, fees, tax (mul/div/sub/add).
14. unit_conversion — dimensional analysis (unit/scale/mul/div).

**Number theory / combinatorics / probability**
15. number_theory — mod cycles, gcd/lcm, divisibility, CRT (mod/gcd/lcm/floor).
16. counting_combinatorics — permutations, binomials, partitions (factorial/choose/prod).
17. probability — finite sample space, dice/urns (prob/choose/sum/div).
18. conditional_expectation — conditioning, expected value (cond/expect/choose).

**Algebra / sequences**
19. equations_functions — solve/substitute, function composition (var/assign/subst/call).
20. sequences_series — arithmetic/geometric sequences, sums (recur/index/sum/range).
21. recurrences — linear/quadratic recurrences (recur/call/induce).
22. floor_log_sums — floor/log summations (floor/log/range/sum).

**Geometry / spatial**
23. geometric_shapes — vertices, sides, closure, area from paths (pos/dist/angle/area/card).
24. coordinate_geometry — distance, midpoint, slope (pos/dist/angle/sqrt).
25. spatial_navigate — position+heading under moves/turns (state/pos/angle/translate/rotate/dist).
26. mental_rotation — rotate/reflect shapes, match (rotate/reflect/angle/check).

**Sequences / strings / stacks**
27. word_sorting — split, sort alphabetically, join (partition/sort/concat).
28. dyck_languages — bracket stack completion/mismatch (push/pop/state/error).
29. shuffle_tracking — track objects through swaps (object/swap/state/index).
30. list_pipelines — filter/map/slice/concat/group-by (filter/map/slice/concat/partition/index).

**Tables / attributes / counting**
31. table_reasoning — lookup/filter/rank/extremum (penguins-style) (attr/filter/sort/index/max/min).
32. object_counting — filter by category, sum quantities (attr/filter/card/sum).
33. colored_objects — attribute+position reasoning (attr/pos/pos/filter/eq).

**Grid / abstract (ARC-style)**
34. grid_transform — rotate/reflect/recolor/crop/tile (grid/rotate/reflect/subst/slice/repeat).
35. rule_induction — infer rule from demo pairs, apply (induce/grid/map/check).
36. pattern_completion — number/grid pattern continuation (induce/recur/index/next).

**Causal / code / meta**
37. causal_judgement — actual cause, but-for, intentionality (cause/counterfact/intent/cond).
38. code_output — predict program output, control flow (if/loop/call/return/state/range).
39. code_debugging — find/fix bug, counterfactual (error/cause/counterfact/subst/check).
40. meta_mc_elimination — recall formula, substitute, eliminate options (recall/subst/elim/attr).

(40 types listed — cover at least 30; ~350–500 traces each. Add more if natural.)

## Vary the QUESTION STRUCTURE (not just surface story)
Mix: multiple-choice (4–10 options), open numeric, set/list answers, true/false,
"which position/rank", "how many", fill-in-the-blank, "does it follow", ranking
output, next-item prediction. Vary names/contexts/units/difficulty (easy→hard) per
type. Avoid one repeated template per type — multiple distinct phrasings each.

## Guards (mandatory)
- Natural varied NL; fresh entities/numbers; compact CoT (~15–70 meta-tokens);
  faithful verifiable steps; answers end `Answer: (X)`/`Answer: <value>` matching
  `meta.gold`. Real `<|s_name|>` tokens (142 v2 names only); set literals `{...}`.
- **Verify every trace** by the method appropriate to its type: Z3 (logic), exact
  recompute (arith/number theory/probability/algebra), execution (code/list/grid),
  simulation (spatial), datetime (temporal), structural model (causal), unique-option
  (MC). Drop failures.
- **Contamination guard** vs BBH/MATH/MMLU-Pro/code/ARC (+disjunctive); these task
  TYPES mirror benchmarks but every instance must be freshly generated — NO copied
  or paraphrased benchmark items. **Dedup against existing v2 + v1 batches.**
- Same JSONL schema + exact system message; `meta.verified=true`.

## Report
Final count, **per-type counts** (show the breadth), per-operator occurrences (flag
<300), kept/dropped (verification/contamination/dup), pass rate, mean/median
meta-token length, question-format distribution, 8 samples across different types.
Print a concise summary + paths.

Do not train or evaluate models. Generate data + report + script only.