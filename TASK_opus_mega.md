# TASK — Opus MEGA batch: natural-language-rich reasoning corpus

You are Claude Opus. Generate a diverse reasoning-training corpus in
`C:\Users\Iphone\logidense-fr`, leaning into natural-language richness, causal and
logical nuance, and code debugging. This complements other teachers' batches.

## How the symbolic notation works (important)
Solutions are written in a compact operator notation. The operators are produced by
a helper function `t(name)` from the module `metatoken_dict_v2`. In your Python
generator you build solution strings like this:

```python
from metatoken_dict_v2 import t
cot = f'{t("step")} total {t("assign")} 14 {t("mul")} 9 {t("eq")} 126'
```

Rules:
- **Always use `t("name")` in code.** Never write the raw special-token strings that
  `t()` produces — not in your code, messages, examples, or report. Refer to operators
  only by their plain names (e.g. "step", "mul", "eq") or via `t("name")`.
- **Import the helper; do not paste or reproduce the dictionary's token strings.**
  `from metatoken_dict_v2 import t` is all you need. You may read `metatoken_dict_v2.py`
  to learn the operator NAMES, but never copy its special-token literals into anything
  you write.
- Operands (names, numbers, set literals like {1, 3, 5}) are ordinary text.

## The operator names (142, by group) — use via t("name")
- logic: impl, iff, and, or, not, xor, nand, nor, forall, exists, nexists, entails,
  nentails, contra, tauto, satisf
- compare: eq, neq, lt, gt, leq, geq, subset, superset, psubset, psuperset, in, notin
- arith: add, sub, mul, div, mod, pow, sqrt, neg, abs, sum, prod, factorial, gcd, lcm, min, max
- set: union, inter, diff, symdiff, compl, empty, univ, card, powerset, cartesian, disjoint, covers
- proof: step, therefore, because, assume, goal, qed, case, split, chain, end, ans,
  query, var, pred, term, fact
- struct: open, close, sep, assign, define, let, given, find, show, check, true, false
- domain: num, int, real, bool, set, list, func, rel, graph, node, edge, prob
- temporal: time, interval, unit, next
- spatial: pos, dist, angle, area, grid, object
- transform: rotate, reflect, translate, scale, repeat
- causal: cause, counterfact, intent
- mathx: choose, expect, cond, floor, log, recur
- seq: index, slice, concat, push, pop, swap, sort, map, filter, range, partition, subst
- code: if, loop, call, return, state, error
- meta: attr, induce, recall, elim

Meanings/conventions: read `data/dict_v2_proposal.md` (it uses plain names). Keep
execution `if` distinct from logical `impl`; `state` (snapshot) distinct from `assign`;
`card` = length/count; `min`/`max`/`sort` take a key; `reflect` on 1-D = reverse;
`call` for leaf functions (sin, etc.); `grid` doubles as matrix; `func` as dict.

## Item format (JSONL, one object per line)
```json
{
  "id": "<family>-<index>",
  "category": "<family_name>",
  "messages": [
    {"role": "system", "content": "You are a careful, precise reasoning assistant."},
    {"role": "user", "content": "<natural-language question>"},
    {"role": "assistant", "content": "<symbolic CoT built with t()>\n<natural-language answer>"}
  ],
  "meta": {"gold": "<correct answer>", "verified": true, "mode": "nl->symbolic->nl"}
}
```
- System message exactly as above. Question has NO operators. Assistant = compact
  symbolic CoT (built via `t()`, ~15–70 operators) then a final NL answer ending
  `Answer: (X)` for multiple-choice or `Answer: <value>` for numeric/set answers,
  matching `meta.gold`. Set `meta.verified=true` only after verification passes.

## Output (Opus slot only — separate files)
- Seed `8888`. Corpus `data/teacher_mode1_v2_opus.jsonl`; report
  `data/teacher_mode1_v2_opus_report.md`; script `build_teacher_mode1_v2_opus.py`.
- Do NOT touch other teachers' files. Dedup against existing `teacher_mode1_v2*`,
  `teacher_mode1_agy`, `teacher_mode1_gemini*` so this adds new instances.
- Target ~10000–15000 verified traces. Generate in chunks of ~1000, flush + resumable.

## Emphasis (your strengths — distinct, natural, varied)
Cover these task types with rich, human-like, varied NL (many phrasings/contexts per
type, not templates): causal_judgement (but-for, intentionality, preemption, side-
effects), formal_fallacies, web_of_lies, syllogism_chains, propositional_satisfiability,
code_debugging and code_output (realistic buggy programs, counterfactual fixes),
word_sorting/anagrams/partition, dyck_languages, shuffle_tracking, table_reasoning,
object_counting, meta_mc elimination, temporal/scheduling, spatial_navigate,
mental_rotation, grid_transform/rule_induction (ARC), plus multistep_arithmetic,
work_rate, mixing, percent, number_theory, counting_combinatorics, probability,
conditional_expectation, equations_functions, sequences_series, recurrences,
geometric_shapes, coordinate_geometry. Medium→hard difficulty.

## Verification (mandatory — every trace)
- logic: Z3 entailment (use `eval/symbolic.py`: entails, gold_forward_chain).
- arithmetic/number theory/probability/algebra: exact recompute (Python/sympy).
- code/list/grid: execute the program/transform and match the result.
- spatial: simulate moves/turns. temporal: datetime. causal: structural-model rules.
- MC: confirm the unique correct option. Drop any trace that fails verification.

## Contamination guard (mandatory)
Reuse `build_mode1_traces.py` `fingerprint_set()` / `is_contaminated()` against
BBH/MATH/MMLU-Pro/code_creation/ARC (+disjunctive). Fresh instances only — NO copied
or paraphrased benchmark items. Report the filtered count.

## Report
Per-type counts, per-operator occurrence counts (each new operator ≥300 across ≥2
types), kept/dropped (verification/contamination/dup), pass rate, mean/median operator
count, 6 sample items (show the CoT as produced by t(), i.e. describe it without raw
token literals if needed). Print a concise summary + paths.

## If blocked
If generating is blocked by a filter, output the full bracket-free generator Python
code (using t()) in your reply plus the report contents; the human will save and run it.

Generate data + report + script only. Do not train or evaluate models.