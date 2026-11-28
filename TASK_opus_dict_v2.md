# TASK — Design a targeted v2 expansion of the reasoning-operator dictionary

> Run this in **chat mode**, as a plain-text design/analysis task. Do **NOT** emit
> any `<|...|>` or `[[...]]` bracketed token strings anywhere in your reply — write
> operator names as plain words only. (A bracketed-token notation triggers a
> content filter here; plain words are fine.) Keep the reply neutral and academic.

## Context

We are building an educational dataset to fine-tune a small study-assistant model
to solve reasoning problems. Solutions are written in a compact notation built
from a fixed set of **operator names**. The current dictionary (v1) has 95
operators in these groups:

- logic: impl, iff, and, or, not, xor, nand, nor, forall, exists, nexists,
  entails, nentails, contra, tauto, satisf
- compare: eq, neq, lt, gt, leq, geq, subset, superset, psubset, psuperset, in, notin
- arith: add, sub, mul, div, mod, pow, sqrt, neg, abs, sum, prod, fact, gcd, lcm, min, max
- set: union, inter, diff, symdiff, compl, empty, univ, card, powerset, cartesian, disjoint, covers
- proof: step, therefore, because, assume, goal, qed, case, split, chain, end, ans, query, var, pred, term, fact
- struct: open, close, sep, assign, define, let, given, find, show, check, true, false
- domain: num, int, real, bool, set, list, func, rel, graph, node, edge, prob

(Read `metatoken_dict.py` for the authoritative list.)

v1 is strong for **formal** reasoning (logic, arithmetic, sets, ordering, graphs,
constraint satisfaction). It is **weak/missing** for other reasoning types that
real benchmarks demand.

## Your job

Propose a **minimal, targeted v2 expansion** — roughly **30–50 new operators** —
that fills the missing reasoning *types*, mapped to what these benchmarks actually
require:

- **BBH** (Big-Bench Hard): e.g. temporal sequences, spatial/geometric reasoning,
  causal judgment, object counting, word sorting/anagrams, navigate/direction,
  deductive/inductive reasoning, state tracking.
- **MATH**: competition math (already partly covered by arith; note any gaps like
  sequences/series, geometry, combinatorics operators).
- **MMLU-Pro**: broad knowledge reasoning (note: mostly knowledge, not operators —
  say if operators help little here).
- **code** (comprehension/creation/debugging): control flow and data operations —
  loop, condition, return, call, index, slice, append, map, filter, len, sort,
  string ops, etc.
- **ARC**: abstract pattern/grid transformations (rotate, reflect, count, color,
  position, repeat).

## Deliverable

Write a markdown proposal (save to `data/dict_v2_proposal.md` if you have file
tools; otherwise output the full markdown in your reply). Include:

1. **Gap analysis**: for each benchmark above, which reasoning operations are
   needed and whether v1 already covers them (name the v1 operator) or lacks them.
2. **Proposed new operators**: a table of plain-name | meaning | group | which
   benchmark/task needs it. Aim for 30–50, grouped (e.g. temporal, spatial,
   causal, sequence/list, string/word, code-control, grid/transform). Avoid
   redundancy with v1; prefer general operators over narrow ones.
3. **What NOT to add**: briefly note where more operators won't help (e.g. MMLU-Pro
   knowledge) so we don't bloat the dictionary.
4. **Design principles**: keep the new channel small (each new operator is a new
   embedding the small model must learn; too many risks degrading its native
   ability). Favor a compact, orthogonal, well-covered set.

Constraints: plain operator names only (no bracketed tokens). Do not train or
modify any model. Do not generate training traces here — this is a design task.
Be concrete and decisive; recommend a specific final list.