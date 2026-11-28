# TASK — Gemini batch 2: harder & broader mode-1 traces (scale toward 10k)

You are Gemini, slot **GEMINI batch 2**. First read `TASK_antigravity_teacher.md`
(the shared spec: dictionary §2, item format §3, families §4, verification §5,
contamination guard §6) and your batch-1 generator `build_teacher_mode1_agy.py`.
Reuse all of that machinery. This batch differs only as below.

## Differences from batch 1

- **Seed:** `4243` (batch 1 used 20261119). New randomness, no overlap with batch 1.
- **Output:** `data/teacher_mode1_gemini_b2.jsonl` (+ report
  `data/teacher_mode1_gemini_b2_report.md`, script `build_teacher_mode1_gemini_b2.py`).
  Do NOT touch batch-1 files (`teacher_mode1_agy.*`) or the Opus files.
- **Target:** **+4000 verified traces** (combined with batch 1 ≈ 8000; we scale
  toward 10k). Quality over count.
- **Use the real meta-token notation** `<|s_name|>` exactly as in the shared spec
  (Gemini tolerates it; this is NOT the Opus plain-notation task).

## Emphasis for batch 2 (harder + broader, still v1-dictionary)

Lean into depth and the families that best exercise the full dictionary:
1. **Multi-hop arithmetic** — 4–6 step word problems (work-rate, mixing, compound
   discounts, distance-rate-time with legs, ages with relations). Vary stories widely.
2. **number_theory** — lcm/gcd synchronization & tiling, modular cycles, modular
   powers, constrained permutations (fact/prod), divisibility.
3. **prob_func** — exact finite-sample-space probability (dice/urns/independent
   events by enumeration), function composition, list filter/trimmed reductions.
4. **graph** — reachability, shortest-path length, in/out-degree, topological
   order, connected components on small directed graphs.
5. **csp / scheduling** — assignment under adjacency/order/parity constraints,
   harder case-splitting; negative clues.
6. **logic** — longer implication chains with distractors, propositional
   satisfiability/contradiction, contrapositive, quantifier reasoning.
7. **code_output (NEW, execution-verified)** — predict the output of small PURE
   functional/arithmetic programs (no loops/side effects): assignments, arithmetic,
   simple function composition, list builtins (len/sum/min/max/sorted/filter).
   Verify by actually executing the program (Python) and matching the printed
   result. Symbolic CoT uses `assign/func/let/define/eq/add/sub/mul/div/list/sum/
   min/max/check` etc. Keep programs short and deterministic. This adds coding
   reasoning (a priority) while staying inside the v1 dictionary.

## Quality & guards (same as shared spec)

- Natural, varied NL; fresh names/numbers; difficulty spread (medium→hard).
- Compact symbolic CoT (~15–70 meta-tokens); faithful, verifiable steps.
- **Verify every trace** (Z3 for logic; exact recompute for arith/set/prob;
  execution for code_output; toposort/BFS/backtracking for graph/csp). Drop failures.
- **Contamination guard** against BBH/MATH/MMLU-Pro/code/ARC (+disjunctive); drop
  matches; report count. Also dedup against your batch-1 questions (load
  `teacher_mode1_agy.jsonl`, reuse the fingerprint/shingle guard) so batch 2 adds
  genuinely new items.
- Same JSONL schema + system message; `meta.verified=true`; answers end
  `Answer: (X)` / `Answer: <value>`.

## Report

Per-family counts, kept/dropped (verification/contamination/batch1-dup), pass rate,
mean/median meta-token length, compression, 5 samples (include a code_output one),
and the new families. Print a concise summary + the three deliverable paths.

Do not train or evaluate models. Generate data + report + script only.