# TASK — Gemini v2 traces: broader-domain mode-1 corpus (expanded dictionary)

You are Gemini (slot GEMINI-v2). Generate a NEW mode-1 corpus using the **v2
dictionary (142 operators)** that fills the reasoning-domain gaps v1 missed
(temporal, spatial, causal, sequences, code control-flow, advanced math, ARC-style
transforms). Run end-to-end in `C:\Users\Iphone\logidense-fr`.

## Read first
- `metatoken_dict_v2.py` — the **142-token v2 dictionary** (authoritative; `t(name)`
  gives the literal `<|s_name|>`). Note `factorial` (was the duplicated `fact`).
- `data/dict_v2_proposal.md` — operator **meanings**, composition conventions
  (§4.3 zero-cost conventions), and coverage requirements (§4.4). Follow these.
- `TASK_antigravity_teacher.md` — shared **item format §3**, **verification §5**,
  **contamination guard §6**, and `SYS` constant. Reuse all of that.
- `build_teacher_mode1_agy.py` / `build_teacher_mode1_gemini_b2.py` — reuse the
  generator/verification/guard machinery.

## Notation
Use the real meta-tokens `<|s_name|>` (Gemini tolerates them). Operators MUST be
from the 142 v2 names; operands are plain text. Set literals stay `{1, 3, 5}`.

## Output (v2 slot only — do NOT touch v1 files)
- `data/teacher_mode1_v2.jsonl` — **target 5000 verified traces**, seed `7777`.
- `data/teacher_mode1_v2_report.md` — per-family counts, **per-operator occurrence
  counts** (every new operator should reach ≥300 occurrences; report any below),
  kept/dropped (verification/contamination/dup), pass rate, mean/median meta-token
  length, 6 samples (one per new group), added families.
- `build_teacher_mode1_v2.py` — reproducible seeded generator importing the v2
  dictionary + repo verification + contamination helpers.

## Family mix (lean into the NEW domains, keep v1 alive)
~60% new-domain families, ~40% v1-style replay (so v2 doesn't dilute v1 skills):

**v2a — highest yield, fully verifiable (prioritize):**
1. **code_control** — predict output of small programs WITH `if/loop/call/return/
   state/range/index`: loops over ranges, conditionals, function calls/recursion
   (`recur`), accumulation. **Verify by executing the program** (sandboxed exec).
2. **seq_ops** — sort/filter/map/push/pop/swap/index/slice/concat/partition over
   lists/strings: word sorting, stack (dyck) completion, tracking shuffled objects
   (`swap`+`state`+`index`), group-by. Verify by exact Python computation.
3. **temporal** — date arithmetic (`time`/`next` with signed step/`unit`), schedule
   free-slot finding (`interval`+`in`/`inter`/`diff`/`compl`). Verify exactly.
4. **meta_mc** — multiple-choice with `elim`/`recall`/`attr`: filter candidates by
   attribute, eliminate options, answer. Verify the unique correct option.

**v2b — include where verifiable:**
5. **mathx** — binomials (`choose`), expectation (`expect`), conditional prob
   (`cond`), floor sums (`floor`), logs (`log`), recurrences (`recur`). Exact verify.
6. **grid_transform (ARC-style)** — small grids (`grid`/`object`/`attr`/`pos`),
   `rotate`/`reflect`/`translate`/`scale`/`repeat`/`subst`(recolor); infer rule
   (`induce`) from demo pairs, apply to test. **Verify by executing the transform**
   on the grid and matching the result.
7. **spatial_navigate** — position+heading (`pos`/`angle`/`dist`), moves/turns
   (`translate`/`rotate`), "back at start?" / final position. Verify by simulation.
8. **causal** — actual cause / but-for (`cause`/`counterfact`/`intent`) over small
   structured scenarios. Verify the causal judgment against the scenario rules.

**v1 replay (~40%):** ordering, comparison, multi-hop arithmetic, syllogistic/
propositional logic, sets, graph, number_theory — as in batch 1/2, fresh instances.

## Quality & guards (same as shared spec)
- Natural varied NL; fresh names/numbers; difficulty spread; compact symbolic CoT
  (~15–70 meta-tokens); faithful verifiable steps; answers end `Answer: (X)` /
  `Answer: <value>` matching `meta.gold`.
- **Verify every trace** (execution for code/seq/grid/spatial; exact for mathx/
  temporal; Z3 for logic; scenario-rule check for causal). Drop failures.
- **Contamination guard** vs BBH/MATH/MMLU-Pro/code/ARC (+disjunctive); also dedup
  against v1 batches (`teacher_mode1_agy/gemini/gemini_b2.jsonl`). Drop matches.
- Same JSONL schema + exact system message; `meta.verified=true`.
- **Coverage:** exercise EVERY new operator across ≥2 families where possible and
  ≥300 occurrences each (proposal §4.4). Use the §4.3 conventions (min/max/sort
  with key; card=length; lt/gt on time/pos; call for leaf functions; reflect=reverse
  on 1-D; grid=matrix; func=dict). Keep execution (`if`) distinct from logic (`impl`).

Do not train or evaluate models. Generate data + report + script only. Print a
concise summary + the three deliverable paths when done.