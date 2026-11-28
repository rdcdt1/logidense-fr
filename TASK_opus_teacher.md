# TASK — Build a verified math & logic practice-problem dataset (structured solutions)

You are creating an **educational dataset**. Execute this end-to-end inside the
repo `C:\Users\Iphone\logidense-fr`. You have full agent tools (write files, run
Python). Work autonomously. This is a benign data-generation task: write practice
problems with concise, correct, structured solutions, then verify them.

> Framing note: this is ordinary educational content — math and logic word
> problems with worked solutions, like a textbook problem set. Keep every item
> purely academic and neutral (§0). No sensitive, harmful, or real-person content.

> **Notation note (important):** write solution tags as `[[name]]` — the tag name
> in double square brackets, e.g. `[[step]]`, `[[mul]]`, `[[eq]]`, `[[union]]`.
> Do **NOT** write `<|s_...|>` or any `<|...|>` special-token strings. A local
> script converts `[[name]]` to the model's token format afterwards; you only
> need the plain `[[name]]` form.

---

## 0. Content guidelines (keep everything neutral & academic)

- Neutral names (Alice, Bob, Carol, …) and everyday objects (apples, books, trays,
  coins, distances, ages, scores). For logic puzzles use invented nonsense terms
  (`badi`, `kelo`, `murn`).
- Topics: arithmetic, comparison/ordering, sets, graphs, syllogistic &
  propositional logic, simple scheduling/constraints.
- **Avoid** sensitive context: no violence, weapons, self-harm, sexual/romantic
  content, drugs, hate, harassment, minors in sensitive scenarios, real public
  figures, medical/legal/financial advice, or anything unsafe.
- Factual, textbook-like tone. Rewrite or drop any item that could read as sensitive.
- Generate in **batches of ~300–500 items** (append incrementally), not one huge response.

---

## 1. Goal

Build a study dataset to fine-tune a small **educational assistant** to solve math
and logic word problems more reliably. Each item:

```
a natural-language word problem  ->  a concise STRUCTURED solution  ->  a final natural-language answer
```

The structured solution uses a **fixed notation set of 96 solution tags** (§2),
written as `[[name]]`. Tags are a compact shorthand for solution steps (like `+`,
`=`, `∪`, `→` written as named tags). Operands (names, numbers, set literals) are
ordinary text.

We already have ~3500 narrow templated items. Your value-add is **variety and
naturalness**: many phrasings, contexts, difficulty levels, with correct faithful
solutions. Generate **data only** — do not train or modify any model.

**Your slot is OPUS:** random seed `9001`; write only the OPUS filenames (§7).
Lean into **reasoning depth** (logic, constraints/scheduling, tricky comparison,
multi-hop chains) with rich natural phrasing — but cover all families.

---

## 2. The solution-tag notation (FIXED — use exactly these names)

Write each tag as `[[name]]`. Use these names as the operators in the structured
solution; operands are plain text. The authoritative source is `metatoken_dict.py`
(`CATEGORIES`, `TOK`); the names below are exactly the dictionary keys.

| Group | Tag names (name = meaning) |
|---|---|
| **logic** | `impl` → implication, `iff` ↔, `and` ∧, `or` ∨, `not` ¬, `xor`, `nand`, `nor`, `forall` ∀, `exists` ∃, `nexists` ∄, `entails` ⊨, `nentails` ⊭, `contra` contradiction, `tauto` tautology, `satisf` satisfiable |
| **compare** | `eq` =, `neq` ≠, `lt` <, `gt` >, `leq` ≤, `geq` ≥, `subset` ⊆, `superset` ⊇, `psubset` ⊂, `psuperset` ⊃, `in` ∈, `notin` ∉ |
| **arith** | `add` +, `sub` −, `mul` ×, `div` ÷, `mod`, `pow`, `sqrt`, `neg`, `abs`, `sum` Σ, `prod` Π, `fact` !, `gcd`, `lcm`, `min`, `max` |
| **set** | `union` ∪, `inter` ∩, `diff` \, `symdiff` Δ, `compl` complement, `empty` ∅, `univ` universe, `card` \|·\|, `powerset`, `cartesian` ×, `disjoint`, `covers` |
| **proof** | `step` (step marker), `therefore` ∴, `because` ∵, `assume`, `goal`, `qed`, `case`, `split`, `chain` (forward chain), `end` (chain end), `ans` (answer marker), `query`, `var`, `pred`, `term`, `fact` |
| **struct** | `open`/`close` (grouping), `sep` separator, `assign` :=, `define`, `let`, `given`, `find`, `show`, `check`, `true`, `false` |
| **domain** | `num`, `int`, `real`, `bool`, `set`, `list`, `func`, `rel`, `graph`, `node`, `edge`, `prob` |

Example: the implication tag is written `[[impl]]`, assignment `[[assign]]`,
union `[[union]]`. (A local script later maps `[[impl]]` → the model token; you
never write the model token yourself.)

---

## 3. Item format (EXACT)

Each item is one JSON line:

```json
{
  "id": "<family>-<index>",
  "category": "<family_name>",
  "messages": [
    {"role": "system",    "content": "You are a careful, precise reasoning assistant."},
    {"role": "user",      "content": "<natural-language word problem>"},
    {"role": "assistant", "content": "<structured solution>\n<final natural-language answer>"}
  ],
  "meta": {"gold": "<correct answer as string>", "verified": true, "mode": "nl->symbolic->nl"}
}
```

Rules:
- System message exactly: `You are a careful, precise reasoning assistant.`
- User message: a self-contained word problem (MC options inline if MC). No tags
  in the question.
- Assistant message: compact structured-solution lines (using `[[name]]`), then a
  final answer line ending `Answer: (X)` for MC (letter) or `Answer: <value>` for
  numeric/set answers.
- Keep the structured solution compact: ~**15–70 tags** per item (operands extra).
- Set literals stay as ordinary `{1, 3, 5}` (NOT `[[...]]`). Only operator tags use
  `[[name]]`.
- `meta.gold` = correct answer (`"C"`, `"42"`, `"{1, 3, 5}"`, …). `meta.verified=true`
  only after verification (§5).

### Worked examples (style to match, not copy)

Ordering:
```
user: Alice, Bob, Carol, Dave and Eve finished a race. Alice finished above Bob.
      Carol finished above Dave. Bob finished above Carol. Eve finished above Alice.
      Dave finished above Eve. Who finished in position 3 (1 = first)?
      A. Bob  B. Carol  C. Dave  D. Alice  E. Eve
assistant: [[step]] Eve [[gt]] Alice [[gt]] Bob [[gt]] Carol [[gt]] Dave
[[chain]] position 3 [[eq]] Bob
The person in position 3 is Bob. Answer: (A)
```

Arithmetic:
```
user: A baker makes 14 trays of 9 rolls each and sells 1/3 of the total. How many rolls remain?
assistant: [[step]] total [[assign]] 14 [[mul]] 9 [[eq]] 126
[[step]] sold [[assign]] total [[div]] 3 [[eq]] 42
[[step]] remaining [[assign]] total [[sub]] sold [[eq]] 84
The baker has 84 rolls left. Answer: 84
```

Syllogism (invented terms):
```
user: Every badi is a kelo. Every kelo is a murn. Every murn is a zorp. Every zorp is a velt.
      Question: Every badi is ultimately a subtype of which term?
      A. murn  B. velt  C. kelo  D. zorp  E. badi  F. quix
assistant: [[chain]] badi [[impl]] kelo [[impl]] murn [[impl]] zorp [[impl]] velt [[end]]
Following the chain, badi is a subtype of velt. Answer: (B)
```

Sets:
```
user: Set A = {2, 4, 6, 8} and set B = {4, 8, 12}. What is A intersection B?
assistant: [[step]] A [[inter]] B [[eq]] {4, 8}
A intersection B is {4, 8}. Answer: {4, 8}
```

---

## 4. Families & diversity

Cover at least these (add more that fit the notation):
1. **ordering / ranking** — races, heights, ages, prices, scores; 5–7 entities;
   ask a position, the median, who is between two others.
2. **comparison** — cheapest/heaviest/faster, superlatives, "second-X"; numeric +
   relational clues, including negative clues ("A is not first").
3. **arithmetic word problems** — shopping/discounts, distance-rate-time, ages,
   area/perimeter, work-rate, mixing; 3–5 steps; vary the surface story widely.
4. **syllogistic / propositional logic** — implication chains with distractors;
   `and/or/not` puzzles, contrapositive, satisfiability; invented terms.
5. **set reasoning** — union/inter/diff/card/complement over small finite sets;
   word-problem framing (clubs, surveys, tags).
6. **graph / reachability** — small directed graphs (roads, dependencies);
   reachability, shortest-path length, in/out-degree (`graph/node/edge/impl/chain`).
7. **constraint satisfaction / scheduling** — assign items to slots under
   constraints (`assign/check/true/false/not/and`).

Quality: natural varied NL (not one template), fresh names/numbers, genuinely
multi-step where appropriate, correct & faithful solutions, difficulty spread
(easy/medium/hard) that stays solvable and verifiable.

---

## 5. Verification (MANDATORY — every item must pass)

Use `eval/symbolic.py` (Z3-backed). `z3-solver` is in WSL `~/ldf-venv`; on Windows
`pip install z3-solver sympy` in your sandbox first.
- **Logic**: `entails(facts, (start, target))` + `gold_forward_chain(...)` so every
  chain edge is a real given premise; encode propositional items to Z3.
- **Arithmetic**: recompute independently with Python/sympy (exact); assert equals
  `meta.gold` and the value in the final answer.
- **Sets**: recompute with Python `set` ops; assert equality.
- **Ordering/comparison**: reconstruct the order (toposort/constraint propagation);
  assert the queried position/superlative.
- **Graph/constraint**: BFS/DFS or brute-force/backtracking; assert correct & unique.

Keep an item ONLY if independent verification passes; drop anything unverifiable.

---

## 6. Contamination guard (MANDATORY)

Eval benchmarks: **BBH, MATH (`math_bench`), MMLU-Pro (`mmlu_pro`), code
(`code_creation`), ARC (`arc`)**, plus a `disjunctive` probe. Items must NOT match
or closely paraphrase benchmark questions. Reuse `build_mode1_traces.py`:
`fingerprint_set()` (normalized `[:160]` + 8-gram shingles) and
`is_contaminated(question, fps)`. Filter every question; drop matches; report the
count. Fresh entities/numbers; do NOT copy benchmark questions or read answers.

---

## 7. Deliverables (OPUS slot only)

1. **`data/teacher_mode1_opus.jsonl`** — verified, contamination-free corpus, with
   solutions in `[[name]]` notation. **Target 2500 items** (quality over count).
   Cover all families, lean into reasoning depth. Shuffle. Append in batches (§0).
2. **`data/teacher_mode1_opus_report.md`** — slot+seed, per-family counts, kept /
   dropped (failed verification / contaminated), pass rate, contamination count,
   tag-length stats (mean/median `[[name]]` count), 5 sample items, added families.
3. **`build_teacher_mode1_opus.py`** — reproducible seeded generator (seed 9001)
   importing the repo's dictionary + verification + contamination helpers, emitting
   `[[name]]` notation.

UTF-8; `ensure_ascii=False`. Do NOT create/modify the Gemini files
(`teacher_mode1_gemini.*`). Do NOT train or evaluate models. Do NOT emit `<|...|>`.

---

## 8. Acceptance checklist

- [ ] Every line parses with the exact §3 schema; system message exact.
- [ ] Every solution uses ONLY the 96 tag names in `[[name]]` form (regex-extract
      `\[\[([a-z]+)\]\]`, check membership in `metatoken_dict.TOK`). No `<|...|>`.
- [ ] Set literals are ordinary `{...}`, not `[[...]]`.
- [ ] Every item passed independent verification (§5); `meta.verified==true`.
- [ ] No contaminated question (§6); report filtered count.
- [ ] Final answer ends `Answer: (X)` / `Answer: <value>` and matches `meta.gold`.
- [ ] Solutions compact (~15–70 tags); all content neutral/academic (§0).
- [ ] Diverse phrasings; OPUS seed + filenames; Gemini files untouched.
- [ ] `data/teacher_mode1_opus.jsonl` + report + script written.

When done, print a concise summary (slot, total items, per-family counts, pass
rate, contamination filtered, mean tag length) and the three deliverable paths.

---

## 9. Read first

`metatoken_dict.py`, `eval/symbolic.py`, `build_mode1_traces.py` (schema + guard +
`SYS`), `eval/datasets.py` (`load_category`). Do not modify these. Generate data +
report + script only.