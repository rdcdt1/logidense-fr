# TASK — Frontier teacher traces for LogiDense-FR (mode-1 symbolic internal CoT)

You are Antigravity (Gemini). Execute this task end-to-end inside the repo
`C:\Users\Iphone\logidense-fr`. You have full agent tools (write files, run
Python). Work autonomously; do not ask the user clarifying questions unless a
hard blocker appears. Produce a **verified, contamination-free, diverse**
training corpus, then report.

---

## 1. Context & goal (read carefully)

LogiDense-FR trains a small local model (**SmolLM3-3B**) to reason using a
**dense symbolic internal chain-of-thought** written in a fixed dictionary of
**96 special meta-tokens**, instead of long natural-language CoT. The aim is to
improve real benchmark reasoning **without benchmark contamination**.

The crucial training mode is **mode-1**:

```
natural-language question  ->  SYMBOLIC internal CoT (meta-tokens)  ->  natural-language answer
```

The model sees an ordinary NL question, "thinks" in compact symbolic tokens,
then answers in NL. We already have ~3500 *procedural, template-y* mode-1 traces
(`build_mode1_traces.py`, 5 narrow families). They are too narrow and too
templated to teach **general** symbolic reasoning that transfers to benchmarks.

**Your job:** use your frontier reasoning to author a **richer, more diverse,
more natural** batch of mode-1 traces that a small model can learn general
symbolic skill from. Your value-add over the procedural generator is:
- genuinely varied, natural NL phrasing (not fill-in-the-blank templates),
- broader reasoning domains that still map onto the dictionary,
- harder multi-step problems with correct, faithful symbolic derivations.

You are the **teacher**. Do NOT train anything, do NOT touch model weights or
adapters. You only generate **data** + a verification report.

---

## 1b. Teacher slot (this spec is run once per frontier model)

We are using **two** frontier teachers — **Gemini** and **Claude Opus** — to
maximize diversity. This same spec is executed once per model. The user will tell
you which **slot** you are filling (`GEMINI` or `OPUS`). Use your slot's row below
for the random seed, output filenames, and primary emphasis. If the user did not
specify a slot, **ask which slot** before generating (do not guess).

| Slot | Seed | Corpus file | Report file | Script file | Primary emphasis (lean in, but cover ALL families) |
|---|---|---|---|---|---|
| **GEMINI** | `4242` | `data/teacher_mode1_gemini.jsonl` | `data/teacher_mode1_gemini_report.md` | `build_teacher_mode1_gemini.py` | **Computational breadth**: multi-step arithmetic word problems, set reasoning, graph/reachability, ordering & comparison. Wide variety of surface stories, units, and numeric ranges. |
| **OPUS** | `9001` | `data/teacher_mode1_opus.jsonl` | `data/teacher_mode1_opus_report.md` | `build_teacher_mode1_opus.py` | **Reasoning depth**: syllogistic & propositional logic, constraint satisfaction / simple planning, tricky comparison with negative clues, harder multi-hop chains. Rich, natural narrative NL phrasing. |

Rules for the multi-teacher run:
- Use **your slot's seed** for all randomness so the two batches are reproducible
  and naturally different. Do NOT use the other slot's seed.
- Write to **your slot's filenames only**. Never overwrite the other teacher's file.
- Cover **all** families in §4, but put extra depth/variety into your emphasis area.
- Each batch targets **2500 verified traces** (so ~5000 merged). Quality over count.
- Guard contamination against the **benchmarks** (§6). Do NOT try to read or dedup
  against the other teacher's file — the human will merge + cross-dedup afterwards.
- Different teachers SHOULD produce different phrasings/problems; do not converge
  on the same templates. Your distinct style is the point.

---

## 2. The symbolic dictionary (FIXED — use exactly these tokens)

Symbolic operators in the CoT MUST be drawn from these 96 meta-tokens. Operands
(entities, numbers, variable names, set literals) are ordinary text. The token
strings are literal — copy them verbatim, including the `<|s_` … `|>` wrapper.

| Category | Tokens (name = meaning) |
|---|---|
| **logic** | `impl` → implication, `iff` ↔, `and` ∧, `or` ∨, `not` ¬, `xor`, `nand`, `nor`, `forall` ∀, `exists` ∃, `nexists` ∄, `entails` ⊨, `nentails` ⊭, `contra` contradiction, `tauto` tautology, `satisf` satisfiable |
| **compare** | `eq` =, `neq` ≠, `lt` <, `gt` >, `leq` ≤, `geq` ≥, `subset` ⊆, `superset` ⊇, `psubset` ⊂, `psuperset` ⊃, `in` ∈, `notin` ∉ |
| **arith** | `add` +, `sub` −, `mul` ×, `div` ÷, `mod`, `pow`, `sqrt`, `neg`, `abs`, `sum` Σ, `prod` Π, `fact` !, `gcd`, `lcm`, `min`, `max` |
| **set** | `union` ∪, `inter` ∩, `diff` \, `symdiff` Δ, `compl` complement, `empty` ∅, `univ` universe, `card` \|·\|, `powerset`, `cartesian` ×, `disjoint`, `covers` |
| **proof** | `step` (step marker), `therefore` ∴, `because` ∵, `assume`, `goal`, `qed`, `case`, `split`, `chain` (forward chain), `end` (chain end), `ans` (answer marker), `query`, `var`, `pred`, `term`, `fact` |
| **struct** | `open`/`close` (grouping), `sep` separator, `assign` :=, `define`, `let`, `given`, `find`, `show`, `check`, `true`, `false` |
| **domain** | `num`, `int`, `real`, `bool`, `set`, `list`, `func`, `rel`, `graph`, `node`, `edge`, `prob` |

Each token's literal string is `<|s_NAME|>`, e.g. `impl` → `<|s_impl|>`,
`assign` → `<|s_assign|>`, `union` → `<|s_union|>`.

The authoritative source is `metatoken_dict.py` (`CATEGORIES`, `TOK`, `t(name)`).
Read it. You may `from metatoken_dict import t` and use `t("impl")` etc.

---

## 3. Trace format (EXACT)

Each trace is one JSON line with this schema (matches `build_mode1_traces.py`):

```json
{
  "id": "<family>-<index>",
  "category": "<family_name>",
  "messages": [
    {"role": "system",    "content": "You are a careful, precise reasoning assistant."},
    {"role": "user",      "content": "<natural-language question>"},
    {"role": "assistant", "content": "<symbolic CoT>\n<natural-language answer>"}
  ],
  "meta": {"gold": "<ground-truth answer as string>", "verified": true, "mode": "nl->symbolic->nl"}
}
```

Rules:
- The **system** message is exactly: `You are a careful, precise reasoning assistant.`
- The **user** message is a self-contained NL question (include any multiple-choice
  options inline if it is MC). No meta-tokens in the question.
- The **assistant** message = compact symbolic CoT lines, then a final NL answer
  line. The NL answer MUST end with `Answer: (X)` for multiple-choice (letter) or
  `Answer: <value>` for numeric/set answers.
- Keep the symbolic CoT **compact**: roughly **15–70 meta-tokens** per trace
  (operands extra). This density is the whole point — do not write long NL CoT.
- `meta.gold` is the correct answer (letter like `"C"`, or number like `"42"`,
  or set literal like `"{1, 3, 5}"`). `meta.verified` must be `true` only after
  the trace passes verification (§5).

### Worked examples (style to match, not to copy)

Ordering/ranking:
```
user: Alice, Bob, Carol, Dave and Eve finished a race. Alice finished above Bob.
      Carol finished above Dave. Bob finished above Carol. Eve finished above Alice.
      Dave finished above Eve. Who finished in position 3 (1 = first)?
      A. Bob  B. Carol  C. Dave  D. Alice  E. Eve
assistant: <|s_step|> Eve <|s_gt|> Alice <|s_gt|> Bob <|s_gt|> Carol <|s_gt|> Dave
<|s_chain|> position 3 <|s_eq|> Bob
The person in position 3 is Bob. Answer: (A)
```

Arithmetic word problem:
```
user: A baker makes 14 trays of 9 rolls each and sells 1/3 of the total. How many rolls remain?
assistant: <|s_step|> total <|s_assign|> 14 <|s_mul|> 9 <|s_eq|> 126
<|s_step|> sold <|s_assign|> total <|s_div|> 3 <|s_eq|> 42
<|s_step|> remaining <|s_assign|> total <|s_sub|> sold <|s_eq|> 84
The baker has 84 rolls left. Answer: 84
```

Syllogistic logic (ProntoQA-style, fresh nonsense terms):
```
user: Every badi is a kelo. Every kelo is a murn. Every murn is a zorp. Every zorp is a velt.
      Question: Every badi is ultimately a subtype of which term?
      A. murn  B. velt  C. kelo  D. zorp  E. badi  F. quix
assistant: <|s_chain|> badi <|s_impl|> kelo <|s_impl|> murn <|s_impl|> zorp <|s_impl|> velt <|s_end|>
Following the chain, badi is a subtype of velt. Answer: (B)
```

Set reasoning:
```
user: Set A = {2, 4, 6, 8} and set B = {4, 8, 12}. What is A intersection B?
assistant: <|s_step|> A <|s_inter|> B <|s_eq|> {4, 8}
A intersection B is {4, 8}. Answer: {4, 8}
```

---

## 4. Diversity & quality requirements (the frontier value-add)

Generate across **at least these families**, and feel free to add more that map
cleanly onto the dictionary:

1. **ordering / ranking** — races, heights, ages, prices, scores, finish times;
   5–7 entities; ask for a position, the median, who is between two others, etc.
2. **comparison** — cheapest/most expensive, heavier/lighter, faster/slower;
   superlatives and "second-X" queries; numeric and relational clues mixed.
3. **arithmetic word problems** — shopping/discounts, distance-rate-time, ages,
   area/perimeter, work-rate, mixing, simple interest, multi-step (3–5 steps).
   Vary the surface story widely (not just "a shop sells N items").
4. **syllogistic / propositional logic** — implication chains with distractor
   premises; also `and/or/not` propositional puzzles, contrapositive, simple
   satisfiability. Use fresh nonsense terms (e.g. `badi`, `kelo`) for syllogisms.
5. **set reasoning** — union/intersection/difference/cardinality/complement over
   small finite sets; word-problem framing (clubs, surveys, tags).
6. **graph / reachability** — small directed graphs (roads, dependencies,
   follow-graphs); reachability, shortest path length, in/out-degree. Use
   `graph/node/edge/impl/chain`.
7. **constraint satisfaction / simple planning** — assign items to slots under
   constraints; ordering with negative clues ("A is not first"); use
   `assign/check/true/false/not/and`.

Quality bar:
- **Natural, varied NL.** Rephrase structures, vary names/contexts/units, mix
  question styles (wh-questions, MC, "how many", "which", "true or false").
  Avoid a single repeated sentence template per family.
- **Fresh entities & numbers every time.** Randomize names, values, set members.
- **Genuinely multi-step** where appropriate (the small model must learn to chain).
- **Correct & faithful symbolic CoT**: every symbolic step must actually follow
  from the question; the final answer must match `meta.gold`. No hallucinated
  premises, no skipped justification that changes the answer.
- **Difficulty spread**: include easy, medium, and hard items (hard = more
  entities / more steps / distractors), but keep them solvable and verifiable.

---

## 5. Verification (MANDATORY — every trace must pass)

Use the repo helpers in `eval/symbolic.py` (Z3-backed). `z3-solver` is installed
in the WSL venv `~/ldf-venv`; if you run on Windows, `pip install z3-solver sympy`
in your sandbox first.

- **Logic families**: verify entailment with `entails(facts, (start, target))`
  and build the chain with `gold_forward_chain(facts, start, target)` so every
  edge is a real given premise. You can also use `verify_symbolic_chain(...)`.
  For propositional items, encode to Z3 and check the claimed answer is forced.
- **Arithmetic**: recompute the result independently with Python / `sympy`
  (exact integer/rational arithmetic) and assert it equals `meta.gold` AND the
  value stated in the NL answer.
- **Sets**: recompute union/inter/diff/card with Python `set` ops; assert equality.
- **Ordering/comparison**: reconstruct the total order from the clues (topological
  sort / constraint propagation) and assert the queried position/superlative.
- **Graph/constraint**: verify with a small solver (BFS/DFS for reachability,
  brute-force/backtracking for CSP) that the answer is correct and unique.

A trace is kept ONLY if its independent verification passes. Set
`meta.verified=true` accordingly. **Drop** any trace you cannot verify.

---

## 6. Contamination guard (MANDATORY — no benchmark overlap)

The eval benchmarks are **BBH, MATH (`math_bench`), MMLU-Pro (`mmlu_pro`),
code (`code_creation`), ARC (`arc`)**, plus a held-out `disjunctive` probe.
Training traces must NOT be the same as, or close paraphrases of, benchmark items.

Reuse the guard already in `build_mode1_traces.py`:
- `fingerprint_set()` loads benchmark questions (via `eval.datasets.load_category`,
  `limit=200, seed=999, difficulty="hard"`) and builds normalized `[:160]`
  fingerprints **plus 8-gram shingles**.
- `is_contaminated(question, fps)` returns True on fingerprint or shingle match.

**Filter every generated question through `is_contaminated` and drop matches.**
Because you generate fresh entities/numbers and novel phrasing, overlap should be
~0; report the count filtered. Do NOT copy or lightly edit any benchmark question.
Do NOT read benchmark *answers* to construct traces.

---

## 7. Deliverables (use YOUR slot's filenames from §1b)

Let `<tag>` be your slot tag (`gemini` or `opus`).

1. **`data/teacher_mode1_<tag>.jsonl`** — the verified, contamination-free corpus.
   **Target: 2500 traces** for your batch (scale up if time/quality allows;
   quality over raw count). Cover all families, leaning into your slot emphasis.
   Shuffle before writing.
2. **`data/teacher_mode1_<tag>_report.md`** — a short report:
   - your slot tag + seed, count per family, total kept, total dropped (failed
     verification / contaminated),
   - verification pass rate, contamination-filtered count,
   - symbolic-CoT length stats (mean/median meta-token count) and compression vs
     a typical NL CoT,
   - 5 sample traces (pretty-printed),
   - any families you added and why.
3. A reusable generator script **`build_teacher_mode1_<tag>.py`** that reproduces
   your corpus deterministically (your slot seed), so we can scale/regenerate
   later. It must import the dictionary + verification + contamination helpers
   from the repo rather than duplicating them.

Write files with UTF-8 encoding. Use `ensure_ascii=False` when dumping JSON.
Do NOT create or modify the other slot's files.

---

## 8. Acceptance checklist (self-verify before reporting done)

- [ ] Every line parses as JSON with the exact §3 schema; system message exact.
- [ ] Every assistant CoT uses ONLY the 96 dictionary meta-tokens as operators
      (validate by regex-extracting all `<|s_…|>` and checking membership in
      `metatoken_dict.META`).
- [ ] Every trace passed independent verification (§5); `meta.verified==true`.
- [ ] No question is contaminated (§6); report the filtered count.
- [ ] NL answer ends with `Answer: (X)` / `Answer: <value>` and matches `meta.gold`.
- [ ] Symbolic CoT is compact (~15–70 meta-tokens); no long NL CoT.
- [ ] Diversity: many distinct phrasings/contexts; not one template per family.
- [ ] Correct slot: your seed + your filenames (§1b); other slot's files untouched.
- [ ] `data/teacher_mode1_<tag>.jsonl` + report + reproducible script all written.

When done, print a concise summary (your slot tag, total traces, per-family
counts, pass rate, contamination filtered, mean CoT length) and the paths of the
three deliverables.

---

## 9. Reference files to read first

- `metatoken_dict.py` — the dictionary (authoritative).
- `eval/symbolic.py` — Z3 verification helpers (`entails`, `gold_forward_chain`,
  `verify_symbolic_chain`).
- `build_mode1_traces.py` — existing procedural generator: copy its JSONL schema,
  `fingerprint_set()` / `is_contaminated()` guard, and `SYS` constant; surpass its
  diversity.
- `eval/datasets.py` — `load_category(...)` used by the contamination guard.

Do not modify these reference files. Do not train or evaluate models. Generate
data + report + script only.