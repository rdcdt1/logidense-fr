# LogiDense-FR — final overnight report (2026-11-16)

## Bottom line
**`adapters/diverse_5fam` is the best adapter and the recommended deliverable.** Trained on
2,000 synthetic Z3-verified symbolic reasoning traces (3 epochs, **no benchmark data**), it
generalizes broadly to held-out real benchmarks — logic, math, coding, and knowledge all improve.
This validates the core thesis: *compact verified symbolic reasoning training transfers to real
tasks; it is not train-to-benchmark.*

The authentic-data experiments (below) did **not** beat it — prose-heavy authentic data interfered
with the symbolic reasoning skill. Details and the path forward are at the end.

## 1. Confirmed generalization — base vs diverse_5fam (n=150/benchmark, identical items)
"n=150" = 150 questions per benchmark; "±" is the 95% uncertainty on the change (paired McNemar).

| Benchmark | Base | diverse_5fam | Change | Significant? |
|---|---|---|---|---|
| BBH (logic) | 50.7% | 80.7% | **+30.0 ±9.4 pp** | yes |
| MMLU-Pro (knowledge) | 32.7% | 56.7% | **+24.0 ±9.0 pp** | yes |
| HumanEval (coding) | 60.0% | 76.7% | **+16.7 ±8.3 pp** | yes |
| MATH L4–5 (hard math) | 28.7% | 42.7% | **+14.0 ±5.9 pp** | yes |
| ARC-Challenge (science) | 88.0% | 91.3% | +3.3 ±5.4 pp | no (near ceiling) |
| **Overall (750)** | **52.0%** | **69.6%** | **+17.6 pp** | — |

Held-out symbolic OOD (disjunctive, never trained): base 55% → diverse_5fam **82%**.
Report: `results/big_cot_report.md`.

## 2. Authentic corpus built (your "source real data yourself" request)
~9,339 SFT items, all non-benchmark, assembled into `data/authentic_mix.jsonl`:
- **Math 3,491** — OpenR1-Math olympiads/contests with worked, machine-verified solutions.
  **Contamination guard removed 206 problems overlapping the MATH eval set.**
- **Code 2,319** — Codeforces official editorials, rating 1900–3500.
- **Logic 3,500** — Z3-verified symbolic families (disjunctive kept held-out).
- **Science 29** — authentic English physics (TOFI), answer-verified against official keys.
  (Clean English text-only science *with* solutions is scarce: the big Physics corpus needs
  diagrams, ScienceOlympiad is answer-only, the worked-solution corpus is Indonesian.)

## 3. All adapters compared (n=150/benchmark, same items, CoT)
| Benchmark | base | diverse_5fam | authentic_mix (1 ep) | authentic_resume |
|---|---|---|---|---|
| BBH logic | 50.7 | **80.7** | 43.3 | 30.7 |
| MMLU-Pro | 32.7 | **56.7** | 44.7 | 42.7 |
| HumanEval | 60.0 | **76.7** | 70.0 | 67.3 |
| MATH | 28.7 | 42.7 | 40.0 | **44.7** |
| ARC | 88.0 | **91.3** | 81.3 | 88.7 |
| **Overall** | 52.0 | **69.6** | 55.9 | 54.8 |
| Disjunctive OOD | 55 | **82** | 57 | 60 |

- `authentic_mix` = fresh 1 epoch on the 9,339 mix (lr 2e-4). Helped math/coding/knowledge vs base
  but **underfit symbolic logic** (BBH below base).
- `authentic_resume` = resume diverse_5fam + 1 epoch on the mix (lr 1e-4, logic replay). Got MATH
  slightly higher but **catastrophically forgot logic** (BBH 30.7%).
- **diverse_5fam beats both authentic variants on overall and on logic/coding/knowledge.**

## 4. Why authentic data underperformed (diagnosis)
The win comes from a *compact symbolic forward-chaining* style. The authentic items are long prose
(olympiad solutions, editorials). Mixing/continuing on that prose shifts the model away from the
effective compact style:
- 1 epoch on a prose-diluted mix doesn't imprint the symbolic format strongly enough.
- Resuming a logic-strong adapter on prose still causes catastrophic forgetting of logic.
So authentic *content* is valuable, but its *prose format* conflicts with the symbolic skill.

## 5. Recommendation / next steps
1. **Ship `diverse_5fam`** as the current best (strong, broad, no benchmark contamination).
2. To make authentic data help, align its format with the symbolic skill, e.g.:
   - distill authentic math/code into compact verified traces (keep the reasoning, compress the form);
   - or a much higher logic-replay ratio / lower LR / shorter prose exposure;
   - or separate per-domain adapters merged at inference.
3. Scale the *symbolic* verified corpus further (it's the thing that transfers), and add authentic
   items only in a compatible format.
4. miniF2F (math proofs) remains blocked: needs HF auth + a Lean checker.

## Artifacts
- Adapters: `diverse_5fam` (best), `authentic_mix`, `authentic_resume`.
- Data: `authentic_mix.jsonl` (+ per-source files), manifest.
- Reports: `big_cot_report.md`, `authmix_report.md`, `authresume_report.md`.
- Logs: `overnight_train_log.txt`, `resume_log.txt`.
- Note: a leftover pre-compaction orchestrator (`overnight_plan.py`) kept respawning and trying to
  launch competing n=450 evals; it was killed and disabled (`overnight_plan.py.disabled`).
