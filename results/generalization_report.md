# Generalization / Transfer Report

The RFT adapter (adapters/rft_extreme) was trained ONLY on extreme MC-endpoint
logic. Tested on fresh held-out items (seed=999) across three transfer types,
against the untrained base model on the identical items.

## Transfer matrix (symbolic mode)

| Transfer | Task | Untrained | RFT adapter | Gain |
|---|---|---|---|---|
| **Difficulty** | ultra logic (depth ≤24, many decoys) | 57.5% acc / 10% valid | **100% acc / 92.5% valid** | **+42.5 pp / +82.5 pp** |
| Format | binary yes/no logic (hard=easy) | 97.5% acc | 95% acc | −2.5 pp |
| Domain | GSM8K math | 90% acc | 85% acc | −5 pp |

## Interpretation (honest)
- **Hard structured reasoning is where the training pays off.** On ultra logic the
  base model collapses (57.5% acc, 10% valid chains, 13 no-answer/truncated); the
  adapter reaches 100% / 92.5%. This is the target regime and the gain is large.
- **On easy tasks and other domains the base model is already competent**, so the
  adapter adds nothing (slightly hurts). The binary "hard" tier is actually easy
  (depth 4–8), and GSM8K is grade-school math the base model handles. This is
  **specialization**, not broad transfer — expected, since training used a single
  task format.
- The adapter spontaneously emits structured arithmetic on math (never trained on
  it), but accuracy doesn't exceed the base model — format transfer without a
  capability gain where the base is already strong.

## Conclusion
Symbolic-CoT + Z3-verified training delivers large gains **precisely where
reasoning is hard and the base model fails**. It does not broadly lift easy or
out-of-domain tasks. To generalize broadly (and toward the French I/O product
goal), train on a **diverse mix of hard, verified task types** across domains,
not a single format.

## Raw results
- gen_ultra_rft.jsonl / gen_ultra_untrained.jsonl (difficulty)
- gen_format_domain_rft.jsonl / gen_format_domain_untrained.jsonl (format + domain)