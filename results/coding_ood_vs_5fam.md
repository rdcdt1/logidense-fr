# Big real-benchmark CoT eval — base vs diverse_5fam adapter

Qwen3-4B-Instruct-2507, 4-bit, CoT mode, seed=999, max_new_tokens=768, batch 8. Identical items for base and adapter. Paired 95% CI from discordant pairs (McNemar); per-accuracy CIs are Wilson.

## Checkpoint (n=150 wave)

| category | n | base | adapter | Δ pp | 95% CI (paired) | gains/losses |
|---|---|---|---|---|---|---|
| mmlu_pro | 150 | 56.7% | 55.3% | -1.3 | ±5.2 | 7/9 |
| math_bench | 150 | 42.7% | 42.0% | -0.7 | ±5.1 | 7/8 |
| bbh | 150 | 80.7% | 80.7% | +0.0 | ±6.4 | 12/12 |
| arc | 150 | 91.3% | 91.3% | +0.0 | ±2.6 | 2/2 |
| code_creation | 150 | 76.7% | 82.7% | +6.0 | ±5.6 | 14/5 |
| overall | 750 | 69.6% | 70.4% | +0.8 | — | — |

Checkpoint = original wave, n=150/category (code_creation n=150 of 164).
