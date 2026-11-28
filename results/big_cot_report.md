# Big real-benchmark CoT eval — base vs diverse_5fam adapter

Qwen3-4B-Instruct-2507, 4-bit, CoT mode, seed=999, max_new_tokens=768, batch 8. Identical items for base and adapter. Paired 95% CI from discordant pairs (McNemar); per-accuracy CIs are Wilson.

## Checkpoint (n=150 wave)

| category | n | base | adapter | Δ pp | 95% CI (paired) | gains/losses |
|---|---|---|---|---|---|---|
| mmlu_pro | 150 | 32.7% | 56.7% | +24.0 | ±9.0 | 46/10 |
| math_bench | 150 | 28.7% | 42.7% | +14.0 | ±5.9 | 22/1 |
| bbh | 150 | 50.7% | 80.7% | +30.0 | ±9.4 | 55/10 |
| arc | 150 | 88.0% | 91.3% | +3.3 | ±5.4 | 11/6 |
| code_creation | 150 | 60.0% | 76.7% | +16.7 | ±8.3 | 35/10 |
| overall | 750 | 52.0% | 69.6% | +17.6 | — | — |

Checkpoint = original wave, n=150/category (code_creation n=150 of 164).
