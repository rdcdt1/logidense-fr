# Big real-benchmark CoT eval — base vs diverse_5fam adapter

Qwen3-4B-Instruct-2507, 4-bit, CoT mode, seed=999, max_new_tokens=768, batch 8. Identical items for base and adapter. Paired 95% CI from discordant pairs (McNemar); per-accuracy CIs are Wilson.

## Checkpoint (n=150 wave)

| category | n | base | adapter | Δ pp | 95% CI (paired) | gains/losses |
|---|---|---|---|---|---|---|
| mmlu_pro | 50 | 44.0% | 42.0% | -2.0 | ±14.1 | 6/7 |
| math_bench | 50 | 52.0% | 38.0% | -14.0 | ±14.7 | 4/11 |
| bbh | 50 | 60.0% | 50.0% | -10.0 | ±16.9 | 7/12 |
| arc | 50 | 82.0% | 84.0% | +2.0 | ±11.7 | 5/4 |
| code_creation | 50 | 60.0% | 54.0% | -6.0 | ±16.1 | 7/10 |
| overall | 250 | 59.6% | 53.6% | -6.0 | — | — |

Checkpoint = original wave, n=150/category (code_creation n=150 of 164).
