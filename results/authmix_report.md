# Big real-benchmark CoT eval — base vs diverse_5fam adapter

Qwen3-4B-Instruct-2507, 4-bit, CoT mode, seed=999, max_new_tokens=768, batch 8. Identical items for base and adapter. Paired 95% CI from discordant pairs (McNemar); per-accuracy CIs are Wilson.

## Checkpoint (n=150 wave)

| category | n | base | adapter | Δ pp | 95% CI (paired) | gains/losses |
|---|---|---|---|---|---|---|
| mmlu_pro | 150 | 32.7% | 44.7% | +12.0 | ±9.8 | 38/20 |
| math_bench | 150 | 28.7% | 40.0% | +11.3 | ±7.0 | 24/7 |
| bbh | 150 | 50.7% | 43.3% | -7.3 | ±10.9 | 30/41 |
| arc | 150 | 88.0% | 81.3% | -6.7 | ±6.8 | 9/19 |
| code_creation | 150 | 60.0% | 70.0% | +10.0 | ±8.8 | 31/16 |
| overall | 750 | 52.0% | 55.9% | +3.9 | — | — |

Checkpoint = original wave, n=150/category (code_creation n=150 of 164).
