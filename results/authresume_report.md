# Big real-benchmark CoT eval — base vs diverse_5fam adapter

Qwen3-4B-Instruct-2507, 4-bit, CoT mode, seed=999, max_new_tokens=768, batch 8. Identical items for base and adapter. Paired 95% CI from discordant pairs (McNemar); per-accuracy CIs are Wilson.

## Checkpoint (n=150 wave)

| category | n | base | adapter | Δ pp | 95% CI (paired) | gains/losses |
|---|---|---|---|---|---|---|
| mmlu_pro | 150 | 32.7% | 42.7% | +10.0 | ±9.9 | 37/22 |
| math_bench | 150 | 28.7% | 44.7% | +16.0 | ±7.4 | 30/6 |
| bbh | 150 | 50.7% | 30.7% | -20.0 | ±9.6 | 15/45 |
| arc | 150 | 88.0% | 88.7% | +0.7 | ±6.0 | 11/10 |
| code_creation | 150 | 60.0% | 67.3% | +7.3 | ±9.1 | 30/19 |
| overall | 750 | 52.0% | 54.8% | +2.8 | — | — |

Checkpoint = original wave, n=150/category (code_creation n=150 of 164).
