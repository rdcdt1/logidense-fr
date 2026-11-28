# LogiDense-FR — Final Report (Gates 0–3)

Goal: train Qwen3-4B to reason in a dense symbolic internal CoT, verified by Z3,
beating natural-language CoT on structured reasoning. Base: Qwen3-4B-Instruct-2507
(4-bit QLoRA), RTX 4070 Laptop 8 GB. Task family: extreme MC-endpoint logic
(deep chains + branching decoys, 6 options, ~17% chance floor).

## Progression (identical held-out items, seed=123)

| Stage | Accuracy | Z3-valid + faithful chains |
|---|---|---|
| direct baseline | 8.5% | — |
| natural CoT baseline | 3.4% | — |
| symbolic CoT, untrained (few-shot) | 73.3% | 15% |
| + Gate 2 SFT (200 verified gold traces) | 100% | 93.3% |
| + Gate 3 RFT (117 self-verified traces) | **100%** | **96.7%** |

## Gates
- **Gate 0 (baselines):** natural CoT collapses on structured tasks — logic 3.4%,
  HumanEval creation 20%, debugging 3% (vs 83%/77% direct). NIAH ~1.8k tokens is a
  ceiling (100%). Established the low-baseline extreme-logic benchmark.
- **Gate 1 (pilot):** few-shot dense forward-chaining prompt → 68.3% (seed=0) vs
  3.4% CoT, but only 20% valid chains. GO. Key: without the few-shot example the
  model writes verbose prose and truncates.
- **Gate 2 (SFT):** QLoRA on 200 BFS gold forward-chains (faithful by construction,
  Z3-verified). Held-out: 100% accuracy, 93.3% validity. Adapter: adapters/sft_extreme.
- **Gate 3 (RFT/STaR):** sampled 120 chains from SFT model, kept 117 (97.5%) that are
  premise-faithful + Z3-valid + correct; continued fine-tuning. Held-out: 100%
  accuracy, 96.7% validity (2 hallucinated premises remain). Adapter: adapters/rft_extreme.

## Method notes
- Verifier checks BOTH validity (Z3 entailment) and faithfulness (every chain step
  is a real given premise) — closing the report's NL->symbolic fidelity gap.
- Parser accepts '→' and '->'. Eval backend supports --adapter for LoRA checkpoints.
- Evaluate on held-out seeds (train seed=0, RFT seed=456, eval seed=123) to avoid leakage.
- Incremental result flush + --resume survived a transient cuBLAS error.

## Conclusion
The symbolic-CoT + Z3-verification training loop is validated: a 4B model, trained
on verified symbolic traces, does faithful structured reasoning at 100% accuracy /
96.7% validity on hard items where natural CoT scores 3.4%.

## Next directions
- Close the residual 3.3% hallucination (another RFT round, or GRPO with a
  faithfulness + validity reward).
- Generalize beyond this task family: harder/other reasoning domains, and the
  French I/O product goal (original LogiDense-FR scope).
- Scale the verified-trace corpus and test transfer to held-out task types.