# Gate 2 — SFT on Verified Symbolic Traces

QLoRA SFT of Qwen3-4B-Instruct-2507 (4-bit) on 200 Z3-verified gold forward-chain
traces (3 epochs, loss 0.16 -> ~0.0001, 33M LoRA params). Evaluated on **held-out**
extreme-logic items (seed=123, disjoint from the seed=0 training set).

## Matched held-out comparison (same 60 items, seed=123)

| Model | Accuracy | Z3-valid + faithful chains |
|---|---|---|
| direct (baseline, seed=0) | 8.5% | — |
| natural CoT (baseline, seed=0) | 3.4% | — |
| symbolic CoT, untrained | 73.3% | 15% |
| **symbolic CoT, after SFT** | **100%** | **93.3%** |

SFT gains on identical held-out items: **+26.7 pp accuracy, +78.3 pp validity.**

## What SFT fixed
- Emits **dense forward-chains** (no verbose prose, no truncation).
- **100% accuracy** on novel hard items.
- **93.3%** of chains fully premise-faithful and Z3-valid (up from 15%).
- Untrained failures: ~30 hallucinated premises, 6 disconnected, 10 no-answer.
  After SFT: only **4 hallucinated premises** (6.7%) — the Gate 3 target.

## Verdict
SFT on verified traces teaches faithful, valid symbolic reasoning and solves the
task. **GO to Gate 3** (RFT/STaR with a faithfulness + Z3-validity reward) to close
the residual 6.7% hallucination gap and harden robustness.

Adapter: `adapters/sft_extreme`. Raw results: `results/sft_symbolic_holdout.jsonl`,
`results/untrained_symbolic_seed123.jsonl`.