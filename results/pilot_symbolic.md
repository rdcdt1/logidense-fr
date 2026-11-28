# Gate 1 Symbolic-CoT Pilot — Extreme Logic

Task: extreme MC-endpoint logic (deep chains + branching decoys, 6 options),
60 items, Qwen3-4B-Instruct-2507 (4-bit), **untrained**, few-shot dense
forward-chain prompt. Same items/seed as the baselines.

## Accuracy

| Mode | Accuracy |
|---|---|
| direct | 8.5% |
| natural CoT | 3.4% |
| **symbolic CoT** | **68.3%** |

Symbolic CoT beats direct by **+59.8 pp** and natural CoT by **+64.9 pp**.
Chance floor is ~16.7% (6 options).

## Chain validity / faithfulness (Z3)

- Fully premise-faithful + valid chains: **20% (12/60)**
- Hallucinated premise (invented edge): 23
- Disconnected chain: 10
- No answer letter (truncation): 15

## Interpretation

- The dense symbolic format dramatically improves accuracy even **untrained**
  (few-shot example was essential — without it the model defaults to verbose
  prose and truncates).
- The model usually reaches the **correct endpoint** (68.3%) but most chains are
  not yet fully faithful/valid (20%). It hallucinates intermediate edges.
- This is exactly the gap that **Z3 process-supervised training** (Gate 3) and a
  **translation-faithfulness reward** are designed to close: reward only chains
  whose every step is a real premise and Z3-valid.

## Verdict

**GO** for the symbolic-CoT approach. The format + verifier mechanism works and
yields a large accuracy win over both baselines; training should convert the
remaining hallucinated/disconnected chains into faithful, verified reasoning.