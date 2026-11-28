# Diverse Verified-Trace Mix — Transfer Results

Trained a fresh adapter (adapters/diverse_mix) from base Qwen3-4B on 360 verified
traces: 120 MC-endpoint logic + 120 binary yes/no logic + 120 multi-step arithmetic
(all traces solver/computation-verified). Evaluated on the SAME held-out items
(seed=999) used for the single-format specialist, for a direct comparison.

## Transfer matrix (symbolic mode, seed=999)

| Test | Untrained | Specialist (RFT, MC-only) | Diverse mix |
|---|---|---|---|
| Ultra logic (hard) | 57.5% / 10% valid | **100% / 92.5% valid** | 85% / 17.5% valid |
| Binary logic (hard) | 97.5% | 95% | **100%** |
| GSM8K math | 90% | 85% | **95%** |
| Arithmetic (synthetic) | — | — | **95%** |

## Findings
- **Diversity improves breadth.** Binary logic 95→100%, GSM8K math 85→95% (also
  beats untrained 90%). Arithmetic training transferred to real GSM8K math.
- **But it dilutes hardest-task depth.** Ultra logic fell 100→85% (validity
  92.5→17.5%) because the mix has only 120 MC-logic examples vs the specialist's
  ~317. Fewer examples per family → weaker specialization on the hardest task.
- This is the **specialization–generalization trade-off** made concrete: spreading
  a fixed data budget across families lifts broad transfer but costs peak
  single-task performance.

## Conclusion / next step
The diverse mix is a better GENERAL reasoner (binary logic + math up), but to also
hold the hardest-task performance we must **scale the verified-trace corpus** —
more examples per family, not just more families. Direction: generate a larger
verified corpus (e.g., 500–1000 per family) and retrain; expect ultra logic to
recover while breadth gains persist.

## Raw results
- diverse_ultra.jsonl (ultra logic)
- diverse_format_domain.jsonl (binary logic + GSM8K + arithmetic)
- Adapters: diverse_mix (this), rft_extreme (specialist), sft_extreme.