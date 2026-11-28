# SmolLM3-3B adaptation findings (2026-11-18/19)

## Base capability (hard n=50, thinking-on, seed 999)
BBH 60%, MMLU-Pro 44%, MATH 52%, code 60%, ARC 82%; overall 59.6%.
Disjunctive OOD: **100% (50/50)** — already perfect, zero headroom.

## Finding 1 — SmolLM3-3B is SFT-fragile
Both SFT approaches regressed general benchmarks:
- Aggressive compact-symbol recipe (smollm3_coding_ood): BBH 60→50, MMLU-Pro 44→?, overall down.
- Gentle NL math teacher (smollm3_teacher, lr 1e-5, 304 verified traces): BBH 60→44,
  MMLU-Pro 44→30, MATH 52→50, code 60→66 (+6, math→code transfer), overall 54.8→48.1.
Conclusion: a strong, heavily post-trained 3B is near a stability edge; SFT on foreign
traces damages native reasoning. The recipe helps weak/robust bases (Qwen3-4B +17.6pp),
not strong fragile ones.

## Finding 2 — meta-token isolation (user hypothesis: new tokens prevent bleed)
Design: 96-token designed dictionary (7 categories), 10k verified multi-family traces
(Z3 + computation), freeze full existing embedding + base, train only new rows + tiny LoRA.
Compression: symbolic traces ~36 tokens vs base NL ~2152 mean = ~59x mean / 12x median.

### LoRA variant (r=8 q/v + 95 new rows, 2.1M trainable)
- **BLEED: BBH 60% → 30%** (−30pp). Sample preds show REAL damage: garbage token emission
  ("ActiveSupport 0 0 0…Rails…"), repetition loops, word substitutions ("stump"/"Step"),
  wrong reasoning — not a parsing artifact.
- **SKILL: 36%** held-out meta-token logic (chance 16.7%); train loss 0.0006 = memorized,
  poor generalization.
- Verdict: isolation did NOT prevent bleed; the attention LoRA disrupted generation broadly.

### Zero-LoRA variant (only 95 new rows, 194,560 trainable, base 100% frozen) — DONE
- **BLEED: BBH 62% (31/50) vs base 60% → NO BLEED.** Native logic fully preserved.
- **SKILL: 0% (0/50)** — frozen base + new embeddings alone cannot learn to use the tokens.
- Train loss stayed high (3.2) vs LoRA variant 0.0006 — no adapter capacity to fit the task.
- **DECISIVE: the LoRA was the entire bleed source.** The user's isolation insight is
  CONFIRMED: new tokens + frozen base do not bleed. Catch-22: skill needs adapter capacity,
  but the attention (q/v) LoRA reintroduces bleed.

### MLP-only LoRA variant (attention frozen, gate/up/down adapt + new rows) — DONE
- **SKILL: 100% (50/50)** held-out meta-token logic — PERFECT generalization (fresh seed),
  not memorization. Train loss 2e-5 (fit well) AND generalizes.
- **BLEED: BBH 42% (21/50)** vs base 60% — partial bleed (−18pp), but much less than q/v (30%).
- Verdict: MLP adaptation learns generalizable symbolic skill while preserving more native
  capability than attention LoRA. The isolation + MLP-only path WORKS for skill.

## Full comparison (BBH base = 60%; skill = held-out meta-token logic, chance 16.7%)
| Variant | BBH (bleed) | Skill | Notes |
|---|---|---|---|
| q/v LoRA + new tokens | 30% (severe) | 36% | memorized, attention disrupted |
| zero LoRA (new tokens only) | 62% (none) | 0% | no capacity to learn token usage |
| MLP-only LoRA + new tokens | 42% (partial) | **100%** | generalizes! best skill/bleed trade |

## Conclusion
The user's isolation hypothesis is VALIDATED in substance:
1. New tokens + frozen base → NO bleed (zero-LoRA BBH 62%). The bleed is from the adapter,
   not the new tokens.
2. Attention (q/v) LoRA → severe bleed + memorized skill.
3. MLP-only LoRA → generalizable 100% symbolic skill + reduced bleed.
The remaining 18pp BBH bleed likely shrinks with a smaller MLP adapter (r=4/r=2) or lower
lr — the skill is robustly learnable (100% at r=8), so capacity can be reduced to cut bleed.
This is a viable path to train strong fragile bases: isolate skill in new tokens + minimal
MLP-only adaptation. Next refinement: sweep MLP LoRA rank/lr to minimize bleed at high skill.

## Recommendation (provisional)
- Proven positive path: recipe on robust Qwen3-4B (+17.6pp, no regression).
- For strong bases: RLVR/GRPO (reward own verified outputs, preserve policy) is the
  principled lever, not SFT.
- The fragility finding itself is a useful scientific result.

## Perf lesson
Making the full 263M embedding trainable + paged_adamw_8bit → 15-32 s/step (24h ETA).
Fix: separate new-rows nn.Parameter via forward hooks + adamw_torch → 2 s/step (~2h).