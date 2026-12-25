# Stopper Lab: Decoupled Inner Stopper & Continuation Loop Architecture

**Target Backbone:** `Qwen/Qwen3-4B-Instruct-2507` (36 layers, `d_model=2560`, 32Q/8KV heads, 4-bit NF4 on 8 GB RTX 4070 Laptop) + portable to `Qwen/Qwen3.5-4B`  
**Isolation Guarantee:** 100% self-contained inside `stopper_lab/`. Zero edits to `train_halting.py`, `run_local_h1.py`, `reward_symbolic.py`, or any active overnight training/eval script.

---

## 1. Core Thesis: Decoupling the Thinker from the Stopper

Single-model exit-token halting (`lora_logic` deciding `CHECK: TRUE FINAL` vs `CHECK: CONTRA:`) suffers from three structural issues:
1. **Actor–Critic Confirmation Bias:** The generator produced Round 1 precisely because those tokens had high probability under its own weights. Asking those same weights one token later whether Round 1 is wrong fights its own likelihood peak (observed in Stage-H1 GPU smoke: `mean_cal = 1.68–1.74` vs `0.693` uniform).
2. **Single-Token Bottleneck & Length Dilution:** Last-token MLPs (`h_last -> p_stop`) lose localized step errors made 200 tokens earlier, while mean-pooling dilutes 1 broken step by $1/N$ (*Building Production-Ready Probes for Gemini*, Kramár et al., DeepMind 2026).
3. **Format/Length Shortcut Confounding & Answer Anchoring:** Outcome-only linear/MLP probes often latch onto trace length or formatting rather than logical validity (`arXiv:2606.02907`, `arXiv:2610.22046`), and waiting until after `=> ANS:` anchors the KV cache to a wrong commitment.

### Our Architecture: Thinker + Dedicated Inner Stopper + `CONTINUE` Control

Instead of relying on the Thinker to self-halt, we separate roles on **one shared 4-bit Qwen3-4B backbone**:

```text
Outer Frozen Qwen3-4B [disable_adapter()]  ──> 0.0 pp general-domain bleed
  └─ Formal Task ──> Inner Reasoning Loop (t = 1 .. T_max):
       1. Thinker [adapter="logic"] streams steps (GIVEN: / STEP: / CASE: / CHECK:)
       2. Optional Pre-Answer Gate (Step-level Stopper, <1 ms):
            • Fires right when Thinker attempts `=> ANS:` (before anchoring!).
            • If min_s P(step_s valid) < tau_pre -> suppress ANS:, inject
              `CONTRA: recheck step k\nSTEP:` and keep thinking!
       3. Draft-Level Stopper (Candidate A / B1 / B2, separate weights!):
            • Scores full draft_t: s_t = P(sound & complete), plus suspect step k*
            • If s_t >= tau_stop (or gold-free Z3 PASS): STOP & COMMIT draft_t
            • Else: inject CONTINUE / `CONTRA: recheck <hint>\nSTEP:` -> Round t+1
       4. Timeout / Best-of-Rounds Guarantee:
            • Commit argmax_{t in 1..T_max} s_t (or ABSTAIN to frozen base if max s_t < tau_abstain)
            • Structurally eliminates C -> W regressions!
```

---

## 2. Head-to-Head Model Matrix (Baselines vs. Candidate A vs. Candidate B)

All candidates are trained with **pure supervised losses (zero RL instability)** on identical task-disjoint splits of on-policy rollouts extracted from the frozen Thinker (`adapters/native_mg_halt_local_v1/final` or `stage_h0`).

| ID | Model Class | Architecture & Input Features | Params / VRAM | Latency / Check | Key Scientific Question Tested |
|---|---|---|---:|---:|---|
| **B0** | `H1SelfFork` | Thinker's own built-in `q_t = sigmoid(logit[' TRUE'] - logit[' CONTR'])` | `0` | `0 ms` | Baseline: how calibrated is joint self-halting? |
| **D0** | `LengthFormatDummy` | Logistic regression on `[n_tokens, n_steps, round_idx, family_onehot]` | `<100` | `<0.1 ms` | Anti-confounder floor (`arXiv:2606.02907`): how much is pure length/format? |
| **B1 (MLP)** | `LastTokenMLPStopper` | 2-layer GELU MLP on final-token hidden state (`h_last`, layer 36 or gated 4-layer) | `~1.3M` (~5 MB) | `<0.5 ms` | Standard probe baseline (`arXiv:2504.05419`). |
| **A0 (Ablation)** | `MultiMaxProbeStopper` | DeepMind Kramár et al. (2026) MultiMax: $H=16$ parallel heads over all step/window states with **hard `max` pooling** (zero length dilution) | `~1.6M` (~6 MB) | `<0.5 ms` | Does hard-max error detection beat last-token MLP? |
| **Candidate A** | **`StepTransformerMultiMaxStopper`** *(Primary Fast Inner Stopper)* | Learned multi-layer fusion (`L={18,24,30,36}`) + step-type embedding + round-index embedding + **5 logit/trajectory dynamics** (`mean_ent`, `max_ent`, `min_margin`, `cos_drift`, `log_len`) $\to$ **2-layer Transformer Encoder** (`d=256`, 8 heads) across all steps/rounds $\to$ **Per-Step Validity Head** $p_s$ (Z3 step-supervised!) + **MultiMax Falsifier Head** ($\min_s p_s$ + learned MultiMax over step latents) + 3-way `STOP / CONTINUE / ABSTAIN` head. Trained with **35% prefix truncation** so it works both pre-answer and post-draft! | `~3.8M` (~15 MB) | **`<1.0 ms`** | Best ultra-fast inner stopper (`ReProbe`/`HSRM` + `MultiMax` + exact Z3 step localization). |
| **Candidate B1** | **`KVCrossAttnStopper`** *(Speculative-Probing Inspired)* | **2-layer Cross-Attention Critic** (`d=256`, 8 heads) with $K=4$ learned `[CHECK]` queries + step queries that **cross-attend directly over prompt premise segments** (clauses/clues/options) AND draft step/window hidden states! | `~5.2M` (~21 MB) | **`~1.5 ms`** | Does re-attending to prompt premise representations fix "blind-spot" errors that draft-only probes miss? |
| **Candidate B2** | **`LoRAStopperAdapter`** *(Full-Backbone Dedicated Critic)* | Dedicated PEFT LoRA (`r=8`, `ALL_LINEAR`, ~16.5M params) loaded as a **second adapter (`"stopper"`) on the SAME 4-bit frozen Qwen3-4B** + lightweight scalar readout on the final `[VERIFY]` position (never materializes full `[1, L, 151936]` logits!). | `~16.5M` (~66 MB) | **`~35–50 ms`** | **Blind-Spot Ceiling Test:** Does full 36-layer attention re-auditing `(prompt, draft)` beat hidden-state probes by a wide margin? |

---

## 3. Exact Mathematical Formulation of Candidate A (`StepTransformerMultiMaxStopper`)

Given an episode up to round $t$ containing $S$ parsed steps (e.g., `GIVEN`, `STEP`, `SPLIT`, `CASE`, `CHAIN`, `INLINE_CHECK`, `ANS`):

1. **Multi-Layer Gated Fusion:** At the end token of each step $s \in \{1 \dots S\}$, extract hidden states from $M=4$ tapped layers $\{h_s^{(\ell_1)}, \dots, h_s^{(\ell_M)}\} \in \mathbb{R}^{M \times d_{\text{lm}}}$ (`layers = [18, 24, 30, 36]` on Qwen3-4B, dynamically scaled by depth ratio). Combine via softmax-normalized learned layer weights $w \in \Delta^{M-1}$:
   $$\tilde{h}_s = \text{LayerNorm}\!\left(\sum_{m=1}^{M} w_m \, h_s^{(\ell_m)}\right)$$
2. **Trajectory & Logit Dynamics Injection:** Concatenate $u_s = [\text{mean\_ent}_s,\; \text{max\_ent}_s,\; \text{min\_margin}_s,\; \text{cos\_drift}_s,\; \log(1 + \text{tok\_len}_s)] \in \mathbb{R}^5$, where $\text{cos\_drift}_s = 1 - \cos(\tilde{h}_s, \tilde{h}_{s-1})$ detects semantic livelocks/stalling. Project to encoder width $d=256$ and add learned `step_type_emb`, `round_emb`, and sinusoidal step positional encodings:
   $$z_s^{(0)} = W_h \tilde{h}_s + W_u u_s + e_{\text{type}}(s) + e_{\text{round}}(s) + e_{\text{pos}}(s)$$
3. **2-Layer Causal/Bidirectional Step Transformer Encoder:**
   $$Z = \text{TransformerEncoder}_{2\text{-layer}}(Z^{(0)}, \text{pad\_mask}) \in \mathbb{R}^{S \times d}$$
   Because $S \le 48$ even across 4 rounds, attention is $O(48^2)$ (< 0.3 ms on GPU, ~1 ms on CPU).
4. **Dual Falsifier + MultiMax Stopping Readout (The Logic Inductive Bias):**
   - **Per-Step Validity Head:** $p_s = \sigma(v^\top \text{GELU}(W_{\text{step}} z_s))$ supervised by exact Z3/AST per-step validity labels $y^{\text{step}}_s \in \{0, 1\}$.
   - **Explicit Log-Min (Soft-Min) Error Feature:** $m_{\text{err}} = \max_{s} (1 - p_s)$ and $\ell_{\min} = \min_s \text{logit}(p_s)$ — a single fatal error step immediately triggers low confidence regardless of trace length!
   - **MultiMax Head Pooling (`H=16` heads):** $g_h = \max_{s=1..S} (q_h^\top z_s)$ for $h=1 \dots H$ (Kramár et al. 2026), concatenated with last-step state $z_S$ and $[m_{\text{err}}, \ell_{\min}]$ to produce:
     - **Calibrated Stop Probability:** $p_{\text{stop}} = \sigma(\text{Head}_{\text{stop}}([g, z_S, m_{\text{err}}, \ell_{\min}]))$
     - **3-Way Action Logits:** `STOP_COMMIT` / `CONTINUE_THINK` / `ABSTAIN_BASE`
   - **Joint Loss (Pure Supervised, Zero RL):**
     $$\mathcal{L} = \mathcal{L}_{\text{BCE}}(p_{\text{stop}}, y_{\text{valid}}) + 0.75\,\mathcal{L}_{\text{step-BCE}}(\{p_s\}, \{y^{\text{step}}_s\}) + 0.35\,\mathcal{L}_{\text{CE}}(\text{action}, y_{\text{action}})$$
   - **Prefix Truncation Augmentation (35% of batches):** Randomly truncate training traces before `=> ANS:` (keeping target = *"prefix has 0 errors so far"* vs *"prefix already contains a broken step"*) so the exact same model supports **pre-answer mid-thought `CONTINUE` interruption**!

---

## 4. Exact Design of Candidate B1 (`KVCrossAttnStopper`) & B2 (`LoRAStopperAdapter`)

### Candidate B1: `KVCrossAttnStopper` (Prompt-Attending Cross-Attention Critic)
- **Motivation:** Inspired by *Speculative Probing* (EMNLP 2026), bridges hidden-state probes and full-backbone re-prefill.
- **Inputs:**
  - Prompt premise segments $P \in \mathbb{R}^{N_p \times d_{\text{lm}}}$ (mean/end hidden state of every prompt sentence/clue/edge/option — extracted *once* during prompt prefill!).
  - Draft step states $Z_{\text{step}} \in \mathbb{R}^{S \times d}$ + rolling 8-token window states $W \in \mathbb{R}^{N_w \times d_{\text{lm}}}$.
- **Architecture:**
  - Step states $Z_{\text{step}}$ **cross-attend into prompt premise segments $P$** (checking each reasoning step directly against every prompt clue/fact!), followed by $K=4$ learned `[CHECK]` query tokens cross-attending over `[P ; Z_step ; W]` + MultiMax error readout + per-step falsification head!
- **VRAM / Latency:** ~5.2M params (~21 MB), ~1.5 ms per round. Zero re-prefill!

### Candidate B2: `LoRAStopperAdapter` (Dedicated 36-Layer PEFT Critic on Frozen 4B)
- **Architecture:**
  - Loads **one** 4-bit NF4 `Qwen3-4B-Instruct-2507` backbone (~2.65 GiB after `empty_cache()`).
  - Registers adapter `"stopper"`: `LoraConfig(r=8, lora_alpha=16, target_modules=ALL_LINEAR)` (~16.5M params, ~66 MB).
  - Input format: `[SYS_STOPPER, prompt, draft_text, "\nAUDIT:"]`.
  - Forward pass uses `base_causal.model(input_ids=..., use_cache=False).last_hidden_state[:, -1:, :]` and projects **only that 1 final token** through a small `Linear(2560, 1)` (or the 2-token `[' TRUE', ' CONTR']` slice of `lm_head`).
  - **Never materializes `[1, L, 151936]` logits!** Peak training VRAM stays `< 4.6 GiB` allocated (< 5.8 GiB nvidia-smi) on 8 GB RTX 4070 with reentrant gradient checkpointing.
  - At inference alongside `"logic"`: `model.set_adapter("logic")` generates draft $\to$ `model.set_adapter("stopper")` audits draft (~40 ms) $\to$ `model.disable_adapter()` resumes outer NL!

---

## 5. Anti-Confounder Evaluation Protocol & Go / No-Go Criteria

### Splits (Strict Zero-Leakage)
- **Extractor Pool (On-Policy):**
  - **Train:** `200` stratified `rlvr_train` tasks × `K=3` rounds/samples (`~600–900` labeled rounds; balanced mix of hard/extreme/medium, 100% blind + mixed-temp rollouts so realistic Thinker mistakes are abundant!).
  - **Val (In-Distribution):** `100` stratified `rlvr_val` tasks (including the exact 60 hard/extreme seed-999 items from `eval_halting_pair.py`!) × `K=2` (`~200–350` rounds).
  - **OOD Transfer (Zero Z3):** `50` `bbh` hard tasks (seed 999) evaluated zero-shot without retraining.

### Metrics Reported for EVERY Candidate
1. **Overall AUROC & AUPRC** (predicting strict round validity `ans_correct & process_score >= 0.85`).
2. **Calibration: ECE (10-bin) & Brier Score** (critical for thresholding $\tau_{\text{stop}}$!).
3. **Within-Prompt Pairwise Accuracy** (length/difficulty-deconfounded: given a valid and invalid draft for the *same prompt*, how often does the stopper rank valid > invalid?).
4. **Length-Residualized AUROC** (residuals after regressing out token length & step count — catches `arXiv:2606.02907` format shortcuts!).
5. **Step Error Localization Accuracy (`Top-1` / `Top-2`)** on flawed drafts: does $\arg\min_s p_s$ pinpoint the actual Z3 first error step?
6. **Simulated & Live `Loop@4` Metrics (Zero Z3 / Blind):** `pass@1`, `loop@4`, `C -> W` (must be $\approx 0$ with Best-of-Rounds!), `W -> C`, and `mean_T`.

### Crisp Decision Rule
- **Ship Candidate A (`StepTransformerMultiMaxStopper`)** if it beats `H1SelfFork` and `LastTokenMLPStopper` by $\ge +5$ AUROC / lower ECE, achieves $\ge 0.85$ blind AUROC, stays within $3$ AUROC points of `LoRAStopperAdapter`, and achieves positive blind `loop@4 - pass@1` with `C -> W <= 2%` at `<1 ms` overhead.
- **Promote Candidate B1 (`KVCrossAttnStopper`)** if prompt cross-attention lifts `ordering`/`graph` AUROC by $\ge +4$ points over Candidate A (confirming prompt-clue re-reading matters) at `<2 ms` overhead.
- **Escalate to Candidate B2 (`LoRAStopperAdapter`)** if full 36-layer re-auditing beats Candidate A and B1 by $\ge +8$ AUROC (proving Thinker blind-spot errors dominate and require full-depth verification).
