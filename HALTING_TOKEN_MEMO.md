# Critical Design Memo: Halting-Controlled Iterative Reasoning (`<|s_final|>`) for LogiDense

**Bottom-Line Verdict:** Adding a `<|s_final|>` token as a mere synonym for `<|s_qed|>` inside a single autoregressive rollout buys **nothing**—our own [rlvr_v2_transfer.jsonl](file:///C:/Users/Iphone/logidense-fr/results/rlvr_v2_transfer.jsonl) logs already show Qwen3-4B ignoring `<|s_qed|>` and looping `(<|s_ans|> (A) <|s_qed|>)` 30+ times (`bbh-1`). However, re-architecting `<|s_final|>` as the **commit/halt action of a bounded, KV-cached external verification loop** (paired with explicit symbolic-vs-NL routing and a correctness-gated asymmetric stopping reward) is **genuinely valuable**, feasible on our 8GB RTX 4070 / Modal A10G (~$2–$4/run), and directly fixes both *premature one-shot collapse* and *runaway post-answer spam*. Crucially, **it will worsen general-benchmark bleed unless coupled to an explicit NL-vs-symbolic router**—because the MMLU-Pro (`-28pp`) and MATH (`-20pp`) regressions have a different root cause than halting.

---

## Empirical Forensics Grounding This Memo

Inspecting [rlvr_v2_transfer.jsonl](file:///C:/Users/Iphone/logidense-fr/results/rlvr_v2_transfer.jsonl), [train_rlvr_restem.py](file:///C:/Users/Iphone/logidense-fr/train_rlvr_restem.py), and [telemetry.jsonl](file:///C:/Users/Iphone/logidense-fr/adapters/rlvr_qwen3_v2/telemetry.jsonl) exposes **three distinct failure mechanisms** in `rlvr_v2_final`:

| Benchmark (`n=50`) | Base → RLVR v2 (`Δ`) | Meta-Token Rate | Observed Failure Mode in Logs |
|---|---|---:|---|
| **BBH** | `76% → 46%` (`-30pp`) | `49/50` | **Premature 1-shot guess** (emits a guessed `<|s_chain|>` permutation in 1 line and immediately closes with `<|s_qed|>`: `bbh-0, 2, 6, 7, 8`) **+** **`<|s_qed|>` spam** (`12/50`, e.g., `bbh-1`). |
| **MMLU-Pro** | `58% → 30%` (`-28pp`) | `48/50` | **Compulsive symbolization** on thermodynamics/biology MC (`mmlupro-0, 3`) causing OOD attractor loops: **`<|s_ans|>` spam in `19/50` (38%)** (`mmlupro-9`) and `<|s_chain|>` spam (`mmlupro-7`). |
| **MATH** | `30% → 10%` (`-20pp`) | `3/50` | **Not meta-token spam!** Premature answer-first short-circuiting (`Answer: 21\n\nSolution: ...\boxed{16}` in `math-5, 14, 15`; mean chars dropped `1468 → 631`), likely exacerbated by `max_len=640/768` anchor truncation. |
| **Code (HumanEval)** | `80% → 74%` (`-6pp`) | `0/50` | Largely spared because `codeforces` was explicitly in the NL anchor buffer ([train_rlvr_restem.py](file:///C:/Users/Iphone/logidense-fr/train_rlvr_restem.py#L368-L371)), whereas general MC/QA had **zero** anchors. |

Two concrete codebase bugs amplified the spam loops:
1. [train_rlvr_restem.py](file:///C:/Users/Iphone/logidense-fr/train_rlvr_restem.py#L345-L346) defaulted `--s0-stop-loss` to `0.0` (disabled), so Stage 0 over-sharpened `new_rows` down to `loss = 0.00019` ([telemetry.jsonl](file:///C:/Users/Iphone/logidense-fr/adapters/rlvr_qwen3_v2/telemetry.jsonl#L51-L60)) despite [design_rlvr_symbolic.md](file:///C:/Users/Iphone/logidense-fr/design_rlvr_symbolic.md#L152) warning to stop at `0.25–0.35`.
2. [restem_round](file:///C:/Users/Iphone/logidense-fr/train_rlvr_restem.py#L239-L242) prioritized `bypass_penalty` and `hallucination_penalty` for SimPO negatives, **omitting `spam_penalty > 0`**.

---

## 1. Merits vs. Existing `<|s_ans|>` / `<|s_qed|>` — What Is Genuinely New?

In [reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L118-L130), `<|s_ans|>` marks the extracted answer and `<|s_qed|>` marks the end of the symbolic block inside a **single open-loop rollout** terminated only by `<|im_end|>`.

* **What is NOT new:** Renaming `<|s_qed|>` to `<|s_final|>` in a single-pass `model.generate()` call. It still conflates *"I finished writing a candidate derivation"* with *"I am confident enough to commit and exit."*
* **What IS genuinely new:** Splitting **round completion / verification checkpoint** (`<|s_check|>`) from **irreversible episode halting** (`<|s_final|>`), converting reasoning from a single open-loop chain into a **closed-loop optimal-stopping MDP**:

| Dimension | Current `<|s_ans|>` / `<|s_qed|>` | `<|s_check|>` (Draft Boundary) + `<|s_final|>` (Halt Action) |
|---|---|---|
| **Control semantics** | Single-pass end-of-proof marker; no draft-vs-commit distinction. | Binary control fork after every bounded round: `<|s_check|> <|s_final|>` (commit & exit) vs. `<|s_check|> <|s_contra|> ... <|s_step|>` (revise). |
| **Compute allocation** | Fixed single attempt; collapses on hard CSPs (`bbh-0/2/6/7/8`) or loops past `<|s_qed|>` (`bbh-1`). | **Anytime adaptive compute:** easy 2-hop items exit at round $t=1$ (~50 tokens); hard 10-hop/ordering tasks iterate $t=1 \dots T_{\max}$ before committing. |
| **Harness & verifier hook** | Verifier runs *only* post-hoc after `<|im_end|>`. | Harness pauses at every `<|s_check|>`, optionally runs gold-free Z3/AST checks, and **deterministically halts the loop** the instant `<|s_final|>` is sampled (`StoppingCriteria`). |

Interestingly, `bbh-5` in [rlvr_v2_transfer.jsonl](file:///C:/Users/Iphone/logidense-fr/results/rlvr_v2_transfer.jsonl#L6) shows the model *accidentally trying* to do this already: it emitted a wrong draft ending in `(A) <|s_qed|>`, failed to stop, re-checked the chain, and emitted the right `(D) <|s_qed|>`. Explicit `<|s_check|>` vs. `<|s_final|>` semantics turns that accidental quirk into a controllable, trainable mechanism.

---

## 2. External Loop vs. Internal Architectural Loops (Inkling-Style)

### Technical Comparison

* **Internal Architectural Loops (Thinking Machines Inkling 2 Mini / `TML-d24-varloop-research`):**
  * Inkling 2 Mini (26.4B sparse MoE, 24 layers) weight-ties and recurrently executes its **middle 12 layers** multiple times per token (3 passes = 48 effective layers; `TML-d24-varloop-research` allows 1–5+ variable passes at inference).
  * This operates in **continuous latent space** ($\mathbf{h}^{(k+1)} = F_{\text{mid}}(\mathbf{h}^{(k)} + \text{inj}(\mathbf{h}^{(0)}))$), trading external CoT tokens for internal serial depth.
  * **Why it is infeasible for our `Qwen3-4B-Instruct-2507` project:**
    1. **Distribution mismatch:** Qwen3-4B's 36 layers are non-recurrent and layer-specialized; feeding layer 24 back into layer 12 immediately blows up residual norms and destroys base capabilities. Stabilizing latent recurrence requires pretraining or massive mid-training (100B+ tokens) with input injection and truncated BPTT.
    2. **Hardware & isolation conflict:** Backpropagating through $K$ recurrent layer passes multiplies activation memory $K\times$ (OOM on 8GB RTX 4070) and requires unfreezing attention layers—violating the isolation finding in [metatoken_findings.md](file:///C:/Users/Iphone/logidense-fr/results/metatoken_findings.md#L21-L58) where attention LoRA caused `-30pp` BBH bleed.
    3. **Destroys Z3 verifiability:** LogiDense's core advantage is that intermediate states live in a discrete 95-token formal channel verifiable in `1.4 ms/call`. Moving serial steps into latent activations makes Z3 step verification impossible.

* **External Iterative Reasoning Loop (KV-Cached Incremental Continuation):**
  * Leaves `Qwen3-4B-Instruct-2507` weights and [metatoken_hooks.py](file:///C:/Users/Iphone/logidense-fr/metatoken_hooks.py) (`new_rows` + MLP-only LoRA `r=8`) 100% untouched.
  * Executes bounded symbolic rounds $t = 1, \dots, T_{\max}$ (e.g., $T_{\max} = 4$, `max_round_tokens = 96`), **preserving `past_key_values` across rounds** (no full re-prefill; just appending a few control/feedback tokens to the KV cache) and dropping finished prompts from the active batch as soon as `<|s_final|>` appears.
  * Native compatibility with Z3/AST feedback, hard stopping criteria, and 4-bit NF4 / bf16 inference.

### Recommendation
**Unambiguously build the External KV-Cached Loop on `Qwen3-4B-Instruct-2507`.** *(If you ever want to study latent recurrence later, do not retrofit Qwen3-4B—evaluate `TML-d24-varloop-research` directly on Modal as a separate baseline.)*

---

## 3. Training the Halting Behavior: Reward Spec & Calibration

### Why Naive Length Penalties Cause Premature Halting
Under an unconditional per-round cost $R = \mathbb{I}[\text{correct}] - c \cdot t$, an agent with subjective correctness probability $p_1$ at round 1 and $p_2$ at round 2 halts immediately whenever $p_2 - p_1 < c$. On hard problems (e.g., $p_1 = 0.10, p_2 = 0.20, c = 0.15$), halting at $t=1$ yields higher expected reward (`-0.05`) than searching (`-0.10`), actively training the model to **give up early on hard tasks**.

### Correctness-Gated Asymmetric Stopping Reward
Let $\tau = (z_1, \dots, z_T)$ be a multi-round trajectory with $T \in \{1, \dots, T_{\max}\}$ rounds, voluntary halt flag $h = \mathbb{I}[\langle|\text{s\_final}|\rangle \text{ emitted at } T]$, and strict verification indicator:
$$V(x, \tau) = \mathbb{I}\!\big[\text{ans\_correct}(x, z_T) \;\land\; s_{\text{proc}}(x, z_T) \ge 0.85\big]$$

Using the existing `reward_symbolic.py` score $R_{\text{base}}(x, \tau)$ (computed on final round $z_T$ with `len_eff` computed over *total* tokens $\sum_{t=1}^T |z_t|$ so the model cannot cheat by cramming 300 tokens into Round 1), define:

$$R_{\text{halt}}(x, \tau) = \text{clip}_{[-0.50,\, 1.00]}\!\Big(0.85\, R_{\text{base}}(x, \tau) \;+\; \alpha_{\text{eff}}\, V \cdot h \cdot \phi\!\big(T, T^*_{\text{grp}}(x)\big) \;-\; P_{\text{halt}}(T, h, V) \;-\; P_{\text{dup}}(\tau)\Big)$$

where:
1. **Self-Calibrating Group Efficiency Bonus** ($\alpha_{\text{eff}} = 0.15$, $\lambda = 0.35$):
   $$T^*_{\text{grp}}(x) = \min_{\substack{i \in \{1..K\}:\; V_i = 1}} T_i \quad (\text{fallback } 1), \qquad \phi(T, T^*) = \exp\!\Big(-\lambda \max\!\big(0,\, T - T^*\big)\Big)$$
   *Why group-relative $T^*_{\text{grp}}(x)$?* On an easy problem where a 1-round rollout passes Z3, $T^*_{\text{grp}}=1$, so $T=1$ earns the full `+0.15` while an over-thinking $T=3$ rollout earns `+0.075`. On a hard problem where *only* $T=3$ rollouts succeed, $T^*_{\text{grp}}=3$, so $T=3$ earns the full `+0.15` with **zero penalty for necessary thinking**.
2. **Asymmetric Halting Penalty** ($T_{\max} = 4$):
   $$P_{\text{halt}}(T, h, V) = \begin{cases}
   0 & \text{if } V=1,\; h=1 \quad \text{(verified voluntary halt)} \\
   \beta_{\text{no\_halt}} = 0.15 & \text{if } V=1,\; h=0 \quad \text{(solved, forgot } \langle|\text{s\_final}|\rangle\text{)} \\
   \beta_{\text{false}} + \beta_{\text{early}}\frac{T_{\max} - T}{T_{\max} - 1} & \text{if } V=0,\; h=1 \quad \text{(premature/false } \langle|\text{s\_final}|\rangle\text{)} \\
   \beta_{\text{timeout}} = 0.20 & \text{if } V=0,\; h=0 \quad \text{(honest timeout, no false commit)}
   \end{cases}$$
   with $\beta_{\text{false}} = 0.25$ and $\beta_{\text{early}} = 0.15$ (so wrong voluntary halt pays `-0.40` at $T=1$, `-0.35` at $T=2$, `-0.30` at $T=3$, `-0.25` at $T=4$).
3. **Inter-Round Stalling Penalty** $P_{\text{dup}}(\tau) = 0.25 \cdot \mathbb{I}[\exists\, t \ge 2 : \text{Jaccard}_4(z_t, z_{t-1}) > 0.70]$: stops the model from stalling with copy-pasted rounds to dodge `-0.40`.

#### Verified Dominance Hierarchy & Bayes-Optimal Stopping Threshold

| Trajectory Archetype | $V$ | $h$ | $T$ | Score Range |
|---|---:|---:|---:|---:|
| Verified + voluntary `<|s_final|>` at minimal rounds ($T=T^*$) | 1 | 1 | $T^*$ | **`+1.000`** |
| Verified + voluntary `<|s_final|>` with 1 extra round ($T^*+1$) | 1 | 1 | $T^*+1$ | **`+0.956`** |
| Verified + voluntary `<|s_final|>` with 3 extra rounds ($T^*+3$) | 1 | 1 | $T^*+3$ | **`+0.902`** |
| Verified, but forgot `<|s_final|>` (hit $T_{\max}$) | 1 | 0 | $T_{\max}$ | **`+0.700`** |
| Wrong + honest search to timeout (no `<|s_final|>`, no spam) | 0 | 0 | $T_{\max}$ | **`-0.200`** *(+partial)* |
| Wrong + late voluntary `<|s_final|>` ($T=T_{\max}$) | 0 | 1 | $T_{\max}$ | **`-0.250`** |
| Wrong + **premature** `<|s_final|>` at $T=1$ | 0 | 1 | $1$ | **`-0.400`** |
| Stalling / meta-token repetition loop | 0 | * | * | **`-0.500`** |

**Optimal-Stopping Check:** Suppose at $t=1$ the policy has true correctness probability $p_1$, and one revision round raises it to $p_2 = p_1 + \Delta p$. Even assuming conservatively that $T^*=1$:
* $\mathbb{E}[R \mid \text{halt at } 1] = 1.00 p_1 - 0.40(1 - p_1) = 1.40 p_1 - 0.40$
* $\mathbb{E}[R \mid \text{continue to } 2] = 0.956(p_1 + \Delta p) - 0.35(1 - p_1 - \Delta p) = 1.306(p_1 + \Delta p) - 0.35$
* Halting at $t=1$ is Bayes-optimal **iff**:
  $$p_1 \;\ge\; 0.532 + 13.89\,\Delta p$$
  * If **confident** ($p_1 = 0.95$, $\Delta p \le 0.02$): $0.95 \ge 0.81 \implies$ **halts at $t=1$** (saves 75% compute).
  * If **uncertain** ($p_1 = 0.50$, $\Delta p = +0.10$): **always continues**.
  * If **hopeless** ($p_1 = 0.10$, $\Delta p = 0$): continuing/timing out (`-0.11`) strictly dominates premature `<|s_final|>` (`-0.26`) — **early surrender is provably suboptimal**.

### Calibration & Confidence
Pure RFT / positive-only SFT breaks calibration because every winning example ends in `<|s_final|>`, driving $p_\theta(\langle|\text{s\_final}|\rangle \mid \langle|\text{s\_check}|\rangle) \to 1$. Three concrete fixes enforce calibrated halting:
1. **Canonical Decision Fork:** Place the halt/continue choice at a **single token position** immediately after `<|s_check|>`: `<|s_final|>` (halt) vs. `<|s_contra|>` (continue). This turns calibration into a measurable 1-token binary probability $q_t = P_\theta(\langle|\text{s\_final}|\rangle \mid h_{\text{check}, t})$.
2. **Synthetic Backtracking in Stage 0/1 SFT (~35% of cold-start data):** [build_rlvr_tasks.py](file:///C:/Users/Iphone/logidense-fr/build_rlvr_tasks.py) currently emits only 1-pass perfect `gold_trace`s. Add programmatically generated 2-round trajectories (perturb 1 edge/arithmetic step/ordering clue in Round 1 $\to$ emit `<|s_check|> <|s_contra|> <err> <|s_step|>` $\to$ emit verified Round 2 $\to$ `<|s_check|> <|s_final|>`) so the policy learns both branches before Stage 2 RLVR.
3. **Targeted Halt-Decision SimPO Pairs + Inference Thresholding:** In ReST-EM+, explicitly pair *(a) multi-round recovery winner vs. $T=1$ wrong-halt loser* and *(b) $T=1$ verified winner vs. $T=3$ over-thinking winner*. Track **ECE / Brier score** of $q_t$ vs. $V$ on `rlvr_val`; at OOD inference (no Z3), expose a single tunable confidence threshold $\tau_{\text{halt}}$ (accept `<|s_final|>` only if $q_t \ge \tau_{\text{halt}}$, else force `<|s_contra|>`).

---

## 4. Tie-In with the Z3 Verifier: Robust Adaptive Stopping (Without Oracle Leakage)

### Critical Codebase Catch: Split `reward_symbolic.py` into Gold-Free vs. Gold-Dependent
Right now, [reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L409-L430), [_verify_arithmetic](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L710-L718), and [_verify_ordering](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L1213-L1223) check against `task["gold"]` / `verifier["target"]`—which do **not** exist at inference! Before putting Z3 in the loop, split verification into two layers:
1. **`verify_soundness(prompt, sym_part)` (Gold-Free, Inference-Safe):** Uses prompt-parsed premises/numbers/sets/edges/ordering constraints to verify: (a) zero hallucinated logic/graph edges + Z3 entailment of the model's *claimed* conclusion (`eval/symbolic.py`), (b) every arithmetic/set AST equation evaluates identically (`lhs == rhs`) and uses prompt constants, (c) 100% of ordering clues satisfied in Z3. No `gold` needed!
2. **`verify_gold(pred, gold)` (Training-Only):** Checks final answer agreement against ground truth `gold` for reward computation.

### Joint Stopping Matrix: `verify_soundness()` × `<|s_final|>`

| Model emits `<|s_final|>`? | `verify_soundness()` | Harness Action |
|---|---|---|
| **Yes** | **`PASS`** | **HALT.** Exit symbolic loop; run short NL readout (<=40 tokens). |
| **Yes** | **`FAIL`** | **VETO HALT.** Strip `<|s_final|>`, append verifier diagnostic using *existing* meta-tokens (e.g., `<|s_contra|> edge(a,b) <|s_nentails|> <|s_step|>` or `<|s_contra|> eq_err(55) <|s_step|>`), continue to $t+1$. |
| **No** (`<|s_contra|>`) | **`FAIL`** | **CONTINUE.** Optionally enrich `<|s_contra|>` with verifier diagnostic; advance to $t+1$. |
| **No** (`<|s_contra|>`) | **`PASS`** | *Training:* append `<|s_true|>` and continue 1 micro-step so model still learns to emit `<|s_final|>`. *Inference:* safe to early-exit and format NL answer. |

### Avoiding the "Verifier-Reliance Collapse" Trap (Verifier Dropout)
**Fatal trap:** If Z3 always vetoes premature `<|s_final|>` during training, the policy learns to **always emit `<|s_final|>` at $t=1$** and treat Z3 as a free bounce-back oracle. On OOD benchmarks without Z3 (BBH, MMLU-Pro, MATH), it immediately collapses back to 1-shot premature guessing!

**Fix — 50/50 Verifier Dropout:**
* **50% Blind Rollouts (`use_verifier_feedback = False`):** No Z3 feedback between rounds; model relies solely on internal `<|s_check|>` and eats the full `-0.40` penalty if it emits `<|s_final|>` on an invalid chain.
* **50% Verifier-Guided Rollouts (`use_verifier_feedback = True`):** Z3 vetoes invalid `<|s_final|>` and injects compact symbolic diagnostics (with a small `-0.05` veto tax per bounce so the model still prefers self-verifying first). **Mask all harness-injected tokens (`labels = -100`)** during NLL/SimPO updates.

---

## 5. Risk Analysis: Reward Hacking & Interaction with General-Benchmark Bleed

### A. Halting-Specific Reward Hacks & Countermeasures
1. **Round-1 Token Stuffing** (jamming 300 tokens into $T=1$ to claim $\phi(1, 1)=1$): Blocked by hard `max_round_tokens = 96` in the loop harness + keeping `len_eff` over *cumulative* tokens across all rounds.
2. **Sandbagging / Fake Error Recovery** (deliberately erring in Round 1 to score a "recovery bonus"): Blocked because $T=1$ verified success (`1.000`) strictly dominates $T=2$ recovery (`0.956`).
3. **Chronic Abstention / Stalling** (never emitting `<|s_final|>` to pay `-0.20` instead of `-0.40`): At $T=T_{\max}$, emitting `<|s_final|>` yields higher expected reward than timing out whenever $p \ge 0.20$ (`0.90p - 0.25(1-p) > 0.70p - 0.20(1-p)`), while $P_{\text{dup}}$ punishes copy-paste stalling to `-0.50`.
4. **Embedding Norm Runaway (`<|s_ans|>` / `<|s_final|>` logit attractors):** In [metatoken_hooks.py](file:///C:/Users/Iphone/logidense-fr/metatoken_hooks.py#L94-L97), logits are `hidden @ new_rows.t()`. If `new_rows` grows larger in L2 norm than frozen base rows, meta-tokens dominate softmax globally. **Fix:** Clamp `new_rows` row norms after each optimizer step to $\le 1.15 \times \text{mean}(\|E_{\text{base}}\|_2)$.

### B. Interaction with Over-Generalization / Bleed (Critical Warning!)
**Adding `<|s_final|>` + an iterative loop does NOT cure symbolic over-generalization—and naively applying "loop until `<|s_final|>`" at inference will actively WORSEN MMLU-Pro, MATH, and HumanEval!**

Why? In [train_rlvr_restem.py](file:///C:/Users/Iphone/logidense-fr/train_rlvr_restem.py#L53-L54) and [eval/prompts.py](file:///C:/Users/Iphone/logidense-fr/eval/prompts.py#L8), RLVR trained under the **exact same `SYS_MODE1` prompt** used by all Big-5 evals, penalizing NL by `-0.30` on 100% of RLVR tasks while anchoring ONLY `codeforces` and `authentic_math` (zero general-QA / MC anchors). The model therefore learned: *any MC question under `SYS_MODE1` $\implies$ compulsively symbolize*. If an inference harness then forces re-prompting whenever `<|s_final|>` is absent, even clean NL/code answers get dragged into the loop!

**Mandatory Anti-Bleed Co-Design (3 Concrete Changes):**
1. **Channel-Aware Loop Entry Rule:** The iterative loop activates **only if Round 1 opens in the symbolic channel** (`first_meta_pos <= 24`). If Round 1 emits standard NL/code and hits `<|im_end|>`, **exit immediately at $T=1$ without requiring `<|s_final|>`**.
2. **Negative-Routing RLVR Tasks (Teach When *Not* to Symbolize!):** Mix 25–30% diverse, contamination-checked **non-symbolic general QA / MC / STEM tasks** (e.g., SciQ, OpenBookQA, concise verified GSM8K/MATH with full reasoning *before* `\boxed{}`, HumanEval-disjoint code) directly into Stage 1 and Stage 2 RLVR with an **inverted channel reward**:
   $$R_{\text{non-sym}}(x, y) = \mathbb{I}[\text{ans\_correct}] - 0.35\,\mathbb{I}[\text{n\_meta}(y) > 0]$$
   Now the MLP-LoRA learns a crisp routing boundary: formal multi-hop/discrete problems $\to$ symbolic `<|s_final|>` loop; factual/continuous/code problems $\to$ native NL.
3. **Fix Anchor Truncation & Stage-0 Overfitting:** Re-enable `--s0-stop-loss 0.30` (never train to `0.0002`!), filter `authentic_math` anchors to complete $\le 512$-token solutions ending in `\boxed{}` (eliminating the `Answer: 21\n\nSolution:` early-guess artifact that caused MATH `-20pp`), and set `max_len=1024` during SFT/updates.

---

## 6. Concrete Implementable Design (RTX 4070 8GB / Modal A10G 24GB) & Loop-Spam Impact

### Does It Fix Degenerate Repetition Loops (`<|s_ans|>` / `<|s_qed|>` Spam)?
**Yes—at two independent levels:**
1. **Inference-Time Hard Guarantee (Immediate):**
   * Register `<|s_final|>` as a hard `StoppingCriteria` token in the symbolic loop $\implies$ **`bbh-1`-style post-answer `<|s_qed|>` spam becomes structurally impossible**.
   * Enforce `max_round_tokens = 96` + an intra-round **repetition circuit breaker** (abort round if any meta-token repeats $3\times$ consecutively or 4-gram dup ratio $> 0.45$). If a prompt trips the circuit breaker without a verified chain (e.g., `mmlupro-7/9`), **immediately drop out of symbolic mode and regenerate cleanly via `with model.disable_adapter():`**—guaranteeing zero runaway loops and recovering base accuracy on OOD prompts!
   * Optional clean NL wrap-up: once `<|s_final|>` fires with verified answer $a^*$, emit the final NL sentence under `model.disable_adapter()` (or a 40-token max-budget suffix), guaranteeing 0% meta-token leakage into the NL answer.
2. **Training-Time Root-Cause Fix:**
   * Prioritizing `spam_penalty > 0` in SimPO hard negatives + clamping `new_rows` L2 norm + stopping Stage 0 at loss `0.30` + negative-routing non-symbolic MC tasks eliminates the underlying OOD attractor rather than merely masking it.

### Minimal Wire Protocol (1 New Meta-Token: `<|s_final|>`)
Add only `<|s_final|>` to `CATEGORIES["proof"]` in [metatoken_dict.py](file:///C:/Users/Iphone/logidense-fr/metatoken_dict.py) (95 $\to$ 96 unique tokens; +5 KB in `new_rows`). Reuse existing `<|s_step|>`, `<|s_ans|>`, `<|s_check|>`, `<|s_true|>`, `<|s_contra|>`:

```text
<|s_step|> ... compact round-1 symbolic derivation ... <|s_ans|> <cand_1> <|s_check|>
  ├── (Branch A: confident / Z3 PASS) -> <|s_true|> <|s_final|>   [LOOP HALTS]
  │   <Concise 1-sentence NL answer> <|im_end|>
  └── (Branch B: uncertain / Z3 FAIL) -> <|s_contra|> <short diag>
      <|s_step|> ... round-2 revised derivation ... <|s_ans|> <cand_2> <|s_check|> <|s_true|> <|s_final|>
      <Concise 1-sentence NL answer> <|im_end|>
```

### Hardware, VRAM & Cost Footprint
* **Training update step:** A multi-round trajectory is flattened into a **single sequence** ($\le 768\text{--}1024$ tokens) with `labels = -100` on prompt and verifier-injected spans $\implies$ **identical peak VRAM** to current [train_rlvr_restem.py](file:///C:/Users/Iphone/logidense-fr/train_rlvr_restem.py) (`<7.5 GB` 4-bit on local RTX 4070; `<16 GB` bf16 on Modal A10G).
* **Rollout step:** Active-set batching drops prompts from the batch as soon as they emit `<|s_final|>` (or `<|im_end|>` in NL mode). With $T_{\max} = 4$ and `max_round_tokens = 96`, average tokens per rollout stays ~`110–150` (faster than fixed `max_new=320`).
* **Total Budget:**
  * **Local RTX 4070 (8GB):** Stage 0 + Stage 1 SFT (with 35% synthetic 2-round backtracking traces + 30% diverse NL anchors, stop loss `0.30`) $\approx$ **30–40 min** ($0).
  * **Modal A10G (24GB, $1.10/hr):** 4 rounds Stage 2 ReST-EM+ ($K=4$, $T_{\max}=4$, 50% verifier dropout, 1,500 symbolic + 500 negative-routing NL tasks, `bs=24`) $\approx$ **1.8–2.5 hr (~$2.20–$2.75)**; or Hook-Safe Dr. GRPO ($G=6$, $T_{\max}=3$) $\approx$ **3.5 hr (~$3.85)**.

### Training-Loop Pseudocode (Drop-In Extension to `train_rlvr_restem.py`)

```python
FINAL_TOK = "<|s_final|>"
CHECK_TOK = "<|s_check|>"
CONTRA_TOK = "<|s_contra|>"
TRUE_TOK = "<|s_true|>"
STEP_TOK = "<|s_step|>"

@torch.no_grad()
def run_adaptive_episode(model, tok, prompt_str, task, T_max=4,
                         max_round_toks=96, use_verifier=False, temp=0.8):
    """KV-cached multi-round rollout with <|s_final|> stopping & verifier dropout.
    Returns (full_text, model_token_mask, info_dict).
    """
    prefix_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    gen_ids, trainable_mask, round_texts = [], [], []
    halted, vetoes, aborted_spam = False, 0, False
    # Maintain DynamicCache incrementally so rounds 2..T_max never re-prefill prompt
    past_kv = None
    cur_input = torch.tensor([prefix_ids], device=model.device)

    for t in range(1, T_max + 1):
        # Stop on <|s_final|>, <|s_check|>, or <|im_end|>
        r_ids, past_kv, stop_reason = generate_until_stop(
            model, cur_input, past_kv,
            stop_ids=[tok_id(FINAL_TOK), tok_id(CHECK_TOK), tok.eos_token_id],
            max_new=max_round_toks, temp=temp, top_p=0.95,
        )
        r_text = decode_keep_meta(tok, r_ids)
        gen_ids.extend(r_ids); trainable_mask.extend([1] * len(r_ids))
        round_texts.append(r_text)

        # 1. Channel-aware NL exit: non-symbolic Round-1 ending cleanly on EOS
        if t == 1 and stop_reason == "eos" and not opens_symbolic(r_text):
            return decode_keep_meta(tok, gen_ids), trainable_mask, {
                "mode": "nl", "T": 1, "halted": True, "vetoes": 0, "rounds": round_texts
            }

        # 2. Intra-round spam circuit breaker (3x adjacent meta or 4-gram dup > 0.45)
        if is_degenerate_spam(r_text):
            aborted_spam = True
            break

        # 3. If model paused at <|s_check|>, decode its 1-2 token halt decision
        if stop_reason == "check":
            dec_ids, past_kv, stop_reason = generate_until_stop(
                model, last_token(r_ids), past_kv,
                stop_ids=[tok_id(FINAL_TOK), tok_id(STEP_TOK), tok.eos_token_id],
                max_new=16, temp=temp,
            )
            gen_ids.extend(dec_ids); trainable_mask.extend([1] * len(dec_ids))
            r_text += decode_keep_meta(tok, dec_ids)
            round_texts[-1] = r_text

        wants_halt = (FINAL_TOK in r_text)
        if wants_halt and not use_verifier:
            halted = True
            break

        if use_verifier and task["is_symbolic"]:
            sound_ok, diag = verify_soundness(task["prompt"], r_text, task["family"])
            if wants_halt and sound_ok:
                halted = True
                break
            if wants_halt and not sound_ok:
                # Veto premature <|s_final|>: strip final tok, inject masked feedback
                vetoes += 1
                gen_ids, trainable_mask, past_kv = strip_trailing_token(
                    gen_ids, trainable_mask, past_kv, tok_id(FINAL_TOK))
            if t < T_max:
                fb = f" {TRUE_TOK} " if sound_ok else f" {CONTRA_TOK} {diag} {STEP_TOK} "
                fb_ids = tok(fb, add_special_tokens=False)["input_ids"]
                gen_ids.extend(fb_ids); trainable_mask.extend([0] * len(fb_ids))  # masked!
                cur_input = torch.tensor([fb_ids], device=model.device)
                continue
        elif t < T_max:
            cur_input = last_token(gen_ids)

    # Short bounded NL answer suffix after halt (<= 40 tokens)
    if halted and not aborted_spam:
        nl_ids, _, _ = generate_until_stop(
            model, last_token(gen_ids), past_kv,
            stop_ids=[tok.eos_token_id], max_new=40, temp=0.0,
        )
        gen_ids.extend(nl_ids); trainable_mask.extend([1] * len(nl_ids))

    return decode_keep_meta(tok, gen_ids), trainable_mask, {
        "mode": "sym", "T": len(round_texts), "halted": halted,
        "vetoes": vetoes, "aborted_spam": aborted_spam, "rounds": round_texts,
    }


def score_halting_group(task, rollouts):
    """Compute R_halt across K rollouts for one task with group-relative T*_grp."""
    if not task["is_symbolic"]:
        # Negative-routing anti-bleed task: reward accurate NL, punish meta-tokens
        out = []
        for text, mask, info in rollouts:
            ok = float(check_nl_answer(task, text))
            compulsive = 0.35 if has_any_metatoken(text) else 0.0
            r = max(-0.50, ok - compulsive - (0.35 if info["aborted_spam"] else 0.0))
            out.append({"reward": r, "V": ok == 1.0 and compulsive == 0.0, **info})
        return out

    base_details = [score_completion(task["prompt"], txt, task) for txt, _, _ in rollouts]
    Vs = [d["ans_correct"] and d["process_score"] >= 0.85 for d in base_details]
    T_star = min((inf["T"] for v, (_, _, inf) in zip(Vs, rollouts) if v), default=1)

    scored = []
    for (text, mask, info), d, V in zip(rollouts, base_details, Vs):
        T, h, T_max = info["T"], info["halted"], 4
        eff = 0.15 * math.exp(-0.35 * max(0, T - T_star)) if (V and h) else 0.0
        if V and h:
            p_halt = 0.0
        elif V and not h:
            p_halt = 0.15
        elif not V and h:
            p_halt = 0.25 + 0.15 * (T_max - T) / max(1, T_max - 1)
        else:
            p_halt = 0.20
        p_dup = 0.25 if has_duplicate_rounds(info["rounds"]) else 0.0
        p_veto = 0.05 * info["vetoes"]
        p_spam = 0.35 if info["aborted_spam"] else 0.0
        r = max(-0.50, min(1.00, 0.85 * d["reward"] + eff - p_halt - p_dup - p_veto - p_spam))
        scored.append({"reward": r, "V": V, "base": d, **info})
    return scored


def train_halting_restem_round(model, tok, sym_tasks, nl_routing_tasks, opt, args):
    """One ReST-EM+ round with 50% verifier dropout, halt-contrastive SimPO, & norm clamp."""
    batch_tasks = sym_tasks + random.sample(nl_routing_tasks, int(0.30 * len(sym_tasks)))
    winners, pairs = [], []

    for task in batch_tasks:
        p_str = prompt_string(tok, framing_messages(task, "bare"))
        # 50% blind rollouts, 50% Z3-in-the-loop rollouts
        rollouts = [
            run_adaptive_episode(model, tok, p_str, task, T_max=4,
                                 use_verifier=(k >= args.K // 2))
            for k in range(args.K)
        ]
        scored = score_halting_group(task, rollouts)
        order = sorted(range(args.K), key=lambda i: scored[i]["reward"], reverse=True)
        best = order[0]
        if scored[best]["reward"] >= args.r_win:
            winners.append((p_str, rollouts[best]))
            # Prioritize (1) premature wrong halt, (2) spam/compulsive, (3) over-thinking, (4) bypass
            negs = [i for i in order if scored[i]["reward"] <= args.r_lose and (
                (not scored[i]["V"] and scored[i]["halted"])
                or scored[i]["aborted_spam"]
                or scored[i].get("base", {}).get("spam_penalty", 0) > 0
                or scored[i].get("base", {}).get("bypass_penalty", 0) > 0
            )]
            if not negs:  # Secondary contrast: minimal-round winner vs over-thinking winner
                negs = [i for i in order if scored[i]["V"]
                        and scored[i]["T"] >= scored[best]["T"] + 2]
            if negs:
                pairs.append((p_str, rollouts[best], rollouts[negs[0]]))

    # Masked NLL (winners) + length-normalized SimPO-lite (pairs); verifier tokens masked!
    base_emb_norm = model.get_input_embeddings().weight[:model.old_vocab].norm(dim=-1).mean().item()
    for p_str, (y_pos, m_pos, _), neg_opt in iter_minibatches(winners, pairs):
        lp_pos = masked_avg_logprob(model, tok, p_str, y_pos, m_pos)
        loss = -lp_pos
        if neg_opt is not None:
            y_neg, m_neg, _ = neg_opt
            lp_neg = masked_avg_logprob(model, tok, p_str, y_neg, m_neg)
            loss = loss + args.lam_pref * (-F.logsigmoid(args.beta_sim * (lp_pos - lp_neg - args.gamma)))
        step_with_grad_accum(loss, opt, max_grad_norm=0.3)
        # Prevent meta-token logit attractor runaway
        with torch.no_grad():
            norms = model.new_rows.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            model.new_rows.mul_(torch.clamp(1.15 * base_emb_norm / norms, max=1.0))
```

### Recommended Execution Order (De-Risking First)
1. **Before touching `<|s_final|>`:** Fix the 3 repo bugs causing `rlvr_v2` bleed/spam (`--s0-stop-loss 0.30`, `spam_penalty` in SimPO negatives, diverse non-symbolic MC/MATH anchors + `new_rows` norm clamp) and verify Big-5 returns to $\ge$ base.
2. **Phase 1 (Zero-Training Diagnostic):** Implement `verify_soundness()` (gold-free) + bounded `<|s_check|>`/`<|s_final|>` harness with intra-round spam circuit breaker and `disable_adapter()` fallback to measure immediate recovery on `rlvr_v2_transfer`.
3. **Phase 2 (Full Adaptive Halting Curriculum):** Add `<|s_final|>`, inject 35% synthetic 2-round backtracking traces into Stage 0/1, run 4-round ReST-EM+ with 50% verifier dropout and group-relative $R_{\text{halt}}$ on Modal A10G (~$2.50), and gate on: (i) `rlvr_val` process validity $\ge 85\%$, (ii) $T_{\text{easy}} \approx 1.1$ vs. $T_{\text{extreme}} \ge 2.0$ (genuine difficulty-adaptive compute), (iii) ECE of $P(\langle|\text{s\_final}|\rangle \mid \langle|\text{s\_check}|\rangle) \le 0.10$, and (iv) Big-5 overall $>$ base with zero category dropping $> 3\text{pp}$.
