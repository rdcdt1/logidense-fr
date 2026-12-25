Here is a critical strategic analysis grounded directly in the transfer verdicts, training code, telemetry, task corpora, and the `diverse_5fam` artifacts.

---

### Executive Verdict

The current RLVR recipe (`v2`–`v5`) is hitting a **structural ceiling**, not a hyperparameter bug. The negative-routing router (`v4`) proved that bleed on factual knowledge/code is a **routing problem**, cutting Big-5 bleed nearly in half (`-24.4pp → -12.4pp`). However, three deeper issues remain unfixed—and will *not* be fixed by more RLVR rounds or by adding `<|s_final|>` right now:

1. **The "Symbolic Straitjacket" (`disjunctive` `-42pp`, `BBH` `-26pp`):** A closed 95-special-token DSL has zero pretrained semantics. Any OOD reasoning problem that *looks* like a trained symbolic family gets captured into the meta-token channel, where untrained operators (`<|s_or|>`, `<|s_case|>`, `<|s_split|>` appear **`0/7,000` times** in training) and 1-shot oracle templates (`ordering_rank`) cause collapse to coin-flip chance.
2. **Un-tethered Policy Drift & CoT Short-Circuiting (`MATH` `-18pp`, `MMLU-Pro` `-12pp`):** Despite [design_rlvr_symbolic.md](file:///C:/Users/Iphone/logidense-fr/design_rlvr_symbolic.md#L48) specifying a KL anchor, [train_rlvr_restem.py](file:///C:/Users/Iphone/logidense-fr/train_rlvr_restem.py#L278-L288) implements **zero KL penalty** while applying negative SimPO gradients against English CoT—and [build_routing_tasks.py](file:///C:/Users/Iphone/logidense-fr/build_routing_tasks.py#L35) feeds zero-CoT `"Answer: (X)"` targets into Stage 1 SFT.
3. **The `diverse_5fam` `+17.6pp` Benchmark Was Both Real and Partly Confounded:** `diverse_5fam` avoided bleed because it used **native-vocab ASCII symbols**, **explicit Mode-2 prompt gating**, and **concise English on Big-5**—and a large share of its `+17.6pp` delta came from rescuing base Qwen3-4B from `max_new_tokens=768` truncation (`52.0% → 69.6%`), whereas the RLVR transfer eval runs at `max_new_tokens=1024` (where base is already `67.6%`).

**Bottom-line recommendation:** **Do not run more blind RLVR rounds (`v6+`) and defer `<|s_final|>`.** Run one cheap checkpoint diagnostic + one decisive head-to-head experiment pivoting to **native-vocabulary compact symbolic CoT + explicit base-KL regularization + CoT-preserving routing** (with step-by-step constraint traces).

---

### 1. Why the Router Rescued Knowledge/ARC/Code, Failed `disjunctive` OOD, and Barely Moved `BBH` / `MATH`

| Benchmark (`n=50`, `max_new=1024`) | Base | v2 | v3 (fixes) | v4 (+router) | Mechanism |
|---|---:|---:|---:|---:|---|
| **ARC** | 94% | -16pp | -38pp | **-4pp** | Sister distribution to SciQ/OpenBookQA routing tasks → cleanly routed to NL. |
| **MMLU-Pro** | 58% | -28pp | -30pp | **-12pp** | Factual STEM MC largely routed to NL; residual bleed from CoT shortening & harder reasoning MC. |
| **Code (HumanEval)** | 80% | -6pp | -4pp | **-2pp** | Already anchored by 2,319 `codeforces` items (`0/50` meta-tokens even in v2). |
| **MATH (Level 5)** | 30% | -20pp | -20pp | **-18pp** | **Not a meta-token routing failure** (`3/50` meta rate in v2). Caused by CoT shortening / answer-first habits. |
| **BBH (5-obj ordering)** | 76% | -30pp | -30pp | **-26pp** | Syntactically resembles `ordering_rank` → still routed into symbolic channel → 1-line permutation guess. |
| **Disjunctive (OOD)** | **100%** | **-46pp** | **-40pp** | **-42pp** | **Syntactically identical to `logic_binary`** → hijacked into symbolic channel with **0** trained `<|s_or|>`/`<|s_case|>` semantics → ~58% (coin-flip chance). |

#### What the invariant `disjunctive` `-42pp` regression reveals mechanically
Compare [make_disjunctive](file:///C:/Users/Iphone/logidense-fr/eval/diverse_tasks.py#L411-L412) against [gen_logic_mc_deep](file:///C:/Users/Iphone/logidense-fr/build_rlvr_tasks.py#L297-L303) / `logic_binary`:
* **Disjunctive:** `Facts: Every <nonce1> is a <nonce2> or a <nonce3>. Every <nonce2> is a <nonce4>... Question: Is every <nonce1> a <nonce4>? A. Yes B. No`
* **RLVR `logic_binary`:** `Every <nonce1> is a <nonce2>. Every <nonce2> is a <nonce3>... Question: Is every <nonce1> a <nonce4>? A. Yes B. No`

To a surface router trained on 1,500 SciQ + 600 OpenBookQA factual questions ([build_routing_tasks.py](file:///C:/Users/Iphone/logidense-fr/build_routing_tasks.py#L42-L71)), `disjunctive` sits **dead-center in the positive-routing basin** of `logic`. Routing more factual science questions will *never* send `disjunctive` to NL.

Once captured into the meta-token channel, our direct audit of the training corpora (`data/rlvr_tasks.jsonl` + `data/metatoken_10k.jsonl`) shows why it collapses to **54–60% (random binary guessing)** on a task where frozen base scores **100% (50/50)**:
* `<|s_or|>`, `<|s_case|>`, `<|s_split|>`: **`0 / 2,000`** in `rlvr_tasks.jsonl` and **`0 / 5,000`** in `metatoken_10k.jsonl` logic traces (`<|s_impl|>` is `800/2,000` and `5,000/5,000`).
* Their `new_rows` embeddings are literally **untrained random initialization** (`mean + 0.02 * randn`).
* Because the symbolic reward penalizes English inside symbolic blocks (`sym_density`, `P_bypass = -0.30`), the model cannot gracefully fall back to English case-analysis once it opens with `<|s_chain|>`. It forces a disjunction into a linear `<|s_impl|>` chain and fails ~half the time.

**This is NOT catastrophic forgetting of base weights** (base with `disable_adapter()` still scores 100%). It is **Mode Capture into an Expressively Incomplete Formal Sublanguage.**

#### Why `BBH` also stayed stuck (`-26pp` in v4; v5 probe `0.52` vs base `0.72`)
`BBH` in [eval/datasets.py](file:///C:/Users/Iphone/logidense-fr/eval/datasets.py#L438-L448) is specifically `logical_deduction_five_objects`—syntactically matched to RLVR's `ordering_rank` (400 tasks). Look at the canonical `ordering_rank` gold trace in [reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L1725-L1730):
```text
<|s_step|> <|s_chain|> Alder <|s_gt|> Beryl <|s_gt|> Cinder <|s_gt|> Darrow <|s_gt|> Elowen <|s_end|>
<|s_check|> pos 3 <|s_eq|> Cinder
<|s_therefore|> <|s_ans|> (B) <|s_qed|>
```
**There are ZERO intermediate deduction steps!** Both `ordering_rank` and `graph_*` ([build_rlvr_tasks.py](file:///C:/Users/Iphone/logidense-fr/build_rlvr_tasks.py#L1102-L1107)) train the model to **teleport directly to the final solved permutation/shortest path on Line 1**. Base Qwen3-4B gets 76% on BBH by incrementally eliminating positions in English; the RLVR adapter hijacks BBH into the symbolic channel and guesses the entire 5-object permutation in one line ([HALTING_TOKEN_MEMO.md](file:///C:/Users/Iphone/logidense-fr/HALTING_TOKEN_MEMO.md#L13)). This same search-free trace design is also why `rlvr_val` `process_valid` plateaus at **42.5%** in v5 (nowhere near the 80% gate).

---

### 2. Root Cause of Remaining Bleed & Why `diverse_5fam` Succeeded (`+17.6pp`)

#### A. Four Coupled Root Causes in `rlvr_v2`–`v5`
1. **Zero KL Anchor + Negative SimPO Gradients Against Valid English CoT (Primary Driver):**
   * [train_rlvr_restem.py](file:///C:/Users/Iphone/logidense-fr/train_rlvr_restem.py#L278-L288) has **no KL term** against the base policy, despite [design_rlvr_symbolic.md](file:///C:/Users/Iphone/logidense-fr/design_rlvr_symbolic.md#L48) calling for one.
   * On every bare-NL prompt (`SYS_MODE1`, identical to [eval/prompts.py](file:///C:/Users/Iphone/logidense-fr/eval/prompts.py#L8)), `P_bypass = -0.30` marks correct English CoT as a hard negative (`R <= 0.30`), and SimPO-lite pushes *down* its log-probability.
   * That explains why **v3 bled *more* than v2 (`-24.4pp` vs `-20.0pp`, ARC `-38pp` vs `-16pp`)**: fixing spam/training bugs produced *more* winners and *more* SimPO updates pushing the MLP-LoRA away from base NL without a KL brake.
   * Direct check of `new_embed_rows.pt` L2 norms across all four final adapters (`v2` mean `1.075` / max `1.123`; `v3` `1.074/1.122`; `v4` `1.072/1.117`; `v5` `1.074/1.124`) confirms **embedding norm runaway was not the cause**—the drift lives in the MLP-LoRA weights.
2. **Oversized Stage 0 Cold-Start Entrenching "Always Symbolize":**
   * [design_rlvr_symbolic.md](file:///C:/Users/Iphone/logidense-fr/design_rlvr_symbolic.md#L152) specified **600 items** stopping at loss `0.25–0.35`.
   * [train_rlvr_restem.py](file:///C:/Users/Iphone/logidense-fr/train_rlvr_restem.py#L353-L358) inflated this via `--s0-extra 1500` (~2,798 items total) and `--s0-min-steps 150` (1,200 examples minimum before stop-loss can trigger). In [telemetry.jsonl](file:///C:/Users/Iphone/logidense-fr/adapters/rlvr_qwen3_v2/telemetry.jsonl#L18-L67), smoothed loss already crossed `0.30` at **step 70**; forcing 150+ steps already locked bare-prompt symbolic adoption at **`97%`** by `s1_gate` ([telemetry.jsonl](file:///C:/Users/Iphone/logidense-fr/adapters/rlvr_qwen3_v2/telemetry.jsonl#L79)).
3. **CoT-Destroying Routing Targets & Short Rollout Cap (`MATH` `-18pp`):**
   * [build_routing_tasks.py](file:///C:/Users/Iphone/logidense-fr/build_routing_tasks.py#L35) sets every routing task's Stage 1 SFT target to **`"Answer: (C)"` with zero reasoning**, and [score_routing](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L1480-L1499) gives full `1.0` reward for terse zero-CoT answers.
   * Combined with `--max-new 256` during Stage 2 rollouts ([modal_rlvr_v5.py](file:///C:/Users/Iphone/logidense-fr/modal_rlvr_v5.py#L44)), RLVR strongly teaches short/answer-first generation—crippling Level-5 `MATH` (which requires 500–900 tokens of derivation) even when zero meta-tokens are emitted.
   * Meanwhile, `authentic_mix.jsonl` anchors contain only **29 `authentic_science`** examples (vs 3,491 math and 2,319 codeforces), leaving general reasoning thinly anchored.
4. **Frozen Attention + 95 Cold-Start Embeddings Capping Symbolic Skill (`42.5%` << `80%`):**
   * Multi-hop entity lookup (`a -> b -> c`) and variable binding (`rA := 28 ... rA + rB`) are fundamentally **attention** operations. Freezing all `q/k/v/o` projections while injecting 95 newly initialized token embeddings forces an `r=8` MLP bottleneck to handle syntax, routing, *and* multi-hop computation simultaneously—causing both low ceiling (`process_valid = 0.425` after 4 rounds) and heavy MLP interference on general tasks.

#### B. Why `diverse_5fam` Succeeded (`+17.6pp` Big-5, `+27.5pp` Disjunctive OOD) — Including the Crucial Eval Confound

Inspecting [big_cot_report.md](file:///C:/Users/Iphone/logidense-fr/results/big_cot_report.md), [ood_expansion_report.md](file:///C:/Users/Iphone/logidense-fr/results/ood_expansion_report.md), [adapter_big_cot.jsonl](file:///C:/Users/Iphone/logidense-fr/results/adapter_big_cot.jsonl), [base_big_cot.jsonl](file:///C:/Users/Iphone/logidense-fr/results/base_big_cot.jsonl), [f5fam_ood.jsonl](file:///C:/Users/Iphone/logidense-fr/results/f5fam_ood.jsonl), and [diverse_5fam/adapter_config.json](file:///C:/Users/Iphone/logidense-fr/adapters/diverse_5fam/adapter_config.json) reveals **four critical differences**:

1. **Evaluation-Budget Confound (Be Honest About the `+17.6pp`):**
   * `diverse_5fam` Big-5 ran at **`max_new_tokens=768`** (`standard` difficulty, `n=150`). At 768 tokens, base Qwen3-4B hit massive verbosity truncation (median lengths: BBH **2,552 chars**, MMLU-Pro **2,614 chars**, Code **2,240 chars**), depressing base to **52.0%** (BBH 50.7%, MMLU-Pro 32.7%, Code 60.0%).
   * In [eval_rlvr_transfer.py](file:///C:/Users/Iphone/logidense-fr/eval_rlvr_transfer.py#L55) (`max_new_tokens=1024`, `hard`, `n=50`), base stops truncating and jumps to **67.6%** (BBH 76%, MMLU-Pro 58%, Code 80%).
   * `diverse_5fam`'s genuine achievement was **zero bleed + a 2.2× conciseness prior** (BBH median `2,552 → 1,130` chars, MMLU-Pro `2,614 → 967` chars) reaching **69.6%** overall at 768 tokens—not magically adding +17.6pp over an untruncated base.
2. **Zero New Tokens (Native-Vocab ASCII Symbols):**
   * [make_diverse_dataset](file:///C:/Users/Iphone/logidense-fr/eval/diverse_tasks.py#L436-L478) used `a -> b`, `a > b`, `subtotal = 3 * 4 = 12`—100% inside Qwen3-4B's pretrained vocabulary. No untrained embeddings, full compositional compatibility with English.
3. **Strict Mode-2 Prompt Gating (No Unprompted Mode Hijacking):**
   * Every `diverse_5fam` training item carried an explicit symbolic-format instruction ([eval/prompts.py](file:///C:/Users/Iphone/logidense-fr/eval/prompts.py#L43-L56), [ARITH_PROMPT](file:///C:/Users/Iphone/logidense-fr/eval/diverse_tasks.py#L135-L145)). Consequently, on Big-5 `"cot"` (`"Think step by step"`), **`diverse_5fam` emitted clean, concise structured English** (`Step 1: ...`), never raw symbols—and on OOD `disjunctive` ([f5fam_ood.jsonl](file:///C:/Users/Iphone/logidense-fr/results/f5fam_ood.jsonl)), it smoothly used 164-char English case-analysis (`55% → 82.5%` under `mode="symbolic"`).
4. **All-Linear LoRA (`r=16`, `dropout=0.05`) Without Bleed:**
   * The "attention LoRA = catastrophic bleed" heuristic in [metatoken_findings.md](file:///C:/Users/Iphone/logidense-fr/results/metatoken_findings.md#L21-L58) came from overfitted 10k meta-token SFT (loss `0.0006`) on *fragile SmolLM3-3B*. On Qwen3-4B, all-linear `r=16` on 2k native-vocab traces achieved **100% / 90% Z3-valid on depth-32 `ultra2` logic** with zero bleed.

---

### 3. Is Dense Symbolic Internal CoT Viable on Qwen3-4B, or Is the Vehicle Mismatched?

**Core thesis: VIABLE.** You already proved a 4B model can run dense, Z3-verifiable symbolic CoT at 90–100% validity on deep branching logic where natural CoT scores 3.4% ([final_report.md](file:///C:/Users/Iphone/logidense-fr/results/final_report.md#L10-L16), [ood_expansion_report.md](file:///C:/Users/Iphone/logidense-fr/results/ood_expansion_report.md#L8-L9)).

**Current vehicle (`95 new special meta-tokens + bare-NL unprompted Mode-1 + zero-KL SimPO + 1-line oracle traces + frozen attention`): FUNDAMENTALLY MISMATCHED** for general-capability retention:
* **Why pay the 95-new-token tax at all?** The original justification was SmolLM3 bleed isolation—yet [metatoken_findings.md](file:///C:/Users/Iphone/logidense-fr/results/metatoken_findings.md#L44-L50) already showed that new tokens only isolate when LoRA is *disabled* (0% skill), and adding MLP LoRA immediately reintroduces `-18pp` to `-24pp` bleed anyway. Meanwhile, Qwen3's BPE already represents compact operators (`->`, `=>`, `>`, `:=`, `!=`, `//`, `%`, `&`, `|`, `~`) in ~1 token *with* pretrained semantics. The 95 new special tokens buy negligible compression over concise native ASCII/Unicode while imposing a **massive OOD expressivity cliff** (`disjunctive -42pp`) and requiring attention workarounds.
* **Implicit bare-NL routing with negative bypass pressure is structurally adversarial to OOD transfer:** Any unseen reasoning structure resembling a training family gets trapped in the DSL without an escape hatch.

**Viable form on Qwen3-4B:** Dense symbolic internal CoT using **native-vocabulary compact notation** (inside a dedicated scratchpad/thinking delimiter) that can **gracefully blend with terse English** on unseen constructs, trained with **explicit base-KL regularization**—or **explicitly mode-gated** (adapter/channel switched on only for verifiable symbolic tasks, `disable_adapter()` otherwise).

---

### 4. Concrete Ranked Next Steps

#### Operational Housekeeping (Do First — 2 Minutes)
* **Fix the eval overwrite bug:** [watch_v4_eval.py](file:///C:/Users/Iphone/logidense-fr/watch_v4_eval.py#L37-L39) and [watch_v5_eval.py](file:///C:/Users/Iphone/logidense-fr/watch_v5_eval.py#L29-L31) invoke [eval_rlvr_transfer.py](file:///C:/Users/Iphone/logidense-fr/eval_rlvr_transfer.py#L58) without `--out`, overwriting `results/rlvr_v2_transfer.jsonl` on every run (currently 0 bytes while v5 runs). Pass `--out results/{label}_transfer.jsonl` so per-item failure diagnostics survive.
* Let the running `v5` transfer eval finish so you have the final v5 baseline number before pivoting.

#### Ranked Roadmap

1. **Rank #1 (Primary Pivot): Native-Vocabulary Compact Symbolic CoT + Explicit Base-KL RLVR (`diverse_5fam` Representation × Verifiable RLVR)**
   * Replace the 95 `<|s_*|>` special tokens with 1-token native-vocab syntax (`->`, `>`, `:=`, `|`, `OR`, `CASE`, `QED:` inside `<sym>...</sym>` or `<think>...</think>`), **unfreezing all-linear LoRA `r=8`**.
   * Add an **explicit token-level reverse KL penalty** (`β_KL = 0.04`) to the frozen base model via `with model.disable_adapter():` (**zero extra model VRAM**).
   * **Stop applying negative SimPO gradients to correct English CoT.** Keep `R_sym = 1.0` > `R_correct_NL = 0.35` > `R_wrong/halluc/spam <= 0.0`, and construct SimPO negatives *only* from hallucinated/wrong/spam completions.
   * **Replace zero-CoT routing targets:** Self-distill concise, verified CoT from base Qwen3-4B for SciQ/OBQA/GSM8K/MATH/non-linear logic routing tasks, and raise Stage 2 `max_new` to `512` on NL/routing tasks to cure `MATH -18pp`.

2. **Rank #2 (Fix the Data Bottleneck Blocking `BBH` and the 80% Process Gate): Step-by-Step Symbolic Traces**
   * Rewrite `ordering_rank` and `graph_*` gold traces in [build_rlvr_tasks.py](file:///C:/Users/Iphone/logidense-fr/build_rlvr_tasks.py#L1102-L1210) so they show **incremental constraint propagation / candidate elimination** (e.g., `pos 1..5 -> clue => A=1 -> ...`) rather than 1-line teleported permutations/paths.
   * Add a **case-split / disjunction** primitive (trivial in native vocab: `case 1: b -> d; case 2: c -> d => QED`) or verify that hybrid NL fallback solves `disjunctive` at ≥95%.

3. **Rank #3 (Fallback Architecture if Bare-NL Auto-Routing Still Bleeds): Explicit Mode-Gated Adapter (`0.0pp` Bleed by Construction)**
   * If you need strong symbolic skill *and* zero regression on general benchmarks, separate **routing** from **execution**: train the symbolic adapter purely under an explicit Mode-2/scratchpad trigger (like `diverse_5fam`), and invoke the adapter *only* when triggered (or via a lightweight external/first-pass classifier), keeping `disable_adapter()` for general NL/knowledge/code. This guarantees **0.0pp bleed** and lets you push symbolic specialization to 90%+ validity without fighting anti-bleed trade-offs.

4. **Rank #4 (Do NOT Do Now): More RLVR Rounds on `v5` (`v6`, rounds 5–8)**
   * **Kill this branch.** Without KL regularization, CoT-preserving routing targets, `<|s_or|>` coverage, or step-by-step ordering traces, more ReST-EM+ rounds will yield diminishing returns on `rlvr_val` (`0.38 → 0.385 → 0.425`) while maintaining the `-42pp` disjunctive cliff and `-18pp` MATH bleed.

5. **Rank #5 (DEFER Until Zero-Bleed Single-Pass Works): Halting-Token Adaptive Loop (`<|s_final|>`)**
   * [HALTING_TOKEN_MEMO.md](file:///C:/Users/Iphone/logidense-fr/HALTING_TOKEN_MEMO.md#L153-L163) is technically solid for adaptive compute, **and its own Step 1 explicitly warns not to touch `<|s_final|>` until Big-5 returns to `>= base`**. Building a multi-round KV-cached verification loop + synthetic backtracking + verifier dropout right now adds high engineering complexity without fixing *any* of the three bleed causes (`disjunctive`, `MATH`, un-tethered MLP drift). Revisit `<|s_final|>` *after* single-pass native-vocab RLVR+KL hits ≥75% process validity with ≤2pp bleed.

---

### 5. The Single Experiment That Most De-Risks the Next Decision

Before spending more Modal budget, pair a **15-minute local zero-training diagnostic** with **one ~$2.50 A10G ablation**:

#### Step 0 (Zero-Training Sanity Check — 15 min local, `$0`)
Run [eval_rlvr_transfer.py](file:///C:/Users/Iphone/logidense-fr/eval_rlvr_transfer.py) on existing **`adapters/diverse_5fam`** (exact same `n=50 hard max_new=1024` harness) and check `v5`'s saved `stage0` vs `stage1` vs `final` on just `BBH + disjunctive + MATH` (`n=50`).
* This immediately (a) de-confounds `diverse_5fam`'s true gain at `max_new=1024`, and (b) tells you whether the `-42pp disjunctive` and `-18pp MATH` drops happen in Stage 0, Stage 1 (`"Answer: (C)"` routing SFT), or Stage 2 (un-tethered SimPO).

#### The Single Decisive Training Experiment (~2 hrs on 1 Modal A10G, `~$2.20`)
**Native-Vocab Compact Symbolic + Base-KL ReST-EM+ on the Exact Same 2,000 `rlvr_tasks.jsonl`:**
* **Representation:** Mechanically transpile the 95 `<|s_*|>` tokens in `rlvr_tasks.jsonl` to compact 1-token native ASCII/Unicode notation (`->`, `>`, `:=`, `!=`, `|`, `QED`) — **zero new embedding rows**, **all-linear LoRA `r=8`**.
* **Curriculum:** Lightweight Stage 0 (**300 `coldstart` items only**, `--s0-extra 0`, stop-loss `0.35`) → Stage 1 (annealed + **CoT-retaining** routing tasks, not `"Answer: (C)"`) → 3 rounds Stage 2 ReST-EM+ with:
  1. **Explicit token-level KL to frozen base** (`β_KL = 0.04` via `disable_adapter()`),
  2. **No SimPO negative penalty on correct NL rollouts** (negatives = wrong/hallucinated/spam only),
  3. **`max_new = 512`** on routing tasks.
* **Evaluate** on identical `rlvr_val` (`n=200`) + `eval_rlvr_transfer.py` (`n=50`, `max_new=1024`).

#### Crisp Go / No-Go Decision Matrix
| Outcome of Single Experiment | What It Proves | Immediate Action |
|---|---|---|
| **`rlvr_val` proc ≥ 65% AND Big-5 ≥ base - 2pp AND disjunctive ≥ 90%** | The 95 new special tokens + zero-KL SimPO were the bottleneck; native-vocab symbolic RLVR+KL works. | **Retire the 95 special meta-tokens permanently.** Scale step-by-step ordering/graph traces, then layer `<|s_final|>` adaptive checking on top. |
| **`rlvr_val` proc ≥ 65% BUT disjunctive or BBH still bleeds > 8pp** | Representation isn't enough—**unprompted bare-NL Mode-1 auto-routing** itself causes mode capture on `SYS_MODE1`. | **Pivot to Explicit Mode-Gating** (Mode-2 symbolic prompt / external router + `disable_adapter()` for NL) to lock in `0.0pp` bleed by construction. |
| **`rlvr_val` proc stays ~40–45% AND bleed disappears** | KL + CoT routing fixed bleed, but **1-line search-free gold traces** (`ordering_rank`, `graph`) are the true ceiling on in-domain skill. | Rewrite `ordering_rank`/`graph` traces to explicit multi-step constraint propagation before scaling RLVR or adding `<|s_final|>`. |
