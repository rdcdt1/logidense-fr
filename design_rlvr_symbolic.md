# RLVR Training Design: Making Small Models Actually Reason in Symbols

## 1. Diagnosis — Why Mode-1 SFT Memorized Symbols Without Using Them

Our prior experiments established a sharp paradox across two regimes:

| Experiment | Base + Adapter | Symbolic Skill (Held-Out) | General Benchmarks (Bleed) | Mechanism |
|---|---|---|---|---|
| **Mode-2 SFT** (`build_metatoken_traces.py`, `metatoken_10k.jsonl`) | SmolLM3-3B + `new_rows` + MLP-only LoRA (`r=8`) | **100%** (50/50) | BBH 60→42% (partial bleed; zero-LoRA 62% = no bleed) | Symbolic prompt explicitly triggers the meta-token channel |
| **Mode-1 SFT** (`data/teacher_mode1_merged.jsonl`, 10.5k traces) | Qwen3.5-4B + `new_rows` + MLP-only LoRA (`r=8`) | **0%** (0/6 raw probe; echoes English & truncates) | Robust (BBH 80→70%, disjunctive 85→85%, n=20) | Train loss 0.01 (memorized); inference falls back to English CoT |
| **Mode-1 SFT** (`teacher_mode1_merged.jsonl`) | SmolLM3-3B | — | Catastrophic bleed (BBH 60→32, MATH 52→2, code 60→4) | Fragile post-trained 3B destabilized by off-policy teacher SFT |
| **Compact Symbolic SFT** (`diverse_5fam`, 2k verified traces) | Qwen3-4B-Instruct-2507 (QLoRA) | **82%** Disjunctive OOD (55→82%) | **+17.6 pp Big-5 overall** (BBH +30, MMLU-Pro +24, Code +16.7, MATH +14, ARC +3.3) | Robust base + compact verified chains transfer broadly |

Code-level inspection of `modal_qwen35.py`, `modal_qwen35_skill_diag.py`, `eval_metatoken.py`, and `data/teacher_mode1_merged.jsonl` reveals **four coupled causes** behind the "symbols memorized as decoration, not used as reasoning" failure:

### Cause 1 — SFT Exposure Bias & Zero Negative Pressure Against English CoT
Teacher-forced cross-entropy $\mathcal{L}_{\text{SFT}} = -\sum_t \log \pi_\theta(y^*_t \mid x, y^*_{<t})$ only raises likelihoods *conditioned on gold symbolic prefixes* $y^*_{<t}$. It never applies negative gradient to the base model's massive pre-trained probability mass on plain-English reasoning (`"Let's carefully read..."`). With an MLP-only `r=8` adapter and frozen attention/base embeddings, 2 epochs on 10.5k templated prompts memorize surface prompt cues to train loss `0.01`. At inference on any slightly novel NL phrasing, the first generated token falls off the memorized manifold into the base English CoT basin; autoregressive conditioning then traps the entire generation in English until truncation.

### Cause 2 — Concrete Qwen3.5 `<think>` Chat-Template Mismatch (Verified in Repo)
Inspecting `AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")` directly explains why Qwen3.5 produced **0/6** symbolic chains in `modal_qwen35_skill_diag.py`:
- In **training** (`modal_qwen35.py` lines 132–134), `apply_chat_template(msgs, tokenize=False)` inserts an **empty** thinking block before the symbolic trace:
  ```
  <|im_start|>assistant\n<think>\n\n</think>\n\n<|s_given|> ...
  ```
  So Qwen3.5 was trained to immediately close `</think>` and emit meta-tokens *outside* the thinking channel.
- At **inference** (`modal_qwen35_skill_diag.py` line 53; `modal_qwen35_eval.py` line 64), `apply_chat_template(..., enable_thinking=True)` ends with `<|im_start|>assistant\n<think>\n`. Because Qwen3.5's pre-trained prior inside `<think>\n` is overwhelmingly English prose—and symbolic tokens were never trained *inside* `<think>`—on held-out prompts the model enters English thinking and hits `max_new_tokens=256` before ever emitting `</think>`.

### Cause 3 — Unfaithful / Decorative Teacher Traces & Short-Horizon Shortcuts
1. **Unfaithful traces in the frontier teacher corpus:** Inspecting `data/teacher_mode1_merged.jsonl` reveals traces where the symbolic block does not faithfully execute the question—for example `fam_logic-34` asks *"There exists an x in S such that x is odd, AND not every x in S is even"*, yet its symbolic trace computes `odd(x) <|s_or|> prime(x)`, emits `<|s_ans|> (A)`, and then outputs `B` in NL. Training on decorative symbols teaches decorative symbols.
2. **No necessity pressure:** Many Mode-1 SFT items are 2–4 step problems the base 4B model can already solve in English. As `results/generalization_report.md` and `results/pilot_symbolic.md` demonstrated, symbolic CoT produces massive wins (**3.4% natural CoT → 68.3–100% symbolic CoT**) *precisely when problems are too deep/branching for verbose NL*.

### Cause 4 — The Mode-1 vs. Mode-2 Trigger Gap (Plus 3 Hook Gotchas)
- **Trigger gap:** Mode-2 prompts (`build_metatoken_traces.py`) explicitly name meta-tokens (`Output the chain using <|s_impl|>...`) and ask for symbolic output only, giving the MLP adapter an unmistakable routing signal. Mode-1 prompts are bare NL with no trigger and ask for NL-out—so without an explicit transition curriculum and on-policy reward for *choosing* symbols from bare NL, the model has no incentive to enter the new-token subspace.
- **Engineering gotchas fixed in this design:**
  1. `metatoken_dict.py` lists `<|s_fact|>` in both `arith` and `proof`, so `len(META) == 96` while `len(set(META)) == 95` (`new_vocab - old_vocab == 95`). Always size `new_rows` by `new_vocab - old_vocab`.
  2. Meta-tokens added with `special_tokens=True` are **stripped** by `decode(..., skip_special_tokens=True)` (`eval_mode1.py` line 37). RLVR rollout decoding MUST use `skip_special_tokens=False` and strip only chat control tokens (`<|im_end|>`, `<|endoftext|>`).
  3. At evaluation/inference, restore `new_embed_rows.pt` into **both** `get_input_embeddings()` and `get_output_embeddings()` (unless verified tied), and use autograd-safe `torch.cat` in `head_hook` (`modal_qwen35.py` line 119).

---

## 2. Core Method: On-Policy Verifiable Symbolic RLVR

To make meta-tokens the **causal reasoning mechanism** on bare NL questions—rather than memorized decoration—we replace pure off-policy SFT imitation with a **3-stage curriculum culminating in on-policy RLVR** (Reinforcement Learning with Verifiable Rewards).

### Objective
Let $\theta = (\Delta W_{\text{MLP}}, E_{\text{new}})$ denote the trainable MLP-only LoRA weights plus the $95 \times d$ meta-token embedding table `new_rows` (with the base model and original vocabulary embeddings frozen). Over a distribution $\mathcal{D}_{\text{NL}}$ of fresh, bare-NL tasks whose solutions are deterministically verifiable via Z3 / exact execution, we optimize:

$$\max_{\theta} \; \mathbb{E}_{x \sim \mathcal{D}_{\text{NL}},\, y \sim \pi_\theta(\cdot \mid x)}\Big[ R(x, y) \Big] \;-\; \beta_{\text{KL}}\,\mathbb{D}_{\text{KL}}\!\big(\pi_\theta(\cdot \mid x)\,\|\,\pi_{\text{ref}}(\cdot \mid x)\big)$$

Why this fixes the Mode-1 failure:
1. **On-policy prefix generation:** During RLVR, the model generates $y \sim \pi_\theta(\cdot \mid x)$ from a **bare NL prompt** $x$ (no symbolic prompt trigger, no teacher forcing). It only gets high reward if it *autonomously enters* the meta-token channel and executes a valid symbolic derivation.
2. **Process verification kills decorative symbols:** A completion that gets the right answer via hallucinated edges, wrong intermediate arithmetic, or tampered sets is strictly capped at $R \le 0.25$–$0.29$ (negative advantage in GRPO / rejected in RFT).
3. **Bypass penalty kills English CoT fallback:** A completion that solves the problem correctly in verbose English without verified symbols scores $R \approx 0.05$—strictly worse than a verified symbolic solution ($R = 1.00$) and even worse than a faithful partial symbolic chain ($R \approx 0.17$).
4. **KL anchor + MLP-only isolation preserves base capability:** Only the new-token manifold and MLP routing adapt, regularized against $\pi_{\text{ref}}$, preventing attention disruption and catastrophic bleed.

---

## 3. Exact Reward Specification (`reward_symbolic.py`)

Every completion $y$ (decoded with `skip_special_tokens=False`, chat EOS stripped) is parsed into a symbolic reasoning segment $y_{\text{sym}}$ and a concise trailing NL answer $y_{\text{nl}}$ (supporting both direct `<|s_qed|>` separation and Qwen3.5 `<think>...</think>` wrapping).

### Scalar Reward Formula
$$R(x, y) = \text{clip}_{[-0.5,\, 1.0]}\!\Big(\text{cap}_{\text{ans}}\big(0.35\,s_{\text{ans}} + 0.40\,s_{\text{proc}} + 0.10\,s_{\text{fmt}} + 0.15\,s_{\text{comp}} - P_{\text{bypass}} - P_{\text{hall}} - P_{\text{spam}}\big)\Big)$$

where $\text{cap}_{\text{ans}}(r) = \min(r, 0.25)$ whenever the final answer is wrong (`ans_correct == False`), preventing the policy from farming format/partial-step reward without solving the task.

| Component | Weight / Range | Exact Definition | Purpose |
|---|---:|---|---|
| **$s_{\text{ans}}$** (`answer_score`) | **$+0.35$** (`[0, 1]`) | `1.0` if extracted NL answer matches `gold` AND agrees with `<|s_ans|>` (if present); `0.5` if NL answer matches `gold` but disagrees with `<|s_ans|>`; `0.0` if wrong. | Rewards solving the NL task and enforces symbolic→NL faithfulness. |
| **$s_{\text{proc}}$** (`process_score`) | **$+0.40$** (`[0, 1]`) | Largest single weight. Deterministic family verifier (below). Zeroed whenever `<|s_ans|>` contradicts the NL answer. | Makes **valid, premise-faithful symbolic computation** the primary source of reward. |
| **$s_{\text{fmt}}$** (`format_score`) | **$+0.10$** (`[0, 1]`) | Sum of four `0.25` checks: (1) opens with a meta-token within first 24 chars of $y_{\text{sym}}$ (no English preamble), (2) uses $\ge 2$ unique meta-tokens including $\ge 1$ domain operator, (3) closes cleanly with `<|s_ans|> <val>` and `<|s_qed|>`/`<|s_end|>`, (4) concise NL answer (`1..40` words). | Clean Mode-1 NL-in → symbolic → NL-out contract. |
| **$s_{\text{comp}}$** (`compactness_score`) | **$+0.15$** (`[0, 1]`) | **Gated on $s_{\text{proc}} \ge 0.5$** (else `0.0`): $0.5 \cdot \text{sym\_density} + 0.5 \cdot \text{len\_eff}$, where $\text{sym\_density} = \text{clip}_{[0,1]}(1 - 2.5 \cdot \text{prose\_frac})$ penalizes English filler words inside $y_{\text{sym}}$, and $\text{len\_eff} = 1$ for $L \le 1.6 L_{\text{gold}}$ decaying linearly to $0$ at $4.8 L_{\text{gold}}$. | Rewards dense, compact symbolic traces over verbose hybrid prose, without rewarding short wrong guesses. |
| **$P_{\text{bypass}}$** (`bypass_penalty`) | **$-0.30$** (`[0, 0.30]`) | If `n_meta < 3` and `full_words >= 18`, OR (`s_proc < 0.2` and `n_prose >= 22`): $\min(0.30, 0.15 + 0.002 \cdot \max(\text{full\_words}, \text{n\_prose}))$. | Actively suppresses plain-English CoT bypass even when the English answer is right. |
| **$P_{\text{hall}}$** (`hallucination_penalty`) | **$-0.20$** (`{0, 0.20}`) | Triggered on any hallucinated edge/premise, arithmetic evaluation mismatch, ungrounded constant fabrication, tampered input set, violated topological/ordering constraint, or `<|s_ans|>`/NL contradiction. | Kills lucky-guess / decorative-symbol trajectories. |
| **$P_{\text{spam}}$** (`spam_penalty`) | **$-0.35$** (`[0, 0.35]`) | `+0.25` for $\ge 3$ literally adjacent identical meta-tokens (`<|s_step|> <|s_step|> <|s_step|>`); `+0.15` for `n_meta > 3.5 * gold_meta + 25`; `+0.25` for 4-gram repetition ratio `> 0.45` (capped at `0.35`). | Prevents token-stuffing and degenerate repetition loops. |

### Per-Family Process Verifiers ($s_{\text{proc}}$)
1. **Logic (`eval/symbolic.py` + Z3):** Extracts `<|s_impl|>` edges from `<|s_chain|> ... <|s_end|>` (ignoring `<|s_given|>`/`<|s_query|>` headers). Calls `verify_symbolic_chain(facts, steps, start, target)` and `entails(facts, (start, target))` via Z3. For `logic_negation`, verifies the positive chain to `mid`, checks citation of `<|s_not|>`/`<|s_disjoint|>`, and verifies disjointness via Z3 `unsat`. For negative binary entailment, checks zero hallucinated edges, connected prefix from `start`, `<|s_nentails|>`, and Z3 `not entails`. Dense partial credit (`<= 0.35`) is given *only* for a real-premise connected prefix from `start` with zero hallucinations.
2. **Arithmetic (Safe AST Evaluator + Grounding):** Splits statements at parenthesis-depth-0 `<|s_sep|>`, converts meta-token operators (`add, sub, mul, div, mod, pow, neg, abs, sqrt, gcd, lcm, min, max, sum, prod, fact`) into a whitelisted Python AST evaluated over exact `Fraction`/`int`. Every `<|s_step|>` equation must evaluate identically to its claimed RHS, use $\ge \text{min\_steps}$ steps, ground literals in prompt numbers (anti-fabrication), and terminate at `gold == <|s_ans|>`.
3. **Set Algebra (Exact `frozenset` Re-execution):** Seeds `env` with ground-truth input sets from `verifier["sets"]` (flagging `tampered=True` if `<|s_given|>` alters any input set!), re-executes every step (`union, inter, diff, symdiff, card, powerset, cartesian, subset, superset, disjoint, in, notin, sum`) exactly, and verifies the final step matches `gold` and `<|s_ans|>`.
4. **Graph (Edge Faithfulness + Optimality + Z3):**
   - *Shortest / weighted path:* Every edge in *every* emitted `<|s_chain|>` must belong to `verifier["edges"]` (zero hallucinated edges); at least one Z3-verified connected `src -> dst` chain (`verify_symbolic_chain`) must achieve optimal hop count / Dijkstra cost; any weight-sum arithmetic step is AST-verified.
   - *Unique topological order:* Emitted `<|s_chain|>` must be a complete permutation of `nodes`, verified by Z3 `Int` precedence constraints (`pos[u] < pos[v]` for all edges), with `seq[pos - 1] == target_node`.
5. **Ordering (Z3 Constraint Satisfaction):** Extracts descending `<|s_gt|>` (or reversed `<|s_lt|>`) `<|s_chain|>`, verifies complete permutation of all entities, verifies 100% of clues (`above`, `adj_above`, `pos`, `not_extreme`, `between`) via Z3 `Int` constraints, and checks `seq[pos - 1] == target_entity`.

### Verified Behavioral Separation (Measured via `python reward_symbolic.py`)
| Completion Archetype | $s_{\text{ans}}$ | $s_{\text{proc}}$ | $s_{\text{fmt}}$ | $s_{\text{comp}}$ | Penalties | **Measured $R$** |
|---|---:|---:|---:|---:|---:|---:|
| Verified symbolic + concise NL (or `<think>`-wrapped) | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | **`+1.000`** |
| Constraint violation / bad intermediate step + lucky answer | 1.00 | 0.00–0.15 | 0.75–1.00 | 0.00 | `-0.20` | **`+0.250–0.290`** |
| Hallucinated premise/edge + lucky right answer | 1.00 | 0.00 | 1.00 | 0.00 | `-0.20` | **`+0.250`** |
| Faithful partial symbolic prefix, wrong answer | 0.00 | 0.175 | 1.00 | 0.00 | 0.00 | **`+0.170`** |
| Valid chain, `<|s_ans|>` contradicts NL answer | 0.50 | 0.00 | 1.00 | 0.00 | `-0.20` | **`+0.075`** |
| Plain-English NL-bypass + right answer | 1.00 | 0.00 | 0.00 | 0.00 | `-0.30` | **`+0.050`** |
| Meta-token spam / repetition loop | 0.00 | 0.00 | 0.25 | 0.00 | `-0.425` (cap `-0.35`) | **`-0.175`** |

This guarantees a **+0.75 margin** between genuine symbolic reasoning (`1.00`) and hallucinated/decorative symbols (`0.25`), and a **+0.95 margin** over correct-answer English bypass (`0.05`).

---

## 4. Task Design for Symbolic Necessity (`build_rlvr_tasks.py`)

To prevent the model from shortcutting in NL, every task family in `data/rlvr_tasks.jsonl` (~2,000 verified tasks; 400 per family) is constructed in the **high-hop / high-branching regime** where prose bloats and slips while meta-token notation stays compact (~30–65 tokens):

| Family | Count | Subfamilies & Structure | Why NL Fails & Symbols Win |
|---|---:|---|---|
| **Logic** | 400 | `logic_mc_deep` (200, depth 6–14 + 6–10 distractors + 5–9 branches, 6 options), `logic_binary` (100, depth 5–13 pos/neg), `logic_negation` (100, depth 5–11 + `No mid is target`) | Natural CoT gets 3.4% on deep branching nonce graphs due to re-reading and truncation; `<|s_chain|>` forward chaining solves in ~20 tokens. |
| **Arithmetic** | 400 | `arith_pipeline` (150, 5–7 chained ops with `//`, `%`, `abs`), `arith_modular` (100, 3-way `lcm`/`gcd` + offset + `mod`), `arith_state_trace` (80, register pipeline with `min`/`max`/`abs`/`mod`), `arith_composite` (70, 3-stage `f(g(h(x)))`) | Compounding 5–7 dependent register states causes prose slip errors; SSA symbolic assignments expose every intermediate state for exact AST verification. |
| **Set** | 400 | `set_multi_op_card` (260, 3–4 chained ops on sets of size 5–9: cardinality, `|P(X)|+|X×Y|`, element sum), `set_relation` (140, 2–3 chained ops + `subset`/`disjoint` Yes/No) | Tracking 3–4 sets of 6–9 integers through `union`/`diff`/`symdiff` in English prose drops/duplicates elements; symbolic set steps execute cleanly in 4 lines. |
| **Graph** | 400 | `graph_shortest_path` (150, 8–12 nodes, competing routes + decoy cycles), `graph_weighted_path` (130, 6–9 nodes DAG where fewest hops $\neq$ lowest cost), `graph_topo_pos` (120, 6–8 stages with Z3/Kahn-unique topological order) | Shuffled 12–20 edge lists trigger prose backtracking and edge hallucinations; `<|s_chain|>` forces explicit real-edge paths verified by BFS/Dijkstra/Z3. |
| **Ordering** | 400 | `ordering_rank` (400, 6–8 entities across 8 fresh non-BBH domains—geological strata, orbital satellites, glaciers, barges, radio dishes, conifers, hydrothermal vents, acoustic bells—with `above`, `adj_above`, `pos`, `not_extreme`, `between`, **Z3-verified unique order**) | Directly targets BBH-style multi-constraint deduction (where `diverse_5fam` gained +30pp) with zero BBH entity/template overlap. |

**Contamination & Split Hygiene:**
- Every prompt is checked via `build_mode1_traces.is_contaminated()` against `build_mode1_traces.fingerprint_set()` augmented with local cached GSM8K, LogiQA, and HumanEval (**86,586 benchmark fingerprints**, 0 contaminated items kept).
- Every task's canonical `gold_trace` is verified through `reward_symbolic.score_completion()` at build time (`reward >= 0.90`, `process_score == 1.0`). Across all 2,000 generated tasks (`data/rlvr_tasks.jsonl`, built in 24.2s, 0 unknown meta-tokens, 0 contaminated, 0 failures): verified gold traces score `min=0.963 / mean=0.999`, whereas correct-answer English bypass scores `mean=-0.041 / max=0.052` (graded at **1.4 ms/call** including Z3).
- Stratified into **`coldstart` (299 tasks, ~15%)**, **`rlvr_train` (1,501 tasks, ~75%)**, and **`rlvr_val` (200 tasks, 10%)**, each across `medium` (600, 30%), `hard` (902, 45%), and `extreme` (498, 25%) difficulty tiers.

---

## 5. Training Algorithm Choice: ReST-EM+ (Primary) vs. Hook-Safe Dr. GRPO

| Criterion | Vanilla STaR / RFT | **ReST-EM+ (RFT + SimPO-lite)** *(Primary)* | **Hook-Safe Dr. GRPO** *(A10G Upgrade)* |
|---|---|---|---|
| **Negative gradient on NL-bypass & hallucinations?** | No (positive-only; slow to suppress English prior) | **Yes** — paired contrastive loss on same-prompt `(winner, bypass/hallucinated loser)` | **Yes** — group-relative negative advantage $A_i < 0$ on every failed rollout |
| **Fits 8GB RTX 4070 / 16GB Kaggle T4?** | Yes (<7 GB VRAM) | **Yes (<7.5 GB VRAM)** — decoupled rollout & update, **no reference model in VRAM** | Tight/OOM on 8GB; **fits 24GB Modal A10G** ($G=6$–$8$, `max_new=384`) |
| **Meta-token `new_rows` hook compatibility** | Native (`train_metatoken.py`) | **Native** — reuses exact `emb_hook`/`head_hook` | Needs ~120-line custom PyTorch loop (avoids TRL `GRPOTrainer` hook conflicts) |
| **Sample efficiency** | Moderate | **High** (100% of winners + hard-negative pairs used) | High (fully online policy gradient) |

### Primary Algorithm: Iterative ReST-EM+ (Reward-Filtered RFT + Contrastive Hard Negatives)
In each RLVR round $t = 1, \dots, 4$:
1. **On-policy rollout (eval mode, KV cache enabled, `skip_special_tokens=False`):** For each bare-NL prompt $x \in \mathcal{D}_{\text{train}}^{(t)}$, sample $K$ completions ($K=4$ on 8GB, $K=6$ on T4, $K=8$ on A10G) at temperature $T = 0.8$, top-$p = 0.95$, `max_new_tokens = 384`.
2. **Deterministic grading:** Score all $K$ rollouts with `reward_symbolic.score_completion(prompt, y, task)`.
3. **Buffer construction:**
   - **Positive buffer $\mathcal{B}^+$:** Keep the highest-reward verified rollout $y^+$ per prompt with $R(x, y^+) \ge 0.85$ (strictly guaranteeing `ans_correct=True`, `process_score >= 0.85`, zero hallucinations, compact symbolic trace).
   - **Contrastive pair buffer $\mathcal{B}^{\pm}$:** Whenever a prompt yields BOTH a winner $y^+$ ($R \ge 0.85$) AND a hard negative $y^-$ ($R \le 0.30$ — prioritizing **NL-bypass** and **hallucinated-chain** rollouts!), add $(x, y^+, y^-)$.
   - **Anti-bleed anchor $\mathcal{B}_{\text{nl}}$ (10% of update steps):** Mix 10% verified concise general-NL replay (or anchor KL) so standard non-symbolic QA stays anchored.
4. **Update step (1 epoch over $\mathcal{B}^+ \cup \mathcal{B}^{\pm} \cup \mathcal{B}_{\text{nl}}$, `lr_lora = 1e-5`, `lr_emb = 2e-5`):**
   $$\mathcal{L}_{\text{ReST-EM+}}(\theta) = \underbrace{\mathcal{L}_{\text{NLL}}(\theta; x, y^+)}_{\text{reinforce verified symbolic}} \;+\; \lambda_{\text{pref}} \underbrace{\Big[-\log \sigma\!\Big(\beta_{\text{sim}}\big(\bar{\ell}_\theta(y^+ \mid x) - \bar{\ell}_\theta(y^- \mid x) - \gamma\big)\Big)\Big]}_{\text{SimPO-lite: actively suppress NL-bypass \& hallucinated chains}}$$
   where $\bar{\ell}_\theta(y \mid x) = \frac{1}{|y|}\sum_{j=1}^{|y|} \log \pi_\theta(y_j \mid x, y_{<j})$, $\lambda_{\text{pref}} = 0.5$, $\beta_{\text{sim}} = 2.0$, and margin $\gamma = 0.5$. Because SimPO is length-normalized and reference-free, it requires **no second copy of the 4B model in VRAM** while giving direct negative gradients against English bypass and hallucinated steps!

### 24GB A10G Upgrade: Hook-Safe Dr. GRPO
Once Stage-1 symbolic adoption exceeds 35% on `rlvr_val`, Modal A10G can run fully online **Dr. GRPO** (Liu et al., 2025 — GRPO without the std-division / response-length bias) using $G = 6$ rollouts per prompt, unbiased group advantage $A_i = R_i - \frac{1}{G}\sum_j R_j$, PPO clip $\epsilon = 0.2$, and explicit token-level KL penalty $\beta_{\text{KL}} = 0.04$ against the frozen Stage-1 adapter (computed cheaply by calling `model.disable_adapter()` + restoring frozen Stage-1 `new_rows`—zero extra model weights in VRAM!).

---

## 6. Three-Stage Curriculum: Bridging Mode-2 → Mode-1

Jumping straight from random `new_rows` to RLVR on bare NL prompts fails because initial symbolic pass@$K$ is 0% (zero reward signal). Jumping straight to Mode-1 SFT for 3 epochs overfits to train loss 0.01 without generalizing. The 3-stage curriculum closes the Mode-2 → Mode-1 gap cleanly:

| Stage | Data & Prompt Framing | Objective & LR | Stop Condition (Crucial!) | Role |
|---|---|---|---|---|
| **Stage 0: Mode-2 Format Cold-Start** | `coldstart` split (300 tasks) using `messages_mode2` (explicit symbolic trigger) + 300 clean Mode-2 logic traces | SFT (1 epoch only), **`lr_emb = 3e-4`**, `lr_lora = 5e-5` | Stop when train loss hits **0.25–0.35** (never 0.01!). Target: >75% `rlvr_val` symbolic validity under Mode-2 prompt. | Carves clean representations for the 95 new meta-tokens and teaches exact grammar without memorizing surface templates. |
| **Stage 1: Mode-1 Prompt-Annealing Bridge** | Same 300 `coldstart` tasks annealed across 3 mixtures: 30% `messages_mode2`, 30% lightweight system hint (`SYS_MODE2` + bare `prompt`), 40% pure Mode-1 (`SYS_MODE1` + bare `prompt`) | SFT (1 epoch), `lr_emb = 1e-4`, `lr_lora = 2e-5` | Target: **$\ge 35\%$ pass@6 verified symbolic rate** on `rlvr_val` using **bare Mode-1 NL prompts** (`SYS_MODE1`). | Transfers the symbolic trigger from explicit Mode-2 instructions to bare NL prompts while keeping the policy plastic for RLVR. |
| **Stage 2: On-Policy RLVR (Bare Mode-1 NL Only)** | `rlvr_train` (1,500 bare-NL tasks, `SYS_MODE1` only): Round 1 = `medium` (450), Round 2 = `medium+hard` (1,125), Rounds 3–4 = all (`medium+hard+extreme`, 1,500) | ReST-EM+ (3–4 rounds) or Dr. GRPO (1–2 epochs), `lr_emb = 2e-5`, `lr_lora = 1e-5` | Early-stop on `rlvr_val` verified symbolic accuracy & BBH bleed probe (`n=30`, must stay within `-2pp` of base). | Converts symbols into the model's **preferred, self-generated reasoning policy** on novel NL questions. |

**Mandatory Chat-Template Rule (Qwen3.5 vs. Qwen3-4B):**
- On **`Qwen/Qwen3-4B-Instruct-2507`**: chat template has no `<think>` tag (`<|im_start|>assistant\n`). Train and eval directly on `<symbolic><|s_qed|>\n<NL>`.
- On **`Qwen/Qwen3.5-4B`**: **never mix** empty `<think>\n\n</think>` in training with `enable_thinking=True` at eval. Either (a) wrap every symbolic block **inside** `<think>\n<symbolic>\n</think>\n<NL>` (making meta-tokens the literal internal thinking channel!) and use `enable_thinking=True` everywhere, or (b) pass `enable_thinking=False` at both train and eval.

---

## 7. Base Model & Parameter Isolation Choice

### Base Model: `Qwen/Qwen3-4B-Instruct-2507` (Primary) vs. `Qwen/Qwen3.5-4B` (Secondary)
- **Primary: `Qwen/Qwen3-4B-Instruct-2507`.** Proven SFT-robust in this repository (`diverse_5fam`: **+17.6 pp Big-5**, zero catastrophic bleed), uses standard Transformer SDPA/FlashAttention (5–10× faster rollout generation than Qwen3.5's pure-PyTorch GDN fallback since `fla` kernels emit NaNs), has no `<think>` template conflict, and runs cleanly across 8GB local 4-bit, 16GB T4 fp16, and 24GB A10G bf16.
- **Secondary: `Qwen/Qwen3.5-4B`.** Viable on Modal A10G *only* after applying the `<think>`-wrapped symbolic alignment above and keeping `torch.cat` in `head_hook`.

### Isolation Architecture: `new_rows` (95 unique tokens) + MLP-Only LoRA (`r=8`)
Grounded directly in `results/metatoken_findings.md`:
- **Base embeddings & existing `lm_head` rows: 100% FROZEN.** Zero bleed from new tokens alone (BBH 62% vs. 60% base). Only the $95 \times d$ `new_rows` parameter is trained via sync-free `emb_hook` and autograd-safe `head_hook`.
- **Attention (`q_proj, k_proj, v_proj, o_proj`): FROZEN.** Attention LoRA was the primary source of catastrophic bleed (BBH 60→30%, garbage token loops) and memorization (36% skill). Pretrained attention already performs general entity copying and multi-hop lookup.
- **MLP (`gate_proj, up_proj, down_proj`): LoRA `r=8`, `lora_alpha=16`, `dropout=0.0`.** Achieved **100% held-out symbolic generalization** on Mode-2 while cutting bleed sharply. Under on-policy RLVR (which preserves base policy entropy via KL / ReST-EM+ anchor instead of off-policy teacher cross-entropy), MLP-only LoRA provides the exact capacity needed to map `new_rows` to symbolic transitions and trigger symbolic entry from NL without touching attention heads.
- **Escalation rule:** Do *not* switch to full LoRA upfront. Only if Stage-2 `rlvr_val` symbolic adoption plateaus below 70% on Qwen3-4B with zero bleed, test MLP `r=16` first before touching `o_proj` (`r=4`).

---

## 8. Success Criteria (Go / No-Go Gates)

Before running a full `n=150` Big-5 evaluation, the Stage-2 checkpoint must clear all four gates on held-out bare-NL prompts (`rlvr_val`, `n=200`, `SYS_MODE1`, greedy decoding):
1. **Symbolic Adoption Rate $\ge 85\%$:** Fraction of bare-NL completions opening cleanly in meta-tokens (`opens_symbolic=True`, `n_meta >= 4`). *(Directly measures fixing the 0/6 Mode-1 failure.)*
2. **Z3 / Exact Process Faithfulness $\ge 80\%$:** Fraction of completions with `process_score == 1.0` and `ans_correct == True` (zero hallucinated edges/arithmetic errors).
3. **NL-Bypass Rate $\le 5\%$** and **Token Compression $\ge 4\times$** vs. base model natural CoT on `rlvr_val`.
4. **Zero Catastrophic Bleed + Positive Transfer:** On `n=50` hard benchmarks (`seed=999`), BBH $\ge$ base, Disjunctive OOD (untrained logic family!) improves over base, and Big-5 overall exceeds base with no category dropping $> 3$ pp.
