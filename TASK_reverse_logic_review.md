# Independent Research Critique: "Reverse Logic" in Symbolic RLVR + Halting-Loop Training

**CRITICAL CONSTRAINTS:**
- **Design & critique ONLY.** Do **NOT** edit or create any code/data files, and do **NOT** run any GPU/training commands (the local RTX 4070 is actively finishing a benchmark).
- You may read workspace files (e.g. `reward_symbolic.py`, `train_halting.py`, `stopper_lab/DESIGN.md`, `results/`) if you want to verify details, then respond directly with your concise, hard-nosed independent evaluation.

---

## 1. Project Context & Verified Results (LogiDense-FR, Qwen3-4B-Instruct-2507)

We train a **mode-gated native-vocab symbolic LoRA** (`r=16`, `ALL_LINEAR`) on `Qwen/Qwen3-4B-Instruct-2507`. General queries route to frozen base via `disable_adapter()` (`0.0 pp` bleed by construction). Formal queries trigger compact symbolic CoT (`GIVEN: / STEP: / CASE: / => ANS: ... CHECK: TRUE FINAL`) verified by a Z3/AST/frozenset soundness checker (`reward_symbolic.py` / `verify_soundness.py`).

### Verified Baseline & Stage-H1 Overnight Pilot (`adapters/native_mg_halt_local_v1/final`)
- **Prior single-pass RLVR (`native_mg_v2_final`, Big-5 `n=150` transfer):**
  Base `65.5%` → `73.7%` (**`+8.3 pp`**): `code_creation +17.3 pp`, `bbh +12.7 pp`, `math_bench +8.7 pp`, `mmlu_pro +4.7 pp`, `arc -2.0 pp`.
- **Stage H0 → Stage H1 local pilot** (2 rounds × 100 tasks × K=4, 50/50 verifier dropout, asymmetric stopping reward, KL `beta=0.04`, 1-token BCE calibration `lam_cal=0.20`, decoupled SimPO, 4-bit NF4, 31 grad steps):
  - **Single-pass `val_eval@512` (`n=200` halting tasks, H0 → H1):**
    - `ans_correct`: `61.5% → 64.5%` (**`+3.0 pp`**)
    - `process_valid`: `31.0% → 43.0%` (**`+12.0 pp`**)
    - `halluc_rate`: `59.0% → 47.0%` (**`-12.0 pp`**)
    - Weakest subfamilies on H1 (`process_valid`): `arith_composite` **16.7%** (1/6), `ordering_rank` **21.2%** (7/33), `graph_weighted_path` **27.3%** (3/11), `arith_state_trace` **28.6%** (2/7), `logic_binary` **37.5%** (3/8), `arith_pipeline` **38.5%** (5/13), `graph_shortest_path` **41.7%** (5/12), `disjunctive_case` **45.5%** (15/33).
    - Strongest subfamilies: `logic_mc_deep` **70.6%**, `logic_negation` **62.5%**, `set_relation` **58.3%**, `set_multi_op_card` **54.5%**, `graph_topo_pos` **50.0%**, `arith_modular` **50.0%**.
  - **Paired native in-turn halting eval (`n=60` hard/extreme, seed 999, H0 → H1):**
    - `pass1_acc`: `55.0% → 60.0%` (**`+5.0 pp`**)
    - `verif loop_valid`: `36.7% → 46.7%` (**`+10.0 pp`**)
    - **Problem 1:** `verif delta_pp = -5.0 pp` (`C→W = 10.0%` [6/60], `W→C = 5.0%` [3/60]) — `evaluate_halting` scores `rounds[-1]` without Best-of-Rounds retention, and strict Z3 hard-vetoes overwrite some right-answer R1s.
    - **Problem 2:** `blind delta_pp = -3.33 pp` (`W→C = 0%`, `prem_wrong_halt = 62.5%`, `mean_T` collapsed `2.18 → 1.37`) — Thinker's own `CHECK:` fork suffers actor-critic confirmation bias.
  - **External multi-turn `loop_probe.py` (`n=60` hard/ext, Best-of-Rounds + Z3 critique):** `pass@1 63.3% → loop@4 66.7%` (**`+3.3 pp`**, `0` spam aborts; `arithmetic +10pp`, `ordering +10pp`).
  - **Transfer sanity (`n=50`, cached base):** `bbh +2.0 pp` (78%), `math_bench +12.0 pp` (42%), `code_creation +8.0 pp` (88%) → **`+7.3 pp` overall**.

### Verified Stopper Lab Results (Decoupled Inner Stopper on top of H1 `final`, Zero Z3 at Test Time)
A parallel track (`stopper_lab/`) decoupled the **Thinker** (`native_mg_halt_local_v1/final`) from a lightweight **Inner Stopper** trained with pure supervised losses (470 train rounds, 160 val rounds, 4 tapped hidden layers + 5 logit/trajectory dynamics + Z3 step labels + Best-of-Rounds):
- **Offline blind AUROC (`rlvr_val`, zero Z3):**
  - **`step_tx_multimax` (Candidate A, 2.36M params, 1.23 ms/chk):** **`0.8310`** (`Ans-AUROC 0.8675`, `ECE 0.1679`, `Pre-ANS AUROC 0.8357`, `Step-Loc Top1 0.2427`)
  - `multimax` (0.73M): `0.8261` | `mlp_last` (1.39M): `0.7987` | `h1_self_fork` (0): `0.7737` | `kv_cross_attn` (4.8M): `0.7677` | `lora_stopper` (17.2M, 376ms): `0.6974`
- **Per-family blind AUROC of `step_tx_multimax`:**
  - Strong: `ordering = 1.0000`, `set = 0.9038`, `logic = 0.8958`
  - Weak / blind spots: **`disjunctive = 0.6032`**, **`arithmetic = 0.6958`**, `graph = 0.7677`
- **Live blind `loop@4` (`n=60` hard/ext, zero Z3, shared greedy Round 1 + Best-of-Rounds):**
  - `h1_self_fork`: `61.7% → 60.0%` (`-1.67 pp`, `W→C 0.0%`, `C→W 1.7%`, `mean_T 1.18`)
  - **`cand_a_step_tx`**: **`61.7% → 65.0%` (`+3.33 pp`, `W→C 5.0%` [only 3 of 23 wrong R1s fixed!], `C→W 1.7%`, `mean_T 2.65`)**
  - `cand_a_pre_ans` (`n=30`): `60.0% → 60.0%` (`0.0 pp`, `0% C→W`, `14` pre-ANS cuts)
  - `cand_b1_kv_xattn`: `61.7% → 60.0%` (`-1.67 pp`, `C→W 5.0%`, `W→C 3.3%`, `mean_T 2.65`)
  - *(Mode 5 `cand_b2_lora_stopper` is still finishing.)*

---

## 2. The Core Question to Critique

The user asks: **"Maybe we need to train on reverse logic in symbolic training — is that a good or bad idea, and what is the best next move?"**

Please give an independent, skeptical, deeply technical assessment answering these 4 questions:

1. **Evaluate all 4 flavors of "reverse logic" in symbolic training** (be blunt — tell us what works, what is hype/trap, and why):
   - **(a) Post-draft Reverse Verification (`Forward CoT → ANS → VERIFY: back-substitute ANS into premises / inverse ops / test ¬ANS → CHECK:`)** — used either on every draft or specifically on Round 2+ when Candidate A triggers `CONTINUE`.
   - **(b) Verifiable Inverse / Abductive Tasks** (`Output + Ops → Initial State`, contrapositive `¬Q → ¬P`, "which premise fails?").
   - **(c) Goal-Directed Backward Chaining (`GOAL ← SUBGOAL ← PREMISE`)** during derivation.
   - **(d) Answer-first reversed traces** (`ANS` before reasoning).
2. **Opportunity-Cost Comparison — Is Reverse Logic actually the #1 highest-ROI next move right now?**
   Look carefully at our two exposed bottlenecks:
   - Candidate A (`step_tx_multimax`) catches errors (`AUROC 0.831`, `mean_T 2.65`) and ALREADY unlocked `+3.33 pp` blind loop gain, **but**:
     1. Thinker only repairs **`3 / 23` wrong R1s (`W→C = 5.0%`)** when told `CONTRA: recheck step k`!
     2. Candidate A's blind spots are **`disjunctive` (`0.603`)** and **`arithmetic` (`0.696`)**, and `Step-Loc Top1` is only `24%`.
     3. Single-pass `process_valid` on `ordering_rank` (`21.2%`), `graph_weighted_path` (`27.3%`), and `arith_composite/state_trace` (`16.7–28.6%`) is still low (and `47%` hallucination rate overall).
   Rank the **top 4 candidate next moves** (including reverse-logic variants AND non-reverse alternatives like: better Round-2 repair/backtracking RLVR, scaling Candidate A stopper data/localization, fixing forward DSL/curriculum on weak families, Best-of-N reranking with Candidate A, or scaling H1 to bf16 on a bigger GPU). Be explicit if a non-reverse move beats reverse logic!
3. **Hidden Failure Modes & Verifier/Reward-Hacking Traps:**
   What could go subtly wrong if we train on reverse logic (e.g., symbolic verifier mismatch, token-budget blowup on 8 GB `max_len=1280`, sycophantic fake `VERIFY: OK` rubber-stamping, hurting `pass@1` or general-domain transfer on `math_bench`/`code_creation`)?
4. **Smallest Falsifiable 1-Night Experiment (8 GB RTX 4070 Laptop):**
   Propose the single highest-signal, lowest-risk experiment we can run next (exact scope, metric targets, and clear Kill / Go criteria).

Keep your response sharp, structured, and concrete (~600–1,000 words). Do not fluff.
