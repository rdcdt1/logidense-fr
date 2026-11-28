# LogiDense-FR: Executable Trained-Halting-Loop Implementation Plan

**Author:** Gemini 4 Neon · **Date:** 2026-11-24 · **Repo Root:** `C:\Users\Iphone\logidense-fr`  
**Targets:** `Qwen/Qwen3-4B-Instruct-2507` (primary, `native_mg_v2_final` active checkpoint) + `Qwen/Qwen3.5-4B` (hybrid GDN vocab/cache compatible)

> **Urgent Discovery Grounding This Plan (Verified Against `data/rlvr_tasks_native_v2.jsonl`):**  
> Measuring token lengths of all 2,400 native stepwise v2 gold traces exposed a **major silent truncation bottleneck** in both [modal_rlvr_mg_v2.py](file:///C:/Users/Iphone/logidense-fr/modal_rlvr_mg_v2.py#L53) and the currently running [modal_rlvr_qwen35_native.py](file:///C:/Users/Iphone/logidense-fr/modal_rlvr_qwen35_native.py#L58): both set `--max-new 256`, yet **21.9% (525/2,400)** of v2 golds — and **20.5% (41/200)** of `rlvr_val`, including **100% (11/11) of `graph_weighted_path`** and **63.6% (21/33) of `ordering_rank`** — exceed 256 tokens (`ordering` p50=292, p90=445; `graph_weighted` p50=357, p90=435). Equally critical: **98.8% (2,370/2,400)** of native v2 single-round traces exceed 96 tokens, so `max_round_tokens` **must** be sized for native stepwise traces (384/256), not old 96-token meta-token teleports. This directly shapes Sections 1, 4, and 5 below.

---

## 1. Forensic Diagnosis of Naive Loop Failure & Minimal Probe Fix

### 1.1 Exact Transition Breakdown Across All Four `loop_probe` Runs
Re-scoring all four `results/loop_probe_*.jsonl` logs (`n=60` hard/extreme = 34 `hard`, 26 `extreme`; `T_max=4`) exposes why the naive loop failed **worse** at higher skill:

| Checkpoint | Mode-2 Val Validity | `loop_probe` `pass@1` | `loop@4` | Δ (pp) | `p1_sound` → `loop_sound` | `C → W` (Broken!) | `W → C` (Fixed!) | `p1 Correct & Unsound` → Broken | `W_sound` (FP) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_kl_v2` | 0.545 | 61.7% (37/60) | 53.3% (32/60) | **-8.3pp** | 24 → 26 (+3.3pp) | **6** | **1** | 13 → **6 (46%)** | 0 |
| `native_mg` | 0.535 | 53.3% (32/60) | 36.7% (22/60) | **-16.7pp** | 19 → 21 (+3.3pp) | **12** | **2** | 13 → **12 (92%)** | 0 |
| `native_mg_v2` | 0.580 | 60.0% (36/60) | 38.3% (23/60) | **-21.7pp** | 22 → 22 (+0.0pp) | **14** | **1** | 14 → **14 (100%)** | 0 |
| `native_mg_v2_final` | 0.615 | 58.3% (35/60) | 38.3% (23/60) | **-20.0pp** | 21 → 23 (+3.3pp) | **13** | **1** | 14 → **13 (93%)** | 0 |

Per-family breakdown on `native_mg_v2_final` ([loop_probe_mg_v2_final.jsonl](file:///C:/Users/Iphone/logidense-fr/results/loop_probe_mg_v2_final.jsonl)):
- `graph`: `p1_c=8/12`, `p1_s=2/12`, **`C_unsound=6 → C->W=6`** (all 3 correct `graph_weighted_path` items + 3 other graph items were broken!), `W->C=1` (`rlvr-graph-topo-99`).
- `set`: `p1_c=8/12`, `p1_s=5/12`, **`C_unsound=3 → C->W=3`**, `W->C=0`.
- `ordering`: `p1_c=3/12`, **`p1_s=0/12`**, `C_unsound=3 → C->W=2` (only 1 kept via repair on pass 3), `W->C=0`.
- `arithmetic`: `p1_c=6/12`, `p1_s=5/12`, `C_unsound=1 → C->W=1`, `W->C=0`.
- `logic`: `p1_c=10/12`, `p1_s=9/12`, `C_unsound=1 → C->W=1`, `W->C=0`.

### 1.2 Five Verified Root Causes in Repo Code
1. **Strict `process_score == 1.0` + No Best-Draft Retention ([verify_soundness.py:19-22](file:///C:/Users/Iphone/logidense-fr/verify_soundness.py#L19-L22), [loop_probe.py:67-82](file:///C:/Users/Iphone/logidense-fr/loop_probe.py#L67-L82)):**  
   Any imperfect-but-correct draft (`n_valid < min_steps`, suboptimal valid graph route, minor format gap, or 256-token truncation before `QED`) gets `sound=False` and enters the loop. `loop_probe.py` unconditionally overwrites `comp` with the last round ($t=4$) even when round 4 stays unsound — destroying **13/14 (93%)** correct-but-unsound pass-1 drafts on `native_mg_v2_final`.
2. **Malformed Assistant-Turn English Critique Explains Why Higher-Skill Mode-Gated Adapters Degrade MORE ([loop_probe.py:62-80](file:///C:/Users/Iphone/logidense-fr/loop_probe.py#L62-L80)):**  
   `base` (`apply_chat_template(..., add_generation_prompt=True)`) already ends with `<|im_start|>assistant\n`. Appending `"\n\nYour previous draft was INVALID:\n" + comp + "\nVerifier diagnosis: ..."` injects English user-style critique **inside the assistant turn**. `native_kl_v2` (trained with NL anchors + Stage-1 bare-NL annealing) tolerated this partially (`C→W = 6/13 = 46%`), whereas sharply mode-gated `native_mg*` adapters (trained strictly on `SYS_MODE2_NATIVE` symbolic traces) got knocked completely OOD and flipped **92%–100%** of flagged correct answers!
3. **`verify_soundness.py` Currently Leaks Gold AND Breaks Without Gold ([verify_soundness.py:16-18](file:///C:/Users/Iphone/logidense-fr/verify_soundness.py#L16-L18)):**  
   `t = dict(task); t.setdefault("gold", "")` does **not** strip `task["gold"]` or gold fields in `task["verifier"]` (`target`, `target_entity`, `target_node`, `opt_hops`, `opt_cost`, `entailed`). Empirically tested on `rlvr_tasks_native_v2.jsonl`: removing `task["gold"]` makes `verify_soundness()` return `sound=False` on **100% of `arithmetic` and `set` gold traces** (`last_val=55 != gold=None`). Meanwhile, keeping `task["gold"]` in `loop_probe.py` caused accidental oracle peeking (`W_sound = 0/240`).
4. **Dataset Mismatch + `--max-new 256` Truncation ([loop_probe.py:88-91](file:///C:/Users/Iphone/logidense-fr/loop_probe.py#L88-L91)):**  
   `loop_probe.py` defaulted to **v1** `data/rlvr_tasks_native.jsonl` (5 families, teleport prompts, no `disjunctive`) and `--max-new 256` even when probing `native_mg_v2*` (trained on v2 stepwise traces where `ordering` averages 312.5 tokens and `graph_weighted_path` averages 366.1 tokens). Result: `0/12` sound on `ordering` and `0/4` sound on `graph_weighted_path`.
5. **Deterministic Greedy Retries (`do_sample=False`, [loop_probe.py:48](file:///C:/Users/Iphone/logidense-fr/loop_probe.py#L48)):**  
   Zero exploration on genuine failures (`W→C = 1/25`).

### 1.3 Minimal Probe Fix (Fair Zero-Training Baseline Before Any Training)
Five surgical edits across `verify_soundness.py` (using gold-free checks added to `reward_symbolic.py`, Section 3.1) and `loop_probe.py`:

1. **Three-Tier Gold-Free Soundness (`verify_soundness.py`):**  
   Replace binary `process_score == 1.0` with a genuinely gold-free `verify_soundness(prompt, comp, task, native=True)` returning `severity ∈ {"pass", "soft", "hard"}`:
   - **`"pass"` (HALT & COMMIT):** 0 hallucinations, consistent `pred_sym`, full gold-free witness check passes (Section 3.1).
   - **`"soft"` (COMMIT, DO NOT REFINE):** 0 hallucinations, non-degenerate, consistent `pred_sym is not None`, `n_valid >= 1`, failing only soft checks (`n_valid < min_steps`, missing optional `CHECK:`, unverified auxiliary wording).
   - **`"hard"` (REFINE ONLY THESE):** `is_degenerate(comp)` OR `hallucinated == True` (invented edge, wrong AST/frozenset eq, violated ordering/topo clue, false `CONTRA`, `sym_ans != nl_ans`) OR `pred_sym is None` (truncated/missing `ANS:`) OR `n_valid == 0` (empty chain / missing `SPLIT:`/`CASE:`).
2. **Gate Refinement Strictly on `severity == "hard"` (`loop_probe.py:run_loop`):**  
   If `t == 1` and `v["severity"] in ("pass", "soft")`, **commit immediately** (`passes=1`). Eliminates the `13/14` C→W destruction by construction.
3. **Proper Multi-Turn / Native Symbolic Continuation (No Assistant-Turn Prose Injection):**  
   Replace lines 78–80 of `loop_probe.py` with a proper multi-turn conversation `[...task["messages_mode2"], {"role": "assistant", "content": comp}, {"role": "user", "content": f"CHECK: CONTRA: {v['diag']}. Re-verify the failed step above; keep your answer if valid or fix the derivation and end with => ANS: <answer> QED."}]` (or for trained halting checkpoints, in-turn native `" CHECK: CONTRA: " + v["diag"] + "\nSTEP:"`). Note the neutral *"verify or fix; keep if valid"* phrasing — never *"Your previous draft was INVALID"*.
4. **Monotonic Best-Draft Selection (Never Degrade Across Rounds):**  
   Maintain `best = (tier_rank(v), v["process_score"], -t, comp)` where `tier_rank = {"pass": 3, "soft": 2, "hard_with_ans": 1, "deg_or_no_ans": 0}`. Return `best[3]` at timeout so a bad round 4 can never overwrite a better earlier draft. If `best` is still `"deg_or_no_ans"`, fall back to `SYS_MODE1` (`disable_adapter()`).
5. **Fix Defaults + Retry Temperature:**  
   Default `--tasks data/rlvr_tasks_native_v2.jsonl` (6 families), `--max-new 512`, `t == 1` greedy (`temp=0.0`), `t >= 2` mild sampling (`temp=0.4, top_p=0.95`).

---

## 2. Synthetic Backtracking Data Specification (`build_halting_tasks.py`)

### 2.1 Native Wire Protocol & Verified Qwen3 / Qwen3.5 Tokenization
Zero new embedding rows; zero changes to `metatoken_dict.py` (`META_SET` stays 95 for legacy parity). Verified directly against local `adapters/native_mg_v2_final` (Qwen3-4B) and `adapters/qwen35_5fam` (Qwen3.5-4B):

| Wire Element | Native String | Qwen3-4B (`vocab=151,669`) | Qwen3.5-4B (`vocab=248,077`) | Control Role |
|---|---|---:|---:|---|
| **Halt / Commit** | `' FINAL'` | **1 tok (`66959`)** | **1 tok (`64697`)** | Hard `StoppingCriteria` token |
| **Halt (no space)** | `'FINAL'` | **1 tok (`98848`)** | **1 tok (`95429`)** | No-space safety match |
| **Fork Branch A (Commit)** | `' TRUE'` | **1 tok (`8214`)** | **1 tok (`7957`)** | First token after `CHECK:` on commit (`CHECK: TRUE FINAL`) |
| **Fork Branch B (Revise)** | `' CONTRA:'` | 3 toks (`[11570, 32, 25]`) | 3 toks (`[11237, 32, 25]`) | First token **`' CONTR'`** (`11570` / `11237`) is 1 token, uniquely contrasting with `' TRUE'` |
| **Round Boundary** | `'CHECK:'` | 2 toks (`[34516, 25]`) | 2 toks (`[33371, 25]`) | Triggers halt fork **only after `ANS:` has appeared in current round** |
| **Revision Opener** | `'STEP:'` | 2 toks (`[50389, 25]`) | 2 toks (`[48694, 25]`) | Opens Round $t+1$ derivation |
| **EOS / PAD** | `<\|im_end\|>` / `<\|endoftext\|>` | `151645` / `151643` | `248046` / `248044` | Always pad with `pad_token_id`, NEVER `eos_token_id` |

> **Critical Implementation Guard (Inline `CHECK:` Collision):** Existing v2 golds in `ordering`, `graph`, `set_relation`, and `disjunctive` already emit inline lines like `CHECK: pos 4 = Schist` *before* `=> ANS:`. Therefore, the canonical round boundary is **`=> ANS: <cand_t>\nCHECK:`**, and the rollout harness fires the halt fork **only when `"CHECK:"` appears after `"ANS:"` in the current round**. Never hardcode `66959`; always resolve via `resolve_halting_tokens(tok)` (Section 4.1).

**Canonical Wire Format:**
```text
# 1-Round Clean Trajectory (65% of Stage-H0 cold-start):
GIVEN: ...
STEP: ...
=> ANS: <val>
CHECK: TRUE FINAL
<Concise 1-sentence NL answer. Answer: <val>>

# 2-Round Backtracking Trajectory (35% of Stage-H0 cold-start):
GIVEN: ...
STEP: ... <1 realistic error in round 1> ...
=> ANS: <wrong_or_flawed_cand>
CHECK: CONTRA: <compact_diag>
STEP: ... <self-contained verified round-2 derivation> ...
=> ANS: <gold>
CHECK: TRUE FINAL
<Concise 1-sentence NL answer. Answer: <gold>>
```

### 2.2 Programmatic 1-Perturbation Generators (Reusing `build_stepwise_tasks.py`)
`build_halting_tasks.py` reads `data/rlvr_tasks_native_v2.jsonl` (or imports all 14 generators + `_augmented_fingerprints()` + `is_contaminated()` directly from `build_stepwise_tasks.py`) and produces `data/rlvr_tasks_halting.jsonl` (`2,400` tasks, preserving identical `coldstart=300 / rlvr_train=1,900 / rlvr_val=200` splits and `0` contamination).

For every `coldstart` and `rlvr_train` task, generate `gold_trace_1r` (replacing `QED` with `\nCHECK: TRUE FINAL`) AND (for a stratified 35% of Stage-H0 tasks, plus a held-out 100-item `corrupted_val_prefixes` calibration set from `rlvr_val`) programmatically synthesize a **verified 2-round backtracking trajectory** `gold_trace_2r` via `perturb_round1(task, rng)`:

| Family | Function in `build_halting_tasks.py` | Exact Round-1 Perturbation | Deterministic `<diag>` Emitted After `CONTRA:` | Round-2 Repair |
|---|---|---|---|---|
| **Logic** | `_perturb_logic(task, rng)` | (a) Skip 1 interior node in `CHAIN:` creating fake edge `(u, w) ∉ facts`, (b) follow a real dead-end decoy branch (`anchor -> dec1`) + wrong option, or (c) on `logic_negation`, drop `STEP: mid -> ~target` and emit `ANS: TRUE`. | `hallucinated_edge(u->w)` / `chain_endpoint_mismatch` / `missing_negation` | Full faithful `CHAIN:` + `=> ANS: <gold>\nCHECK: TRUE FINAL` |
| **Arithmetic** | `_perturb_arith(task, rng)` | Select step $k \in [1, m-1]$, perturb evaluated RHS by $\delta \in \{\pm 1, \pm 2, \pm 10\}$ (carry/off-by-one error), propagate the corrupted variable value through steps $k+1 \dots m$ so downstream lines stay locally consistent, emit corrupted `=> ANS: <bad_ans>`. | `arith_err(<var_k>)` | Full self-contained SSA trace with exact values → `=> ANS: <gold>\nCHECK: TRUE FINAL` |
| **Set** | `_perturb_set(task, rng)` | Perturb 1 intermediate set `X` or `Y` by dropping 1 true element or adding 1 false element from `1..24`, propagate into final `CARD`/`SUM`/relation check (flipping `ANS:` when possible). | `set_err(<var>)` | Exact `frozenset` recomputation → `=> ANS: <gold>\nCHECK: TRUE FINAL` |
| **Graph** | `_perturb_graph(task, rng)` | • `shortest_path`: insert 1 fake shortcut edge `(u, v) ∉ edges` in frontier + `CHAIN:` (claiming `opt_hops - 1`).<br>• `weighted_path`: take the 2-hop trap route (`src -> trap_mid -> dst`) with wrong sum (`±5`) OR hallucinated direct edge (`src -> dst`) — keeps Round 1 compact (~85 toks!).<br>• `topo_pos`: swap two prerequisite-ordered adjacent nodes `(order[i], order[i+1])` in `CHAIN:` (targeting `pos-1` when possible). | `hallucinated_edge(u->v)` / `weight_sum_err` / `topo_violates(u->v)` | Full faithful BFS / Dijkstra / Kahn trace → `=> ANS: <gold>\nCHECK: TRUE FINAL` |
| **Ordering** | `_perturb_ordering(task, rng)` | Swap 2 entities `(order[i], order[j])` violating ≥1 Z3 constraint (preferring `pos-1 ∈ {i, j}` so the option letter flips). Emit `GIVEN:` + first 2–3 steps + corrupted `CHAIN:` + `CHECK: pos <p> = <wrong>` + `=> ANS: (<wrong>)` (keeps R1 compact ~110 toks so R1+R2 fits easily in `max_len=1536`!). | `order_violates(<n>/<tot>:<clue_tag>)` | Full Z3-verified constraint propagation trace → `=> ANS: (<gold>)\nCHECK: TRUE FINAL` |
| **Disjunctive** | `_perturb_disjunctive(task, rng)` | (a) Omit 1 `CASE:` branch (incomplete split), (b) hallucinate an edge on a diverging branch to falsely claim `Yes` (directly cures Always-Yes bias), or (c) mark a satisfiable branch `CONTRA`. | `missing_case(<br>)` / `hallucinated_edge(u->v)` / `false_contra(<br>)` | Complete `SPLIT:` + all `CASE:` branches → `=> ANS: <gold>\nCHECK: TRUE FINAL` |

### 2.3 Output Schema & SCoRe Masking Spans (`data/rlvr_tasks_halting.jsonl`)
Each record retains all `rlvr_tasks_native_v2.jsonl` fields plus:
```json
{
  "halting_mode": "2round_backtrack",
  "gold_trace_1r": "...\n=> ANS: (D)\nCHECK: TRUE FINAL\nThe stratum in position 4 is Schist. Answer: (D)",
  "gold_trace_2r": "<R1_flawed>\n=> ANS: (A)\nCHECK: CONTRA: order_violates(2/7:adj(Schist,Basalt))\n<R2_verified>\n=> ANS: (D)\nCHECK: TRUE FINAL\nThe stratum in position 4 is Schist. Answer: (D)",
  "target_sft": "<gold_trace_2r if 2round_backtrack else gold_trace_1r>",
  "sft_unmask_char_start": 312,
  "messages_mode2": [
    {"role": "system", "content": "<SYS_MODE2_HALTING>"},
    {"role": "user", "content": "<prompt_mode2_halting>"}
  ]
}
```
- **`sft_unmask_char_start` (SCoRe Turn-1 Protection):** On the 65% `1round` examples, `sft_unmask_char_start = 0` (entire clean trace + `TRUE FINAL` unmasked). On the 35% `2round_backtrack` examples, `sft_unmask_char_start` points to the exact character immediately after Round 1's `CHECK:` — so `prompt + corrupted_R1 + "\nCHECK:"` gets `labels = -100`! Thus Stage H0 **never trains the model to emit Round-1 mistakes**, while directly training both (1) emitting ` CONTRA: <diag>` after a flawed Round 1 and (2) generating the full verified Round 2 ending in ` TRUE FINAL`.
- **Mandatory `python build_halting_tasks.py --check` Invariants (must pass 100%):**
  1. `0` contaminated prompts (`is_contaminated == False`).
  2. `100%` of `gold_trace_1r` pass gold-free `verify_soundness()["severity"] == "pass"` AND `score_native()["reward"] >= 0.95, process_score == 1.0`.
  3. `100%` of Round-1 drafts in `gold_trace_2r` trigger gold-free `verify_soundness()["severity"] == "hard"` (with `>= 70%` changing the answer between R1 and R2).
  4. `100%` of Round-2 drafts in `gold_trace_2r` pass gold-free `verify_soundness()["severity"] == "pass"` AND `score_native()["reward"] >= 0.95, process_score == 1.0`.
  5. `100%` of `prompt + target_sft` fit within `<= 1536` tokens on **both** Qwen3-4B and Qwen3.5-4B tokenizers.

---

## 3. Reward & Verifier Changes (`reward_symbolic.py`, `verify_soundness.py`, `native_symbolic.py`)

### 3.1 Clean Gold-Free vs. Gold-Dependent Split (Inference-Safe)
Edit `reward_symbolic.py` to add `gold_free: bool = False` to `_verify_logic`, `_verify_arithmetic`, `_verify_set`, `_verify_graph`, `_verify_ordering`, and `_verify_disjunctive`, and expose `verify_soundness_core(prompt, comp_meta, task)` (wrapped by `verify_soundness.py`):

- **Sanitization Barrier:** Before calling any verifier in `gold_free=True` mode, `verify_soundness_core` builds a stripped task dict removing `gold` and stripping gold-only keys from `verifier` (`target`, `target_entity`, `target_node`, `opt_hops`, `opt_cost`, `entailed`), keeping **only prompt-parseable premises** (`facts`, `pos_facts`, `neg_fact`, `disjunctions`, `negations`, `start`, `query_target`, `options`, `prompt_numbers`, `sets`, `nodes`, `edges`, `src`, `dst`, `entities`, `constraints`, `pos`).
- **Gold-Free Witness Rules per Family:**
  - `arithmetic`: 0 AST eval errors, prompt-number grounded, `n_valid >= 1`, `sym_ans == last_val` (`n_valid < min_steps` → `severity="soft"`, never `"hard"`).
  - `set`: 0 tampered given sets, 0 eval errors, `n_valid >= 1`, `sym_ans == last_val` (`n_valid < min_steps` → `severity="soft"`).
  - `ordering`: complete permutation of `entities`, Z3 `check_ordering_constraints_z3 == (tot, tot)` (**100% gold-free & sufficient**), `_check_ordering_intermediate_steps` true, `options[sym_ans] == seq[pos - 1]`; on failure report first violated clue (`order_violates(k/tot:clue)`).
  - `graph`: `topo_pos` = 0 hallucinated edges, `_z3_verify_topo_order == True`, `options[sym_ans] == seq[pos - 1]` (**100% gold-free & sufficient**); `shortest_path` = 0 hallucinated edges, connected `src -> dst`, `sym_ans == len(ch)`; `weighted_path` = 0 hallucinated edges, comparisons valid, connected `src -> dst`, exact weight sum `== sym_ans`.
  - `logic`: 0 hallucinated edges, connected chain from `start`; for MC / `Yes`, chain ends at `chosen_term` / `queried_target`; for `No`, connected reachable prefix + `nentails` marker (and on `logic_negation`, `mid -> ~target` cited from `neg_fact`).
  - `disjunctive`: 0 hallucinated edges, valid premise `SPLIT:`, all branches covered by `CASE:`, all `CONTRA` branches Z3-UNSAT under prompt premises, surviving branches agree with claimed `Yes`/`No`/option.
- **Native Transpilation Compatibility (`native_symbolic.py`):**
  - Update `to_meta(text)` to normalize `\bFINAL\b` → `TOK["qed"]` (case-sensitive; preserves lowercase `"final answer"` prose) and add `FINAL` to `_ROUTE_MARKER_RE`.
  - Add `extract_round_text(round_str)` helper stripping trailing `CHECK: TRUE FINAL` / `CHECK: CONTRA: ...` cleanly so `score_completion()` grades any single round $z_t$ identically to v2 single-pass traces.

### 3.2 Correctness-Gated Asymmetric Stopping Reward (`score_halting_group` in `reward_symbolic.py`)
Given task $x$ and $K$ multi-round trajectories $\{\tau_i\}_{i=1}^K$ where $\tau_i = (z_{i,1}, \dots, z_{i,T_i})$ with $T_i \in \{1 \dots T_{\max}\}$ (`T_max=4`), voluntary halt indicator $h_i = \mathbb{I}[\texttt{FINAL} \text{ emitted voluntarily at } T_i]$, verifier veto count $v_i$, and degeneration flag $d_i$:

1. **Base Score & Cumulative Budget:** Compute `base = score_native(x["prompt"], z_{i, T_i}, x)` on the final round $z_{i, T_i}$, replacing `len_eff` inside compactness with cumulative symbolic units $\sum_{t=1}^{T_i} |z_{i,t}|$ (prevents Round-1 token stuffing).
2. **Strict Verification Gate:**
   $$V_i = \mathbb{I}\!\big[\text{base["ans\_correct"]} \;\land\; \text{base["process\_score"]} \ge 0.85 \;\land\; \text{base["hallucination\_penalty"]} == 0.0 \;\land\; \neg d_i\big]$$
3. **Group-Relative Efficiency Bonus ($\alpha_{\text{eff}} = 0.15,\; \lambda = 0.35$):**
   $$T^*_{\text{grp}}(x) = \min_{\{j \in 1..K :\; V_j = 1\}} T_j \quad (\text{fallback } 1), \qquad \phi(T_i, T^*_{\text{grp}}) = \exp\!\big(-0.35 \max(0,\, T_i - T^*_{\text{grp}})\big)$$
   *Easy task ($T^*_{\text{grp}}=1$):* $T=1$ earns `+0.150`; unnecessary $T=3$ earns `+0.075`. *Hard task ($T^*_{\text{grp}}=3$):* $T=3$ earns the full `+0.150` (**zero speed penalty for necessary multi-round thinking**).
4. **Asymmetric Halting Penalty $P_{\text{halt}}(T_i, h_i, V_i)$:**
   $$P_{\text{halt}} = \begin{cases}
   0.00 & V_i=1,\; h_i=1 \quad (\text{verified voluntary } \texttt{FINAL}) \\
   0.15 & V_i=1,\; h_i=0 \quad (\text{verified, forgot } \texttt{FINAL}) \\
   0.25 + 0.15\,\dfrac{T_{\max} - T_i}{\max(1,\, T_{\max} - 1)} & V_i=0,\; h_i=1 \quad (\text{wrong } \texttt{FINAL}: -0.40\text{ at }T=1,\; -0.35\text{ at }T=2,\; -0.30\text{ at }T=3,\; -0.25\text{ at }T=4) \\
   0.20 & V_i=0,\; h_i=0 \quad (\text{honest search to timeout})
   \end{cases}$$
5. **Inter-Round Stalling, Veto Tax & Degeneration Penalties:**
   - $P_{\text{dup}}(\tau_i) = 0.25 \cdot \mathbb{I}[\exists\, t \ge 2 : \text{Jaccard}_4(z_{i,t}, z_{i,t-1}) > 0.70]$ (kills copy-paste stalling).
   - $P_{\text{veto}} = 0.05 \cdot v_i$ (keeps intrinsic self-checking strictly preferred over verifier bounce-backs).
   - $P_{\text{deg}} = 0.35 \cdot \mathbb{I}[d_i]$ (per-round EOS-trimmed `is_degenerate` + `spam_penalty > 0`).
6. **Final Scalar Reward (with Wrong-Commit Ceiling):**
   $$R_{\text{raw}} = 0.85\,R_{\text{base}} + 0.15\,V_i h_i \phi(T_i, T^*_{\text{grp}}) - P_{\text{halt}} - P_{\text{dup}} - P_{\text{veto}} - P_{\text{deg}}$$
   $$R_{\text{halt}}(x, \tau_i) = \text{clip}_{[-0.50,\, 1.00]}\!\Big(\min(R_{\text{raw}},\, -0.10)\text{ if }(V_i=0 \land h_i=1)\text{ else } R_{\text{raw}}\Big)$$

**Verified Dominance Hierarchy:**

| Trajectory Archetype | $V$ | $h$ | $T$ | $R_{\text{halt}}$ |
|---|---:|---:|---:|---:|
| Verified + voluntary `FINAL` at $T = T^*_{\text{grp}}$ | 1 | 1 | $T^*$ | **`+1.000`** |
| Verified + voluntary `FINAL` with 1 extra round ($T^*+1$) | 1 | 1 | $T^*+1$ | **`+0.956`** |
| Verified + forgot `FINAL` (timed out at $T_{\max}$) | 1 | 0 | $T_{\max}$ | **`+0.700`** |
| Wrong + honest timeout (no `FINAL`, no spam) | 0 | 0 | $T_{\max}$ | **`-0.200`** |
| Wrong + late voluntary `FINAL` ($T = T_{\max}$) | 0 | 1 | $T_{\max}$ | **`-0.250`** |
| Wrong + **premature** `FINAL` at $T = 1$ | 0 | 1 | $1$ | **`-0.400`** |
| Stalling (`Jaccard_4 > 0.70`) or Degeneration / Spam | 0 | * | * | **`-0.500`** |

**Bayes-Optimal Stopping Property:** Halting at $t=1$ strictly dominates revising to $t=2$ iff $p_1 \ge 0.532 + 13.89\,\Delta p$. Confident drafts ($p_1=0.95, \Delta p \le 0.02$) exit immediately at $T=1$; uncertain drafts ($p_1=0.50, \Delta p=+0.10$) revise; hopeless drafts ($p_1=0.10, \Delta p=0$) strictly prefer honest search/timeout (`-0.11`) over premature wrong `FINAL` (`-0.26`), provably eliminating early surrender.

### 3.3 50/50 Verifier Dropout & Degeneration Negatives
- **50/50 Verifier Dropout:** For each prompt's $K=4$ rollouts, `k in (0, 1)` run **blind** (`use_verifier=False`: model relies purely on its own `CHECK:` fork and eats `-0.40` on premature wrong `FINAL`); `k in (2, 3)` run **verifier-guided** (`use_verifier=True`: gold-free `verify_soundness()` vetoes `severity == "hard"` commits with `-0.05` veto tax and injects masked ` CONTRA: <diag>\nSTEP:`).
- **Degeneration Negatives:** Every round is decoded with `pad_token_id=tok.pad_token_id` and EOS-trimmed before `is_degenerate()`. Any degenerate or stalling rollout immediately aborts, gets $R_{\text{halt}} = -0.50$, and is ranked #2 (right after premature wrong halt) for SimPO hard-negative pairing.

---

## 4. Trainer & Inference Architecture (`train_halting.py`)

Create a dedicated sibling trainer **`train_halting.py`** importing tested primitives (`load_native_model`, `save_ckpt`, `token_logps`, `masked_mean`, `kl_k3`, `ref_logps`, `is_degenerate`, `train_mode`, `make_opt`) from [train_native_rlvr.py](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py) so active Qwen3.5 single-pass runs stay untouched.

### 4.1 Token Budget Resolution (`max_round_tokens`) & Dynamic Vocab Hook
- **Dynamic Vocab Helper `resolve_halting_tokens(tok)`:** Resolves `id_final = tok(" FINAL")[0]` (`66959` Qwen3 / `64697` Qwen3.5), `id_true = tok(" TRUE")[0]` (`8214` / `7957`), `id_contra0 = tok(" CONTRA:")[0]` (`11570` / `11237`), `eos_id`, `pad_id` at startup with `assert len == 1`.
- **Reconciling `max_round_tokens=96` vs. Native Stepwise v2 Lengths:**  
  Measured directly on `data/rlvr_tasks_native_v2.jsonl`: `arithmetic` p50=157, `logic` p50=143, `set` p50=195, `disjunctive` p50=229, `graph` p50=199 (`graph_weighted` p50=357), `ordering` p50=292 (`p90=445`). Setting `max_round_tokens=96` truncates **98.8% (2,370/2,400)** of Round-1 golds.
  - **Default Budget (`--round1-max-new 384 --round1-max-new-long 512 --rev-max-new 256 --nl-max-new 48 --max-len 1536`):** Round 1 gets `384` tokens (`512` on `ordering`/`graph_weighted`), revision rounds $t \ge 2$ get `256` tokens, NL readout gets `48` tokens, `T_max = 4`, total flattened cap `1,024` generated tokens (`max_len=1536` including prompt — fits `<18 GB` bf16 on 24GB A10G with gradient checkpointing). Keep `--round1-max-new` CLI-configurable (e.g., `96` only if evaluating compact chunked traces later).

### 4.2 Zero-Truncation KV-Cached Rollout (`run_halting_episode` — Qwen3 & Qwen3.5 GDN Safe!)
A subtle engineering hazard: `Qwen3.5-4B` hybrid Gated DeltaNet recurrent states cannot be cleanly rolled back via `DynamicCache.crop()` after generating a vetoed `FINAL` token. **Clean solution — evaluate the 1-token fork BEFORE stepping `past_kv` past `CHECK:`:**

```python
@torch.no_grad()
def run_halting_episode(model, tok, htoks, prompt_str, task, T_max=4,
                        r1_max=384, rev_max=256, use_verifier=False,
                        temp=0.75, tau_halt=0.0):
    """KV-cached multi-round rollout; zero KV truncation needed on veto (Qwen3 + Qwen3.5 safe)."""
    prefix_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    gen_ids, train_mask, round_texts, fork_records = [], [], [], []
    halted, vetoes, aborted_spam = False, 0, False

    # Prefill prompt ONCE into past_kv
    out = model(input_ids=torch.tensor([prefix_ids], device=model.device), use_cache=True)
    past_kv = out.past_key_values
    next_logits = out.logits[:, -1, :]

    for t in range(1, T_max + 1):
        cap = r1_max if t == 1 else rev_max
        # Incremental decode reusing past_kv; stops at EOS OR 'CHECK:' AFTER 'ANS:' appeared in round t
        r_ids, past_kv, next_logits, stop_reason = decode_round_incremental(
            model, tok, past_kv, next_logits, max_new=cap, temp=temp,
            stop_on_post_ans_check=True, eos_id=htoks["eos"],
        )
        r_text = tok.decode(r_ids, skip_special_tokens=False)
        gen_ids.extend(r_ids); train_mask.extend([1] * len(r_ids))
        round_texts.append(r_text)

        # 1. Channel-aware NL/code exit at T=1 (zero bleed on non-symbolic outputs)
        if t == 1 and stop_reason == "eos" and not opens_symbolic_native(r_text):
            return gen_ids, train_mask, {"mode": "nl", "T": 1, "halted": True,
                                         "vetoes": 0, "aborted_spam": False,
                                         "rounds": round_texts, "forks": []}

        # 2. Per-round EOS-trimmed degeneration circuit breaker
        if is_degenerate(r_text):
            aborted_spam = True
            break

        # 3. Read 1-token halt confidence AT 'CHECK:' BEFORE stepping past_kv!
        #    q_t = sigmoid(logit[' TRUE'] - logit[' CONTR'])
        logit_true = next_logits[0, htoks["true_sp"]].float()
        logit_contra = next_logits[0, htoks["contra_0"]].float()
        q_t = torch.sigmoid(logit_true - logit_contra).item()
        fork_pos = len(prefix_ids) + len(gen_ids) - 1  # exact position predicting fork token
        # Sample (training) or threshold (blind inference) the 1-token decision
        wants_halt = (random.random() < q_t) if temp > 0 else (q_t >= tau_halt)

        v_info = verify_soundness(task["prompt"], r_text, task, native=True) if use_verifier else None
        fork_records.append({"t": t, "pos": fork_pos, "q_t": q_t,
                             "wants_halt": wants_halt, "round_text": r_text})

        # 4. Joint Stopping Decision (past_kv sits cleanly at 'CHECK:' -> ZERO truncation on veto!)
        if wants_halt and (not use_verifier or v_info["severity"] in ("pass", "soft")):
            commit_ids = [htoks["true_sp"], htoks["final_sp"]]
            gen_ids.extend(commit_ids); train_mask.extend([1, 1])
            out = model(input_ids=torch.tensor([commit_ids], device=model.device),
                        past_key_values=past_kv, use_cache=True)
            past_kv, next_logits = out.past_key_values, out.logits[:, -1, :]
            halted = True
            break

        if wants_halt and use_verifier and v_info["severity"] == "hard":
            vetoes += 1
            if t < T_max:
                # Mask harness-injected verifier feedback (train_mask = 0!)
                fb = f" CONTRA: {v_info['diag']}\nSTEP:"
                fb_ids = tok(fb, add_special_tokens=False)["input_ids"]
                gen_ids.extend(fb_ids); train_mask.extend([0] * len(fb_ids))
                out = model(input_ids=torch.tensor([fb_ids], device=model.device),
                            past_key_values=past_kv, use_cache=True)
                past_kv, next_logits = out.past_key_values, out.logits[:, -1, :]
                continue

        # Intrinsic backtrack (wants_halt == False)
        if t < T_max:
            if use_verifier and v_info["severity"] == "hard":
                fb = f" CONTRA: {v_info['diag']}\nSTEP:"
                fb_ids = tok(fb, add_special_tokens=False)["input_ids"]
                gen_ids.extend(fb_ids); train_mask.extend([0] * len(fb_ids))
            else:
                # Let model emit its own ' CONTRA: <self_diag>\nSTEP:' (unmasked, train_mask = 1!)
                c_ids = tok(" CONTRA:", add_special_tokens=False)["input_ids"]
                gen_ids.extend(c_ids); train_mask.extend([1] * len(c_ids))
                out = model(input_ids=torch.tensor([c_ids], device=model.device),
                            past_key_values=past_kv, use_cache=True)
                d_ids, past_kv, next_logits, _ = decode_until_str(
                    model, tok, out.past_key_values, out.logits[:, -1, :],
                    stop_str="\nSTEP:", max_new=32, temp=temp, eos_id=htoks["eos"])
                gen_ids.extend(d_ids); train_mask.extend([1] * len(d_ids))
                continue
            out = model(input_ids=torch.tensor([fb_ids], device=model.device),
                        past_key_values=past_kv, use_cache=True)
            past_kv, next_logits = out.past_key_values, out.logits[:, -1, :]

    # Bounded NL answer readout after FINAL (<= 48 tokens)
    if halted and not aborted_spam:
        nl_ids, _, _, _ = decode_round_incremental(
            model, tok, past_kv, next_logits, max_new=48, temp=0.0,
            stop_on_post_ans_check=False, eos_id=htoks["eos"])
        gen_ids.extend(nl_ids); train_mask.extend([1] * len(nl_ids))

    return gen_ids, train_mask, {
        "mode": "sym", "T": len(round_texts), "halted": halted, "vetoes": vetoes,
        "aborted_spam": aborted_spam, "rounds": round_texts, "forks": fork_records,
    }
```

### 4.3 Halting Curriculum Stages, Masking, Calibration & Channel-Aware Router
1. **Stage H0 — Backtracking & Halting Cold-Start (`--stage h0`):**
   - Resume LoRA `r=16` from `native_mg_v2_final` (or `native_mg_v2_512`, Section 5).
   - Data: `1,500` Mode-2 tasks (`300` `coldstart` + `1,200` stratified `rlvr_train`) from `data/rlvr_tasks_halting.jsonl`: **65% 1-round `CHECK: TRUE FINAL`**, **35% 2-round `CHECK: CONTRA: <diag> -> R2 -> CHECK: TRUE FINAL`**.
   - **SCoRe Span Masking:** `labels = -100` on prompt tokens AND on the corrupted Round-1 prefix up to `sft_unmask_char_start` on 2-round examples (only `CONTRA: <diag> + R2 + TRUE FINAL` contributes gradient).
   - Hyperparams: `lr=3e-5`, `kl_beta=0.04` (clamped `d.clamp(-10, 10)`), `grad_accum=8`, `max_len=1536`, `stop_loss=0.25`, `min_steps=120`.
2. **Stage H1 — Online Multi-Round Halting ReST-EM+ (`--stage h1`, 3 rounds):**
   - Mode-gated ONLY (`SYS_MODE2_HALTING`; zero bare-NL annealing, zero general-NL anchor loss).
   - Pools: Round 1 = `500` (`medium+hard`); Rounds 2–3 = `650` (`70% hard/extreme, 30% medium`) so hard multi-round recovery gets dense signal.
   - `K=4` rollouts/task with **50/50 verifier dropout** (`k=0,1` blind; `k=2,3` gold-free `verify_soundness()`), `T_max=4`, `temp=0.75`.
   - **Masked NLL + Clamped KL + Halt-Contrastive SimPO + 1-Token Fork Calibration Loss:**
     - Harness-injected feedback tokens (`train_mask == 0`) AND failed Round-1 mistake tokens on multi-round winners (`--score-mask-r1`) are masked (`mask = 0`) across NLL, `kl_k3`, and SimPO `lp_pos`/`lp_neg`.
     - **SimPO Negative Priority:** (1) premature wrong `FINAL` (`V=0, h=1, T=1`), (2) degenerate/stalling (`aborted_spam` or `P_dup > 0`), (3) hallucinated/wrong (`R_halt <= 0.20`), (4) efficiency pair (`V=1, T=T*` winner vs `V=1, T >= T*+2` over-thinker).
     - **Direct 1-Token Calibration Loss (`lam_cal = 0.20`):** On every `CHECK:` fork position `pos` in the winning/losing sequence (where true round validity $y_t = V(x, z_t) \in \{0, 1\}$ is known during training), add:
       $$\mathcal{L}_{\text{cal}} = \text{BCEWithLogits}\!\big(\ell_{\text{pos}}[\text{` TRUE`}] - \ell_{\text{pos}}[\text{` CONTR`}],\; y_t\big)$$
       Prevents sequence-length dilution (`1/250`) of the single halting decision token and directly optimizes **ECE** and **Brier score** of $q_t = \sigma(\ell_{\text{TRUE}} - \ell_{\text{CONTR}})$!
3. **Channel-Aware Router & Zero-Bleed Inference (`eval_halting.py`):**
   - **Empirical Zero-Bleed Anchor:** In `results/native_mg_v2_final_transfer.jsonl`, even with the mode-gated LoRA **active** on `SYS_MODE1`, symbolic marker leakage is `0/50` on `code_creation`, `0/50` on `arc`, `0/50` on `disjunctive`, and Big-5 rises **+6.0pp** (`67.6% → 73.6%`).
   - **Inference Routing Rules:**
     1. General NL / Code / MMLU-Pro / MATH / ARC stay on `SYS_MODE1` and **exit at $T=1$ without entering the halting loop** (plus Rule 1 in `run_halting_episode`: any Round-1 output that does not start with `GIVEN:`/`STEP:`/`CHAIN:`/`SPLIT:` within 24 chars exits immediately at $T=1$).
     2. Optional decoupled **Frozen-Feature Prompt Router** (2-layer MLP, ~50K params on frozen layer-24 hidden state via `disable_adapter()`, trained in 30s on `rlvr_train` vs `routing_tasks.jsonl + authentic_mix.jsonl` at precision `≥98%`, $\tau_{\text{route}}=0.85$) dispatches formal constraint problems into `SYS_MODE2_HALTING`.
     3. **Confidence-Gated Blind Halting:** When no verifier is available at inference, accept `FINAL` iff $q_t \ge \tau_{\text{halt}}$ (default `0.65`, tuned on `rlvr_val` ECE curve); if all $T_{\max}$ rounds fail with `aborted_spam` or `HARD_FAIL`, fall back to `SYS_MODE1` cleanly.

---

## 5. Prerequisite Decision: Start Halting Training at `0.615`, or Push to `≥0.75` First?

### Verdict: **Run a `$0` 15-Minute Diagnostic First — `0.615` Is Almost Certainly an Artificial `--max-new 256` Ceiling, NOT a True Reasoning Ceiling!**

Look at the exact token-length measurements on `data/rlvr_tasks_native_v2.jsonl` (`rlvr_val`, `n=200`):

| Subfamily | `val` Count | Gold Token p50 / p90 / Max | `val` Golds `> 256` Toks | Impact Under `modal_rlvr_mg_v2.py` (`--max-new 256`) |
|---|---:|---:|---:|---|
| `graph_weighted_path` | 11 | 357 / 435 / 506 | **11 / 11 (100.0%)** | **100% hard-truncated before `ANS:`!** |
| `ordering_rank` | 33 | 292 / 445 / 752 | **21 / 33 (63.6%)** | **64% hard-truncated (100% of extreme)!** |
| `disjunctive_case` | 33 | 229 / 292 / 368 | **7 / 33 (21.2%)** | **93% of extreme truncated!** |
| `set_multi_op_card` | 22 | 200 / 241 / 334 | **2 / 22 (9.1%)** | Extreme truncated |
| All other 10 subfamilies | 101 | 117–187 / 123–212 / 231 | **0 / 101 (0.0%)** | Unclipped |
| **TOTAL `rlvr_val`** | **200** | — | **41 / 200 (20.5%)** | **`0.615` valid = `123/200` ≈ `77.4%` of the 159 non-truncated items!** |

### Decision Rule & Cheapest Path
Do **NOT** start halting training blindly on a `256`-truncated checkpoint, and do **NOT** burn `$4` rebuilding single-pass from scratch! Take this exact two-branch path:

1. **Step P0 (`$0.00`, 15 min local RTX 4070):** Evaluate `adapters/native_mg_v2_final` on `data/rlvr_tasks_native_v2.jsonl` `rlvr_val` (`n=200`) at **`--max-new 512`** (greedy), printing per-family validity.
   - **Branch A (`validity@512 >= 0.72` AND `ordering >= 0.55` AND `graph >= 0.65`):** **START HALTING TRAINING IMMEDIATELY** from `native_mg_v2_final`! The `0.615` was purely a `256`-token truncation artifact; true single-pass skill already meets the `≥0.72–0.75` bar at `$0` extra spend.
   - **Branch B (`validity@512 < 0.72`, because RLVR Rounds 1–3 never saw untruncated `ordering`/`graph_weighted` winners):** Run a **targeted 2-round continuation** (`modal_rlvr_mg_v2.py --stage 2 --resume /ckpts/native_mg_v2/final --rounds 2 --max-new 512 --max-len 1280 --tier-cap 600` on A10G, **~1.1 hr ≈ `$1.25`**) to unlock full-length `ordering` & `graph_weighted_path` winners before launching Stage H0/H1.
2. **Urgent Note for Active Qwen3.5-4B Run ([modal_rlvr_qwen35_native.py:58](file:///C:/Users/Iphone/logidense-fr/modal_rlvr_qwen35_native.py#L58)):** It currently has the same `--max-new 256` cap. Evaluate its checkpoint at `--max-new 512` as soon as it lands, and bump `--max-new 512` on any continuation or halting port!

---

## 6. First Decisive Experiment, Budget & Go / No-Go Criteria

### 6.1 Pre-Flight `$0` Local Sequence (~45 min total, RTX 4070 8GB)
1. **Eval P0 (15 min, `$0`):** `native_mg_v2_final` on `rlvr_tasks_native_v2.jsonl` `rlvr_val` (`n=200`, `--max-new 512`) → executes Branch A vs Branch B decision above.
2. **Fixed Zero-Training Baseline Probe (28 min, `$0`):** Run patched gold-free `loop_probe.py` (Section 1.3) on `rlvr_tasks_native_v2.jsonl` (`--hard --n 120 --tmax 4 --max-new 512`, 20/family × 6 families) → records fair zero-training `pass@1` vs `loop@4` with `C→W ≈ 0%`.
3. **Build & Verify Halting Dataset (2 min CPU, `$0`):** `python build_halting_tasks.py && python build_halting_tasks.py --check`.

### 6.2 First Decisive Training Run (`modal_halting_v1.py`, 1× Modal A10G 24GB @ `$1.10/hr`)
- **Checkpoint:** `native_mg_halt_v1` (resumed from `native_mg_v2_final` under Branch A, or `native_mg_v2_512` under Branch B).
- **Stage H0 (14 min, `$0.25`):** `1,500` Mode-2 tasks (65% 1-round / 35% 2-round with SCoRe Round-1 masking), `kl_beta=0.04`, `lr=3e-5`, `max_len=1536`, `stop_loss=0.25`, `min_steps=120`.
- **Stage H1 (2.6 hr, `$2.85`):** 3 rounds multi-round ReST-EM+, `K=4` (**50/50 verifier dropout**), `T_max=4`, `r1_max=384` (`512` on `ordering`/`graph_weighted`), `rev_max=256`, `tier_cap=500/650/650` (70% hard+extreme in R2–R3), `R_halt` + `lam_cal=0.20` 1-token BCE + halt-contrastive SimPO + clamped `kl_k3` (`0.04`), `lr=5e-6`.
- **Final Paired Eval on Modal (20 min, `$0.35`):** Full `rlvr_val` (`n=200`, hard+extreme slice `n=133`) across `pass@1`, `loop_blind@4`, and `loop_verif@4` (gold-free), followed by local Big-5 + `disjunctive` transfer (`$0`).
- **Total Modal Cost:** **`~$3.45`** (Branch A) or **`~$4.70`** (Branch B including `$1.25` `@512` single-pass continuation) — squarely inside the `$3–5` envelope.

### 6.3 Decisive Go / No-Go & Early-Kill Matrix

| Gate | Exact Metric & Threshold | GO Action | KILL / Pivot Action |
|---|---|---|---|
| **Kill 1 — Stage H0 Fork Check** *(t = 15 min, `$0.25`)* | On synthetic-corrupted val prefixes: `P(CONTR \| flawed R1) >= 0.65`, `P(TRUE \| clean R1) >= 0.80`, and `pass@1` validity `>= resume - 3pp` | Launch Stage H1 RLVR | **KILL immediately.** Fix `sft_unmask_char_start` / `CHECK:` formatting before spending RLVR compute. |
| **Kill 2 — R1 Verifier-Reliance Check** *(t = 1.1 hr, `$1.20`)* | Blind `loop_blind@4`: `mean_T >= 1.15` AND `premature_wrong_halt_rate <= 65%` of wrong pass-1 items | Continue to R2 | **KILL.** Verifier-reliance collapse: raise blind dropout `50% → 70%` and `lam_cal 0.20 → 0.40`. |
| **Kill 3 — R2 Recovery Check** *(t = 2.0 hr, `$2.20`)* | `loop_verif@4 - pass@1 >= +3.0pp` on `hard+extreme`, `C→W <= 4%`, `degen <= 5%`, `bbh_probe >= base - 3pp` | Run R3 & final eval | **KILL.** Do not pay for R3; inspect per-family `W→C` logs. |
| **SHIP / GO GATE** *(Post-R3, `$3.45–$4.70`)* | **(1)** On `hard+extreme` (`n=133`): **`loop_verif@4` beats `pass@1` by `≥ +6.0 pp`** (both answer acc & process validity) AND beats single-pass `native_mg_v2_final@512` by `≥ +6.0 pp`.<br>**(2)** Intrinsic **`loop_blind@4` beats `pass@1` by `≥ +3.0 pp`** (no oracle crutch).<br>**(3)** `C→W <= 2.0%` (`W→C / C→W >= 4.0`).<br>**(4)** Blind fork calibration **`ECE <= 0.10`**, **`Brier <= 0.16`**; adaptive compute `mean_T(medium) <= 1.35` vs `mean_T(extreme) >= 1.80`.<br>**(5)** Big-5 transfer **`≥ +4.0 pp` vs base** (`0` category dropping `> 2pp`, `0%` code/ARC symbolic bleed). | **SHIP** Qwen3 halting loop and immediately port `train_halting.py` (`--model Qwen/Qwen3.5-4B --lora-target all-linear`, auto-resolving `FINAL=64697`) to Qwen3.5-4B! | If `loop_verif@4` lifts `+6pp` ONLY via external verifier while `loop_blind@4 < +1pp` after dropout tuning → pivot to `$0`-train **Best-of-$N$ + Gold-Free Witness Reranking** on witness-sufficient families (`ordering`, `graph_topo`, `logic`). |

---

## 7. File-by-File Implementation Checklist (Execution Order)
1. **[reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py):** Add `gold_free=False` to all 6 `_verify_*` functions, expose `verify_soundness_core()` with key-stripping barrier, add `score_halting_group()` + `compute_dup_penalty()`, accept `FINAL` alongside `QED`.
2. **[native_symbolic.py](file:///C:/Users/Iphone/logidense-fr/native_symbolic.py):** Map `\bFINAL\b` → `TOK["qed"]` in `to_meta()`, add `FINAL` to `_ROUTE_MARKER_RE`, add `SYS_MODE2_HALTING` and `opens_symbolic_native()`.
3. **[verify_soundness.py](file:///C:/Users/Iphone/logidense-fr/verify_soundness.py):** Switch to `verify_soundness_core()` (genuinely gold-free) returning `{"sound", "hard_fail", "severity", "process_score", "diag", "pred_sym", "spam"}`.
4. **[loop_probe.py](file:///C:/Users/Iphone/logidense-fr/loop_probe.py):** Apply Minimal Probe Fix (Section 1.3: refine only `severity=="hard"`, proper multi-turn neutral prompt, monotonic best-draft keep, `--tasks rlvr_tasks_native_v2.jsonl`, `--max-new 512`, retry `temp=0.4`) and run `$0` baseline + Step P0 `@512` check.
5. **`build_halting_tasks.py`** *(new)*: Generate `data/rlvr_tasks_halting.jsonl` (65% 1-round / 35% 2-round with SCoRe `sft_unmask_char_start`, all 6 families) and pass `--check` 100%.
6. **`train_halting.py` + `modal_halting_v1.py`** *(new)*: Implement `resolve_halting_tokens()`, zero-truncation KV-cached `run_halting_episode()`, Stage H0 + Stage H1 (`R_halt` + 50/50 dropout + `lam_cal=0.20` BCE + clamped `kl_k3`), and launch on Modal A10G (`~$3.45`).
