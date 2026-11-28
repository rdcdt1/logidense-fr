# Critical Design Memo: Pure-Logic Sub-Model ("Another Atmosphere of the Brain") with Adaptive Halting Loop on Qwen3-4B

> **Urgent Live-Run Alert (Check Before Doing Anything Else):** Direct inspection of [train_native_rlvr.py](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py#L209-L247) and [results/native_kl_v2_transfer.jsonl](file:///C:/Users/Iphone/logidense-fr/results/native_kl_v2_transfer.jsonl) uncovered a **critical bug in the just-launched [modal_rlvr_mg.py](file:///C:/Users/Iphone/logidense-fr/modal_rlvr_mg.py) run**: `rollout()` passes `pad_token_id=tok.eos_token_id` (`<|im_end|>`) at `rollout_bs=24` and decodes `raw = tok.decode(row[plen:], skip_special_tokens=False)` *without trimming post-EOS batch padding*, while `is_degenerate(raw)` flags `raw.count("<|im_end|>") >= 3`. In any batch of 24, **every short, clean, winning rollout finishing ≥2 tokens before the longest item in its batch gets right-padded with ≥3 `<|im_end|>` tokens**, causing `restem_round()` ([L398-L406](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py#L398-L406)) to **reject valid short winners and mine them as SimPO hard negatives**. Inspect `native_mg`'s `degenerate` telemetry immediately; if it is firing on ~70–95% of rollouts, abort, apply the 3-line EOS-trim + `pad_token_id=tok.pad_token_id` fix, and relaunch.

---

## Bottom-Line Verdict

1. **The User's Vision Is Realizable on Our Budget — as a Mode-Gated Adapter Sub-Region + Isolated External Loop, NOT Internal Weight Recurrence.**
   The honest, feasible, budget-aligned realization of *"a pure-logic model inside the model that loops until a halting token and hands back to outer thinking"* on `Qwen/Qwen3-4B-Instruct-2507` (8 GB local / ~$5 per Modal A10G run) is **Option (a) + Isolated Discrete Scratchpad**:
   - **Two functional atmospheres on ONE frozen 4B backbone (zero extra base VRAM):**
     - **Outer Atmosphere (`disable_adapter()`):** Frozen `Qwen3-4B-Instruct-2507` handles general NL, code, knowledge, and OOD prose — guaranteeing **0.0 pp general bleed by construction** on unrouted tasks.
     - **Inner Pure-Logic Atmosphere (`enable_adapter("logic")`):** A mode-gated all-linear LoRA (`r=8`–`16`, 16.5M–33M params, ~66–132 MB, **native ASCII/Unicode vocabulary, zero new embedding rows**) that runs a **bounded, KV-cached external verify→refine loop** (`T_max=4`) until emitting the single-token native commit marker **` FINAL`** (`id=66959`) + passing gold-free `verify_soundness()`.
     - **Clean Hand-off:** Intermediate drafts live in a **dedicated `KV_inner`** that is freed on exit; only a compact `<logic_result>` commit (~25 tokens) is appended to `KV_outer` so the frozen outer model resumes its NL thinking cleanly without context bloat or `k_proj/v_proj` KV mismatch.
2. **True Architectural Recurrence (Inkling / Huginn / Ouro / CoTFormer / Relaxed Recursive Transformers / Coconut) Is a Hard NO on Our Budget.**
   Even retrofitting a pretrained transformer into a looped block with depth-wise LoRA required **15B–60B tokens** of continual pretraining (Bae et al., ICLR 2025), while scratch-trained recurrent-depth models require **800B–7.7T tokens** (Geiping et al., 2025; ByteDance Ouro, 2025). Looping middle layers of Qwen3-4B via LoRA + truncated BPTT breaks sequential layer alignment, OOMs 8 GB VRAM, and **destroys LogiDense's core advantage — deterministic 1.4 ms Z3/AST step verification**.
3. **Sequencing Verdict: Do NOT Train the Multi-Round Loop NOW — Fix Single-Pass Primitives First.**
   Mode-gating eliminates the prior `≤2 pp bleed` prerequisite by construction, **but does NOT relax the `≥70–75%` single-pass validity prerequisite**. Today `native_kl_v2` plateaus at **`0.545`** `process_valid_rate` on `rlvr_val` because `ordering_rank` (20%) and `graph_*` (20%) train **4-line teleporting gold traces** with zero intermediate search/elimination steps, and disjunction (`CASE:`/`SPLIT:`) has **0/2,000** training examples. Looping a policy that only knows 1-line teleport guesses yields blind re-guessing, not self-correction. **Build order:** (0) fix the `is_degenerate` + `kl_k3` bugs → (1) properly sized Mode-Gated single-pass run with step-by-step `ordering`/`graph` traces + `disjunctive` family (~$3.50–$4.50 A10G) → (2) **$0 local zero-training verify→refine loop probe** on that checkpoint to prove real multi-round lift → (3) full Mode-Gated Halting-Loop RLVR run (~$4.50–$5.50 A10G).

---

## Forensic Grounding & Corrections to Prior Claims

Before designing on top of prior memos, direct inspection of the codebase and raw transfer JSONLs corrects **three important factual errors** in earlier analyses:

| Prior Claim | Actual Measurement from Repo Files | Why It Matters for This Design |
|---|---|---|
| **`native_kl_v2` BBH `-34pp` was `24/50 <|im_end|> spam = entropy collapse`** ([TASK_neon_submodel_loop.md](file:///C:/Users/Iphone/logidense-fr/TASK_neon_submodel_loop.md#L16)) | **`0 / 300`** items in [native_kl_v2_transfer.jsonl](file:///C:/Users/Iphone/logidense-fr/results/native_kl_v2_transfer.jsonl) had genuine mid-text `<|im_end|>` spam (`real_mid_im = 0` across all 6 categories). Every `<|im_end|>` run was **`transformers` batch right-padding** (`bs=4`, `pad_token_id=tok.eos_token_id` in [eval_rlvr_transfer.py](file:///C:/Users/Iphone/logidense-fr/eval_rlvr_transfer.py#L38); note `arc` at 90% acc had `36/50` with `≥3 <|im_end|>`). The **real** BBH failure was **`22/50` English prose 4-gram repetition loops** (`17/29` wrong items repeating premises verbatim or `(B) (B) (B)`), coinciding with an unclamped `kl_k3` spike from **`1.70 → 30.70`** in Round 3 ([native_v2.log](file:///C:/Users/Iphone/logidense-fr/results/native_v2.log#L168-L174)). | Caused the live **`is_degenerate()` right-padding bug** in [train_native_rlvr.py](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py#L209-L211): at `bs=24`, padding short rollouts with `<|im_end|>` flags clean winners as degenerate. Also proves `kl_k3` ([L136](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py#L136)) needs log-ratio clamping `d.clamp(-10, 10)`. |
| **`native_kl_v2` `disjunctive -36pp` was symbolic mode capture** | **`0/50`** `disjunctive` items in [native_kl_v2_transfer.jsonl](file:///C:/Users/Iphone/logidense-fr/results/native_kl_v2_transfer.jsonl) opened symbolic (`1/50` contained any symbolic marker). Instead, the model stayed in terse English and developed an **Always-Yes (`A`) syllogism shortcut**: `45/50` predicted `A`, `15/18` wrong predicted `A`, `0/18` wrong predicted `B` (e.g., `disj-999-0`: jumped from `A -> B or C; B -> D; C -> E` straight to `Therefore A -> D. Answer: A`). | Proves KL (`β=0.04`) + CoT-distilled routing **still suffers subtle reasoning drift** on adjacent OOD logic tasks (consistent with χPO, arXiv:2407.13399, and Catastrophic Goodhart, arXiv:2407.14503) whenever the adapter stays active on general prompts. |
| **Earlier Neon claim: `diverse_5fam` achieved "zero bleed" via Mode-2 prompt gating** ([NEON_STRATEGY_MEMO.md](file:///C:/Users/Iphone/logidense-fr/NEON_STRATEGY_MEMO.md#L78-L84)) | False when evaluated unconfounded at `max_new=1024` ([diverse_5fam_1024_transfer_verdict.txt](file:///C:/Users/Iphone/logidense-fr/results/diverse_5fam_1024_transfer_verdict.txt)): while Big-5 overall was `+1.2pp` (`BBH +10.0pp`, `MATH +8.0pp`, `MMLU-Pro +4.0pp`), **`code_creation` dropped `-12.0pp`** (`80% → 68%`) and **`disjunctive` dropped `-24.0pp`** (`100% → 76%`). Likewise `v5_stage0` (Mode-2 SFT only, adapter active on `SYS_MODE1`) dropped `BBH -48pp`, `MATH -18pp`, `disjunctive -78pp` ([v5_stage0_transfer_verdict.txt](file:///C:/Users/Iphone/logidense-fr/results/v5_stage0_transfer_verdict.txt)). | **Prompt-only Mode-2 gating is NOT enough.** Leaving a trained symbolic LoRA active on general NL/code prompts leaks `-12pp` to `-24pp`. True `0.0pp` bleed requires **architectural `disable_adapter()` switching** at inference. *(Also note `rlvr_v2_transfer.jsonl` on disk was overwritten by `rlvr_v5` on 23/11 `14:27`, matching `rlvr_v5_transfer_verdict.txt` `19/50` BBH.)* |

---

## 1. Feasibility Matrix: Realizing a "Pure-Logic Sub-Model" on Qwen3-4B (8 GB Local / ~$5 Modal)

| Approach | Realizes "Brain Region + Loop Until Commit + Outer Resume"? | Fits 8 GB RTX 4070 / ~$5 A10G? | General Bleed | Z3/AST Step Verifiability | Literature / Empirical Grounding | **Verdict** |
|---|---|---|---|---|---|---|
| **(a1) Mode-Gated All-Linear LoRA (`r=8–16`, native vocab) + Isolated External KV-Cached Verify→Refine Loop (`FINAL`)** | **Yes — functionally exact.** Shared frozen 4B cortex (`disable_adapter()`) dispatches formal sub-problems into an isolated logic region (`enable_adapter("logic")`), loops until `FINAL` + `verify_soundness`, returns compact verified result to outer NL. | **Yes.** 0 extra base VRAM; adapter = 66–132 MB; training ~1.8–4.5 hr A10G (**~$3.50–$5.50**); 4-bit inference fits 8 GB (<6.5 GB peak). | **0.0 pp** on unrouted general tasks by construction (`disable_adapter()`). | **100% preserved** (`1.4 ms/call` exact Z3/AST/frozenset). | `native_kl_v2` already reached `0.545` proc with 0 new rows; `disable_adapter()` isolation proved mathematically 0-bleed. | **BUILD THIS (Recommended)** |
| **(a2) Stacked / Dual PEFT Adapters (`logic_exec` + `router_or_critic`) on Shared Frozen Backbone** | **Yes.** `set_adapter()` switches between execution and an optional verifier-critic or router adapter (~66 MB each, 0 base duplication). | **Yes** (~$4–$6), though adds a second training pipeline. | **0.0 pp** if outer NL uses `disable_adapter()`. | **100% preserved.** | Useful **only later** if a tiny linear/MLP prompt router proves insufficient and we need a learned sub-problem extractor. | **DEFER (v2 Upgrade)** |
| **(a3) Separate Small Distilled Logic Sidecar Model (0.5B–1.5B)** | Partial. Physically separate sub-model, but breaks shared world/entity knowledge and adds awkward text-serialization overhead. | **Poor fit on 8 GB.** Adds 1–3 GB resident weights + second KV cache; 0.5B–1.5B struggles on 8-entity CSPs & 14-hop graphs compared to 4B attention heads. | **0.0 pp** (physically separate). | Preserved. | Strictly dominated by (a1): LoRA on Qwen3-4B gives 4B reasoning capacity for 66 MB VRAM instead of 1.5B capacity for 1–3 GB. | **REJECT** |
| **(b1) Pretrained Looped / Recurrent-Depth Transformers (Inkling 2 Mini / `TML-d24-varloop`, Huginn-3.5B, Ouro-1.4B/2.6B, CoTFormer, ITT)** | Architecturally loops middle layers in latent space per token, but lacks clean explicit symbolic sub-problem hand-off. | **NO — 10⁵×–10⁶× over budget.** Pretraining scale only. | N/A (new base model). | **Destroyed** (intermediate reasoning is opaque continuous latents). | **Huginn-3.5B** (Geiping et al., arXiv:2502.05171): **800B tokens** from scratch. **Ouro-1.4B/2.6B** (ByteDance, arXiv:2510.25741): **7.7T tokens**. **Inkling 2 Mini / `TML-d24-varloop`**: 26.4B MoE (3.4B active), frontier pretraining. **CoTFormer** (Mohtashami et al., 2023) & **ITT** (Chen et al., arXiv:2502.13842): scratch/pretraining-scale training. | **HARD NO** *(eval open weights separately if curious; never train)* |
| **(b2) Retrofitting Middle-Layer Recurrence onto Qwen3-4B (Looped Layers + Learned Residual/Injection + Truncated BPTT)** | Appears tempting ("loop layers 12–23 for logic"), but non-recurrent layers reject re-entry. | **NO — 10⁴× over budget + OOM on 8 GB.** | Severe if base weights touched; unstable even with LoRA. | **Destroyed** (latent steps cannot be checked by Z3). | **Relaxed Recursive Transformers** (Bae et al., ICLR 2025, arXiv:2410.20672) retrofitted Gemma-2B with depth-wise LoRA and **still required 15B–60B tokens** of continual pretraining + forward-KL distillation (~10⁴× our ~1M-token budget). **SOLAR DUS** (Kim et al., arXiv:2312.15166) proved depth-duplication breaks layer alignment immediately without large-scale continual pretraining. Truncated BPTT across $K$ loops multiplies activation memory $K\times$ (OOM on 8 GB). | **HARD NO** |
| **(b3) Coconut — Continuous Latent Thought Loop** (Hao et al., Dec 2024, arXiv:2412.06769) | Feeds final hidden state directly back as next input embedding (`<bot> ... <eot>`). | **Borderline / Fails at 4B Instruct.** Works on GPT-2 124M, but BPTT through latent chains OOMs 8 GB at 4B, and multi-stage latent curricula struggle on heavily language-pretrained 3B–8B instruct models. | Risk of corrupting LM manifold unless mode-gated. | **Destroyed** (continuous vectors are unverifiable by Z3/AST; ablations also show extreme curriculum fragility). | Hao et al. (2024) required a brittle multi-stage curriculum gradually replacing text CoT on GPT-2 124M; scaling to modern instruct LLMs faces severe optimization friction, and we lose our 1.4 ms symbolic verifier. | **NO** |
| **(c1) Inference-Only Layer Looping (Zero Weight Change)** | Re-executes middle layers of frozen Qwen3-4B at inference. | Fits VRAM, **$0**, zero value. | Corrupts outputs immediately. | Broken. | Directly refuted by **SOLAR DUS** (Kim et al., 2023) & **Relaxed Recursive Transformers** (Bae et al., 2025): Qwen3-4B's 36 layers have specialized depth-dependent norms/subspaces; feeding layer 24 back into layer 12 causes immediate distribution collapse. | **DEAD ON ARRIVAL** |
| **(c2) Pause / Filler Tokens & Quiet-STaR** | Appends `[pause]`/`...` tokens (Goyal et al., ICLR 2024; Pfau et al., 2024) or token-wise parallel rationales (Quiet-STaR, Zelikman et al., 2024). | Pause SFT fits ~$2, Quiet-STaR is compute-heavy. | Low if gated. | **Zero** (pause/filler tokens carry no auditable proof). | **Goyal et al. (ICLR 2024, arXiv:2310.02226)** proved **fine-tuning-only pause tokens give negligible/inconsistent gains** without pause-pretraining. **Pfau et al. (arXiv:2404.15758)** showed filler tokens only help narrow parallelizable ($\text{TC}^0$) tasks, NOT serial multi-hop/CSP search. | **NOT WORTH A PROBE** |
| **(c3) Isolated Recurrent Discrete Scratchpad Buffer** *(Refinement of (a1))* | Logic region loops over a **bounded working-memory buffer (`KV_inner`)** outside the outer NL conversation, discarding failed rounds on exit and committing only `<logic_result>`. | **Yes** (same ~$4–$5 budget as (a1), lower memory than keeping all rounds in outer prompt). | **0.0 pp** (outer context never sees failed symbolic drafts). | **100% preserved** (every round is discrete native syntax verified by Z3/AST). | Solves both the **KV-cache growth trap** and **adapter-switch KV mismatch** while delivering the exact "separate atmosphere" UX the user described. | **FOLD INTO (a1)** |

### Concrete Identity of the "Sub-Model" and the "Switch"
- **What the "sub-model" is:** A single **mode-gated all-linear LoRA (`r=8` or `r=16`, 16.5M–33M trainable params, zero new embedding rows)** attached to the frozen `Qwen/Qwen3-4B-Instruct-2507` backbone, operating strictly inside an **isolated `KV_inner` scratchpad context** under `SYS_MODE2_NATIVE` (`native_symbolic.py`). It is a *policy delta* that repurposes the full 4B transformer's attention and MLP circuits into a pure formal-reasoning engine when enabled, and vanishes cleanly (`disable_adapter()`, <1 ms toggle) when disabled.
- **What the "switch" is:** A **decoupled, zero-bleed router** (NEVER co-trained inside the symbolic LoRA's weights!). Two clean options:
  1. **v1 (Zero-Training / Immediate):** **Lightweight Frozen-Feature Prompt Router** — either (i) a tiny 2-layer MLP / logistic classifier (~50K params, trained in 30s on CPU) over the frozen base model's last prompt-token hidden state from layer 24/36, trained on `(rlvr_train + formal constraints → 1)` vs `(Big-5-disjoint general QA / code / factual / prose → 0)`, **OR** (ii) explicit tool-call prompting on the frozen base (`disable_adapter()`) where the outer model emits `<call_logic> ... </call_logic>` when it encounters a formal multi-constraint sub-problem.
  2. **Why decoupled is non-negotiable:** `diverse_5fam_1024` (`-12pp code`, `-24pp disjunctive`) and `native_kl_v2` (`-34pp BBH`, `-36pp disjunctive`) proved that asking one LoRA to handle *both* routing and symbolic execution causes catastrophic bleed via mode capture and distribution drift. A frozen-feature classifier or frozen-base tool call touches **0** base generation weights.

---

## 2. Control Flow & Wire Protocol: "Loop Until the Token, Then Continue Outer Thinking"

### Architecture Flow (Two Atmospheres, Two KV Caches, Zero Bleed)

```text
User Prompt x
   │
   ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ OUTER ATMOSPHERE: Frozen Qwen3-4B  [with model.disable_adapter():]         │
│ Cache: KV_outer (base k_proj/v_proj only — ZERO adapter contamination)     │
│                                                                            │
│  • General NL / Code / MMLU-Pro / ARC / MATH / OOD Prose:                  │
│      Router does NOT dispatch (or base does not emit <call_logic>).        │
│      Generates directly to <|im_end|> -> 0.0 pp BLEED BY CONSTRUCTION.     │
│                                                                            │
│  • Formal Sub-Problem Detected (Router=1 or base emits <call_logic>):      │
│      Pause outer generation; extract sub-problem spec q_sub;               │
│      preserve KV_outer in VRAM (or CPU if tight on 8 GB).                  │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ Hand-off (q_sub, family_hint)
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ INNER LOGIC ATMOSPHERE: Mode-Gated Logic LoRA  [enable_adapter("logic")]   │
│ Cache: KV_inner (LoRA k_proj/v_proj) — prefilled ONCE (~15–40 ms)          │
│                                                                            │
│  Prompt: [SYS_MODE2_NATIVE, q_sub]  (native ASCII/Unicode, 0 new rows)     │
│  Loop t = 1 .. T_max (T_max = 4, max_round_tokens = 96):                   │
│    1. Generate Round t until stop_id ∈ {CHECK:, FINAL, <|im_end|>}         │
│    2. Circuit-breaker check (EOS-trimmed 4-gram rep < 0.55 or 4x token     │
│       run -> immediate ABSTAIN, discard KV_inner, return to frozen base!)  │
│    3. Decision fork after CHECK: -> sample 1-token halt prob:              │
│         q_t = P_θ(token 66959 ' FINAL' | h_check,t)                        │
│         Branch A (commit): TRUE FINAL   [hard StoppingCriteria on 66959]   │
│         Branch B (revise): CONTRA: <self-diag> STEP:                       │
│    4. Gold-free verify_soundness(q_sub, sym_t, family):                    │
│         • FINAL & PASS  (and q_t >= τ_halt if no verifier): COMMIT & EXIT  │
│         • FINAL & FAIL: VETO (strip FINAL from KV_inner, append masked     │
│           ' CONTRA: <short diag>\nSTEP:' to KV_inner -> Round t+1)         │
│         • CONTRA & FAIL: append optional short diag -> Round t+1           │
│         • CONTRA & PASS (inference): safe early-commit                     │
│  Free KV_inner immediately on exit (O(1) outer memory!).                   │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │
                 ┌───────────────────┴───────────────────┐
                 │ Verified Commit (PASS)                │ Timeout / Circuit-Break
                 ▼                                       ▼
   Append ~25 tokens to KV_outer:          Append nothing (or abstain tag):
   <logic_result verified="true">          Discard failed symbolic drafts;
     ans=<val>; proof=<compact_chain>      frozen outer base continues
   </logic_result>                         pure English CoT with ZERO
                 │                         contamination!
                 └───────────────────┬───────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ OUTER ATMOSPHERE RESUMES: Frozen Qwen3-4B [with model.disable_adapter():]  │
│ Prefills ONLY the ~25 appended <logic_result> tokens onto preserved        │
│ KV_outer, then continues natural-language thinking & emits final answer.   │
└────────────────────────────────────────────────────────────────────────────┘
```

### Verified Native-Vocab Hand-off Tokenization (Zero New Embedding Rows)

Direct verification against `adapters/native_kl_v2/tokenizer.json` (Qwen3-4B vocab `151,669`, `eos = <|im_end|>` `151645`, `pad = <|endoftext|>` `151643`):

| Wire Token | Native String | Qwen3 Token Count & IDs | Role |
|---|---|---|---|
| **Commit / Halt** | `' FINAL'` / `'FINAL'` | **1 token** (`66959` / `98848`) | Single-token stopping action (`StoppingCriteria`) + calibrated probability $q_t = P_\theta(66959 \mid h_{\text{check}, t})$ |
| **Pass Marker** | `' TRUE'` / `'TRUE'` | **1 token** (`8214` / `20611`) | Pre-commit check verdict (`CHECK: ... = TRUE FINAL`) |
| **Check Boundary** | `'CHECK:'` | 2 tokens (`[34516, 25]`) | Marks end of Round $t$ draft; triggers verifier hook & decision fork |
| **Backtrack Marker** | `'CONTRA:'` | 3 tokens (`[5790, 20252, 25]`) | Opens revision branch (`CONTRA: edge(a,b) |/= STEP:`); first token `' CONTR'` (`11570`) contrasts directly against `' FINAL'` (`66959`) |
| **Outer Dispatch Tags** | `<logic>` / `</logic>` | 3 tokens each (`[27, 24225, 29]` / `[522, 24225, 29]`) | Outer frozen base hand-off delimiter (no tokenizer surgery!) |

*(Why `FINAL` beats `QED` and `HALT`: both `' QED'` (`[' Q', 'ED']`) and `' HALT'` (`[' HAL', 'T']`) are 2-token sequences in Qwen3's BPE, whereas `' FINAL'` (`66959`) is a **single native token**, giving an exact 1-token stopping head and zero-latency `StoppingCriteria` with **zero new embedding rows**.)*

### Crucial KV-Cache Mechanics (Being Honest About Adapter Switching)
You **cannot** blindly pass `KV_outer` (computed under `disable_adapter()`) directly into `enable_adapter("logic")` when using **all-linear LoRA** (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), because the LoRA modifies `k_proj` and `v_proj` at every layer—reusing base KV entries creates a silent key/value subspace mismatch for attention inside the logic region.

The **Clean Context Split (`KV_outer` vs. `KV_inner`)** solves three problems at once:
1. **Zero KV distribution mismatch:** `KV_outer` contains *only* frozen-base keys/values; `KV_inner` contains *only* logic-LoRA keys/values.
2. **True incremental KV reuse inside the loop:** `KV_inner` prefills `[SYS_MODE2_NATIVE, q_sub]` (~120–250 tokens ≈ 15 ms on A10G / ~40 ms on RTX 4070) **once**, then appends rounds $t = 1 \dots T_{\max}$ incrementally without ever re-prefilling the sub-problem.
3. **O(1) outer KV growth & zero outer context bleed:** On `FINAL` (or abstain), `KV_inner` is **immediately freed** (releasing ~350–600 tokens of working scratchpad). Only the ~25-token verified `<logic_result>` summary is incrementally appended onto `KV_outer`. On 8 GB VRAM, if `KV_outer` is long (>2k tokens), offload `KV_outer` tensors to pinned CPU RAM during the ~0.5 s inner loop (~120 MB transfer = <10 ms over PCIe) and restore on exit.

### Minimal Wire Protocol & Orchestrator Pseudocode

```python
FINAL_IDS = {66959, 98848}       # ' FINAL', 'FINAL' (single native tokens in Qwen3)
PAD_ID = 151643                  # <|endoftext|> (NEVER use eos_token_id=151645 as pad!)
EOS_ID = 151645                  # <|im_end|>

@torch.no_grad()
def run_submodel_reasoning(model, tok, user_prompt, router, T_max=4,
                           max_round_toks=96, tau_halt=0.70):
    """Outer frozen NL atmosphere delegates formal sub-problems into an
    isolated mode-gated logic atmosphere that loops until FINAL, then resumes."""
    # 1. OUTER ATMOSPHERE: 100% frozen base (0.0 pp bleed on unrouted tasks)
    with model.disable_adapter():
        route = router.classify(model, tok, user_prompt)  # frozen hidden probe or tool-call
        if not route.invoke_logic:
            return generate_base_nl(model, tok, user_prompt, max_new=1024)

        # Prefill KV_outer once; outer base frames/extracts sub-problem q_sub
        outer_prefix, kv_outer = prefill_outer(model, tok, user_prompt)
        q_sub = route.extract_subproblem(user_prompt)

    # 2. INNER LOGIC ATMOSPHERE: mode-gated LoRA + isolated KV_inner
    model.enable_adapter_layers()  # activates "logic" LoRA
    inner_msgs = [{"role": "system", "content": SYS_MODE2_NATIVE},
                  {"role": "user", "content": q_sub}]
    kv_inner, cur_ids = prefill_inner(model, tok, inner_msgs)

    rounds, verified_ans, verified_chain = [], None, None
    for t in range(1, T_max + 1):
        # Incremental generation reusing kv_inner; stops at CHECK:, FINAL, or EOS
        r_ids, kv_inner, reason = generate_step_kv(
            model, cur_ids, kv_inner,
            stop_strs=["CHECK:", "FINAL"], stop_ids=[66959, 98848, EOS_ID],
            max_new=max_round_toks, pad_token_id=PAD_ID,
        )
        r_text = decode_trimmed(tok, r_ids, eos_id=EOS_ID, pad_id=PAD_ID)
        rounds.append(r_text)

        # Circuit breaker on EOS-trimmed text (4-gram rep < 0.55 or 4x token run)
        if is_degenerate_trimmed(r_text):
            break  # ABSTAIN cleanly -> frozen base solves without contamination

        # Decision fork after CHECK:: read 1-token halt confidence q_t
        q_t = 1.0
        if reason == "CHECK:":
            dec_ids, kv_inner, q_t = decode_halt_decision(
                model, kv_inner, final_ids=FINAL_IDS, max_new=12
            )
            r_text += decode_trimmed(tok, dec_ids, eos_id=EOS_ID, pad_id=PAD_ID)
            rounds[-1] = r_text

        wants_halt = ("FINAL" in r_text)
        sound_ok, diag, parsed_ans = verify_soundness_native(q_sub, r_text, route.family)

        if sound_ok is True and (wants_halt or t == T_max):
            verified_ans, verified_chain = parsed_ans, compact_summary(r_text)
            break
        if sound_ok is None and wants_halt and q_t >= tau_halt:
            # OOD problem without deterministic parser: calibrated confidence halt
            verified_ans, verified_chain = parsed_ans, compact_summary(r_text)
            break

        # Veto premature FINAL or continue after CONTRA:
        if wants_halt:
            kv_inner = truncate_kv_tail(kv_inner, n_toks=1)  # strip FINAL token
        if t < T_max:
            fb = f" CONTRA: {diag}\nSTEP:" if diag else " CONTRA: recheck\nSTEP:"
            cur_ids = tok(fb, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)

    del kv_inner  # Free isolated working memory immediately!

    # 3. RESUME OUTER ATMOSPHERE: frozen base integrates verified result (or solves solo)
    with model.disable_adapter():
        if verified_ans is not None:
            handoff = (f"\n<logic_result verified=\"true\"> "
                       f"ans={verified_ans}; chain={verified_chain} </logic_result>\n")
            return continue_outer_from_kv(model, tok, kv_outer, handoff, max_new=256)
        # Abstain fallback: frozen base solves cleanly with zero symbolic contamination
        return continue_outer_from_kv(model, tok, kv_outer, "", max_new=1024)
```

---

## 3. Training Curriculum & Single-Pass Prerequisite Analysis

### Does Mode-Gating Change the Prior Prerequisite (`≥75%` Validity / `≤2 pp` Bleed)?
Split the answer cleanly in two:
- **Bleed Gate (`≤2 pp` Big-5 regression): YES — SOLVED BY CONSTRUCTION.** With architectural `disable_adapter()` routing, unrouted general NL/code/knowledge tasks execute on the untouched frozen base (**0.0 pp bleed**). You no longer need to burn capacity on general-NL anchors, CoT-distilled routing replay, or bare-NL Stage-1 annealing inside the logic adapter (note [train_native_rlvr.py](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py#L531-L536) already zeroes `anchor_sft`, `anchor_frac`, `routing_frac`, and Stage 1 under `--mode-gated`).
- **Single-Pass Validity Gate (`≥70–75%` on `rlvr_val`): NO — STILL MANDATORY BEFORE TRAINING LOOPS.**
  Why? Inspecting [data/rlvr_tasks_native.jsonl](file:///C:/Users/Iphone/logidense-fr/data/rlvr_tasks_native.jsonl) and [build_rlvr_tasks.py](file:///C:/Users/Iphone/logidense-fr/build_rlvr_tasks.py#L1102-L1213) shows the exact ceiling blocking `native_kl_v2` at **`0.545` `process_valid_rate`** (`0.345` hallucination rate):
  - `arithmetic` averages **9.5 lines** (explicit SSA steps) and `set` averages **6.9 lines** (explicit set intermediates).
  - `ordering` averages **4.0 lines** and `graph` averages **4.0 lines** — literally **1-line teleportation** of the entire 8-entity permutation or shortest path (`STEP: CHAIN: Basalt > Calcite > ... > Pumice END`), with **zero** intermediate constraint propagation or path relaxation steps!
  - `disjunctive` (`CASE:`/`SPLIT:`) has **0 / 2,000** training tasks.
  - **Why looping fails below ~70% single-pass skill:** Multi-round verify→refine only helps when the conditional self-correction probability $\Delta p = P(\text{valid at } t+1 \mid \text{fail at } t, \text{diag}_t)$ is materially positive. If the logic adapter has never learned intermediate deduction steps (constraint elimination, edge relaxation, case-splitting), feeding it `CONTRA: ordering violates 2/6 constraints` merely triggers another blind 1-line permutation guess—burning $3\times$ compute and driving verifier-bounce hacking. Once single-pass Mode-2 validity clears **≥72–75%** *with genuine multi-step traces*, Round 2 actually knows how to edit the single broken step/constraint!

### Splitting `reward_symbolic.py` into Gold-Free vs. Training-Only Verification
Direct inspection of [reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py) confirms exactly which checks are inference-safe (gold-free) vs. training-only:

| Family | Gold-Free `verify_soundness(prompt, native_sym)` (Inference-Safe) | Training-Only `verify_gold(pred, gold)` | Honest Caveat |
|---|---|---|---|
| **Logic** ([L361-L445](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L361-L445)) | Parse facts/query from prompt (`eval/symbolic.py`); verify **0 hallucinated edges**, connected chain from `start`, Z3 entailment (`entails`) or disjointness (`unsat`) for model's *claimed* answer, and **case-split soundness** (both disjunct branches reach target). | Compare extracted answer against `task["gold"]` / `verifier["target"]`. | 100% gold-free for prompt-parseable logic! |
| **Arithmetic** ([L604-L726](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L604-L726)) | Safe AST exact `Fraction` re-evaluation of every `STEP:` equation (`lhs == rhs`), prompt-number constant grounding, and `last_val == sym_ans`. | `last_val == gold_frac` ([L710-L714](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L710-L714)). | Checks algebraic soundness, not whether the model translated a word problem's *formula* right (catches all calculation/carry slips). |
| **Set** ([L894-L1020](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L894-L1020)) | Parse input sets from prompt; detect tampered `GIVEN:` sets; exact `frozenset` re-execution of every `STEP:` and `CHECK:`; verify `last_val == sym_ans`. | Final value matches `task["gold"]`. | 100% gold-free for all set calculation & tamper errors. |
| **Ordering** ([L1163-L1230](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L1163-L1230)) | Verify complete permutation of prompt entities + **`check_ordering_constraints_z3` = `tot_n / tot_n`** (100% of clues satisfied in Z3) + `seq[pos-1] == sym_ans`. | `target_entity` / `gold` option check ([L1219-L1227](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L1219-L1227)). | **100% gold-free AND sufficient for unique-solution CSPs** (like BBH 5-obj and `ordering_rank`!). |
| **Graph** ([L1024-L1130](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L1024-L1130)) | `graph_topo_pos`: 100% gold-free via `_z3_verify_topo_order`. `shortest/weighted`: verify **0 hallucinated edges**, connected `src -> dst` path (`verify_symbolic_chain`), and exact AST weight sum. | Compare path length/cost against `opt_hops` / `opt_cost` ([L1077-L1128](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L1077-L1128)). | **Honest note:** Gold-free soundness certifies *valid connected path + exact sum*, NOT global optimality (unless BFS/Dijkstra is run inside the verifier, which would make the verifier itself solve the graph—don't leak solver answers as feedback!). |

### Composed Mode-Gated Halting Curriculum (Zero General-NL Bleed)

Once single-pass Mode-2 skill clears the validity gate, train the iterative sub-model loop purely under `SYS_MODE2_NATIVE` (skipping Stage-1 bare-NL annealing and all general-NL anchors, since outer NL stays on `disable_adapter()`):

1. **Stage 0 — Mode-Gated Backtracking Cold-Start (~1,800 Mode-2 items, `kl_beta=0.04` clamped, stop-loss `0.28–0.32`):**
   - **65% 1-round verified traces** (multi-step `ordering`/`graph`/`logic`/`disjunctive`/`arithmetic`/`set` ending in `CHECK: ... = TRUE FINAL`).
   - **35% synthetic 2-round backtracking traces** generated programmatically in `build_rlvr_tasks.py`: perturb 1 clue/edge/arithmetic step/case branch in Round 1 → emit `CHECK: CONTRA: <compact error> STEP:` → emit corrected Round 2 → `CHECK: ... = TRUE FINAL`. Teaches both branches of the `CHECK:` fork before RL begins.
2. **Stage 1 — Mode-Gated Multi-Round ReST-EM+ (4 rounds, `K=4`, `T_max=4`, `max_round_tokens=96`, `kl_beta=0.04` with `d.clamp(-10, 10)`):**
   - **50/50 Verifier Dropout:** Half of each prompt's $K=4$ rollouts run **blind** (no Z3 feedback; premature `FINAL` eats the full `-0.40` penalty); half run **`verify_soundness()`-guided** (invalid `FINAL` is vetoed with `-0.05` bounce tax, and harness-injected `CONTRA: <diag>\nSTEP:` tokens are masked with `labels = -100` during NLL/SimPO updates).
   - **Correctness-Gated Asymmetric Stopping Reward ($R_{\text{halt}}$ from [HALTING_TOKEN_MEMO.md](file:///C:/Users/Iphone/logidense-fr/HALTING_TOKEN_MEMO.md#L68-L110)):**
     - Verified voluntary `FINAL` at minimal group round $T = T^*_{\text{grp}}(x)$: **`+1.000`** (`0.85 R_base + 0.15 exp(-0.35 max(0, T - T*))`).
     - Verified voluntary `FINAL` with extra round ($T^*+1$): **`+0.956`** (never punishes necessary multi-round search on hard tasks where $T^*_{\text{grp}} = 2$ or $3$).
     - Verified but timed out (no `FINAL`): **`+0.700`**.
     - Wrong + honest search to timeout: **`-0.200`** (strictly dominates premature surrender!).
     - Wrong + late `FINAL` ($T=4$): **`-0.250`**; wrong + premature `FINAL` ($T=1$): **`-0.400`**.
     - Stalling (`Jaccard_4(z_t, z_{t-1}) > 0.70`, `P_dup=0.25`) or EOS-trimmed degeneration: **`-0.500`** (mined as SimPO hard negatives).
   - **Calibration & Halt-Contrastive SimPO Pairs:** Pair (i) verified multi-round recovery winner vs. $T=1$ premature wrong-`FINAL` loser, (ii) verified $T=1$ winner vs. $T \ge 3$ over-thinking winner, and (iii) verified winner vs. EOS-trimmed degenerate/hallucinated loser. Track **ECE / Brier score** of $q_t = P_\theta(\text{token } 66959 \mid h_{\text{check}, t})$ vs. $V$ on blind `rlvr_val`.
3. **Separate Zero-Bleed Router (Trained Outside the Logic LoRA):**
   - Extract frozen Qwen3-4B layer-24/36 last-token hidden states (`disable_adapter()`) on 1,500 positive formal prompts (`rlvr_train` + `disjunctive`) and 1,500 negative general prompts (SciQ, OpenBookQA, Codeforces, general MATH/prose — strictly contamination-checked against Big-5). Train a tiny 2-layer MLP classifier (~50K params, <1 min, $0) tuned for **high precision (≥98%)** so general NL/code almost never enters the logic region.

---

## 4. Concrete Next Experiments, Budget & Go / No-Go Matrix

### Immediate Action 0 (Today — 5 Minutes, `$0`)
Inspect the currently running `modal_rlvr_mg.py` logs/telemetry on Modal:
1. Check `degenerate` vs. `winners` in `rlvr-r1`. Because [train_native_rlvr.py](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py#L236) passes `pad_token_id=tok.eos_token_id` and [L209-L211](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py#L209-L211) flags `raw.count("<|im_end|>") >= 3` at `rollout_bs=24`, **verify immediately whether clean winners are being flagged degenerate**.
2. Patch two real bugs in [train_native_rlvr.py](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py):
   - **Fix 1 (`rollout` + `is_degenerate`):** Set `pad_token_id=tok.pad_token_id` (`151643` = `<|endoftext|>`), slice each `row[plen:]` up to the first `tok.eos_token_id` (`151645`) / strip trailing `pad_token_id` before decoding `raw`, and run `is_degenerate` only on genuine generated tokens (4-gram uniqueness `< 0.55` or 4× identical token run).
   - **Fix 2 (`kl_k3` numerical guard, [L136](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py#L136)):** Clamp `d = (ref_logp - logp).clamp(-10.0, 10.0)` to prevent the Round-3 KL explosion (`1.70 → 30.70`) observed in [native_v2.log](file:///C:/Users/Iphone/logidense-fr/results/native_v2.log#L168-L174).

### Ranked Execution Roadmap (Sized Properly — No Toy False-Economy Runs)

| Step | Experiment | Goal | Hardware & Budget | Timing Verdict |
|---|---|---|---|---|
| **Step 1 (NOW)** | **Mode-Gated Single-Pass v2 (`native_mg_v2`)** with: (i) bug fixes above, (ii) rewritten **step-by-step `ordering_rank` & `graph_*` gold traces** (constraint elimination / frontier relaxation instead of 4-line teleports), (iii) new **400-task `disjunctive` (`CASE:`/`SPLIT:`)** family (`2,400` total native tasks), (iv) all-linear LoRA `r=16` (`33M` params, Mode-2 only, `kl_beta=0.04` clamped, 3 ReST-EM+ rounds, `K=4`, `max_new=384`). | Push Mode-2 single-pass `rlvr_val` `process_valid_rate` from **`0.545` → `≥0.75`** and `disjunctive` under Mode-2 to **`≥92%`**, with **0.0 pp** Big-5 bleed via `disable_adapter()` + frozen-feature router. | 1× Modal A10G (~3.2–4.0 hr) = **`~$3.50–$4.40`** | **DO THIS FIRST.** Unblocks both single-pass ceiling AND the multi-step primitives loops need to self-correct. |
| **Step 2 (Zero-Cost Gate)** | **Zero-Training External Loop Diagnostic** on `native_mg_v2`: implement gold-free `verify_soundness_native()` + isolated `KV_inner` loop (`T_max=3`, `CONTRA:` diagnostic injection, `disable_adapter()` abstain fallback) and evaluate `pass@1` vs. `loop@3` on `rlvr_val` (`n=200`), `BBH` (`n=50`), and `disjunctive` (`n=50`). | Measure **raw verifier-guided recovery lift** (`loop@3 - pass@1`) and confirm the isolated `KV_inner` ↔ `KV_outer` wire protocol end-to-end before spending RLVR compute on halting. | Local RTX 4070 8 GB (~25 min) = **`$0`** | **RUN IMMEDIATELY AFTER STEP 1.** |
| **Step 3 (Conditional on Gates)** | **Full Mode-Gated Adaptive Halting Sub-Model (`submodel_loop_v1`)**: Stage 0 (Mode-2 only, 35% synthetic 2-round backtracking traces) → 4 rounds ReST-EM+ (`K=4`, `T_max=4`, 50/50 verifier dropout, $R_{\text{halt}}$, `FINAL` 1-token calibration, fixed DfPO negatives, clamped `kl_k3`). | Train genuine **blind + verifier-guided self-correction & calibrated halting** inside the logic atmosphere; beat single-pass `native_mg_v2` on `hard`/`extreme` `rlvr_val` and routed `BBH` while keeping `T_easy ≈ 1.1` and `0.0 pp` unrouted bleed. | 1× Modal A10G (~4.2–5.0 hr) = **`~$4.60–$5.50`** | **ONLY AFTER STEP 1 + STEP 2 CLEAR GATES.** |

### Crisp Go / No-Go Decision Matrix

| Gate | Metric & Threshold | **GO Action** | **NO-GO / Pivot Action** |
|---|---|---|---|
| **Gate 1 (After Step 1: `native_mg_v2`)** | Mode-2 `rlvr_val` `process_valid_rate >= 0.72` **AND** Mode-2 `disjunctive >= 90%` **AND** `ordering`/`graph` proc `>= 0.65` | Proceed to **Step 2** ($0 loop diagnostic). | Inspect per-family errors on `rlvr_val`: if `ordering`/`graph` still lag <0.65, enrich step-by-step trace format or increase Stage-0 coverage before building any loop. |
| **Gate 2 (After Step 2: $0 Loop Probe)** | `loop@3` beats single-pass `pass@1` by **`>= +6 pp`** on `hard`+`extreme` `rlvr_val` (and `>= +4 pp` on routed `BBH`) with `<5%` abstain regressions | **GO to Step 3 (`submodel_loop_v1`)** — proves the logic region has real multi-round recovery headroom worth distilling into calibrated `FINAL` halting! | If `loop@3 - pass@1 < +3 pp` even *with* gold-free verifier diagnostics, the remaining errors are **not** recoverable by iterative refinement; invest budget in richer single-pass primitives / verifier-assisted best-of-$N$ instead of RLVR halting. |
| **Gate 3 (After Step 3: `submodel_loop_v1` Ship Bar)** | (i) Blind `rlvr_val` `process_valid >= 0.80` (and `> Step 1 + 4 pp` on `extreme`), (ii) adaptive compute: `mean_T(medium) <= 1.25` vs `mean_T(extreme) >= 1.8`, (iii) blind `FINAL` calibration **`ECE <= 0.10`**, (iv) routed Big-5 overall **`> base`** with **0.0 pp** unrouted bleed and **0** category dropping `> 2 pp`. | Ship two-atmosphere sub-model architecture as LogiDense's core inference & reasoning engine. | If blind `loop` collapses while verifier-guided `loop` succeeds → verifier-reliance collapse: raise blind rollout fraction from `50%` to `70%` and increase premature `FINAL` penalty. |

---

## 5. Sub-Model-Specific Risks, Reward Hacks, & Concrete Mitigations

| Risk / Failure Mode | Exact Mechanism in Sub-Model Framing | Concrete Mitigation in Our Design |
|---|---|---|
| **1. Verifier-Reliance Collapse** | If `verify_soundness()` always vetoes invalid `FINAL` during training, the logic region learns to emit `FINAL` unconditionally at $T=1$ and treat Z3 as a free retry oracle—collapsing back to 1-shot guesses on OOD tasks without a verifier. | **50/50 Verifier Dropout** during RLVR (blind rollouts eat full `-0.40` premature-`FINAL` penalty); `-0.05` veto tax per verifier bounce; mask all harness-injected tokens (`labels = -100`); gate on **blind `rlvr_val` ECE `<= 0.10`** for $q_t = P_\theta(\text{token } 66959 \mid h_{\text{check}, t})$. |
| **2. Infinite-Loop / Never-Halt / Stalling** | Policy dodges `-0.40` false-commit penalty by never emitting `FINAL` (paying `-0.20` timeout) or copy-pasting Round 1 into Rounds 2–4. | Hard `T_max = 4` and `max_round_tokens = 96`; at $T = T_{\max}$, committing `FINAL` strictly dominates timeout whenever $p \ge 0.20$ (`0.90p - 0.25(1-p) > 0.70p - 0.20(1-p)`); inter-round Jaccard-4 penalty `P_dup = 0.25` (pushes score to `-0.50`); EOS-trimmed 4-gram repetition circuit breaker. |
| **3. Premature Commit (1-Shot Guessing)** | Naive per-round length penalty makes early surrender Bayes-optimal on hard problems; 1-line teleport gold traces reinforce guessing on Round 1. | **Group-relative $T^*_{\text{grp}}(x)$** efficiency bonus (zero speed penalty when hard tasks require $T=2$–$3$); asymmetric `-0.40` at $T=1$ vs `-0.20` timeout (provably makes early surrender suboptimal for low $p_1$); **rewrite `ordering`/`graph` traces to multi-step elimination** before training loops; inference threshold $q_t \ge \tau_{\text{halt}}$ on blind tasks. |
| **4. Region Bleed into Outer NL (Weight Bleed + Context Bleed)** | Two channels: (a) leaving logic LoRA active on general prompts leaked `-12pp code` / `-24pp disjunctive` even in `diverse_5fam`, and (b) dumping failed multi-round symbolic scratchpads into the outer NL context confuses the outer base model. | **Architectural `disable_adapter()`** for outer atmosphere (0.0 pp weight bleed); **decoupled high-precision router** (never co-trained inside logic LoRA); **isolated `KV_inner` freed on exit** (outer model sees ONLY a verified ~25-token `<logic_result>` or nothing on abstain). |
| **5. KV-Cache Growth & Adapter-Switch KV Mismatch** | (a) Reusing `KV_outer` (frozen `k_proj/v_proj`) inside `enable_adapter("logic")` (all-linear LoRA `k_proj/v_proj`) silently corrupts attention keys/values; (b) keeping $T=4$ rounds in the outer prompt bloats context $4\times$ and risks OOM on 8 GB. | **Strict `KV_outer` / `KV_inner` split**: `KV_inner` is bounded at `≤ 640` tokens, reused incrementally across rounds $1 \dots T_{\max}$, and immediately `del`'d on exit. `KV_outer` grows by only ~25 tokens per logic call (optional CPU-pin offload of `KV_outer` on 8 GB if outer context >2k tokens). |
| **6. Repo Operational Traps (Already Observed)** | (a) `pad_token_id=tok.eos_token_id` right-padding falsely triggers `is_degenerate()` on short winners at `bs=24`; (b) unclamped `torch.exp(ref_logp - logp)` in `kl_k3` spiked KL `1.7 → 30.7` in Round 3; (c) `bbh_probe` (`0.78`) hid `eval_rlvr_transfer` (`0.42`) due to prompt suffix + bf16 vs 4-bit differences. | (a) Use `pad_token_id=tok.pad_token_id` (`151643`) + EOS-trim before `is_degenerate()`; (b) clamp `d = (ref_logp - logp).clamp(-10.0, 10.0)` in `kl_k3`; (c) align `bbh_probe` prompt to exact [eval/prompts.py](file:///C:/Users/Iphone/logidense-fr/eval/prompts.py#L89-L90) phrasing and log `4gram_rep` rate per round. |
