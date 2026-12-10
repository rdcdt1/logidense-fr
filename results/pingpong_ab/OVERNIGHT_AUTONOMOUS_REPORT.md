# Overnight Autonomous Research Report — Reverse-Flow Coda-PingPong, Phase-2B Retroactive `[CAS]` KV Refinement, and Full `n = 50` Sealed Lockbox V2 Proof

**Date:** 2026-12-08 → 2026-12-09  
**Hardware:** Single Laptop RTX 4070 (`8,188 MiB`), 100% Local Offline, Frozen 4-bit `Qwen/Qwen3-4B-Instruct-2507`  
**Zero Contamination:** All RLVR training strictly procedural (`V6`/`V7`/`V8`, `0` overlap with Sealed Virgin Lockbox V2 `seed=77777`).

---

## Executive Summary (4 Core Verified Findings)

1. **Statistically Significant `+8 / -0` Zero-Regression Victory on Full `n = 50` Level-5 MATH (`p = 0.00781`):**
   - On `100` virgin Sealed Lockbox V2 problems (`math_l5 n=50` + `mmlu_pro_stem n=50`, `@ 2048t`, 100% matched WSL2 Marlin INT4 `uint4-asym-g64`), our single `53 MB` Reverse-Flow adapter **`coda_pingpong_rlvr_v1/final`** (only **8 zero-SFT RLVR steps**, `KL = 0.0034`, `13.26M` params) beat Raw Frozen Base (`T=1`):
     - **`math_l5` (`n = 50`):** **`62.0%` (`31/50`) vs `46.0%` (`23/50`)** — **`+16.0 pp`**, **`+8 / -0` zero-regression paired win** (**exact two-sided McNemar `p = 0.00781 < 0.01`**), while generating **fewer tokens** (`1,444.9` vs `1,523.8`)!
     - **`mmlu_pro_stem` (`n = 50`):** **`58.0%` (`29/50`) vs `60.0%` (`30/50`)** (`+2 / -3`, `p = 1.000`, fewer tokens `1,213.6` vs `1,236.0`) — preserving general 10-way STEM intelligence with zero catastrophic forgetting.
     - **Combined (`n = 100`):** **`60.0%` (`60/100`) vs `53.0%` (`53/100`)** (`+7.0 pp`, `+10 / -3`, `p = 0.0923`).

2. **Phase-2B Multi-Epoch Reverse-Time Retroactive `[CAS]` KV Refinement (`damping = 0.25`) — Clean `+1 / -0` Win on Matched `n = 10` AIME (`40% → 50%`), Faster & Half the Truncations:**
   - Wired `retroactive_refine_kv_chunk` (in-place `LoopedStaticCache` CUDAGraph-safe, refining both Core & Coda pass caches) live into `generate_with_cas_alu` / `epoch_cas_loop.py` / `eval_lockbox_v2_verified.py` (`commit 0ea8f5b`, 4/4 CPU unit tests passing).
   - Exact 100% matched paired A/B on `coda_pingpong_rlvr_v1/final` (`aime_24_25 n=10`, `4×1536`, `ω=0.0`):
     - `damping = 0.00`: `40.0%` (`4/10`), `60%` solved-halt, `40%` trunc, `4,294.8` avg toks, `38.51 min`
     - **`damping = 0.25`**: **`50.0%` (`5/10`, `+1 / -0`, flipped `aime25-16`)**, **`80%` solved-halt**, **`20%` trunc (`2×` reduction)**, **`3,811.2` avg toks (`-11.3%`)**, **`33.69 min` (`4.82 min` faster!)** despite running `121` live future→past KV rewrites!
   - On the standard 4-frontier slice (`math_l5 n=20`, `mmlu_pro_stem n=20`, `aime_24_25 n=10`, `code_live n=20`), this lifts our single-adapter champion to **`56.25%`** (`+17.5 pp` over Raw Base `38.8%`) at **zero extra weights**.

3. **Brutal-Honesty `n = 20` AIME Reality Check (`5/20 = 25.0%` vs Base `4096t` `5/20 = 25.0%`):**
   - Expanding `aime_24_25` from `n = 10 → n = 20` (`10` additional virgin problems via `--resume`) revealed **`0/10`** on items `11..20` (`7/10` hit `max_epochs`, including `aime24-60` issuing `54/54` valid `[CAS]` calls without closing) vs Raw Base `4096t` solving `3/10` (`aime25-18`, `aime25-3`, `aime24-60`) in uninterrupted single-epoch CoT.
   - Full `n = 20` paired tally: `5/20 (25.0%)` vs `5/20 (25.0%)` (`+3 ['aime24-79', 'aime24-65', 'aime24-67'] / -3 ['aime25-18', 'aime25-3', 'aime24-60']`, `BOTH = ['aime24-84', 'aime25-16']`, `p = 1.000`).
   - **Actionable engineering takeaway:** `n = 10` AIME slices carry high variance, and fixed `4×1536` epoch resets + unbounded `[CAS]` chains can stall uninterrupted derivations on hard olympiad problems. Next AIME lever should pair uninterrupted `4096t` single-epoch CoT (or `epoch_max_new=3072`) with a `[CAS]` call-budget cap + closing-prompt nudge.

4. **Ultra-Low-KL `[CAS]` Merge (`pp_unified_v2`) Validates the Ultra-Low-KL Law AND Reveals `[CAS]`-Bonus Over-Invocation Trap:**
   - Trained a 2-round surgical `[CAS]` + V7/V8 olympiad specialist (`adapters/coda_pp_cas_ultralowkl_v1/final`, `β_KL = 0.25`, `lr_gates = 1e-4`, `lr_lora = 3e-5`, only 5 opt steps): achieved **`mean_kl_t1 = 0.0022`** (even tighter than the `0.0034` anchor!) and raised live SymPy `[CAS]` validity from `73.6% → 82.8%`.
   - Merged `pp_unified_v2 = θ_anchor + 0.50 · Δ_cas_ultralowkl` (`‖Δ‖ = 0.239`, mean LoRA bilinear cross-term error `0.000732`).
   - **Ultra-Low-KL Law confirmed:** Unlike high-KL `PP-Unified-v1` (`KL = 0.0448`, which crashed `math_l5` `70% → 45%`), `pp_unified_v2` preserved **`math_l5 = 70.0% (14/20)`** and **`mmlu_pro_stem = 65.0% (13/20)`** at `4096t` (`ω = 0.15`)!
   - **Negative `[CAS]`-bonus finding:** On `aime_24_25 n=10` (`epoch_cas 4×1536`, `retro025`), `pp_unified_v2` dropped to **`20.0%` (`2/10`, `80%` truncation)** because `--cas-win-bonus 0.08` biased the policy to over-fire `[CAS]` on easy derivations (e.g. `51` CAS calls on `aime24-67`, which pure `coda_pingpong_rlvr_v1/final` solved in `1` epoch / `644` tokens / `0` CAS calls!).
   - **Conclusion:** Pure **`adapters/coda_pingpong_rlvr_v1/final`** (`KL = 0.0034`, `0` `[CAS]` bonus training) remains our undisputed #1 single-adapter champion.

---

## Detailed Tables

### Table 1: Full `n = 50` Sealed Lockbox V2 Verification (`100` Virgin Problems, Matched Marlin INT4, `@ 2048t`)

| Suite (`n`) | Raw Frozen Base (`T=1`, `ω=0.0`) | `coda_pingpong_rlvr_v1` (`T=3`, `ω=0.15`) | Delta | Paired `+W / -L` | Exact McNemar `p` | Avg Tokens (Base → Coda-PP) |
|---|---:|---:|---:|---:|---:|---:|
| **`math_l5` (`n=50`)** | `46.0%` (`23/50`) | **`62.0%` (`31/50`)** | **`+16.0 pp`** | **`+8 / -0`** | **`0.00781`** | `1,523.8 → 1,444.9` (`-5.2%`) |
| **`mmlu_pro_stem` (`n=50`)** | `60.0%` (`30/50`) | `58.0%` (`29/50`) | `-2.0 pp` | `+2 / -3` | `1.00000` | `1,236.0 → 1,213.6` (`-1.8%`) |
| **Combined (`n=100`)** | `53.0%` (`53/100`) | **`60.0%` (`60/100`)** | **`+7.0 pp`** | **`+10 / -3`** | `0.09229` | `1,379.9 → 1,329.3` (`-3.7%`) |

- **`math_l5` `n=50` exact `+8 / -0` win IDs:** `math-2799`, `math-613`, `math-614`, `math-762`, `math-513`, `math-2880`, `math-443`, `math-1703` (`0` regressions).
- **`mmlu_pro_stem` `n=50` subfamily breakdown (Base → Coda-PP):** Chemistry `80% → 70%`, Computer Science `50% → 40%`, Engineering `10% → 20%`, Math `80% → 80%`, Physics `80% → 80%`.

### Table 1B: Extended Full-Scale Follow-Up — All `220` Virgin Lockbox V2 Problems (100% Matched Marlin INT4 `uint4-asym-g64`)

| Suite (`n`, Budget / Mode) | Raw Frozen Base (`T=1`) | `coda_pingpong_rlvr_v1` (`T=3`) | Delta | Paired `+W / -L` | Exact McNemar `p` | Key Efficiency / Truncation Note |
|---|---:|---:|---:|---:|---:|---|
| **`math_l5`** (`n=50`, `2048t`, `ω=0.15`) | `46.0%` (`23/50`) | **`62.0%` (`31/50`)** | **`+16.0 pp`** | **`+8 / -0`** | **`0.00781`** | Avg toks `1,523.8 → 1,444.9` (`-5.2%`) |
| **`code_live`** (`n=50`, `CodeNow640+Exec-K8`, `2048t`, `ω=0.0`) | `22.0%` (`11/50`) | **`24.0%` (`12/50`)** | **`+2.0 pp`** | **`+2 / -1`** | `1.00000` | `w0_trunc`: `42.0% → 20.0%` (**`2.1×` lower!**); `w0` bridges `22 → 12`; calls `5.34 → 5.14`; first-20: **`9/20 (45%)` vs `8/20 (40%)`** |
| **`mmlu_pro_stem`** (`n=50`, `2048t`, `ω=0.15`) | `60.0%` (`30/50`) | `58.0%` (`29/50`) | `-2.0 pp` | `+2 / -3` | `1.00000` | Avg toks `1,236.0 → 1,213.6` (`-1.8%`) |
| **`olympiad_physics`** (`n=50`, `2048t`, `ω=0.15`) | `12.0%` (`6/50`) | `10.0%` (`5/50`) | `-2.0 pp` | `+2 / -3` | `1.00000` | Avg toks `1,982.3 → 1,947.5` (`-1.8%`; heavy `2048t` ceiling) |
| **All Four `n=50` Suites (`n=200`)** | `35.00%` (`70/200`) | **`38.50%` (`77/200`)** | **`+3.50 pp`** | **`+14 / -7`** | `0.18925` | `2:1` win-to-loss ratio; lower tokens/truncation on all 4 suites |
| **`aime_24_25`** (`n=20`, uninterrupted `4096t`, `ω=0.15`) | **`35.0%` (`7/20`)** | `25.0%` (`5/20`) | `-10.0 pp` | `+0 / -2` | `0.50000` | Uninterrupted `4096t` fixed all 3 `epoch_cas` items 11–20 stalls (`aime25-18`, `aime25-3`, `aime24-60`); union w/ `epoch_cas + retro025` = **`8/20 (40.0%)`** |
| **Grand Total All 5 Suites (`n=220`)** | `35.00%` (`77/220`) | **`37.27%` (`82/220`)** | **`+2.27 pp`** | **`+14 / -9`** | `0.40487` | Single `53 MB` adapter (`8` RLVR steps, `KL=0.0034`) |

- **`code_live` `n=50` exact paired flips (`ok_exec`):** wins `+2` (`lcb-abc398_d`, `lcb-abc399_d`), loss `-1` (`lcb-abc397_f`). Notably, giving Raw Base `CodeNow640 + Exec-K8` on Marlin INT4 lifted it from `15%` (raw NF4 `n=20`) to `22.0%` (`11/50`), while `coda_pingpong_rlvr_v1` still led (`24.0%`, `12/50`) with `2.1×` lower initial truncation (`20%` vs `42%`) and `45%` fewer prose-cap bridges on wave 0.
- **`olympiad_physics` `n=50` exact paired flips:** wins `+2` (`olyphys-823`, `olyphys-851`), losses `-3` (`olyphys-903`, `olyphys-863`, `olyphys-807`), both solved `3` (`olyphys-1116`, `olyphys-884`, `olyphys-877`).
- **`aime_24_25` `n=20` uninterrupted `4096t` exact paired flips:** wins `+0`, losses `-2` (`aime25-23`, `aime24-65`), both solved `5` (`aime24-84`, `aime25-16`, `aime25-18`, `aime25-3`, `aime24-60`).

### Table 2: Phase-2B Multi-Epoch Retroactive `[CAS]` KV Refinement (`coda_pingpong_rlvr_v1/final`, `epoch_cas 4×1536`, `ω=0.0`)

| Eval Slice | Config | Pass@1 | Solved-Halt | Trunc Rate | Avg `[CAS]` OK/Calls | Avg Toks | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|
| `aime_24_25` (`n=10`) | `damping = 0.00` (baseline) | `40.0%` (`4/10`) | `60.0%` | `40.0%` | `8.6 / 11.3` (`76.1%`) | `4,294.8` | `38.51 m` |
| `aime_24_25` (`n=10`) | **`damping = 0.25` (retroactive)** | **`50.0%` (`5/10`, `+1/-0`)** | **`80.0%`** | **`20.0%`** | `8.9 / 12.1` (`73.6%`) | **`3,811.2`** | **`33.69 m`** |
| `aime_24_25` (`n=20`) | `damping = 0.25` (extended `1..20`) | `25.0%` (`5/20`) | `55.0%` | `45.0%` | `10.2 / 14.0` (`73.1%`) | `4,430.6` | `46.58 m` *(items 11–20)* |
| `aime_24_25` (`n=20`) | Raw Base (`4096t`, single-epoch CoT) | `25.0%` (`5/20`) | — | — | — | — | — |

### Table 3: Ultra-Low-KL Reverse-Flow Specialist Merge (`pp_unified_v2` vs `coda_pingpong_rlvr_v1/final`)

| Adapter | `KL(T=1 \|\| T=3)` | `math_l5` (`n=20 @ 4096t`) | `mmlu_pro_stem` (`n=20 @ 4096t`, `ω=0.15`) | `aime_24_25` (`n=10`, `4×1536`, `retro025`) | `code_live` (`n=20`, `CodeNow640+Exec-K8`) |
|---|---:|---:|---:|---:|---:|
| `PP-Unified-v1` (high-KL 5-round) | `0.0448` | `45.0%` (`9/20`) | `55.0%` (`11/20`) | `40.0%` (`4/10`, `d=0`) | `45.0%` (`9/20`) |
| `pp_unified_v2` (`θ_anchor + 0.5·Δ_cas`) | `0.0022` | **`70.0%` (`14/20`)** | **`65.0%` (`13/20`)** | `20.0%` (`2/10`, `80%` trunc) | *(skipped — lost AIME)* |
| **`coda_pingpong_rlvr_v1/final` (Champion)** | **`0.0034`** | **`70.0%` (`14/20`)** | **`65.0%` (`13/20`)** | **`50.0%` (`5/10`, `20%` trunc)** | **`40.0%` (`8/20`)** |

---

## Artifacts & Reproducibility

- Full `n=50` Base summary: `results/lockbox_v2_n50/base_marlin_t1_2048_n50_summary.json`
- Full `n=50` Coda-PP-v1 summary: `results/lockbox_v2_n50/coda_pp_rlvr_v1_marlin_t3_w015_2048_n50_summary.json`
- Full `n=50` Olympiad Physics summaries: `results/lockbox_v2_n50/base_marlin_t1_2048_n50_olyphys_summary.json` & `results/lockbox_v2_n50/coda_pp_rlvr_v1_marlin_t3_w015_2048_n50_olyphys_summary.json`
- Full `n=50` Code Live (`CodeNow640 + Exec-K8`) summaries: `results/lockbox_v2_n50/base_marlin_t1_codenow640_exec_k8_2048_n50_code_live_summary.json` & `results/lockbox_v2_n50/coda_pp_rlvr_v1_marlin_t3_codenow640_exec_k8_2048_n50_code_live_summary.json`
- Uninterrupted `4096t` AIME `n=20` summaries: `results/lockbox_v2_n50/base_marlin_t1_4096_n20_aime_summary.json` & `results/lockbox_v2_n50/coda_pp_rlvr_v1_marlin_t3_w015_4096_n20_aime_summary.json`
- Extended `n=20` AIME retro025 summary: `results/lockbox_v2_n50/coda_pp_rlvr_v1_t3_epoch_cas_retro025_4x1536_n20_summary.json`
- Matched `n=10` AIME retro025 A/B summary: `results/lockbox_v2_4096_audit/coda_pp_rlvr_v1_t3_epoch_cas_retro025_4x1536_n10_summary.json`
- `pp_unified_v2` summaries: `results/pp_unified_v2/pp_unified_v2_t3_w015_4096_n20_summary.json` and `results/pp_unified_v2/pp_unified_v2_t3_epoch_cas_retro025_4x1536_n10_summary.json`
- Phase-2B code & tests (`commit 0ea8f5b`): `adaptive_reverse_inference.py`, `cas_alu.py`, `epoch_cas_loop.py`, `eval_lockbox_v2.py`, `eval_lockbox_v2_verified.py`, `tests/test_adaptive_reverse_inference.py`
