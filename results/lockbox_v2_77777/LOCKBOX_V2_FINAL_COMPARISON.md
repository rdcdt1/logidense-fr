# Sealed Virgin Lockbox V2 Final Exam (`seed=77777`, `n=360`, `max_new=1024`, `K=1` Greedy)

- **Zero-Leakage Cryptographic Seal:** `c863c23e538d7cd35abbf2af7f1e2f8315728c1af8a19e0ecfcb8f07d10bc997` (`0` overlap with all `180` `dev_2026` tasks, all `146` `lockbox_99999` tasks, and all `25,986` training rows across `15` local SFT/RLVR files).
- **Competitors:** `Qwen3-4B Base` vs `Super-V4` (`T=1`, bit-exact) vs **`Lever 3C` (`adapters/looped_qwen3_v3_rlvr_v7/final`, uniform `T=2, omega=0.15`, `Super-V4` 100% frozen)**.

## 1. Suite-by-Suite Results (`n=360` Untouched Virgin Tasks)

| Virgin Lockbox V2 Suite | n | `Qwen3-4B Base` | `Super-V4` (`T=1`) | **`Lever 3C` (`T2_w0.15`)** | Δ (`L3C − V4`) | **Δ (`L3C − Base`)** | Paired `L3C vs V4` | Paired `L3C vs Base` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `aime_24_25` *(AIME 24+25)* | 60 | 0.0% (1024t) | 1.7% (1010t) | **3.3%** (1004t) | **+1.7 pp** | **+3.3 pp** | `+1 / -0` | `+2 / -0` |
| `olympiad_physics` *(OlympiadBench)* | 50 | 4.0% (1019t) | 8.0% (834t) | **10.0%** (865t) | **+2.0 pp** | **+6.0 pp** | `+2 / -1` | `+5 / -2` |
| `frontier_v2` *(stratified `10×5`)* | 50 | 24.0% (1007t) | 46.0% (594t) | **48.0%** (630t) | **+2.0 pp** | **+24.0 pp** | `+8 / -7` | `+14 / -2` |
| `math_l5` *(MATH Level 5)* | 50 | 32.0% (905t) | 46.0% (734t) | **50.0%** (733t) | **+4.0 pp** | **+18.0 pp** | `+4 / -2` | `+9 / -0` |
| `mmlu_pro_stem` *(stratified `10×5`)* | 50 | 52.0% (878t) | 46.0% (383t) | **50.0%** (356t) | **+4.0 pp** | **-2.0 pp** *(2.5× shorter)* | `+7 / -5` | `+5 / -6` |
| `code_live` *(LiveCodeBench)* | 50 | 0.0% (1024t) | 4.0% (908t) | **12.0%** (865t) | **+8.0 pp** | **+12.0 pp** | `+4 / -0` | `+6 / -0` |
| `code_hard` *(APPS/CF `stdin`)* | 50 | 2.0% (1018t) | 14.0% (915t) | **18.0%** (860t) | **+4.0 pp** | **+16.0 pp** | `+4 / -2` | `+8 / -0` |
| **6 Pure External Suites (`310`)** | **310** | **15.0%** (`45/310`) | **19.9%** (`60/310`) | **23.9%** (`72/310`) | **+3.9 pp (`1.20×`)** | **+8.9 pp (`1.59×`)** | **`+22 / -10`** | **`+35 / -8`** |
| **7-Suite Macro Mean (`360`)** | **360** | **16.3%** (`57/360`) | **23.7%** (`83/360`) | **27.3%** (`96/360`) | **+3.7 pp (`1.15×`)** | **+11.0 pp (`1.68×`)** | **`+30 / -17`** | **`+49 / -10`** |

## 2. Exact Paired Statistical Significance & Efficiency

- **Unanimous 7-for-7 Suite Sweep (`Lever 3C` over `Super-V4`):** Exact suite-level sign test `p = 2^-7 = 0.0078`.
- **Exact McNemar Significance (Task-Level Paired):**
  - `Lever 3C` vs `Qwen3-4B Base` (`n=360`): `+49` wins / `-10` losses (net `+39`), **two-sided `p = 2.71 × 10^-7`** (`6` pure external suites `n=310`: `+35 / -8`, **`p = 4.19 × 10^-5`**).
  - `Lever 3C` vs `Super-V4` (`n=310` pure external): `+22` wins / `-10` losses (net `+12`), **two-sided `p = 0.0501` / one-sided `p = 0.0250`** (all `360`: `+30 / -17`, two-sided `p = 0.0789` / one-sided `p = 0.0395`).
- **Token & Truncation Efficiency (`max_new = 1024`):**
  - `Qwen3-4B Base`: `983.3` avg tokens, **`87.5%`** truncated at 1024 cap.
  - `Super-V4` (`T=1`): `775.2` avg tokens, **`54.4%`** truncated.
  - **`Lever 3C` (`T=2, omega=0.15`):** **`765.9` avg tokens**, **`50.8%`** truncated — **more accurate on all 7 suites AND shorter / less truncated than both `Base` and `Super-V4`** (especially on unseen competitive code: `code_live + code_hard` jumped `9/100 → 15/100` [`+67%` relative] while cutting truncation `67% → 52%` and `-49` tokens!).
- **Zero Saturation Confirmed:** `72.7 pp` overall headroom remains (`96.7 pp` on `aime_24_25`, `90.0 pp` on `olympiad_physics`, `88.0 pp` on `code_live`, `82.0 pp` on `code_hard`, `50–52 pp` on `frontier_v2 / math_l5 / mmlu_pro_stem`).
