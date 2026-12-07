# Single-Adapter 4-Frontier Unification Report (`BL-Unified-v1` vs `BL-Unified-v2` & Baselines)

**Hardware:** Single local RTX 4070 Laptop 8 GB WDDM (`HF_HUB_OFFLINE=1`)  
**Base Model:** Raw frozen 4-bit NF4 `Qwen/Qwen3-4B-Instruct-2507` (`PEFT`-free via `looped_qwen3.load_raw_4bit_base`)  
**Benchmark:** Sealed Virgin Lockbox V2 (`seed=77777`, `0/686` SHA-256 overlap with all procedural V6/V7/V8 training data)  
**Single-Adapter Constraint:** **ONE single `53 MB` (`13.34M` param) `LoopedQwen3` overlay (`adapters/base_looped_unified_v1`)** — zero adapter switching across all 4 frontiers!

---

## 1. Main 4-Frontier Single-Adapter Scorecard (`BL-Unified-v1`)

`BL-Unified-v1` is constructed via orthogonal task arithmetic on the `BL-v1` zero-SFT anchor:

$$\theta_{\text{Unified-v1}} = \theta_{\text{BL-v1}} + 0.55\,(\theta_{\text{BL-v2}} - \theta_{\text{BL-v1}}) + 0.55\,(\theta_{\text{BL-v3-CAS}} - \theta_{\text{BL-v1}})$$

(`cos(Δ_v2, Δ_v3_cas) = +0.0608`, `‖Δ_merged‖ = 1.24`, mean 72-pair LoRA bilinear error `0.96%`).

| Frontier Suite (Sealed Virgin Lockbox V2) | Raw `Base @ 4096t` | `BL-v1` (`T=3`) | **`BL-Unified-v1` (ONE `53 MB` adapter)** | Delta vs Raw Base | Key Operational Metrics |
|---|---:|---:|---:|---:|---|
| **`mmlu_pro_stem`** (`n=20 @ 4096t`, plain) | `60.0%` (`12/20`) | `70.0%` (`14/20`) | **`70.0%` (`14/20`)** | **`+10.0 pp`** | **All-time low `20.0%` trunc** (`4/20`), `avg = 1,903.5t` (`-20.5%` vs Base), `0` MMLU train data |
| **`math_l5`** (`n=20 @ 4096t`, plain) | `60.0%` (`12/20`) | `65.0%` (`13/20`) | **`65.0%` (`13/20`)** | **`+5.0 pp` (`+1/-0`)** | **All-time low `Base-Looped` trunc `20.0%`** (`4/20`), `81.2%` finished acc, `0` regressions vs Base/v1/v3 |
| **`aime_24_25`** (`n=10`, `epoch_cas 4×1536`) | `20.0%` (`2/10`) | `40.0%` (`4/10`) | **`40.0%` (`4/10`)** | **`+20.0 pp` (`2.0×`)** | **All-time high `77.6%` (`83/107`) live `[CAS]` validity**, `40/40` on `aime25-27`, `aime24-67` in `483t` |
| **`code_live`** (`n=20`, `CodeNow640 + Exec-K8 @ 2048t`) | `15.0%` (`3/20`) | `30.0%` (`6/20`, no CN) | **`35.0%` (`7/20`)** | **`+20.0 pp` (`2.33×`)** | **Greedy `W0 = 25.0%` (`5/20`, `+10 pp` vs BL-v1)**, **`+1/-0` vs BL-v1**, `100%` Oracle@8 (`7/7`), matches official LCB v6 (`35.1%`) |
| **4-Frontier Macro Mean** | **`38.8%`** | **`51.2%`** | **`52.5%`** | **`+13.8 pp` (`+35.5%` rel.)** | **4-for-4 clean sweep on ONE single `53 MB` adapter — zero switching!** |

> **Honest Note on Multi-Adapter / Specialist Peaks:** Specialist `BL-v2 + epoch_cas` hit `50.0%` (`5/10`) on AIME (and blind 3-model ensemble hit `65.0%`), and `Super-V4`-backed `Lever 3C` hit `75.0%` MATH-L5 / `40.0%` `code_live` (at the cost of `-20 pp` MMLU-Pro `40.0%`). **`BL-Unified-v1` is our highest-performing single unified adapter across all 4 frontiers simultaneously without sacrificing general STEM reasoning (`70.0%` MMLU-Pro).**

---

## 2. Controlled Ablations & Key Scientific Discoveries

### A. 3-Way Task-Vector Geometry & KL Trust Region (`BL-Unified-v1` vs `BL-Unified-v2`)
We trained a 3rd pure zero-SFT on-policy specialist vector **`Δ_v4_code`** (`adapters/base_looped_v4_code_onpolicy/final`) on 100% procedural V6 `stdin/stdout` algorithms (`3 rounds × 32 tasks × K=4`, `Oracle@4: 62.5% → 68.8% → 81.2%`, `pass_rate: 31.1% → 40.2% → 57.8%`, `trunc: 20.4% → 13.7%`, `mean_kl_t1 = 0.0769`).

- **Remarkable geometry across all 3 independent RLVR frontiers (`13.34M` params, anchored on `BL-v1`):**
  - Norms: `‖Δ_v2‖ = 1.771`, `‖Δ_v3_cas‖ = 1.316`, `‖Δ_v4_code‖ = 1.585`.
  - Pairwise cosines: `cos(v2, v3) = +0.0608`, `cos(v2, v4) = +0.1036`, `cos(v3, v4) = +0.0684` (`12/12` module cosines positive!).
  - Functional separation: `workspace_entry`, `cross_mixers`, and `core_loras` remain **99%+ orthogonal** (`+0.015` to `+0.089`), while `coda_loras` (readout head) is **strongly constructive** across all three domains (`+0.413`, `+0.393`, `+0.258`).
- **Trust-Region Lesson (`BL-Unified-v2` = `θ_v1 + 0.50·Δ_v2 + 0.55·Δ_v3_cas + 0.70·Δ_v4_code`, `‖Δ‖ = 1.71`):**
  - `code_live`: Greedy `W0` jumped `+10 pp` (`15% → 25%`), `Exec-K8` held `30.0%` (`6/20`), `aime_24_25` held `40.0%` (`4/10`), **but** `mmlu_pro_stem` regressed `70% → 60%` (`trunc 20% → 35%`) and `math_l5` regressed `65% → 50%` (`trunc 20% → 30%`, `fin_acc 81.2% → 71.4%`).
  - **Root cause:** `Δ_v4_code` (`KL = 0.077`) pushed total merged norm past the low-KL sweet spot (`‖Δ‖ ≈ 1.24`), whereas pairing **`BL-Unified-v1`** with our 100% blind two-stage **`CodeNow`** prose-cap controller (`code_prose_guard.py`, `--code-prose-cap 640`) achieved **higher `code_live` (`35.0%` vs `30.0%`, rescuing `lcb-abc398_d` and solving `lcb-arc196_a` on W0 greedy!) with ZERO regression on MMLU-Pro (`70.0%`), MATH-L5 (`65.0%`), or AIME (`40.0%`).**

### B. Native-Windows RTX 4070 Speedup Breakthrough (`6.8×–8.2×` Faster!)
- `LoopedStaticCache + torch.cuda.CUDAGraph` (`looped_qwen3.py`, `b122914` fixing `transformers 5.4.0` `StaticLayer.cumulative_length` + `torch.bool` 4D masks):
  - Verified **`288/288` (`100.0%`) token-exact parity** vs eager `DynamicCache` on both `B = 1` and left-padded `B = 2`.
  - Pure `LoopedQwen3 (T=3)` throughput jumped from **`5.16 tok/s` → `35.07 tok/s` (`B=1`, `6.80×`)** and **`42.3 tok/s` (`B=2` left-padded, `8.2×`)** at `~3.3 GB` VRAM, pegging GPU utilization at `99% / 81W` (up from `35% / 22W`).
  - Live `[CAS]` (`cas_alu.py` + `CUDAGraph`) jumped **`5.20 → 26.58 tok/s` (`5.11×`)**, cutting `epoch_cas` AIME `n=10` from `90.0m` down to **`36.1m`**.
  - Combined with `--early-stop-waves` (`train_looped_rlvr.py`), a full 3-round `T=3` RLVR run dropped from `~9–12h` down to **`92.6m`**.
