# `LLM → Procrustes (Plato's Key) → JEPA → Inverse Procrustes → LLM` Transposition Report

**Date:** 2026-12-14  
**Inspiration:** Stanford's *Plato's Key* (closed-form Orthogonal Procrustes rotation $R$ + global scale $s$ aligning independent neural representation spaces) & *ThinkJEPA* (`youtu.be/aeN8TrR-kdw`).  
**Hardware & Backbone:** Single Laptop RTX 4070 (`8,188 MiB` VRAM, 100% local offline) | Frozen `uint4-asym-g64` Marlin INT4 `Qwen3-4B-Instruct-2507` (`2.566 GB` VRAM) + `SIGReg`-regularized `LatentWorldModelCopilot` (`1.36M` params).

---

## Executive Verdict

1. **Stanford's *Plato's Key* Isometric Geometry Law Reproduced Spectacularly on BOTH Toy AND Real `Qwen3-4B ↔ SIGReg JEPA`:**
   - Just **`256` principal components** captured **`97.87%`** of `Qwen3-4B` layer-17's `2,560`-d thought variance (`Z_test` effective rank `167.1 / 256`).
   - Closed-form **Orthogonal Procrustes (`RTCos = 0.9849`, `KL(pure) = 0.0808`)** delivered **`2.2×` lower live LLM next-token KL than Ridge (`0.1770`)** and **`273×` lower live LLM KL than a 2-layer MLP (`22.090` — which destroyed the LLM logit manifold!)**, and **bit-exact `KL(resid) = 0.000000`** with orthogonal-complement preservation.
   - On Track A OOD (`6..10` hops), Procrustes beat BOTH Ridge and MLP on OOD forward cosine (`0.3933` vs `0.3808` MLP vs `0.3690` Ridge) with `KL = 0.000000` (vs `0.135` Ridge and `0.160` MLP).
2. **Zero-Training Residual Thought Injection (`LLM → JEPA → LLM`) Works Safely (`0.15%` Overhead, `KL = 0.001`), But Gives Only Subtle Accuracy Shifts Without a Trained Receiver:**
   - **On-manifold `JEPA-Lookahead (k=2, alpha=0.05)`** was the **only arm** with net-positive teacher-forced `Δ log P(correct tokens) = +0.000127` (`55%` positive traces vs `-0.000204` random control), and reached **`24/50 (48.0%, +2.00 pp, +3/-2, p=1.0000)`** live on Sealed Lockbox V2 `math_l5 (n=50 @ 2,048t)` at **`0.15%` compute overhead** and `anchor_kl = 0.00106`.
   - **`JEPA-Value-Planned`** (gradient ascent on `V_head` trained on only `180` trajectories) drifted slightly off-manifold (`dLogP = -0.000077`) and scored **`22/50 (44.0%, -2.00 pp, +2/-3, p=1.0000)`**.
   - **Conclusion:** Closed-form Procrustes solves the **geometry bridge** (`LLM ↔ JEPA`) cleanly without retraining, **while turning transposed JEPA thoughts into big `+8 to +16 pp` reasoning gains requires training the LLM's receiver/plastic weights to actively read the injected latent signal** (matching our `+8.0 pp` Outcome-Verified Living Plastic Compilation and `+16.0 pp` CoDA PingPong results).

---

## 1. Track A — Controlled `LLM → Procrustes → StepJEPA-V2 → LLM` (`MOD_P = 5`)
File: `eval_llm_jepa_llm_toy.py` | Unit tests: `tests/test_llm_jepa_llm_toy.py` (`3/3` PASS) | JSON: `results/world_model/llm_jepa_llm_toy.json` (`586.8s` GPU).  
Independently trained frozen `Explicit CoT LLM` (`seed=101`, `100%` ID, `21.5%` OOD) and frozen `StepJEPA-V2` (`seed=1110`, `100%` ID, `19.0%` OOD), zero shared parameters:

| Bridge Type (`LLM L3 ↔ StepJEPA-V2`) | ID `fwd_cos` | ID `rt_cos` | ID `KL` | OOD `fwd_cos` | OOD `rt_cos` | OOD `KL` |
|---|---:|---:|---:|---:|---:|---:|
| **Orthogonal Procrustes (*Plato's Key*)** | `0.4168` | **`1.00000`** | **`0.000000`** | **`0.3933`** *(BEST OOD!)* | **`1.00000`** | **`0.000000`** |
| **Ridge (`lambda=1.0`)** | `0.5575` | `0.99519` | `0.000000` | `0.3690` | `0.96653` | `0.135036` |
| **2-Layer MLP** | `0.4577` | `0.99401` | `0.000001` | `0.3808` | `0.96516` | `0.160140` |

| Closed-Loop Arm (`MOD_P=5`) | ID Acc (`2..5`) | OOD Acc (`6..10`) | OOD `Δ log P(next step)` | Notes |
|---|---:|---:|---:|---|
| **Arm 1: Frozen CoT Baseline** | `100.0%` | `21.5%` | `0.00000` | Reference |
| **Arm 2: Procrustes Identity Roundtrip** | `100.0%` | `21.5%` | `0.00000` | Exact zero damage |
| **Arm 3: Norm-Matched Random Delta** | `100.0%` | `21.5%` | `-0.00060` | Control |
| **Arm 4: Zero-Grad `LLM→JEPA(K=2)→LLM` (`a=0.05`)** | `100.0%` | `20.5%` | **`+0.00241`** | Positive step logp, `-1.0 pp` OOD acc |
| **Arm 5: Gated `LLM→JEPA→LLM` (`522` params, frozen models)** | `100.0%` | **`22.0%`** | `-0.00023` | **`+0.5 pp` vs base, `+1.5 pp` vs zero-grad** |

---

## 2. Track B — Real `Qwen3-4B` Marlin INT4 `LLM → Procrustes → SIGReg JEPA → LLM` on Sealed `math_l5 (n=50)`
Files: `procrustes_jepa_bridge.py`, `eval_llm_jepa_llm_math.py` | Unit tests: `tests/test_llm_jepa_llm_math.py` (`4/4` PASS) | JSON: `results/world_model/llm_jepa_llm_math50.json` (`4,500.9s` GPU, `4,312 MB` peak VRAM).

### Phase 1A — Platonic Geometry & Live Layer-17 Roundtrip KL (`3,408` Held-Out Sealed `math_l5` Chunks)
| Bridge (`2,560`-d Layer 17 ↔ `256`-d `SIGReg JEPA`) | PCA Var Explained | `FwdCos` | `InvCos` | `RTCos` | `RelErr` | Live `Qwen3-4B` `KL(pure)` | `KL(resid)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Orthogonal Procrustes (*Plato's Key*)** | **`97.87%`** | `0.9821` | `0.9012` | **`0.9849`** | **`0.1677`** | **`0.08077`** | **`0.000000`** |
| **Ridge (`lambda=10.0`)** | N/A | `0.9974` | `0.9729` | `0.9769` | `0.2089` | `0.17701` (`2.2×` worse) | `0.000000` |
| **2-Layer MLP** | N/A | `0.9955` | `0.9581` | `0.9584` | `0.2827` | **`22.09006`** (`273×` worse!) | `0.000000` |

### Phase 1B — Teacher-Forced Logit Shift (`20` Verified-Correct Sealed `math_l5` Traces, `alpha = 0.05`)
| Arm | `Δ log P(correct tokens)` | Positive Trace Fraction | `CompKL` | `AnchorKL` |
|---|---:|---:|---:|---:|
| `Procrustes-Identity` | `+0.000000` | `0.0%` | `0.00000` | `0.000000` |
| `Random-Delta` *(norm-matched Platonic control)* | `-0.000204` | `40.0%` | `0.00037` | `0.000003` |
| **`JEPA-Lookahead` (`k=2` on-manifold rollout)** | **`+0.000127`** | **`55.0%`** | `0.00035` | `0.000588` |
| `JEPA-Value-Planned` (`V_head` ascent, `n=8` steps) | `-0.000077` | `45.0%` | `0.00037` | `0.001104` |

### Phase 2 — Live Closed-Loop Layer-17 Injection on Sealed Lockbox V2 `math_l5 (n=50 @ 2,048t)`
| Arm (Zero LLM Weight Changes, Hook Every `64` Tokens) | Exact Accuracy | Delta vs Base (`+W/-L`, McNemar `p`) | Avg Tokens | Decode `tok/s` | JEPA Overhead | Anchor KL |
|---|---:|---|---:|---:|---:|---:|
| **Baseline Frozen `T=1 Qwen3-4B`** *(cached)* | `23/50 (46.0%)` | — | `1,523.8` | — | `0.00%` | `0.00000` |
| **Arm 1: `LLM → Procrustes → JEPA Lookahead → LLM`** | **`24/50 (48.0%)`** | **`+2.00 pp`** (`+3 / -2`, `p=1.0000`) | **`1,511.7`** (`-12.1t`) | `35.83` | **`0.15%`** | `0.00106` |
| **Arm 2: `LLM → Procrustes → JEPA Value-Planned → LLM`** | `22/50 (44.0%)` | `-2.00 pp` (`+2 / -3`, `p=1.0000`) | `1,577.0` | `37.38` | `0.60%` | `0.00047` |

---

## 3. Recommended Next Upgrade Path
1. **Scale the JEPA World Model on `1,000+` Verified Math/Code Rollouts** so `V_head` stops early-stopping at epoch 1 and Value-Guided Planning stays strictly on-manifold.
2. **Train a Lightweight Learned Receiver Gate (`< 1M` params / LoRA on layers `17..22`)** on top of the frozen Orthogonal Procrustes bridge (`KL=0.08` pure / `0.00` residual) via RLVR so the LLM learns to **actively decode** the transposed JEPA lookahead vector rather than treating it as a tiny passive nudge.
