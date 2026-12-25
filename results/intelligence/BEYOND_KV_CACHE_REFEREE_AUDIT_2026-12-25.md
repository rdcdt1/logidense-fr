# Independent Referee Audit — *Beyond the KV Cache* (LogiDense-FR)

**Auditor:** paper-auditor (independent, adversarial but fair)
**Date:** 2026-12-24
**Primary target:** `C:\Users\Iphone\logidense-fr\paper\beyond_kv_cache.md` (208 lines; `.tex` 629 lines consulted for wording not in the Markdown)
**Secondary target:** `paper\paper_a_hybrid_kv_svd.md` (24 lines)
**Method:** read-only; no project files edited; no GPU jobs run. JSON parsed with scratch scripts under `diag\audit_tmp`. McNemar p-values and Wilson intervals were recomputed from the counts. Numerical errors quoted from CPU unit tests were not re-run.

**Evidence base:** `results\intelligence\*.json`, especially `kv_v41_compress_bench.json`, `kv_v41_parity_audit.json`, `fwem_f1_results.json`, `fwem_f2_analytic.json`, `multislot_fwkv_f3.json`, `teacher_theorem_transfer_g7.json`, `code_compiled_neurogenesis_g8.json`, `memory50b_neurogenesis_unified_v2.json`, `qwen35_kvfree_cognitive.json`, `qwen35_o1_window.json`, `qwen35_o1_end2end_niah.json`, `qwen35_svd_superposition.json`, `qwen35_svd_pareto_n100.json`, `qwen35_svd_v2_law19_longdoc.json`, `qwen35_pp_twostage_py.json`, `cas_showdown_r4.json`, `cognitive_engine_c1.json`, `multiday_compounding_c2.json`, `self_neurogenesis_g6.json`, `qwen35_4096_o1_intelligence_i11.json`, `paper_a_final_checks.json`, `paper_a_reviewer_controls.json`, `paper_a_opus_decisive_summary.json`, and A-1 files `qwen35_learned_kv_a1.json`, `qwen35_learned_kv_extreme_a1b.json`, `qwen35_paper_b_controls_a1c.json`, `qwen35_paper_b_upgrades_a1d.json`, plus `INTELLIGENCE_PUSH_REPORT.md` (a later secondary summary, dated 24 Dec).

---

## 0. Executive verdict

**The arithmetic is unusually clean; the framing is not.** Almost every number in the primary tables matches a result JSON to rounding, and the exact McNemar p-values recompute correctly. The paper is a serious empirical engineering memo with genuinely useful negative results.

**But the central title claim is ahead of the evidence.** The paper does **not** eliminate the KV cache:

- Pillar 1 keeps a **18.0 MiB BF16 KV cache** (`Sink64+Win512`) plus a **49.50 MiB fixed GDN recurrent state** (67.5 MiB total fixed GPU state). That is *O(1) in context length L*, not zero KV.
- Removing the 8 full-attention KV layers entirely gives **0/15** on episodic recall (`gdn_only_r16_int8_ZERO_KV`). The paper itself defers "distilling the remaining 8 full-attention layers … to achieve strict O(1) memory for both reasoning and verbatim recall" (L202).
- Pillar 2 "fast-weight states" are an **exact KV cache cached in CPU RAM** (`AnalyticFastWeightKVBank`; 12.85 MB per slot, 17.47 MB average), compressed for Qwen3.5 by SVD+INT8; the SVD-compressed slot still **retains 1.43 MB of BF16 KV** and a quantized convolution state.
- The "0.00 MB KV" labels for Pillars 3 and 4 mean **zero KV for the added memory tier**; the running Qwen3-4B/Qwen3.5-4B transformer still uses its normal attention KV cache. Generation in the Tier-2/Tier-3 scripts uses `max_new_tokens` with the base model's cache; only logit probes pass `use_cache=False`.
- "O(1) memory" is true for the GPU working state as a function of L, but **not for total system memory**: the O1-v2 SVD spill grows in CPU RAM with document length, the Tier-1 bank grows with the number of stored slots, the Tier-2 bundle count grows with consolidated facts, and the Tier-3 archive is 10.07 GB on disk.

**The most damaging concrete synthesis problem** is Pillar 1's headline: the **12/20 = 60% SmartCascade** was measured by `qwen35_pp_twostage_py.py` on a **full-KV, 1,536-token run with no eviction code**, while the O(1) window result (10/20 vs 11/20) is a separate run without the Python cascade. The two halves of Pillar 1 were never evaluated jointly. The "30.0% inline [CAS]" comparator is a different backbone and adapter (Qwen3-4B Coda-PP-v4-CAS, n=50), not a Qwen3.5-4B inline-CAS arm. The +10 pp cascade gain is 2 wins, 0 losses, exact McNemar **p = 0.5**, and Stage-2 Python alone solves only **4/20**.

**Several selective-reporting problems are material:**

- The paper says eviction "destroys verbatim NIAH retrieval (16/16 → 4/16, 0/12 evicted)". True for eviction-only. But `qwen35_o1_end2end_niah.json` (written 18:44, before the draft's 18:57 timestamp) already showed that Sink64+Win512 + 3.4 MB SVD spill rescues **15/16 evicted needles, 19/20 total**. The paper never mentions it. That rescue is relevant to the very claim under audit.
- Abstract L23: the archive "consolidates into Tier-2 weights (26/30 total, 9/10 unseen applications)". The JSON's **pure weights are 19/30, app 2/10**; 26/30 and 9/10 are *grown weights → Python*. The body table is closer, the abstract overstates.
- Abstract L22 and L123/L208 claim **"0% poisoning under context-isolated dual verification"**. G-6 records 0 false accepts among only 3 verifier runs and 2 commits. But the later C-2 JSON has **`poison_count: 1`** (fam10 committed with `a_ans="26"`, `b_ans=""`, `actually_correct_telemetry=false`). C-2's paragraph (L190) omits this poison entirely.
- C-1 (L189) says the engine "kept 3/3 dense theorems in Tier-1". True as retention, but the same JSON records **`day2_tier1_lossless_theorems: "0/3"`** after reload. The paper omits that failure.
- "SVD-compressed lossless wake slots" (L208) is a misnomer: `svd_r4_int8` has relative Frobenius error **0.1814** and uses INT8. It is lossy compression with 15/15 task accuracy on n=15, not lossless. A later n=100 run exists with different numbers (r4 95/100, r2 96/100, exact 87/100, GDN-zeroed 85/100) and supersedes the r4 recommendation.

**Verdict:** Major revision required. The empirical core is credible and valuable; the paper should be reframed as **bounded-GPU-KV inference with a multi-tier external memory hierarchy**, not as KV elimination or as a demonstrated integrated four-pillar system. If Track A-1 is added, it materially strengthens the bounded-memory claim up to 2M single-needle tokens but still does not eliminate KV, and its 10.5M failure must be reported.

---

## 1. What the paper actually claims, and what it defers

### 1.1 Actual claims (with lines)

| Area | What is claimed | Lines |
|---|---|---|
| Title / frame | "Beyond the KV Cache: Eliminating Unbounded Context Memory on Edge GPUs" via hybrid DeltaNet fast-states, SVD working slots, cone-gated neurogenesis, 50B-token NVMe archives | L1 |
| Scope | 24 controlled offline experiments; one RTX 4070 8,188 MiB; Qwen3-4B-Instruct-2507 (36 full-attn, T=3 Ping-Pong) and Qwen3.5-4B (24 GDN + 8 full-attn) | L12, L37–L41 |
| Law A | Post-hoc INT8/FP4 KV quantization collapses T=3 math_l5 from 62.0% to 48.0% (p=.0156) and 46.0% (p=.0215); kernels bit-exact; 6.29× compression; "memory must be moved out of attention KV" | L14, L49–L59 |
| Law B | A faithful d=2560 FWEM backport (12.03M slow params) writes in 90–110 ms but scores 0/10 zero-shot and 41/41 false triggers without cone gating | L15, L65–L70 |
| Law C | Evicting only the 8 full-attn KV layers destroys verbatim NIAH (16/16→4/16, 0/12 evicted) yet math_l5 survives O(1) 512-token eviction at parity (10/20 vs 11/20, p=1.0); fixed 49.50 MB GDN state is a 3.95× short-slot tax; naive state summation fails (0/10) | L16, L76–L79 |
| Law D | FFN neurogenesis gets 9/10 unseen applications at 0 MB KV, but only 2–3/10 on dense Olympiad theorems and 1/10 when compiled to bare code | L17, L85 |
| Pillar 1 | O(1) hybrid working window (Sink+Win512) paired with clean 2-stage externalized Python verification: 12/20=60% SmartCascade, 0 regressions, vs 30.0% inline [CAS] | L19–L20, L108–L111 |
| Pillar 2 | Zero-training analytic fast-weight states 70/70 on Qwen3-4B; 6/10 Olympiad siblings and 8/10 3-hop RoPE at 6.56e-7; SVD r=4 INT8 compresses slots 51.00→3.39 MB (15.04×) at 15/15 and 26.6 ms | L21, L113–L116 |
| Pillar 3 | 2.70 MB BF16 sparse SwiGLU FFN + skip edges, 0.00 MB KV, 4.48 ms routing, 0/41 false triggers at N=1,000, 0% poisoning, 3/3 anti-stale retirement | L22, L118–L123 |
| Pillar 4 | 100M-chunk / 51.20B-token C/OpenMP popcnt inverted NVMe index, 10.07 GB disk, 0.00 MB VRAM, 10/10 recall at 122 ms; consolidates into Tier-2 weights 26/30, 9/10 unseen apps after archive deletion; 5-day monotonic compounding 0/10→3/10, 0/41 interference | L23, L125–L126 |
| Memory table | Qwen3-4B KV 36/144/576/2,304 MB at 256/1k/4k/16k; Qwen3.5 totals 57.5/81.5/177.5/561.5 MB; O(1) Sink64+Win512 57.5/67.5/67.5/67.5 MB; SVD Tier-1 3.39 MB; Tier-2 2.70 MB; Tier-3 10.07 GB | L134–L142 |
| Main tables | SVD Pareto (Table 5.2), 13-track master table (5.3), CAS table (5.4), C-1/C-2 lifecycle | L144–L190 |
| Conclusion | A single 8 GB GPU can unify O(1) working reasoning, 3.39 MB SVD-compressed lossless wake slots, zero-KV neurogenesis, and 51.2B-token archival consolidation into a persistent, self-compounding cognitive engine | L208 |

### 1.2 Explicitly deferred or qualified

- **L196:** larger multi-seed evaluations across broader reasoning benchmarks are needed; current n=50/20/10–30.
- **L197:** scaling to 32B–70B and multi-GPU serving is future work.
- **L198:** SVD r=4 INT8 verified only on short episodic slots (~50–90 tokens); "long-document slots (1k–8k) will require higher rank r or hierarchical chunked slots."
- **L199:** the 100M background chunks of the 51.20B-token index are **synthetic** (calibrated PCA-512 covariance + Zipfian entity spectrum of real Qwen3-4B hidden states), not raw web text.
- **L201:** delta-centered DeltaNet superposition is an open milestone.
- **L202:** **"Distilling the remaining 8 full-attention layers … to achieve strict O(1) memory for both reasoning and verbatim recall" is explicitly open.** This is the cleanest admission that strict O(1) for both capabilities is not yet achieved.
- `.tex` L199: "Active reasoning can run in strictly bounded O(1) working KV … whereas exact verbatim facts *cannot* survive 8-layer KV eviction and must live in Tier-1/2/3 memory."
- `.tex` L617: same two open milestones.

**Not deferred but not demonstrated:** a joint end-to-end run of all four pillars on one backbone, and a Pillar-1 run combining the bounded window with the Python cascade.

---

## 2. Audited-claims table

Status labels: **Verified** = matches primary JSON; **Verified\*** = number matches but with a material caveat or ambiguous scope; **Overclaim** = wording/framing exceeds evidence; **Mismatch** = a stated number/list/range does not match the record; **Unverified** = no primary result JSON located. "intel/" abbreviates `results/intelligence/`.

| # | Claim | Paper line | Source evidence | Status |
|---:|---|---|---|---|
| 1 | Single RTX 4070, 8,188 MiB, both 4B backbones Marlin W4 + BF16 lm_head | L6, L12, L37–L40 | Architecture arithmetic checks: Qwen3-4B 36×8×128×2×2 B = 144 KiB/token; Qwen3.5 8×4×256×2×2 B = 32 KiB/token; GDN 24×32×128×128×4 B = 48 MiB + 1.5 MiB conv = 49.5 MiB | Verified (arithmetic); hardware log not independently inspected |
| 2 | "24 controlled … experiments"; "All 13 Verified Tracks" | L12, L156 | No experiment manifest/count in JSON; Table 5.3 has 13 rows, some combining two tracks (G-7/G-8; Q35-KVFree twice) | Unverified (count/definition) |
| 3 | Law A baseline: bf16+none 62.0% (31/50), 19 truncated, finished precision 93.5% (29/31) | L14, L53 | `kv_v41_parity_audit.json` | Verified |
| 4 | Base T1 46.0% (23/50), 25 truncated, 84.0% (21/25), +0/−8 vs bf16 T3, p=0.00781 | L54 | same | Verified |
| 5 | int8+none 48.0% (24/50), 24 truncated, 84.6% (22/26), +0/−7, p=0.01562 | L55 | same | Verified |
| 6 | fp4_e2m1+all 46.0% (23/50), 27 truncated, 87.0% (20/23), +1/−9, p=0.02148 | L56 | same | Verified |
| 7 | int8+all 42.0% (21/50), 27 truncated, 87.0% (20/23), +0/−10, p=0.00195 | L57 | same | Verified |
| 8 | Teacher-forced KL/top-1: 0.00000/100%; 0.00084/99.32%; 0.05672/95.24%; 0.00225/99.32% | L53–L57 | `kv_v41_compress_bench.json` logit_kl_matrix | Verified |
| 9 | Triton dequant max diff 0.0 for int8/int4/fp4; bf16+none matches stock generate 4/4; CUDAGraph vs Eager 0/128 across 512 boundary | L49 | `kv_v41_parity_audit.json` | Verified |
| 10 | "6.29× KV VRAM compression" (fp4+all B=8,L=2224: 773.2 MB KV, 84.1 tok/s); 16,400t in 3,825.5 MB peak | L49 | `kv_v41_compress_bench.json`: B8 fp4_all kv 773.19 MB, agg 84.11 tok/s; B1_16384_fp4_all peak 3825.5 MB. 6.29× is **per-sequence** vs B4 bf16_none 2432.5/4=608.1 MB vs 773.19/8=96.65 MB; total ratio B4→B8 is 3.15×. 84.1 is aggregate (10.51/seq) | Verified\* (per-sequence, not total) |
| 11 | "erases the entire +16.0 pp gain of looping" | L59 | 62−46=16 pp; int8 48 vs base 46; fp4 46 vs 46. Single benchmark, one adapter, four comparisons without multiplicity correction (Holm would leave int8 p=.0156 and fp4 p=.0215 borderline at α=.0125) | Verified as description; overgeneralized as a "law" |
| 12 | FWEM: 12,028,165 slow params; 240 episodes; 924.2 s ON / 908.1 s OFF; 4,622.3 MB peak | L15, L65 | `fwem_f1_results.json` | Verified |
| 13 | FWEM write 110.47 ms ON / 90.94 ms OFF; CE 3.779→0.719, 0.730→0.445, 0.465→0.402; norms 4.000≤4.0 at K=20 | L65–L67 | same (3.7794→0.7187; 0.7297→0.4446; 0.4652→0.4024; 4.0) | Verified (training CE only, not held-out) |
| 14 | FWEM 0/10 direct, 0/10 paraphrase, 0/10 overwrite latest, 0/10 co-resident, 0/20 capacity, both ON/OFF | L15, L68 | same | Verified |
| 15 | Without cone gate 41/41 false triggers, max Δlogit 10.25, mean 8.48; with gate 0/41, 10/10 bit-exact, 0.0 diff | L15, L68 | same (ON arm; OFF `interference_audit` is null) | Verified\* (ON arm only for interference) |
| 16 | NIAH: full 16/16; Sink64+Win512 4/16, strictly evicted 0/12, 18.0 MB fixed KV; Sink16+Win64 0/16 at 2.5 MB | L16, L77 | `qwen35_o1_window.json` | Verified |
| 17 | `gdn_only_r16_int8_ZERO_KV` 0/15 | L16, L154 | `qwen35_svd_superposition.json` (avg slot 4.17 MB) | Verified |
| 18 | math_l5 n=20: 10/20 vs 11/20, +0/−1, p=1.0; max KV 41.44 vs 73.44 MB (1.77×); avg 21.31 vs 39.70 MB | L16, L77 | `qwen35_o1_window.json` | Verified numbers |
| 19 | "survives … at statistical parity" / "establish … parity for Law #18 (p=1.0)" | L16, L77, L196; .tex L619 | Same JSON: only **one discordant pair**; Wilson 95% CI 29.9–70.1% (arm) and 34.2–74.2% (full). Later I-11 n=50 at 4,096t: 32/50=64% vs 37/50=74%, 0 wins/5 losses, p=.0625, 2.67× less KV | Overclaim (non-rejection presented as parity; later trend negative) |
| 20 | Win256: 8/20 (40%) vs 11/20, +0/−3, p=0.25, 2.20× less KV | L77 | `qwen35_o1_window.json` (max KV 33.44 vs 73.44 MB) | Verified |
| 21 | "across 100–829 evictions on solved problems at 20.2–20.7 tok/s" | L77 | Same JSON: 10 solved, one with **0 evictions**; 9 solved with >0 evictions span 100–829 but throughput **19.14–20.41 tok/s**; all 20 rows 17.17–20.70 tok/s | Mismatch (minor range) |
| 22 | Q35-O1 peak 3,699.2 MB | L77, L170 | `qwen35_o1_window.json` | Verified |
| 23 | Qwen3.5 fixed state 49.50 MB; short slots 50.81–51.00 MB; 3.95× larger than Qwen3-4B 12.85 MB "KV" | L16, L78 | `qwen35_kvfree_cognitive.json` (50.81), `qwen35_svd_superposition.json` (51.00), `fwem_f2_analytic.json` (K=1 bank RAM 12.85 MB). 50.81/12.85=3.954. 12.85 MB is the whole Q3 analytic bank slot, not pure KV | Verified\* (label "KV" imprecise) |
| 24 | SVD Pareto Table 5.2: exact 51.00 MB 15/15; r32_bf16 15.00/3.40×/14/15; r16_bf16 9.00/5.67×/15/15; r16_int8 5.68/8.98×/15/15; r8_int8 4.15/12.29×/15/15; r4_int8 3.39/15.04×/0.1814/26.63 ms/15/15; gdn_only_r16_int8_ZERO_KV 4.17/12.23×/0/15 | L148–L154 | `qwen35_svd_superposition.json` | Verified (n=15) |
| 25 | "SVD r=4 INT8 (3.39 MB, 15.04×)" "shatters" the 49.50 MB state tax | L21, L78, L116 | 3.39 MB is the **whole slot**: in later n=100 decomposition, avg GDN r4 = 0.762 MB (63.0× on GDN), avg BF16 KV retained = 1.432 MB, remainder conv/overhead. The 15.04× is total-slot vs 51.00 MB, not state-only | Verified\* (attribution imprecise) |
| 26 | Later SVD evidence (post-draft) | — | `qwen35_svd_pareto_n100.json` (22:29, after md 18:57): exact 87/100, r16 86, r8 91, r4 95 (3.319 MB total, 15.35×), r2 96 (2.938 MB, 17.34×), r1 95, gdn_zeroed_8L_kv_only 85/100, kv_zeroed GDN-only 0/100. `paper_a_reviewer_controls.json`: r2 vs full +11/−2 p=.0225; r2 vs gdn_zeroed +13/−2 p=.0074 | Outdated recommendation (r2 better than r4; r4 not "lossless") |
| 27 | Law C superposition: gdn_only 1/10 at 38.1 ms; gdn+rope_kv 0/10 at 54.4 ms; "triples shared system-prompt matrix" | L16, L79 | `qwen35_svd_superposition.json` (1/10, 38.11 ms; 0/10, 54.35 ms). Norm-tripling is a proposed mechanism, not measured in JSON. Abstract L16 quotes only 0/10, omitting 1/10 | Verified numbers; mechanism Unverified; abstract selective |
| 28 | G-7: 7/10 original unsolved rescued (+3/5 math_l5, +4/5 AIME), 0/41 FP, 3,727.4 MB; ~8.7 s/family; unseen siblings 2/10 pure, 3/10 Grown→Py vs 2/10 frozen | L85, L165 | `teacher_theorem_transfer_g7.json`: total 7/10, math 3/5, AIME 4/5, peak 3727.4, walls mean 8.65 s, params 1,364,480; arm_a 2/10, arm_b 3/10, frozen 2/10 | Verified |
| 29 | G-7 transferred to siblings "(fam03, fam04, fam06)" | L85 | JSON: arm_b (Grown→Py) correct = **fam03, fam04, fam07**; arm_a pure correct = **fam03, fam06**. No consistent set fam03/04/06 | Mismatch (minor) |
| 30 | G-8: 10/10 sleep round-trip gate, 1/10 unseen siblings (vs 6/10 F-3), 0/41 FP, 3,516.8 MB; bare-code docstring stripping causes caller mis-invocation (e.g. z=15 vs z²=225) | L85, L165 | `code_compiled_neurogenesis_g8.json`: gate 10/10, siblings frozen 2/10, G7 3/10, F3 6/10, G8 1/10, adaptive 1/10, peak 3516.8, FP 0/41. G-8 code bundles are 1,733,120 params (≈3.47 MB BF16), not 1.36M/2.70 MB | Verified\* (size differs for G-8) |
| 31 | F-2: 70/70=100%: 30/30 domains, 10/10 overwrite, 20/20 capacity; 220.0 ms write; 0/41 FP, 0.0 diff; 3,517 MB | L21, L161 | `fwem_f2_analytic.json`: 30/30 + 10/10 updated + **10/10 co-resident** + 20/20 capacity = 70/70; write 219.97 ms; max diff 0.0; peak 3516.8. Table breakdown lists 30+10+20=60, omitting co-resident | Verified total; breakdown incomplete |
| 32 | F-3: 6/10 Olympiad siblings (5/10 pure); 8/10 3-hop; 103.5 ms merge; 2/41 FP (0.0 diff); 3,517 MB | L21, L162, L174 | `multislot_fwkv_f3.json`: arm_a 5/10, arm_b 6/10, 3-hop 8/10, merge p50 103.51 ms, FP 2/41, max diff 0.0, peak 3516.8. Footnote L174 honestly attributes 2/41 to hyphenated stems patched later | Verified |
| 33 | RoPE errors 6.56e-7 (Q3-4B) and 5.48e-6 (Q3.5 partial RoPE; exact 0.0 on 192 NoPE dims) | L21, L115 | `INTELLIGENCE_PUSH_REPORT.md` L350/L445 citing `tests/test_analytic_fwkv.py` and `tests/test_qwen35_svd.py`; not in a results JSON; not re-run | Verified via report/CPU tests only; mixing numeric error with 8/10 task accuracy is imprecise |
| 34 | M+G-v2 archive: 100M chunks = 51.20B tokens; 10.071 GB disk; 1,967.8 MB RSS; 116.2 s build at 0.441B tok/s; codes 3.20 + 6.40 GB, PQ 800 MB, bloom 400 MB; 0 extra VRAM | L23, L126, L142 | `memory50b_neurogenesis_unified_v2.json` build_stats | Verified (synthetic background, L199) |
| 35 | Archive retrieval 10/10 at 122.0 ms p50; RAG 29/30 (dir 10/10, para 9/10, app 10/10) | L23, L163 | same: retrieval_slot_hit 10/10, p50 121.958 ms, total 29/30 | Verified on 10 injected domains; not a general recall benchmark |
| 36 | Archive "consolidates into Tier-2 weights (26/30 total, 9/10 unseen applications after complete archive deletion)" | L23, L163 | same stage4: pure weights **19/30** (dir 8/10, para 9/10, app **2/10**); grown weights→Python **26/30**, app **9/10** | Overclaim (26/30 is Python-assisted, not pure weights) |
| 37 | Tier-2 routing 4.48 ms (27.2×), 0/41 FP, 3/3 absent abstain, 0.00 MB KV | L22, L163 | same: route p50 4.476 ms, speedup 27.2×, 0/41, 3/3, rag_ctx_tokens_used 0 | Verified\* ("0.00 MB KV" = no KV for memory tier; base-model KV unchanged) |
| 38 | C-1: Day-1 13 Tier-1 slots, 293.6 ms p50, 286.84 MB RAM, +5 cold Tier-3 records; sleep 184.34 s; 10/10 promoted; freed 150.66 MB (5.8× BF16); kept 3/3 dense theorems | L189 | `cognitive_engine_c1.json`: tier1_kv_slots 13, ram 286.84, wall 184.34, promoted list 10, freed 150.66, kept 3. Report L367 gives 293.6 ms and 13+5; JSON `tier3_cold_records` is 18 (total stored). 5.8× is report-derived, not in JSON | Verified counts; 293.6 ms/5.8× report-only; "kept 3/3" omits 0/3 accuracy below |
| 39 | C-1 Day-2: 13/15 (86.7%) Tier-2; 3/3 anti-stale retirement, 3/3 updated, 2/2 untouched; 10/10 Tier-3 cold-to-hot promotion; Day-3 3/3 absent, 0/41 FP | L189 | same: 5/5+4/5+4/5=13/15; retired 3/3, updated 3/3, untouched 2/2; promoted_from_cold 5/5, direct 5/5, app 5/5; absent 3/3, FP 0/41. **`day2_tier1_lossless_theorems: "0/3"` omitted.** "10/10 promotion" is 5 promotions × (direct+app), not 10 promotions | Verified numbers; Overclaim wording; material omission (0/3) |
| 40 | C-2: held-out 0/10→0/10→1/10→1/10→3/10→3/10 monotonic; routed 0→0→1→2→4→5; 4 Tier-2 + 1 Tier-1 fallback; 0/41 FP | L23, L167, L190 | `multiday_compounding_c2.json`: day_curve matches; summary_counts verified_commits 5, tier2_kvfree_promoted 4, tier1_lossless_fallback 1, math_l5_fp 0/41 | Verified |
| 41 | C-2 "zero held-out leakage" and no mention of poisoning | L190 | day_logs show fam10 committed on Day 5 with `a_ans="26"`, `b_ans=""`, `ver_agree=false`, `actually_correct_telemetry=false`; `summary_counts.poison_count=1`; report L484 calls it "1 poison on a relaxed not b_ok commit". Leakage is a design assertion not directly auditable from JSON | Overclaim/omission; zero-leakage Unverified |
| 42 | "0% poisoning under context-isolated dual verification" | L22, L123, L208 | G-6 `self_neurogenesis_g6.json`: verifier_b_ran 3, passed 2, false_accept_poison 0, committed 2/2 correct. C-2 has poison_count 1. Wilson 95% CI for 0/3 is 0–56% | Overclaim (G-6 small denominator; contradicted by C-2 relaxed gate) |
| 43 | G-6: math_l5 42/50 (84%), AIME 11/20 (55%), 0% poison, 1.41 ms route, 0/41 FP, 4,039 MB | L164 | `self_neurogenesis_g6.json` has rescued_math_l5 1, rescued_aime 1, route 1.411, FP 0/41, peak 4039.3, committed 2/2. It does **not** contain 42/50 or 11/20. Report L292 presents them as "single-run new ceilings" built on prior 41/50, 10/20 baselines (`autonomous_self_growth_g2.json` records 41/50 and 10–11/20) | Unverified from primary JSON; report-derived cumulative ceilings |
| 44 | Q35-KVFree Tier-2: 21/30 (70%) Grown→Py, 16/30 pure, app 6/10; 5.7–13.6 s; 0/41 at N=1,000; 3,758 MB; 0.00 MB KV | L168 | `qwen35_kvfree_cognitive.json`: direct 8/10, para 7/10, app_pure 1/10, app_grown_py 6/10, totals 16/30 and 21/30; compile walls 5.72–13.56 s; peak 3758.3; FP 0/41 at n_bundles 1000 | Verified\* ("0.00 MB KV" tier-only) |
| 45 | Q35-KVFree Tier-1: 20/20 (5/5 dir, app, overwrite, co-resident), 50.8 MB RAM, 365.8 ms write, 0/41 | L169 | same: write_p50 365.79 ms, avg_slot_mb 50.81, all 5/5, FP 0/41 | Verified |
| 46 | Q35-PP: 12/20 (60%) SmartCascade, +10 pp vs T=3 CoT, 2× Stage-2 Py, 0 regressions; T=1 11/20, T=3 CoT 10/20, 9/20 truncated; 2,942 MB | L20, L172, L183–L185 | `qwen35_pp_twostage_py.json`: T=1 CoT 11/20, stage2 2/20, cascade 11/20; T=3 CoT 10/20, stage2 4/20, cascade 12/20, trunc 9; cascade vs CoT wins 2 losses 0 **p=0.5**; T3 vs T1 CoT wins 0 losses 1 p=1.0; peak 2941.8 | Verified numbers; "+10 pp" not significant; "2× Stage-2" is 10%→20% absolute |
| 47 | Pillar 1 is "O(1) bounded working window paired with clean 2-stage externalized Python verification (12/20)" | L20, L93, L111 | `eval_qwen35_pp_twostage_py.py` uses `_greedy_gen_qwen35` full cache; no eviction/sink code. `qwen35_o1_window.json` math arm has no Python cascade. Separate runs | Overclaim (joint configuration never measured) |
| 48 | 2-stage Python beats "30.0% for inline mid-trace [CAS]" | L20, L181–L182 | `cas_showdown_r4.json`: Qwen3-4B Coda-PP-v4-CAS 15/50=30%, v1-CAS 13/50=26%, +7/−5 p=.7744. On the 20 Q35 prompts, Q3-4B v4-CAS = 6/20=30%. Qwen3.5-4B has no inline-CAS arm. 60% is Qwen3.5-4B PP | Overclaim (backbone + adapter + n confounded) |
| 49 | Memory table: Qwen3-4B 36/144/576/2304 MB; Qwen3.5 total 57.5/81.5/177.5/561.5; KV-only 8/32/128/512; Sink64+Win512 57.5/67.5/67.5/67.5; SVD 3.39; Tier-2 2.70; NVMe 10.07 GB | L134–L142 | `qwen35_kvfree_cognitive.json` test1 scaling + arithmetic. 2.70 MB is 2.73 MB decimal / 2.60 MiB for 1,364,480 BF16 params. MB/MiB used interchangeably throughout (18.0 MiB KV written "18.0 MB") | Verified\* (unit hygiene) |
| 50 | "operating entirely under 4.1 GB peak VRAM" / "all components <4.1 GB peak VRAM" | L19, L208; .tex L257 | Architecture tracks max G-6 4,039.3 MB; Q35 3,758.3; Q35-O1 3,699.2; Q35-PP 2,941.8; Q35-SVD 2,766.2. F-1 baseline 4,622.3 MB exceeds 4.1 GB. No single joint run across pillars | Overclaim if read as all experiments/integrated; Verified only for listed architecture tracks |
| 51 | "Tier-1 lossless wake memory" / "SVD-compressed lossless wake slots" | L21, L208 | `svd_r4_int8` avg_frob_err 0.1814; INT8; `exact_fp32` is lossless but 51.00 MB. F-2 analytic bank is exact KV offload in CPU RAM, not weight consolidation | Overclaim (lossy compression; "fast weights" are cached KV) |
| 52 | L198: long-document SVD slots "will require higher rank r or hierarchical chunked slots" (future work) | L198 | `qwen35_svd_v2_law19_longdoc.json` (18:16 same day): L=267/492/946/1890 × r=4 INT8 all hit (24/24 across ranks; r4 GDN 0.76 MB, total 60.9 MB at L=1890). `paper_a_opus_decisive_summary.json`: n=30, L=512/1024/2048, r4 and r2 29/30, gdn_zeroed 1/30 | Mismatch/outdated (r4/r2 already work on these long-doc recall tests) |
| 53 | L201 delta-centered superposition as an open frontier | L201 | `qwen35_svd_v2_law19_longdoc.json` test1: delta r4 gdn-only 1/10, delta r4 gdn+rope 0/10, delta r16 gdn+rope 2/10. Not promising yet | Verified as open; existing negative evidence should be cited |
| 54 | L202 distilling the remaining 8 full-attention layers is open | L202 | Consistent with 0/12 evicted NIAH and 0/15 zero-KV. O1-v2 spill is a workaround, not distillation | Verified as deferral |

---

## 3. Major issues, prioritized

### M1. "Eliminating unbounded KV" is not what Pillar 1 or the system demonstrates

Pillar 1's own definition (L20, L108–L111) is a hybrid model with 24 GDN layers and **8 full-attention layers capped to Sink+Win512**, i.e. a bounded but non-zero KV cache (18.0 MiB) plus a fixed 49.50 MiB FP32 recurrent state. The zero-KV ablation (`gdn_only_r16_int8_ZERO_KV`) scores **0/15**; the later n=100 `kv_zeroed_24L_gdn_only` scores **0/100**. The paper's own L202 defers removing the remaining 8 layers to achieve strict O(1) for both reasoning and verbatim recall. Therefore:

- "Eliminating **unbounded** KV" is defensible only in the narrow sense "the cache no longer grows without bound with L on the GPU".
- "KV-elimination architecture" (L19, L89), "Beyond the KV Cache" (title), and "zero-KV" as a system description are not.
- "O(1) memory" must be "O(1) **GPU working state as a function of L at fixed memory cardinality**". Tier-1 bank RAM grows with stored slots (K=20 → 259.77 MB), Tier-2 bundles grow with consolidated facts, Tier-3 is 10.07 GB, and the O1-v2 spill grows with document length.
- The paper should either retitle (e.g. "Bounding Unbounded KV: …") or add a precise scope sentence to title/abstract: bounded KV + recurrent state + external tiers; not zero-KV, not constant total memory.

### M2. Pillar 1's 60% headline is not measured in the O(1) window, and the 30% comparator is confounded

Evidence:

- `eval_qwen35_pp_twostage_py.py` imports `_greedy_gen_qwen35` and generates with `max_new_tokens`; there is no eviction/sink/window logic. Its JSON is a full-KV, 1,536-token experiment (peak 2,941.8 MB; Table 5.3 itself labels Context KV "1,536t+320t").
- `qwen35_o1_window.json` runs the window math without the Python cascade: 10/20 vs 11/20, p=1.0.
- The inline `[CAS]` 30.0% is Qwen3-4B `Coda-PP-v4-CAS` (n=50) from `cas_showdown_r4.json`; the 60% is Qwen3.5-4B PP with a different adapter and n=20. On the same 20 Q35 prompts, Q3-4B v4-CAS scores 6/20=30%, so the comparison is at least same-problem but still cross-backbone/cross-adapter. There is no Qwen3.5 inline-CAS arm.
- Within `qwen35_pp_twostage_py.json`, Stage-2 Python alone solves only 4/20 (20%); T=3 CoT alone 10/20; cascade 12/20. The cascade's gain over T=3 CoT is **2 wins, 0 losses, p=0.5**. T=3 CoT is not better than T=1 CoT (10/20 vs 11/20, p=1.0). The "verification" stage is a second independent Python solver prompted with a draft excerpt, not a sound verifier of the draft.

Consequence: the paper cannot claim "O(1) bounded working window + external Python verification achieves 60%" or "externalized 2-stage Python beats inline CAS". It can claim: "At full KV and 1,536 tokens, a T=3 Qwen3.5-4B cascade scored 12/20 vs 10/20 for CoT (p=0.5); in a separate eviction-only run, math_l5 scored 10/20 vs 11/20 full KV." A joint run is needed.

### M3. "Statistical parity" is an underpowered non-rejection, and later evidence trends negative

- Q35-O1 n=20, only one discordant pair (math-957), exact two-sided p=1.0. Wilson 95% CIs overlap widely (29.9–70.1% vs 34.2–74.2%). Failure to reject is not evidence of equivalence; no non-inferiority margin was pre-specified. `+0/−1` also means the entire estimated −5 pp comes from one problem.
- `.tex` L619 says McNemar tests "establish … parity for Law #18 (p=1.0)". That is a textbook misinterpretation.
- Later, higher-power `qwen35_4096_o1_intelligence_i11.json` (n=50, 4,096t, PromptSink+Win1024): O(1) 32/50=64% vs full KV 37/50=74%, wins 0/losses 5, p=.0625, 2.67× less KV. AIME n=20 at 4,096t: 5/20=25%, 75% truncated, finished precision 100% (only 5 finished). This is not statistically significant either, but the direction is consistently negative and the gap grew from 0 pp at 1,536t to −10 pp at 4,096t. `paper_a` L11 reports this honestly; `beyond_kv_cache` predates it and should cite it.
- A-1's 4,096t math result (38/50=76% vs full 37/50=74%, p=1.0) is better evidence that a learned bank can preserve reasoning at 4k, but it is still n=50, single seed, and not the Sink+Win512 arm.

### M4. The raw "Law C destroys verbatim recall" is incomplete: the paper's own later spill result rescues 15/16 evicted needles

`qwen35_o1_end2end_niah.json` (timestamp 18:44, before the md 18:57):

- Sink64+Win512 (18.0 MB fixed GPU KV) + automatic SVD r=4 INT8 CPU-RAM spill of rare-entity chunks: **19/20 total**, **15/16 evicted needles rescued**, 18.0 MB fixed KV, peak GPU VRAM 2,766.2 MB, `math_l5_fp 0/41`.
- Per-length: 4/4 at 1k, 2k, 4k, 8k; 3/4 at 16k (one failure: depth 0.15, prediction `"ORBIT-"` instead of `ORBIT-939`).
- Spilled chunks grow with L: 2, 6, 13, 28, 57 chunks for 1k, 2k, 4k, 8k, 16k. So GPU KV is O(1), **host memory is not**.

The paper reports only the eviction-only 4/16 and 0/12. The statement "evicting middle tokens … destroys verbatim NIAH retrieval" is true for the bare window, but the architecture's Tier-1 SVD spill (Pillar 2) already repairs it up to 16k. A referee should require either (a) citing O1-v2 as a positive result and restating Law C as "the bare 8-layer window cannot retain evicted verbatim facts; they must be spilled to Tier-1/2/3", or (b) explicitly scoping all NIAH claims to the eviction-only arm and explaining why O1-v2 is excluded. The title claim of "eliminating unbounded context memory" also needs the host-RAM caveat because of this spill.

### M5. "Consolidates into Tier-2 weights (26/30, app 9/10)" overstates pure-weight consolidation

`memory50b_neurogenesis_unified_v2.json` stage4:

- Pure grown weights: **19/30 (63.3%)**: direct 8/10, paraphrase 9/10, app **2/10**.
- Grown weights → Python: **26/30 (86.7%)**, app **9/10**.

The body table (L163) says "26/30 (app=9/10)" without marking it Python-assisted; the abstract (L23) says "consolidates into Tier-2 weights (26/30 total, 9/10 unseen applications)". A reader will conclude the weights alone encode the applications. They do not: pure app is 2/10, barely above frozen. Similarly, Law D's abstract "FFN neurogenesis nails … 9/10 unseen applications at 0 MB KV" (L17) is the Python-assisted number from M+G-v2, not pure FFN; Q35-KVFree pure app is 1/10, grown→Python 6/10. The paper should state both tiers of the cascade everywhere and reserve "consolidation into weights" for 19/30 / 2/10 app.

### M6. "0% poisoning" is contradicted by C-2, and C-1 omits 0/3 dense-theorem failure

- **G-6:** `verifier_b_ran: 3`, `passed: 2`, `false_accept_poison: 0`, `committed_total: 2`, `committed_correct: 2`. "0% poisoning" is 0/3 runs, 0/2 commits — a Wilson 95% upper bound of ~56% on the run-level rate. Not strong evidence for a universal 0% claim.
- **C-2:** `summary_counts.poison_count: 1`. Day 5 fam10 `oscillating_tangencies` committed with `a_ans="26"`, `b_ans=""`, `ver_agree=false`, `actually_correct_telemetry=false`, `tier2_kvfree_ffn`. Report L484: "1 poison on a relaxed `not b_ok` commit — proving strict `ver_agree=True` is mandatory!" The paper's C-2 paragraph (L190) reports only the monotonic curve and 0/41 FP, omitting the poison. Abstract L22's "0% poisoning" and L208's conclusion should be qualified to the strict G-6 protocol, with the C-2 relaxed-gate exception disclosed.
- **C-1:** `day2_tier1_lossless_theorems: "0/3"`. Report L372 explains a routing bug: the shared keyword `"theorem"` caused all three dense theorem slots to be merged, fixed later by adding "theorem"/"lemma" to `_GENERIC_MATH_WORDS`. L189's "while keeping 3/3 dense theorems in Tier-1" reports retention, not post-reload accuracy. A reader will assume the lossless tier worked; it scored 0/3. This must be stated, with the fix and re-test evidence.

### M7. SVD claims: "lossless" is wrong, r=4 is outdated, and the state-tax attribution is imprecise

- `svd_r4_int8`: relative Frobenius error **0.1814** (18% of the state norm), INT8 per-singular-vector quantization, plus quantized conv state. It is lossy. "Lossless" should be "near-lossless at the task level (15/15 on short synthetic probes)".
- n=15 is small: Wilson 95% CI for 15/15 is 79.6–100%. The later n=100 (`qwen35_svd_pareto_n100.json`, 22:29) gives exact 87/100, r4 95/100, **r2 96/100**, r1 95/100, gdn_zeroed 85/100, kv_zeroed GDN-only 0/100. r2 has the best total compression (2.938 MB, 17.34×) and highest accuracy; r4 is not the sweet spot. Report L527: r2 vs exact +11/−2 p=.0225. If the paper is submitted now it must cite this and likely change its recommendation to r2.
- The 15.04× is total slot (51.00→3.39 MB); the GDN matrices alone shrink 48.0→0.762 MB (63.0×), while 1.432 MB BF16 KV is retained. L78's "fixed 49.50 MB state … which we shatter via SVD r=4 INT8 (3.39 MB, 15.04×)" conflates state-only and whole-slot ratios.
- "Each 128×128 state has low numerical rank" (L116) is only the exact rank bound rank ≤ min(128, L_slot) ≈ 50–90; that does not imply numerical rank 4. The 18% error shows it is not numerically rank-4. The justification for r=4 is empirical accuracy, not low numerical rank.

### M8. "0.00 MB KV" labels are tier-local, not model-wide

Table 5.3's "Context KV" column gives 0.00 MB for F-1 (0 tok), M+G-v2, G-6, G-7/G-8, Q35-KVFree Tier-2, and the abstract calls Pillar 3 "zero-KV". But these tracks run the base Qwen3-4B (36 full-attention layers) or Qwen3.5-4B (8 full-attention layers) with normal KV-cached generation. The parametric bundle or archive adds no KV of its own; the model's attention KV is still there. This is a legitimate and useful distinction, but the table header/abstract must say "**additional** KV for memory tier" or "memory-tier KV", not "Context KV = 0.00 MB". Otherwise the paper appears to claim math_l5 42/50 with no KV cache at all, which would contradict its own architecture.

### M9. Integration claim: four pillars are not shown working together

- Pillar 1 and the Q35 SVD/Tier-1/Tier-2 results are on Qwen3.5-4B.
- Pillars 3/4 (M+G-v2, G-6, G-7/G-8, C-1, C-2) are on Qwen3-4B; Q35-KVFree ports Tier-1 and Tier-2 only, not the 51.2B archive or multi-day lifecycle.
- No JSON records a single run combining Sink+Win512 + Python cascade + SVD Tier-1 + Tier-2 neurogenesis + Tier-3 archive. The "Four-Pillar Architecture operating entirely under 4.1 GB" is a conceptual synthesis across tracks/backbones. State this explicitly or run an integrated demonstration.
- Peak VRAM: architecture tracks max 4,039.3 MB (G-6), under 4.1 GB decimal; F-1 is 4,622.3 MB. "All components <4.1 GB" is true per-component, not for a joint run.

### M10. "Laws" and mechanisms are overgeneralized from single-model, single-seed, narrow tests

- Law A: one adapter (Coda-PP-v1), one benchmark (math_l5 n=50), one seed; four quantized configs vs one baseline without multiplicity adjustment. The p-values are valid per comparison; "Law" is too strong. Call it an empirical regularity on this looped reasoner.
- Law B: one d=2560 FWEM backport, 10 synthetic domains, 10 overwrite names, one training pool. "Learned hypernetworks memorize training-pool vocabulary priors" is a plausible but unmeasured mechanism; "wake memory requires analytic, zero-training states" is falsified as a general statement by A-1's learned bank (see §6).
- Law C: "shared-prefix blowup because summing triples S_sys" is a theoretical explanation; no state-norm measurements in JSON. The v2 delta-centered test only gets 1–2/10, so the proposed fix is weak.
- Law D: 10 families, single run; "nails crisp single-formula rules" is 9/10 only with Python assistance; pure FFN app is 2/10 in M+G-v2.
- "24 controlled experiments" has no manifest; many are ablations on the same small probe sets, not independent replications.

### M11. Small n, single seed, no confidence intervals, selective emphasis

- Headline 100% results: 15/15 (Wilson 79.6–100%), 20/20 (83.9–100%), 70/70 (94.8–100%), 16/16 (80.6–100%), 24/24 (86.2–100%). They are encouraging but not precise.
- 0/41 false triggers has Wilson upper 8.6%; 0/12 has upper 24.2%; 0/3 has upper 56.1%; 0/9 upper 30%. "0%" claims should be written as 0/k with CIs.
- The interference audit is on 41 previously solved math_l5 prompts, not a broad negative set; it measures non-triggering on familiar prompts, not general false-activation rate.
- G-6 42/50 and 11/20 are cumulative single-run ceilings, not fresh full evaluations; report them as such and point to G-2/G-5 primary records.
- No multi-seed error bars anywhere; no paired confidence intervals; "p=1.0" and "p=0.5" presented as positive findings.

---

## 4. Minor issues

1. **Units:** MB and MiB are used interchangeably. 18.0 MiB KV is called 18.0 MB; 49.50 MiB is called 49.50 MB; 1,364,480 BF16 params = 2.729 MB decimal = 2.60 MiB, called 2.70 MB. Standardize to MiB or decimal MB.
2. **G-8 bundle size:** code-compiled bundles are 1,733,120 params ≈3.47 MB BF16, not the 1.36M/2.70 MB quoted for `NeuroNodeBundle`; Pillar 3's size applies to prose bundles only.
3. **F-2 breakdown:** 30/30 + 10/10 + 20/20 = 60, but total is 70/70. The missing 10/10 untouched co-resident is in JSON but omitted from the table breakdown. Add it.
4. **G-7 family list:** see table row 29; correct to pure {fam03, fam06}, Grown→Py {fam03, fam04, fam07}, or say "4/10 families in at least one arm".
5. **Throughput range:** see row 21; either state 19.1–20.4 tok/s on the 9 solved evicted problems, or 17.2–20.7 across all rows.
6. **C-1 wording:** "10/10 Tier-3 cold-to-hot promotion" is 5 promotions, each scored direct and app (5/5 + 5/5). Say "5/5 promoted; 10/10 direct+application checks". Also 293.6 ms and 5.8× are only in the report, not the JSON; the 5.8× derivation (freed RAM / BF16 bundle total) should be shown.
7. **"bit-exact post-hoc INT8/FP4 quantization" (L14):** kernels are bit-exact against PyTorch; the quantized cache itself is lossy. Reword to "bit-exact kernels".
8. **6.29× compression:** per-sequence vs B4 baseline; total KV at B8 fp4 is 773.19 MB vs 2,432.5 MB at B4 bf16 none (3.15×). State the denominator.
9. **"2× Stage-2 Py":** Stage-2 alone is 2/20 (T=1) → 4/20 (T=3), i.e. 10%→20%; do not imply 2× overall accuracy.
10. **"bit-exact … 6.56e-7 error":** 6.56e-7 is a CPU unit-test numeric error, not an end-to-end accuracy; 8/10 is the task result. Separate them.
11. **F-1 4,622.3 MB** exceeds the 4.1 GB architecture claim; footnote that F-1 is a diagnostic baseline, not part of the architecture peak.
12. **F-3 2/41 FPs:** footnote says patched before later tracks. Report a post-patch F-3 re-audit, or state F-3 is pre-patch and excluded from the 0/41 claim.
13. **"Qwen3.5-4B Tier-1 lossless" 20/20:** only 20 synthetic probes (5 dir, 5 app, 5 overwrite, 5 co-resident); not a reasoning or long-context benchmark.
14. **"G-6 0% poisoning"** should be "0/3 verifier runs false-accepted, 0/2 commits poisoned under strict protocol"; C-2's relaxed gate had 1 poison.
15. **"G-8 gate 10/10"** is a round-trip execution/fidelity gate, not correctness; the paper mostly makes this distinction (L85), keep it prominent in the abstract.
16. **"Frozen baseline" vs "base T=1":** in G-6 the frozen base is 41/50? The 42/50 is a cumulative ceiling, not a head-to-head same-run comparison with a fresh frozen baseline. Clarify.
17. **Reference/fidelity claims:** "faithful reproduction of MIT FWEM, arXiv:2612.27029" is not independently audited here; the paper should specify how faithfulness was checked (parameter count alone is not architecture equivalence).
18. **Q35-PP "verification":** Stage 2 is a second solver, not a verifier; call it "second-pass Python solver" or add a checking step that can reject the draft.
19. **"Monotonic 5-day compounding":** the curve is non-decreasing, but Day 5 commits a poisoned fam10 and fam05 (committed Day 3) is not correct on Day 5's held-out list. Report both.
20. **L198 future-work claim** is superseded by the paper's own v2 long-doc JSON and `paper_a`; update.

---

## 5. Verified strengths

- **High numeric traceability.** Tables 5.1, 5.2, and most of 5.3 match JSON exactly to rounding. Recomputing exact two-sided McNemar from the discordant counts reproduces every p-value quoted in the primary paper (0.00781, 0.01562, 0.02148, 0.00195, 1.0, 0.25, 0.5, 0.7744).
- **Law A is a well-controlled negative result.** Kernel parity, stock-generate parity, CUDAGraph parity, paired per-problem wins/losses, truncation and finished-precision columns, and base-T=1 control are all present. The qualitative claim "quantization erases the looping gain" is supported.
- **FWEM F-1 is a genuine negative baseline** with both WeightProj ON/OFF arms, training curves, write latency, capacity curve, norm bounds, and cone-gate ablation. The contrast with F-2 (analytic exact KV bank) is informative.
- **Several honest, non-cherry-picked findings:** r32_bf16 14/15 < r4 15/15; G-7 pure 2/10 and G-8 1/10 are reported as failures; F-3's 2/41 is footnoted; L199 discloses synthetic background; L202 explicitly defers strict O(1) for both capabilities.
- **Engineering contributions are real and reproducible from JSON:** 4B models on one 8 GB laptop GPU, Marlin W4, offline; C/OpenMP popcnt NVMe index with 100M chunks, 10.07 GB, 116 s build; SVD per-singular-vector INT8 of GDN states; cone-gated routing with 0/41 interference at N=1000 across several tracks; anti-stale-shadow retirement 3/3; multi-day persistence.
- **The follow-up evidence strengthens the program:** n=100 SVD, I-11 4,096t evaluation, O1-v2 spill, and A-1 learned KV controls are all serious attempts to close gaps. A-1's six-arm ablation (naive rolling 0/12, KV-norm 0/12, H2O 0/12, latent-only 0/12, salience-only 12/12, dual 11/12) is the kind of control the primary paper needs.
- **Paper A is the more mature framing:** "Bounded-VRAM" rather than "KV elimination"; it reports the 4,096t −10 pp result, the short-slot prompt/truncation artifact, the negative delta-centered result, and a raw-text-spill baseline.

---

## 6. Track A-1 (learned KV bank): what the paper may and may not claim

A-1 files are dated 23–24 Dec, after the draft (21 Dec 18:57). The paper **cannot** claim A-1 results as original. If added, it should be a new "post-draft extension" section with its own limitations.

### 6.1 What A-1 actually shows (from JSON)

| Result | Evidence | Number |
|---|---|---|
| Learned bank size | `qwen35_learned_kv_a1.json` | 5,537,920 params = 10.56 MB BF16; trained 3 epochs, 71.41 s; 8 full-attn layers, 4 KV heads, d=256; salience m=32, latent m=32 |
| Zero-spill O(1) NIAH 1k–32k | same | 24/24 hits, 20/20 evicted rescued, max fixed KV 21.09 MB, external CPU spill 0.0 MB, peak 3,140.3 MB |
| Extreme single-needle NIAH | `qwen35_learned_kv_extreme_a1b.json` | 65k–131k: 8/8 hits, fixed KV 20.03 MB, peak 2,766.2 MB |
| Multi-needle weakness | same | 4 needles × 16k/32k: base bank only 1/8 recalled; `msal128` zero-retrain variant 8/8 at 25.03 MB |
| Math_l5 4,096t | `qwen35_learned_kv_a1.json` | 38/50 = 76%; vs full KV 37/50 = 74%, wins 2/losses 1, p=1.0; vs naive rolling Win1024 64%, wins 6/losses 0, p=.0312; rescued 10/21 |
| Six-arm evicted NIAH 4k–32k | `qwen35_paper_b_controls_a1c.json` | naive rolling 0/12, heuristic KV-norm 0/12, H2O/SnapKV 0/12, learned latent-only 0/12, learned salience-only 12/12, learned dual 11/12 |
| Real long-doc QA 16k–64k | same | n=9, max_new 512: naive 0/9, H2O 0/9, salience 9/9, dual 9/9. At 256t truncation diagnostic: 3/9 salience, 2/9 dual |
| MMLU-Pro STEM 4k | same | learned O(1) 35/50 = 70% vs full KV 35/50 = 70%, wins 3/losses 3, p=1.0, max fixed KV 48.62 MB |
| Control3 1k–524k | same | 7/7 hits, fixed KV 20.03–21.19 MB |
| Extreme scaling | `qwen35_paper_b_upgrades_a1d.json` | 1M: hit OMEGA-9100-CY, fixed KV 20.0 MB, peak 2,905.3 MB; 2M: hit OMEGA-9141-AX; **10.5M: both fail** |
| 10.5M failure detail | same | monotonic gold OMEGA-9182-AX → output `"The exact secret override passcode is **123456**."`; cache_relative → output `"O"`; fixed KV still 20.0 MB; prefill 3,413 s / 3,390 s; folds 5,120 |
| Instrumented replay (given) | parent's replay, not re-run here | at fold 1280 many needle tokens are rejected at eviction by the Top-64 salience bank; final answer generic "123456" instead of OMEGA-9182-AX |

### 6.2 What may be claimed if A-1 is added

- **O(1) GPU KV memory at fixed bank capacity** is genuinely demonstrated: fixed_kv_mb 20.0 at 1M, 2M, and 10.5M; peak VRAM 2,905.3 MB flat across those lengths; zero CPU spill for NIAH up to 32k/131k/524k single needle. This is stronger than the hand-crafted Sink+Win512 for moderate lengths and for real long-doc QA (n=9) under 512-token generation.
- **Learned salience is doing the work**: six-arm ablation shows latent-only 0/12 and salience-only 12/12; learned salience beats naive rolling and H2O on evicted NIAH and real QA. This is a legitimate positive learned-memory result.
- **Reasoning parity at 4,096t**: 38/50 vs 37/50 (p=1.0) is at least as good evidence as the 1,536t parity claim, though still n=50 single seed.
- **MMLU parity at 4k**: 35/50 vs 35/50, p=1.0, a useful real-benchmark control (still single seed, small n).
- **A-1 changes Law B's scope**: "Wake memory requires analytic, zero-training states" is no longer universally true. A learned bank with the right inductive bias (salience landmarks inside attention layers) can bind unseen entities and recover evicted needles. Law B should be restated narrowly: "this FWEM-style hypernetwork backport, without cone gating/landmark selection, collapsed on 10 synthetic domains." The Pillar 2 rationale can still prefer analytic Tier-1 for zero-training exact recall, but not claim learned memory is impossible.

### 6.3 What may NOT be claimed

- **"Unbounded verbatim recall."** A-1 passes 1M and 2M single-needle but fails both RoPE modes at 10.5M; 0/2 at that length. The instrumented replay locates the failure at eviction/retention (Top-64 salience bank rejects needle tokens at fold 1280), not merely at RoPE extrapolation. A fixed-capacity lossy bank cannot guarantee retaining arbitrary rare tokens over arbitrarily long contexts. "Bounded memory" does not imply "bounded information loss".
- **"Eliminating the KV cache."** A-1 still has a 20–21 MB KV cache (25.03 MB in msal128) plus 10.56 MB learned parameters plus 49.5 MB GDN state. It is a learned, fixed-size KV consolidation bank, not zero KV. The title "Eliminating Unbounded KV" can survive only if "unbounded" means unbounded growth; "Beyond the KV Cache" remains inaccurate for Pillar 1.
- **"20 MB always suffices."** Multi-needle 4×16k/32k base bank is 1/8; msal128 needs 25.03 MB to reach 8/8. Report the capacity/accuracy trade-off.
- **"Zero-training / zero-shot"** for A-1: the bank is trained (3 epochs, 71.4 s). It is zero-spill and zero-CPU at inference, not zero-training.
- **"General long-context capability."** Real long-doc QA n=9; MMLU n=50; math n=50; single seed; A-1c's 16k–64k QA at 512 tokens is 9/9 but at 256 tokens only 3/9 salience / 2/9 dual. The 10.5M failure is the main external-validity limit.
- **"A-1 validates the paper's Pillar 1 as written."** The paper's Pillar 1 is Sink64+Win512 + 2-stage Python at full KV for the 60%. A-1 is a different mechanism (learned bank, no Python cascade reported) and its 4k math is without Python. Adding A-1 does not retroactively make the 60% joint claim true.

### 6.4 Is "eliminating unbounded KV" justified for Pillar 1?

**Yes, only in the bounded-growth sense; no in the zero-KV/elimination sense.**

- As written, Pillar 1 caps KV at 18.0 MiB regardless of L and holds 49.50 MiB state: GPU working memory is O(1) in L. If the phrase is "eliminating **unbounded** KV" = removing the linear growth, it is justified for GPU memory.
- It is not "eliminating KV": 18 MB remains and is strictly required for verbatim recall (0/15 without it). The paper's own L202 defers removing the remaining 8 layers. "KV-Elimination Architecture" should be "bounded-KV architecture" or "KV-bounded working window".
- With A-1, the same verdict: 20 MB learned KV remains; memory is O(1) GPU but recall is not reliable at 10.5M. The honest headline is "**O(1) GPU memory and bounded KV at 20 MB, with verbatim recall verified to 2M single-needle and failing at 10.5M**", not "KV eliminated" or "unbounded verbatim recall".

**Suggested title options if revised:**

- "Bounding Unbounded KV: O(1) GPU-State Hybrid Inference with Learned Landmark Consolidation and External Memory Tiers"
- "Beyond Unbounded KV Caches: Bounded-KV Hybrid Inference, SVD-Compressed Slots, and External Memory on Edge GPUs"

If the title keeps "Eliminating Unbounded Context Memory", the abstract must immediately say "bounded GPU KV + recurrent state + external host/disk tiers; total host memory is not constant when spill/archives are counted".

---

## 7. Suggested concrete edits and experiments (prioritized)

### P0 — must fix before submission

1. **Reframe title/abstract and every "0.00 MB KV" label.** State explicitly: Pillar 1 = bounded 18.0 MiB KV + 49.5 MiB GDN state; Pillars 3/4 = zero *additional* KV for the memory tier; base-model KV remains. State "O(1) GPU working state in L at fixed memory cardinality"; total host/disk memory is not O(1).
2. **Run Pillar 1 jointly.** Qwen3.5-4B T=3 PP under PromptSink+Win512 (and Win256) + SmartCascade on the same n=20 (ideally n=50) prompts, with full-KV control. Report per-problem table, paired discordant counts, exact p, CI. Also run a Qwen3.5 inline-CAS arm on the same backbone, or remove the 30% comparison from the abstract and call it cross-architecture context only.
3. **Correct the archive attribution.** Everywhere: pure weights 19/30 (app 2/10); grown weights→Python 26/30 (app 9/10). Remove "consolidates into Tier-2 weights (26/30)" or rewrite "consolidates into weights plus a Python call layer". Same for Law D 9/10.
4. **Disclose C-1 0/3 dense theorems and C-2 poison_count 1.** Qualify "0% poisoning" to G-6's strict 0/3 runs/0/2 commits; report the C-2 relaxed-gate poison and the later strict-gate fix if any. If a strict-gate C-2 rerun exists, cite it; otherwise do not claim universal 0% poisoning.
5. **Update SVD with n=100 and drop "lossless".** Report r2 96/100 (2.938 MB, 17.34×), r4 95/100 (3.319 MB, 15.35×), exact 87/100, gdn_zeroed 85/100, kv_zeroed 0/100; recommend r2; call it "lossy SVD+INT8 with near-lossless task accuracy on these probes". Update L198 (long-doc SVD already works at 512–2048 in paper_a/v2).
6. **Include O1-v2 spill in Law C and the memory table.** Report 19/20 total, 15/16 evicted rescued, 18.0 MB GPU KV + growing CPU-RAM SVD spill; restate Law C as "bare window cannot retain evicted verbatim facts; spill to Tier-1 repairs up to 16k". If excluded, say why.

### P1 — strongly recommended

7. **Add A-1 as a separate post-draft section** with the full table above, including the 10.5M failure, the generic "123456"/"O" outputs, the fold-1280 Top-64 rejection replay, multi-needle 1/8 vs msal128 8/8 at 25.03 MB, and trained-parameter count. Revise Law B's takeaway to be scope-limited. State A-1 does not remove KV.
8. **Replace "parity" with "no significant difference detected"** and add CIs/non-inferiority framing. Cite I-11 4,096t (64% vs 74%, p=.0625) and A-1 4k (76% vs 74%, p=1.0) side by side. Report AIME 4k 5/20 with 75% truncation.
9. **Make G-6 42/50 and 11/20 traceable.** Either add a primary G-6 per-item evaluation JSON with those totals, or report them as "cumulative single-run ceilings: prior 41/50 + 1 G-6 rescue = 42/50; prior 10/20 + 1 rescue = 11/20". Include G-2/G-5 baselines and the 0/3 verifier-run denominator.
10. **Add a joint four-pillar run or explicitly label the architecture as a synthesis.** At minimum a Qwen3.5-4B run with Tier-1 SVD + Tier-2 bundle + Tier-3 archive + O(1) window, reporting total GPU VRAM and host RAM. If not feasible, add a table column "backbone/integration status" and state no single run integrates all four.
11. **Statistical hygiene:** report exact two-sided p, discordant b/c counts, Wilson or paired CIs for every headline; add seeds (≥3) for Law A, Q35-O1, Q35-PP, C-2; apply Holm or pre-register primary comparisons for Law A; report all arms including Stage-2 alone and T=1/T=3 controls.

### P2 — polish / mechanism

12. **Measure the mechanisms** rather than asserting them: state-norm ratios for superposition; an ablation of FWEM training-pool diversity or cone gating to support "vocabulary priors"; report state singular-value spectra to justify r=4/r=2 rather than "low numerical rank".
13. **Fix minor numbers:** G-7 family list; F-2 breakdown add 10/10 co-resident; throughput range; units; G-8 bundle size; "2× Stage-2" phrasing; "bit-exact kernels"; 6.29× denominator.
14. **Rename "laws"** to "empirical regularities" or explicitly scope each to the tested model/suite/seed. Add a limitations bullet: "all laws are single-model/single-seed observations; A-1 already narrows Law B".
15. **Post-patch F-3 audit** and report 0/41 or exclude F-3 from the 0/41 claim; report all 41 FP prompts' pre/post patch results.

---

## 8. Secondary audit — `paper_a_hybrid_kv_svd.md`

**Overall:** Paper A is the more defensible framing: "Bounded-VRAM Hybrid … Auditing Eviction, Raw-Text Spill, and Rank-2 State Compression". It reports the 4,096t degradation, the prompt/truncation artifact, and negative superposition results. Its main weakness is provenance: several headline controls exist only in a derived summary JSON, and one p-value is one-sided despite a stated two-sided protocol.

| Paper A claim | Line | Evidence | Status |
|---|---|---|---|
| 4,096t n=50: PromptSink+Win1024 32/50=64% vs full 37/50=74%, +0/−5, p=.0625, 2.67× less KV | L11 | `qwen35_4096_o1_intelligence_i11.json` | Verified |
| Long-doc n=30 (L=512/1024/2048×10): exact_fp32 29/30, r4 29/30, r2 29/30, gdn_zeroed 1/30, +28/−0 p=3.73e-9 | L13 | `paper_a_opus_decisive_summary.json` exp2; no primary per-item JSON in results. Summary says "verified from task-367.log & task-391.log", logs not in results. p=3.73e-9 is **one-sided** (0.5^28); two-sided exact McNemar is 7.45e-9, contrary to Paper A's stated exact two-sided convention | Verified only via derived summary; p one-sided mismatch |
| r2 GDN 0.38 MiB =126.0×; TTFT 501.6→223.2 ms (2.25×), 844.8→222.7 (3.79×), 1705.0→229.6 (7.43×) | L13–L14 | Same derived summary; n100/reviewer controls give r2 96/100, avg GDN 0.381 MB, 125.98× | Numbers consistent across files; TTFT provenance summary-only |
| Removing "Answer concisely." + max_new_tokens 512 → all three arms 30/30; "proving" short-slot jump was prompt/truncation not denoising | L15 | `paper_a_opus_decisive_summary.json` exp3 (30/30 each; avg toks 110.6/116.5/139.1). **Conflict:** `paper_a_final_checks.json` check_a (no-concise, apparently ~96-token cap) has full_prefill 2/30, r2 0/30, avg_toks ~95–96. The 512-token rerun is plausible but its primary JSON is missing | Partially verified / provenance risk; "proving" overconfident; reconcile with n=100 r2 96 vs exact 87 p=.0225 ("denoising" tension) |
| 4-arm 32k NIAH: kv_only_spill 4/24 (0/20 evicted), 115.3 ms; svd_r2_spill 23/24 (19/20), 116.9 ms, ≤2.88 MB; raw_text_spill 23/24 (19/20), 84.5 ms, ~200 B, ~15,000× smaller RAM, flat 2,653.3 MiB, 5.40 GiB free; full KV 3,318.7 MiB at 16k, CUDA error at 32k | L16–L19 | `paper_a_opus_decisive_summary.json` exp1; no primary JSON. Arithmetic checks: 8188−2653.3=5534.7 MiB=5.40 GiB; 2.88 MB/200 B=15,100× | Verified via derived summary only; n=24 small; "beats" is speed/memory tie on accuracy (23/24 both) |
| Superposition: 0/10 naive, 2/10 delta-centered vs 9/10 sequential replay, 8/10 RoPE-shifted full-attn KV | L20 | `qwen35_svd_superposition.json` (0/10 gdn+rope; 1/10 gdn-only), `qwen35_svd_v2_law19_longdoc.json` (delta r16 2/10 gdn+rope; r4 0/10), `paper_a_reviewer_controls.json` control2 sequential 9/10; `multislot_fwkv_f3.json` 8/10 on Q3-4B | Verified numbers; 9/10 and 8/10 are different backbone/mechanism than the Q3.5 delta arms |
| "SVD-INT8 compression is strictly necessary on reused long prefixes" | L12 | exact_fp32 also 29/30; r2/r4 29/30; gdn_zeroed 1/30. GDN state is necessary for long docs; SVD compression is necessary only for memory, not accuracy. Short-slot n100 gdn_zeroed is 85/100, so necessity is regime-dependent | Overclaim wording |
| Design rule: short evicted lines → raw-text spill; reused long prefixes → SVD r2 | L22–L24 | Supported by exp1/exp2 summaries; raw-text spill is external raw text (not KV) and wins on speed/size, ties accuracy | Reasonable; label as design rule from n=24/n=30 |

**Paper A bottom line:** its bounded-VRAM framing is the right one. Before submission it should (a) save the primary exp1/exp2/exp3 JSONs or cite the task logs, (b) use two-sided p or label one-sided, (c) soften "strictly necessary"/"proving", (d) reconcile the 30/30 prompt-artifact claim with the n=100 r2>exact result, and (e) explicitly say sequential replay 9/10 and RoPE-shift 8/10 are Qwen3-4B full-attention results, not hybrid Qwen3.5 composition.

---

## 9. Provenance, timestamps, and audit limits

- `beyond_kv_cache.md` mtime: 21 Dec 2026 18:57; PDF 18:58. `beyond_kv_cache.tex` is a fuller 629-line version with figures and some wording not in the Markdown (e.g. explicit "verbatim facts cannot survive" takeaway, L199; same limitations).
- Post-draft evidence: `qwen35_svd_pareto_n100.json` 21 Dec 22:29; `qwen35_o1_end2end_niah.json` 21 Dec 18:44 (before md); `qwen35_4096_o1_intelligence_i11.json` 22 Dec 07:13; `paper_a_reviewer_controls.json` 22 Dec 00:55; `paper_a_final_checks.json` 22 Dec 09:33; `paper_a_opus_decisive_summary.json` 22 Dec 15:24; `paper_a_hybrid_kv_svd.md` 22 Dec 18:10; A-1 files 23–24 Dec.
- `INTELLIGENCE_PUSH_REPORT.md` is a later (24 Dec) secondary narrative; where it is the only source for a number (6.56e-7, 5.48e-6, G-6 42/50/11/20, C-1 293.6 ms/5.8×, A-1 narrative) the status is marked report-only. Primary JSON is preferable.
- CPU unit tests were not re-run; no GPU jobs were run. No project files were modified. Scratch scripts are under `C:\Users\Iphone\Documents\deepseek-harness\default-workspace\diag\audit_tmp`.
- Some tests are inherently not auditable from JSON alone: "faithful reproduction" of FWEM, "zero held-out leakage" design in C-2, and whether the synthetic background calibration truly matches real hidden-state statistics. These are marked accordingly, not treated as false.

---

## 10. One-paragraph bottom line

The paper is a rich, numerically honest systems-and-memory study whose main defect is that it sells a **bounded-GPU-KV plus external-memory hierarchy** as **KV elimination**. The individual numbers are mostly right; the synthesis is not yet demonstrated. Fix the title/abstract framing, run Pillar 1's window and Python cascade jointly with a same-backbone inline-CAS control, report the O1-v2 spill rescue and the C-1/C-2 negative details, correct the 26/30 attribution, drop "lossless", update SVD with n=100/r2, and add A-1 with its 10.5M failure. With those changes the paper would be a credible, useful contribution about **bounding and externalizing** KV on edge GPUs; without them, "Eliminating Unbounded KV" is a claim the data do not yet support.
