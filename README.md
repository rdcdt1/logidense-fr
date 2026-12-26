# LogiDense Research — Bounded-VRAM Hybrid LLM Systems on Consumer GPUs

[![Paper A DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25626620.svg)](https://doi.org/10.5281/zenodo.25626620)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Author:** Wandrille du Chalard de Taveau (*Independent Researcher — LogiDense Research, France*) · `wanduchalard@gmail.com`  
> **Hardware Testbed:** Single consumer laptop NVIDIA RTX 4070 (`8,188 MiB` VRAM, SM 8.9, strictly offline)  
> **Core Backbone:** Hybrid linear-attention `Qwen3.5-4B` (24 Gated-DeltaNet + 8 full-attention layers, 4-bit Marlin) & dense `Qwen3-4B` control

---

## Research Program Overview

This repository houses a cohesive, strictly offline systems-ML research program investigating **how far a single `8 GiB` consumer GPU can push long-context memory, zero-forgetting modular continual learning, and neural compression** without datacenter clusters or hidden fallbacks. Every claim is backed by reproducible scripts, offline CPU unit tests, and raw JSON logs in [`results/intelligence/`](results/intelligence/).

| Paper | Status | Core Question | Key Verified Result | Artifacts |
|---|---|---|---|---|
| **Paper A** | **Published Preprint** ([DOI](https://doi.org/10.5281/zenodo.25626620)) | *When does Gated-DeltaNet state compression actually beat simpler baselines?* | Raw-text spill (`~200 B`, `84.5 ms`) beats SVD on short evictions (`23/24`); `126×` Rank-2 `SVD-INT8` (`0.38 MiB` GDN) matches FP32 (`29/30` vs. `1/30` `0-GDN`, `p=3.73e-9`) & cuts TTFT **`2.25×–7.43×`** on reused long prefixes (`L=512–2,048`) | [`paper_a/`](paper_a/) · [PDF](paper_a/paper/paper_a_hybrid_kv_svd.pdf) |
| **Paper B** | **Camera-Ready Preprint** | *Can we eliminate external CPU spill completely by learning what to keep inside the 8 attention layers?* | **`2.02 MiB`** per-KV-head salience scorer (`21.4 s` train, `0.00 MiB` spill): **`12/12`** evicted NIAH (`p=0.00049`), **`9/9`** real `16k–64k` multi-hop QA (`p=0.00391` vs. `0/9` block-8 `DeltaS` & `H2O`), `3×` recall vs. dense `Qwen3-4B`, `10.49M`-tok synthetic scaling (`20–26 MiB` KV), **`73/100`** vs. `72/100` Full-KV on `4k` STEM | [`paper_b/`](paper_b/) · [PDF](paper_b/paper_b_learned_o1_kv.pdf) |
| **Paper C** | **Camera-Ready Preprint** | *Why do modular continual learners break when sparsified at inference—and how do we fix composition?* | Causal proof of **Train-Test Routing Symmetry**: dense gating (`26/48`) collapses to `4/48` under Top-1; **Isolated-Sparse Growth** hits **`44/48 (91.7%, p=2.61e-12)`** (Routed LoRA) & **`38/48 (79.2%)`** (Grown MLP) at `~0.39 MiB/skill`, `0/50` Lockbox FP, `0/30` Near-OOD FP (`tau=0.65`), and **`4/8`** zero-retrain sequential 2-skill switching vs. `0/8` additive | [`paper_c/`](paper_c/) · [PDF](paper_c/paper_c_routing_symmetry.pdf) |
| **Paper D** | **In Preparation** *(Code & Logs Live)* | *Can bounded-$O(1)$-KV models power bit-exact streaming compression & sub-2 MiB queryable archives?* | Bit-exact SHA-256 streaming LLM arithmetic coding (`22 MiB` fixed KV) + sub-`2 MiB` `128k` query-ready neural archives (`qwen35_o1_neural_compressor_v2.py`, `qwen35_extreme_neural_archives.py`) | [`results/intelligence/`](results/intelligence/) |

---

## Paper Highlights

### Paper A — Bounded-VRAM Hybrid Gated-DeltaNet Inference ([`paper_a/`](paper_a/))
*Self-contained release (PDF, LaTeX, BibTeX, standalone `code/`, offline `tests/`, and 10 raw JSONs).*
- **Eviction Asymmetry:** Capping only `Qwen3.5-4B`'s 8 full-attention layers (`67.50 MiB` fixed GPU state) drops evicted verbatim NIAH to `0/12`, while prompt-pinned `MATH Level-5` degrades by `-10.0 pp` at `4,096t` (`32/50` vs. `37/50`, `p=0.0625`, `2.67×` less KV).
- **Short Evictions (`1k–32k` NIAH, `n=24`, flat `2,653.3 MiB` VRAM):** `raw_text_spill` (`~200 B`, `0 ms` write) matches `svd_r2_spill` (`23/24`, `19/20` evicted) at **`1.38×` faster end-to-end TTFT** (`84.5` vs. `116.9 ms`), while `kv_only_spill` fails (`0/20` evicted) and Full-KV crashes at `32k` on 8 GiB.
- **Reused Long Prefixes (`n=30`, `L ∈ {512, 1024, 2048}`):** `SVD r=2 INT8` (`48.00 → 0.38 MiB` GDN = `126.0×`) matches uncompressed FP32 identically (**`29/30`** vs. **`1/30`** for `0-GDN`, `p = 3.73e-9`) and accelerates end-to-end TTFT **`2.25×–7.43×`** (`1,705.0 → 229.6 ms` at `2,048t`).
- **Honest Negative Results:** Retracted an earlier short-slot `+30 pp` jump as an `"Answer concisely."` truncation artifact (`30/30` across all arms at `512t`), and proved why right-multiplicative affine decay breaks additive DeltaNet merging (`2/10` vs. `9/10` sequential replay).

### Paper B — Learned Future-Attention Salience for $O(1)$ KV Consolidation ([`paper_b/`](paper_b/))
*Eliminates external CPU spill (`0.00 MiB`) via layer-local post-RoPE KL salience distillation.*
- **Strictly Equalized 640-Slot Ablation (`21.19 MiB` cap):** `learned_salience_only` (`2.02 MiB` BF16) cuts held-out SDPA error by **`-49.5%`** and hits **`12/12 (100%)`** evicted NIAH vs. `0/12` for `StreamingLLM`, `KV-Norm`, `window_attn`, and `learned_latent_only (M_lat=64)`.
- **Non-Strawman Competitor Knockout:** Fine-grained 2-pass `DeltaS (block=8)` reaches `8/12 (66.7%)` on single-needle NIAH yet collapses to **`0/9 (0.0%)`** on real `16k–64k` multi-hop QA (same as block-64 `DeltaS` and true accumulated post-RoPE `H2O`), whereas single-pass `learned_salience_only` hits **`9/9 (100%, p=0.00391)`**.
- **Cross-Architecture Proof & 75% NoPE Subspace:** Hybrid `Qwen3.5-4B` achieves **`3×` higher evicted recall** than dense 36-layer `Qwen3-4B` (`100%` vs. `33.3%`) at `4.51×` fewer dual-channel parameters. Exploiting `Qwen3.5-4B`'s `75%` position-invariant NoPE subspace (`d_NoPE = 192/256`) enables synthetic repetitive-filler scaling to **`10.49M` tokens** (`5,120` folds, `26.0 MiB` KV; `20.0 MiB` with zero-retrain NoPE Dedup-NMS, `2.90×` tagged multi-fact gain) and reveals a clean **supervision-distribution law** (zero-needle pure-prose achieves the lowest `8k` PPL `2.9531` vs. `3.0728` rolling, yet `0/12` NIAH).

### Paper C — Train-Test Routing Symmetry in Modular Continual Learning ([`paper_c/`](paper_c/))
*Zero-forgetting 12-skill continual learning at `~0.39 MiB/skill` (`KL = 0.000000`).*
- **Causal Routing-Symmetry Proof:** Permissive dense gating (`tau=0.35`) yields `26/48` (`0/48` clean routing, `12/50` Lockbox FP) and collapses to `4/48` (`1/44` on skills `#2..#12`) when sparsified at inference. **Isolated-Sparse Growth** jumps unseen zero-context transfer to **`38/48 (79.2%, p=1.45e-10)`** for Grown MLPs (`4.94 MiB`) and **`44/48 (91.7%, p=2.61e-12)`** for parameter-matched **Routed LoRA** (`4.96 MiB`, `9/12` skills at `100%`), both with `48/48` clean routing and `0/50` Lockbox V2 FP.
- **Near-OOD Calibration & Sequential Switching:** A 30-prompt shared-vocabulary Near-OOD audit uncovers `3/30` FPs at `tau=0.55` and eliminates them cleanly to **`0/30` at `tau=0.65`** (`+0.281` cosine margin, `48/48` ID recall). On 2-skill prompts, zero-retrain sequential step-level switching lifts end-to-end accuracy from **`0/8` (additive) → `4/8 (50.0%)`** with `8/8` automatic temporal order recovery.

---

## Quick Verification (Offline CPU Tests — No GPU Needed)

```bash
# Paper A: SVD-INT8 compression, partial-RoPE shift (rotary_dim=64), delta-centered superposition
python paper_a/tests/test_qwen35_svd.py

# Paper B: Layer-local O(1) learned KV consolidator & NoPE Dedup-NMS
python tests/test_qwen35_learned_kv_compressor.py
python tests/test_track_b1_frontier45.py

# Paper C: Anchor-orthogonalized multi-prototype routing & isolated-sparse neuron growth
python tests/test_track_b3_living_brain.py

# Paper D (WIP): Bit-exact 32-bit integer RangeEncoder/RangeDecoder & neural archive round-trips
python tests/test_track_c2_compression.py
```

---

## Repository Layout

| Path | Contents |
|---|---|
| [`paper_a/`](paper_a/) | **Paper A (Live on Zenodo `10.5281/zenodo.25626620`)** — PDF, LaTeX, BibTeX, self-contained `code/`, offline `tests/`, verified `results/` |
| [`paper_b/`](paper_b/) | **Paper B (Camera-Ready)** — PDF, LaTeX, BibTeX, Markdown twin, X hero graphic |
| [`paper_c/`](paper_c/) | **Paper C (Camera-Ready)** — PDF, LaTeX, BibTeX, Markdown twin |
| [`results/intelligence/`](results/intelligence/) | All verified raw JSON experiment logs backing Papers A, B, C, and D |
| [`tests/`](tests/) | Offline CPU unit tests across all tracks |
| [`docs/`](docs/) · [`eval/`](eval/) · [`scripts/`](scripts/) | Architecture notes, baseline evaluation harness, and helper utilities |
| [`research_archive/`](research_archive/) | Archived exploratory scripts and historical lab notes |
