# LogiDense Research — Bounded-VRAM Hybrid Gated-DeltaNet Inference

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25626620.svg)](https://doi.org/10.5281/zenodo.25626620)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Author:** Wandrille du Chalard de Taveau (*Independent Researcher — LogiDense Research, France*) · `wanduchalard@gmail.com`  
> **Preprint (Zenodo DOI):** https://doi.org/10.5281/zenodo.25626620  
> **Hardware Testbed:** Single consumer laptop NVIDIA RTX 4070 (`8,188 MiB` VRAM, SM 8.9, strictly offline)

---

## Paper A: Bounded-VRAM Hybrid Gated-DeltaNet Inference

Everything for Paper A—manuscript, LaTeX source, core implementation, evaluation scripts, CPU unit tests, and all 10 verified raw JSON logs—lives in the self-contained [`paper_a/`](paper_a/) directory:

- **PDF (8 pages):** [`paper_a/paper/paper_a_hybrid_kv_svd.pdf`](paper_a/paper/paper_a_hybrid_kv_svd.pdf)
- **LaTeX Source & BibTeX:** [`paper_a/paper/paper_a_hybrid_kv_svd.tex`](paper_a/paper/paper_a_hybrid_kv_svd.tex) · [`paper_a/paper/paper_a_references.bib`](paper_a/paper/paper_a_references.bib)
- **Markdown Summary:** [`paper_a/paper/paper_a_hybrid_kv_svd.md`](paper_a/paper/paper_a_hybrid_kv_svd.md)
- **Code, Tests & Raw JSONs:** [`paper_a/code/`](paper_a/code/) · [`paper_a/tests/`](paper_a/tests/) · [`paper_a/results/`](paper_a/results/)

### Core Empirical Findings (`Qwen3.5-4B`: 24 Gated-DeltaNet + 8 Full-Attention Layers)

1. **Hybrid Eviction Asymmetry:** Capping only the 8 full-attention layers to `Sink64+Win512` (`18.00 MiB` fixed GPU KV + `49.50 MiB` GDN = `67.50 MiB` total fixed GPU state) collapses middle-evicted verbatim NIAH to `0/12`, whereas prompt-pinned `MATH Level-5` degrades gracefully at `1,536` tok (`n=20`: `10/20` vs `11/20`, `p=1.0`, `1.77x` less KV) and incurs a bounded `-10.0 pp` penalty at `4,096` tok (`n=50`, `PromptSink+Win1024`: `32/50 = 64.0%` vs `37/50 = 74.0%`, `+0/-5`, `p=0.0625`, `2.67x` less KV).
2. **Raw-Text Spill Beats SVD on Short Evicted Lines (`1k -> 32k` NIAH, `n=24`, `20` evicted):**

| Streaming Arm (`1k–32k`) | GPU VRAM | Host RAM | Write Time | True E2E TTFT | NIAH (Evicted) |
|---|---:|---:|---:|---:|---:|
| Full $O(L)$ KV (`Qwen3.5-4B`) | `3,319 MiB` @ 16k* | `0` | `0` | `74.2 ms` (after 24s prefill) | `14/14` @ 1k–16k* |
| `O(1)` + `kv_only_spill` | **`2,653.3 MiB`** | `1.43 MiB` | `~80 ms` | `115.3 ms` | `4/24` (**`0/20`**) |
| `O(1)` + `svd_r2_spill` | **`2,653.3 MiB`** | `<= 2.89 MiB` | `~365 ms` | `116.9 ms` | **`23/24` (`19/20`)** |
| **`O(1)` + `raw_text_spill`** | **`2,653.3 MiB`** | **`~200 B`** | **`0 ms`** | **`84.5 ms`** | **`23/24` (`19/20`)** |

*\*Un-evicted Full-KV climbs from `2,730 MiB` (1k) to `3,319 MiB` (16k) and hits a CUDA error at 32k on the 8 GiB RTX 4070; all `O(1)` arms stay flat at `2,653.3 MiB` (`5.40 GiB` free headroom) with `0/41` `MATH Level-5` false triggers (95% upper bound `8.6%`).*

3. **Where Rank-2 `SVD-INT8` Actually Wins — Reused Long Prefixes (`n=30`, `L = 512, 1024, 2048`):**

| Length $L$ | Exact FP32 | `SVD r=4` | **`SVD r=2` (`0.38 MiB` GDN)** | `0-GDN` (8L KV) | Raw TTFT | **`r=2` E2E TTFT** | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `512` | `9/10` | `9/10` | **`9/10`** | `0/10` | `501.6 ms` | **`223.2 ms`** | **`2.25x`** |
| `1,024` | `10/10` | `10/10` | **`10/10`** | `1/10` | `844.8 ms` | **`222.7 ms`** | **`3.79x`** |
| `2,048` | `10/10` | `10/10` | **`10/10`** | `0/10` | `1,705.0 ms` | **`229.6 ms`** | **`7.43x`** |
| **Total** | **`29/30`** | **`29/30`** | **`29/30`** | **`1/30`** | — | $r=2$ vs `0-GDN`: `+28/-0`, **`p = 3.73e-9`** | — |

4. **Self-Audit & Algebraic Superposition Limit:**
   - **Short-slot prompt artifact resolved:** An apparent `+30 pp` short-slot jump (`17/30 -> 26/30`) under `"Answer concisely."` at a `96`-token cap disappears completely when removing the conciseness prompt at `512` tokens (`30/30` across `full_prefill`, `svd_r2_int8`, and `gdn_zeroed`).
   - **Affine-decay composition limit:** Naive (`0/10`) and delta-centered (`2/10`) additive DeltaNet slot merging fail vs. sequential replay (`9/10`) and RoPE-shifted full-attention KV (`8/10`) due to right-multiplicative affine decay $S_{AB} - (S_A + S_B - S_0) = (S_A - S_0)(H_B - I)$.

---

## Quick Verification

```bash
# 1. Offline CPU unit tests (no GPU or model weights required)
python paper_a/tests/test_qwen35_svd.py

# 2. Re-run decisive 4-arm 1k-32k NIAH & e2e TTFT audit (pass local path or HF repo ID)
python paper_a/code/eval_paper_a_exp1_fast.py \
  --model-dir Qwen/Qwen3.5-4B \
  --out paper_a/results/paper_a_exp1_4arm_niah_repro.json
```

---

## Repository Layout

| Path | Contents |
|---|---|
| [`paper_a/`](paper_a/) | **Frozen Paper A release** (PDF, LaTeX, BibTeX, self-contained `code/`, offline `tests/`, verified `results/`) |
| [`docs/`](docs/) | Technical notes & architecture documentation |
| [`eval/`](eval/) | Baseline evaluation harness |
| [`tests/`](tests/) | Core unit tests |
| [`results/`](results/) | Full experimental result archive |
| [`research_archive/`](research_archive/) | Archived exploratory scripts & historical lab notes |
