<div align="center">

# LogiDense Research
### **Full-Stack Frontier LLM Systems on One 8 GB Laptop GPU**
*Bounded-VRAM Hybrid Memory · Zero-Forgetting Continual Learning · Neural Data Compression · Test-Time Reasoning*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rdcdt1/logidense-fr/blob/main/paper_b/demo/Paper_B_Interactive_Demo.ipynb)
[![Paper A DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25626620.svg)](https://doi.org/10.5281/zenodo.25626620)
[![Paper B DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25720186.svg)](https://doi.org/10.5281/zenodo.25720186)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hardware: 1x RTX 4070 8GB](https://img.shields.io/badge/Hardware-1x_RTX_4070_8GB-76b900.svg)](#)
[![Offline Reproducible](https://img.shields.io/badge/Reproducibility-100%25_Offline_JSONs-0ea5e9.svg)](#quick-verification)

**No 8× H100 cluster. No hidden cloud fallback. No cherry-picked demos.**  
Just one 8 GB consumer laptop GPU (RTX 4070), open-weight `Qwen3.5-4B`, raw JSON receipts, and honest negative results.

*Wandrille du Chalard de Taveau · Independent Researcher, France · `wanduchalard@gmail.com`*

</div>

---

<p align="center">
  <img src="paper_b/assets/x_hero_paper_b.png" alt="2.02 MiB Learned Salience: Flat O(1) GPU KV Through 10.49M Tokens on One 8 GB Laptop GPU" width="100%"/>
</p>

## Four Research Pillars (1× 8 GB RTX 4070)

- **1. Bounded-VRAM Hybrid Memory** ([Paper A](paper_a/paper/paper_a_hybrid_kv_svd.pdf) · [Paper B](paper_b/paper_b_learned_o1_kv.pdf))  
  Flat **`20–26 MiB`** GPU KV with **`0 MB` CPU spill** (`12/12` NIAH, `9/9` `64k` QA, `10.49M` synthetic tokens* in `21 s` of training), plus **`7.43×`** faster long-prefix TTFT via `126×` Rank-2 `SVD-INT8`.

- **2. Zero-Forgetting Continual Learning** ([Paper C](paper_c/paper_c_routing_symmetry.pdf))  
  **`91.7%`** (`44/48`, `p = 2.6e-12`) zero-context unseen skill transfer at `~0.39 MiB/skill` with **`0/50`** STEM and **`0/30`** Near-OOD false triggers (`KL = 0.000000`).

- **3. Neural Data Compression & Queryable Archives** *(Paper D WIP)*  
  **Bit-exact SHA-256** streaming LLM arithmetic coding (`21.7×` JSON, `16.8×` Python) + **`1.64 MiB`** `128k` query-ready archives (`219×` faster TTFT).

- **4. Test-Time Reasoning & World-Model Steering**  
  Looped `T=3` Ping-Pong decoding (`+16 pp` MATH L5), GDN-State JEPA fork steering, Tight-KL on-policy RLVR (`KL = 3.7e-4`), and `51.2B`-token NVMe archives.

---

## Pick Your Paper

### 1. [Paper A — When Does State Compression Actually Pay Off?](paper_a/paper/paper_a_hybrid_kv_svd.pdf) · [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25626620.svg)](https://doi.org/10.5281/zenodo.25626620)
> **The short version:** *Stop compressing short evicted lines — store raw UTF-8 text (`~200 B`, `1.38×` faster). Reserve `126×` Rank-2 Gated-DeltaNet `SVD-INT8` for reused long prefixes (`L ≥ 512`), where it hits `29/30` (`p = 3.73e-9`) and cuts end-to-end TTFT up to `7.43×`.*

<p align="center">
  <img src="paper_a/assets/x_hero_card.png" alt="Paper A: Raw-Text Spill vs 126x Rank-2 SVD-INT8 on Qwen3.5-4B" width="96%"/>
</p>

- **Read & Reproduce:** [`paper_a/`](paper_a/) (self-contained PDF, LaTeX, code, offline CPU tests, and 10 raw JSONs)
- **What we killed by self-auditing:** Retracted an earlier `+30 pp` short-slot jump as an `"Answer concisely."` truncation artifact (`30/30` across all arms at `512t`), and proved why affine decay breaks additive DeltaNet merging (`2/10` vs. `9/10` sequential replay).

---

### 2. [Paper B — Zero-Spill `O(1)` KV Consolidation in 21 Seconds](paper_b/paper_b_learned_o1_kv.pdf) · [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25720186.svg)](https://doi.org/10.5281/zenodo.25720186) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rdcdt1/logidense-fr/blob/main/paper_b/demo/Paper_B_Interactive_Demo.ipynb)
> **The short version:** *A `2.02 MiB` per-KV-head salience predictor inside `Qwen3.5-4B`'s 8 attention layers eliminates CPU spill completely — hitting `100%` on `64k` multi-hop QA where fine-grained `DeltaS` and true `H2O` score `0%`, beating dense `Qwen3-4B` by `3×`, matching Full-KV on `4k` STEM (`73/100` vs. `72/100`), and recovering `16/24` strict / `19/24` value-exact (`0/24` stale leaks, `3,062 tok/s`) on 5× conflicting mutable-fact overwrites.*

- **Read & Try Live:** [`paper_b/paper_b_learned_o1_kv.pdf`](paper_b/paper_b_learned_o1_kv.pdf) · [Zenodo `10.5281/zenodo.25720186`](https://doi.org/10.5281/zenodo.25720186) · [`paper_b/demo/`](paper_b/demo/) (free Colab T4 Gradio demo)
- **Key Mechanisms:**
  - **75% NoPE Subspace (`d_NoPE = 192/256`):** Explains why raw monotonic RoPE survives to `10.49M` synthetic tokens (`26 MiB` KV; `20 MiB` with zero-retrain NoPE Dedup-NMS, `2.90×` tagged multi-fact gain) at `3,074 tok/s` (fused Triton `causal_conv1d_fn`).
  - **Supervision-Distribution Law:** A zero-needle pure-prose OOD control achieves the best unseen `8k` PPL (`2.9531` vs. `3.0728` rolling) yet scores `0/12` NIAH — proving retrieval-aligned supervision is causally necessary for exact fact lookup.

---

### 3. [Paper C — Zero-Forgetting Modular Continual Learning](paper_c/paper_c_routing_symmetry.pdf) · *Camera-Ready Preprint*
> **The short version:** *Dense-gated continual learners secretly co-adapt and collapse when sparsified (`26/48 → 4/48`). Training in strict isolation lifts unseen zero-context transfer to `79.2%` (Grown MLP) and `91.7%` (parameter-matched Routed LoRA, `p = 2.61e-12`) with `0%` forgetting — and sequential step-level switching breaks the `0/8` additive superposition wall (`4/8`).*

- **Read:** [`paper_c/paper_c_routing_symmetry.pdf`](paper_c/paper_c_routing_symmetry.pdf) · [`paper_c/`](paper_c/)
- **Near-OOD Proof:** On 30 shared-vocabulary non-skill prompts, calibrating `tau = 0.65` (zero retraining, `+0.281` cosine margin) achieves **`48/48` ID recall | `0/30` Near-OOD FP | `0/50` Lockbox V2 FP (`KL = 0.000000`)**.

---

### 4. Paper D — Bit-Exact Neural Compression & `1.64 MiB` `128k` Queryable Archives *(In Preparation)*
> **The short version:** *Paper B's `O(1)` KV backbone powers **bit-exact SHA-256 streaming arithmetic coding** (`21.70×` JSON, `16.76×` Python, `12.38×` CSV, `+1 B` random-bytes guard) and **`1.64 MiB` `128k` query-ready neural archives** (`2,466× < Full-KV`, `219×` faster TTFT, `6/6` 4-doc hot-merge in `244 ms`).*

- **Code & Logs:** `qwen35_o1_neural_compressor_v2.py`, `qwen35_extreme_neural_archives.py`, [`results/intelligence/`](results/intelligence/)

---

### 5. Additional Research Tracks in This Repository
Beyond the four flagship papers, this repo also contains full reproducible code and JSON logs for:
- **Looped Transformer Reasoning (`Coda-PP-v1`):** `T=3` Ping-Pong looped decoding with hidden contrastive decoding (`+16.0 pp` on `MATH Level-5`, plus Triton `INT8`/`FP4` KV quantization parity audit).
- **GDN-State JEPA World-Model Steering:** `5.10 MiB` latent world model (`qwen35_gdn_jepa_copilot.py`) over native Gated-DeltaNet recurrent states steering high-entropy forks at `~5 ms/fork`.
- **Tight-KL On-Policy RLVR & Analytical Skill Compilation:** Hard-capped `KL = 0.000367` on-policy RLVR (`qwen35_onpolicy_rlvr_pingpong.py`) and Analytical Looped WSP routing (`qwen35_looped_wsp_living_bridge.py`).
- **51.2B-Token Inverted NVMe Archive:** `C/OpenMP` hardware-popcnt inverted index (`100M` chunks, `10.07 GB` disk, `0 MB` VRAM, `122 ms` lookup) under [`research_archive/`](research_archive/).

---

## Quick Verification

Run offline CPU unit tests right away (no GPU or model weights required):

```bash
python paper_a/tests/test_qwen35_svd.py              # Paper A: SVD-INT8 & partial-RoPE shift
python tests/test_qwen35_learned_kv_compressor.py    # Paper B: O(1) learned salience KV
python tests/test_track_b3_living_brain.py           # Paper C: Isolated-sparse routing
python tests/test_track_c2_compression.py            # Paper D: Bit-exact range coding
```

<details>
<summary><b>Repository Layout (click to expand)</b></summary>

| Path | Contents |
|---|---|
| [`paper_a/`](paper_a/) | **Paper A (Zenodo `10.5281/zenodo.25626620`)** — PDF, LaTeX, BibTeX, self-contained `code/`, offline `tests/`, 10 verified JSONs, hero graphic |
| [`paper_b/`](paper_b/) | **Paper B (Zenodo `10.5281/zenodo.25720186`)** — PDF, LaTeX, BibTeX, interactive Colab T4 Gradio `demo/`, X charts |
| [`paper_c/`](paper_c/) | **Paper C (Camera-Ready)** — PDF, LaTeX, BibTeX, Markdown twin |
| [`results/intelligence/`](results/intelligence/) | All raw verified JSON logs backing Papers A, B, C, and D |
| [`tests/`](tests/) | Offline CPU unit tests across all tracks |
| [`research_archive/`](research_archive/) | Archived exploratory scripts and historical lab notes |

</details>

*\*10.49M-token scaling evaluates a single buried needle inside synthetic repetitive filler (`n=1`); `16k–64k` multi-hop QA, `4k` STEM, and `8k` PPL use natural-language and competition benchmarks.*
