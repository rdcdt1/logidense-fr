# Bounded-VRAM Hybrid Gated-DeltaNet Inference: Auditing Eviction, Raw-Text Spill, and Rank-2 State Compression

> **Author:** Wandrille du Chalard de Taveau (Independent Researcher — LogiDense Research, France) · `wanduchalard@gmail.com`  
> **LaTeX Source:** [`paper_a_hybrid_kv_svd.tex`](paper_a_hybrid_kv_svd.tex) | **PDF:** [`paper_a_hybrid_kv_svd.pdf`](paper_a_hybrid_kv_svd.pdf) | **BibTeX:** [`paper_a_references.bib`](paper_a_references.bib)  
> **Hardware Testbed:** Single consumer laptop NVIDIA RTX 4070 (`8,188 MiB` VRAM, SM 8.9, strictly offline)

---

## Core Empirical Results (All Verified Offline on RTX 4070 `8 GiB`)

1. **Finding 1 — Hybrid Eviction Asymmetry (Section 3):** Capping `Qwen3.5-4B`'s 8 full-attention layers to `Sink64+Win512` (`18.00 MiB` fixed GPU KV; `67.50 MiB` total fixed GPU state) destroys middle-evicted verbatim NIAH (`16/16 -> 4/16`, `0/12` evicted), whereas prompt-pinned `MATH Level-5` degrades gracefully at `1,536t` (`n=20`: `10/20` vs `11/20`, $p=1.0$, `1.77x` less KV) and incurs a bounded `-10.0 pp` penalty at `4,096t` (`n=50`, `PromptSink+Win1024`: `32/50 = 64.0%` vs `37/50 = 74.0%`, `+0/-5`, $p=0.0625$, `2.67x` less KV).
2. **Finding 2 — `126x` Gated-DeltaNet SVD-INT8 Compression Is Strictly Necessary on Reused Long Prefixes (Section 4):**
   - On **`n = 30` long documents (`L = 512, 1,024, 2,048` $\times 10$)**, `exact_fp32` (`29/30`), `svd_r4_int8` (`29/30`), and **`svd_r2_int8` (`0.38 MiB` GDN = `126.0x`, `29/30 = 96.7%`)** match identically, while **`gdn_zeroed` (`0-GDN`, 8L KV only) collapses to `1/30 (3.3%)`** (`+28/-0`, exact McNemar **$p = 3.73 \times 10^{-9}$**).
   - **True End-to-End Query TTFT (decompress + question):** `501.6 -> 223.2 ms` (`2.25x`) at `512t`, `844.8 -> 222.7 ms` (`3.79x`) at `1,024t`, and **`1,705.0 -> 229.6 ms` (`7.43x`)** at `2,048t`.
   - **Short-Slot Prompt-Artifact Resolution:** Removing `"Answer concisely."` and raising `max_new_tokens` to `512` brings all three arms (`full_prefill`, `svd_r2_int8`, `gdn_zeroed`) to **`30/30 (100%)`** — proving the short-slot `17/30 -> 26/30` jump was a prompt-steering/truncation interaction, not intrinsic denoising.
3. **Finding 3 — 4-Arm `1k -> 32k` Streaming NIAH: Raw-Text Spill Beats SVD on Short Evicted Lines (Section 5):**
   - `kv_only_spill` (`1.43 MiB`, `0-GDN`): **`4/24` (`0/20` evicted)**, `115.3 ms` e2e TTFT.
   - `svd_r2_spill` (`<= 2.88 MiB`, `~365 ms` write): **`23/24 (95.8%)` (`19/20` evicted)**, `116.9 ms` e2e TTFT.
   - **`raw_text_spill` (`~200 B`, `0 ms` write):** **`23/24 (95.8%)` (`19/20` evicted)**, **`84.5 ms` e2e TTFT (`1.38x` faster, `~15,000x` smaller RAM)** at flat **`2,653.3 MiB` GPU VRAM** (`5.40 GiB` free headroom vs un-evicted Full-KV climbing to `3,318.7 MiB` at `16k` and failing with a CUDA error at `32k`).
4. **Finding 4 — Affine-Decay Multi-Slot Superposition Limit (Section 6):** Right-multiplicative Delta-Rule updates ($S_{AB} = S_A H_B + \Delta_B \ne S_A + \Delta_B$ since $H_B \ne I$) prevent additive multi-slot fusion (`0/10` naive, `2/10` delta-centered vs `9/10` sequential replay and `8/10` RoPE-shifted full-attention KV).

### Architectural Design Rule
- **Short evicted lines ($L \le 44$):** Use $O(1)$ windowing + **raw-text spill** (`~200 B`, `0 ms` write, `84.5 ms` e2e TTFT).
- **Reused long prefixes ($L \ge 512$):** Use **`SVD r=2 INT8`** (`0.38 MiB` GDN = `126x`, `29/30` vs `1/30` without GDN at $p=3.73\times 10^{-9}$, `2.25x–7.43x` faster end-to-end TTFT).
