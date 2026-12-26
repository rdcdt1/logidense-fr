# Bounded-VRAM Neural Compression and Queryable State Archives on Edge GPUs

**Wandrille du Chalard de Taveau**  
*Independent Researcher — LogiDense Research, France*  
`wanduchalard@gmail.com` | [github.com/rdcdt1/logidense-fr](https://github.com/rdcdt1/logidense-fr)

---

## Abstract

Large language models are strong lossless compressors, yet standard Transformer caches grow linearly with sequence length and standard autoregressive decoding bottlenecks single-stream decompression to ~20 tok/s on consumer GPUs. We systematically audit two distinct compression regimes on a single 8 GiB laptop GPU (NVIDIA RTX 4070, 8,188 MiB VRAM) using a frozen W4A16 hybrid linear-attention model (`Qwen3.5-4B`: 24 Gated-DeltaNet layers + 8 full-attention layers, 2.40 GiB W4-body/W8-head):

- **Regime I (Bit-Exact Lossless Arithmetic Coding):** Pairing $O(1)$ learned-salience KV consolidation (22.0 MiB KV) with a zero-VRAM suffix-hash mixer and online temperature calibration achieves **21.70× (0.369 bpb)** on structured JSON, **16.76× (0.477 bpb)** on Python code, **16.14× (0.496 bpb)** on long-range cross-references, **13.95× (0.573 bpb)** on unseen prose, **12.38× (0.646 bpb)** on CSV, and **8.15× (0.982 bpb)** on LaTeX across 434.6 kB of text — outperforming `lzma -9` by **2.18×–3.82×** while adding only **+1 B (+0.012%, 8.001 bpb)** on incompressible SHA-256 random bytes. On the official **1 MB Hutter Prize `enwik8`** benchmark (269,845 BPE tokens, bit-exact round-trip verified), we uncover a **Regime Boundary Law**: $O(1)$+SuffixMixer reaches **0.7356 bpb (10.88×, 22.66 MiB KV)**, whereas local 4k chunk resets win on multi-topic Wikipedia (**0.6631 bpb, 12.06×**) at 5.65× larger KV (128.0 MiB). Multi-stream batched `StaticCache + CUDAGraph` decoding ($B=8$, 4,054.3 MiB VRAM) accelerates bit-exact decompression **8.97× (20.06 → 179.90 tok/s, 14/14 symmetric arms SHA-256 exact)**, while exposing a **BF16 GEMM-vs.-GEMV Symmetry Law**: asymmetric prefill-encode + CUDAGraph-decode breaks SHA-256 parity (0/2).
- **Regime II (Lossy Query-Ready State Archives):** Channel-centered group-INT4 KV quantization, layer-weighted adaptive SVD-INT8 Gated-DeltaNet compression, and zero-conv folding compress 16k–32k documents to **2.23 MiB at 9/9 (100%) QA+NIAH** (413.6× smaller than full BF16 KV, 56.7× faster TTFT) and 64k documents to **3.56 MiB at 4/4 (100%)** (607.7× smaller KV, 128.7× TTFT). On 128k documents (4,042.3 MiB full KV), 1.64 MiB and 2.71 MiB archives reach 2/4 and 3/4 (1,489.9×–2,461.6× smaller KV, 167.4×–189.5× TTFT). Four separate 16k archives (63,498 tokens, 1.67 MiB each) hot-merge in **244.5 ms (75.9× faster than 64k prefill)** via variance-preserving $\sum S_i / \sqrt{N}$ to **6/6 (100%)**, including 2/2 cross-document 2-hop reasoning.
- **Structural-vs.-Factual Decoupling (MLP Pruning):** Halving MLP width (1,260.0 MiB body) wipes world trivia (**5/12 → 0/12**) while retaining **96.3% of full-4B JSON compression (20.90×)** and **6/12 in-context logic**, whereas archive QA degrades to 1/3.

---

## 1. Regime I: Bit-Exact $O(1)$-KV Streaming Arithmetic Coding

> **Model-Weight Amortization Caveat:** Consistent with neural compression literature (NNCP, Delétang et al. ICLR 2024), bit-exact ratios measure bitstream size amortized over a shared static checkpoint (2.40 GiB W4-body/W8-head, or 1.23 GiB pruned body). Classical codecs (`gzip`/`bz2`/`lzma`) remain self-contained and 100–1,000× faster on isolated kilobyte files.

### 1.1 Six-Domain Benchmark + Random Guard (434,560 B)

| Domain | Raw (B) | $H$ (bpb) | `gzip -9` | `bz2 -9` | `lzma -9` | 4k Reset (128 MiB) | $O(1)$ Base (22 MiB) | $O(1)$ Full Stack (22 MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Structured JSON (24k) | 58,135 | 4.97 | 7.64× (1.048) | 8.83× (0.906) | 9.26× (0.864) | 11.03× (0.726) | 18.90× (0.423) | **21.70× (0.369)** |
| Python Codebase (32k) | 110,550 | 4.78 | 4.18× (1.915) | 4.42× (1.812) | 4.62× (1.733) | 16.51× (0.484) | 15.32× (0.522) | **16.76× (0.477)** |
| Long-Range XRef (24k) | 67,338 | 5.33 | 3.80× (2.105) | 4.21× (1.902) | 4.38× (1.828) | 13.86× (0.577) | 15.43× (0.519) | **16.14× (0.496)** |
| Unseen Prose (32k) | 95,388 | 5.02 | 3.27× (2.443) | 3.68× (2.174) | 3.66× (2.188) | 13.40× (0.597) | **13.95× (0.573)** | 13.60× (0.588) |
| Tabular CSV (24k) | 30,950 | 4.94 | 4.46× (1.793) | 5.90× (1.357) | 5.69× (1.405) | 10.54× (0.759) | 11.84× (0.676) | **12.38× (0.646)** |
| LaTeX Math Paper (24k) | 64,007 | 5.40 | 2.75× (2.910) | 3.09× (2.587) | 3.04× (2.631) | 8.05× (0.994) | 7.81× (1.025) | **8.15× (0.982)** |
| SHA-256 Random (8 kB) | 8,192 | 7.97 | 1.00× (8.023) | 0.95× (8.464) | 0.99× (8.059) | 1.00× (8.001) | 1.00× (8.001) | **1.00× (8.001)** |

### 1.2 Official 1 MB Hutter Prize `enwik8` (1,000,000 B, 269,845 BPE tokens)

| Codec / Mode | Comp. (B) | Ratio | bpb | KV (MiB) | tok/s |
|---|---:|---:|---:|---:|---:|
| `gzip -9` (CPU) | 355,791 | 2.81× | 2.846 | 0.0 | — |
| `lzma -9` (CPU) | 290,692 | 3.44× | 2.326 | 0.0 | — |
| `bz2 -9` (CPU) | 281,323 | 3.55× | 2.251 | 0.0 | — |
| $O(1)$ Salience (raw) | 95,532 | 10.47× | 0.7643 | 22.66 | 2,484 |
| Naive Rolling ($W=512$) | 94,480 | 10.58× | 0.7558 | 18.66 | 2,698 |
| $O(1)$ + Temp + Suffix | 91,947 | 10.88× | 0.7356 | 22.66 | 1,673 |
| **Chunk Reset 4k (65×)** | **82,887** | **12.06×** | **0.6631** | 128.00 | 2,327 |

**Regime Boundary Law:** Persistent $O(1)$ salience + suffix-hash mixing beats 4k chunk resets on cohesive long-range structured streams (up to +96.7% on JSON), whereas multi-topic Wikipedia (`enwik8`) favors periodic 4k resets because article switches make stale state slightly harmful.

---

## 2. Multi-Stream CUDAGraph Decode & BF16 Symmetry Law

| Arm | Decode (tok/s, Prose / Py) | Speedup | Prose Ratio | Py Ratio | Peak VRAM (MiB) | SHA-256 |
|---|---:|---:|---:|---:|---:|:---:|
| $B=1$ Eager Base | 20.06 / 19.93 | 1.00× | 12.82× | 9.75× | 2,591 | Exact |
| $B=1$ CG Base | 25.89 / 25.93 | 1.29× | **15.07×** | **20.21×** | 3,349 | Exact |
| $B=4$ CG Base | 96.09 / 95.22 | 4.79× | 13.36× | 16.32× | 3,651 | Exact |
| $B=8$ CG Base | **179.90 / 178.41** | **8.97×** | 12.49× | 13.74× | 4,054 | Exact |
| $B=8$ PrefillEnc / CGDec | 169.12 / 169.82 | 8.48× | 12.50× | 13.89× | 4,095 | **FAIL** |

---

## 3. Regime II: Sub-2 MiB Queryable State Archives & 64k Hot-Merge

| Scale | Archive Profile | Disk (MiB) | vs. Full KV | QA | NIAH | Total | TTFT (ms / Speedup) |
|---|---|---:|---:|---:|---:|---:|---:|
| 16k–32k ($n=9$) | `128t K3/V2 aSVD2 lzma` | **1.07** | **864.4×** | 4/6 | 3/3 | 7/9 (77.8%) | 196.8 ms (45.9×) |
| 16k–32k ($n=9$) | `160t K4/V3 aSVD4 lzma` | 1.64 | 562.8× | 5/6 | 3/3 | 8/9 (88.9%) | 202.1 ms (44.9×) |
| 16k–32k ($n=9$) | `192t gint4 SVD4 zeroC` | 2.23 | 413.6× | **6/6** | **3/3** | **9/9 (100%)** | **148.8 ms (56.7×)** |
| 64k ($n=4$) | `192t gint4 SVD4 zeroC` | **2.23** | **967.1×** | 2/3 | 1/1 | 3/4 (75.0%) | **150.2 ms (133.3×)** |
| 64k ($n=4$) | `192t gint4 SVD8 int8C` | 3.56 | 607.7× | **3/3** | **1/1** | **4/4 (100%)** | 152.3 ms (128.7×) |
| 128k ($n=4$) | `128t K3/V2 aSVD2 lzma` | **1.07** | **3,781.1×** | — | — | 0/4 (0.0%) | 181.0 ms (208.3×) |
| 128k ($n=4$) | `160t K4/V3 aSVD4 lzma` | 1.64 | 2,461.6× | — | — | 2/4 (50.0%) | 199.9 ms (189.5×) |
| 128k ($n=4$) | `192t K4/V4 aSVD6 lzma` | 2.71 | 1,489.9× | — | — | **3/4 (75.0%)** | 222.7 ms (167.4×) |

**64k Multi-Document Hot-Merge (4×16k = 63,498 tokens, 6.68 MiB total):** Merging 4 independent archives via variance-preserving $\sum S_i/\sqrt{N}$ + partial-RoPE shifted KV takes **244.5 ms (75.9× faster than 18,558.9 ms 64k prefill)** and achieves **6/6 (100%)** (4/4 single-doc + 2/2 cross-doc 2-hop), vs. 5/6 for mean averaging and 0/6 with no archive.

---

## 4. Structural-vs.-Factual MLP Pruning Frontier

| Keep $k$ | Body (MiB) | World Trivia | In-Ctx Logic | JSON (24k) | Python (32k) | XRef (24k) | Prose (32k) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.00 (Full 4B) | 1,842.2 | 5/12 | 7/12 | 21.71× | **17.49×** | **16.76×** | **14.13×** |
| 0.75 (Ridge) | 1,551.0 | 3/12 | 7/12 | **22.44×** | 15.82× | 15.23× | 11.98× |
| 0.50 (Ridge) | 1,260.0 | **0/12** | 6/12 | 20.90× | 13.52× | 12.11× | 8.97× |
| 0.25 (Ridge) | 968.9 | 0/12 | 4/12 | 18.86× | 9.85× | 8.46× | 5.95× |
| 0.15 (Ridge) | **852.4** | 0/12 | 0/12 | 14.56× | 7.33× | 6.41× | 4.61× |

All pruned arms remain bit-exact (SHA-256 verified) and outperform `lzma -9` on all four domains even at $k=0.15$ (852.4 MiB body), whereas query-ready archive QA drops to 1/3 at $k=0.50$.
