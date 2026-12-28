# Bounded-VRAM Neural Compression and Queryable State Archives on Edge GPUs

**Wandrille du Chalard de Taveau**  
*Independent Researcher — LogiDense Research, France*  
`wanduchalard@gmail.com` | [github.com/rdcdt1/logidense-fr](https://github.com/rdcdt1/logidense-fr)

---

## Abstract

We present an end-to-end systems audit of two strictly separated neural compression regimes on a single **8 GiB laptop GPU** (NVIDIA RTX 4070, 8,188 MiB VRAM) using a frozen W4A16 hybrid linear-attention backbone (`Qwen3.5-4B`: 24 Gated-DeltaNet + 8 full-attention layers, 2.40 GiB W4-body/W8-head):

- **Regime I (Bit-Exact Lossless Arithmetic Coding):** Combining $O(1)$ learned-salience KV consolidation (22.0 MiB KV) with a zero-VRAM `Neural-PPM+LZ77` mixer and online sparse logit-bias SGD achieves **21.88× (0.366 bpb)** on JSON, **17.75× (0.451 bpb)** on Python, **16.93× (0.472 bpb, 96.6% of 768 MiB Full-KV)** on long-range cross-references, and **14.11×** on unseen prose — plus **13.95×–19.03×** on strictly post-cutoff **December 2026** files (0% contamination). On official 1 MB `enwik8`, 4k reset + `Neural-PPM` reaches **0.6521 bpb (12.27×, 3.57× < `lzma -9`)** while $O(1)$+NPPM (22.7 MiB KV) reaches **0.7299 bpb (10.96×)** (**Regime Boundary Law**). Over a **10 MB (3.94M-token)** stream, $O(1)$+NPPM executes **7,692 consecutive folds** at **0.6621 bpb (12.08×, 2.49× < `lzma -9`)** with strictly flat **22.0–23.2 MiB KV (5,440× < Full-KV)** and **0.0 MiB VRAM drift (2,832.1 MiB)**. On non-text binaries (PCM audio, grayscale rasters, FP32 telemetry), pre-filtered `lzma -9` beats byte-level LLM coding by **1.35×–1.41×** (honest boundary), while a raw-fallback guard caps CSPRNG overhead at **+1 B (+0.0061%)**.
- **Throughput & Determinism:** Register-tiled Triton Gated-DeltaNet kernels, deterministic GQA math SDPA, and **Symmetric Speculative Arithmetic Coding (SSAC)** lift bit-exact `SHA-256`-verified decoding up to **861.2 tok/s (882.1 steady, 43.1×)** on full 4B and **903.6 tok/s (926.0 steady, 45.2×)** on 50%-MLP pruned 4B (`B=64, K=1`; **47/47 arms `SHA-256=EXACT`**), with batched prefill encoding hitting **4,021.5 tok/s**. Exact self-contained model+data break-even against `lzma -9` is **4.36–12.67 GB** using `byte_shuf4+lzma-9`-packed 50%-pruned weights (781.2 MB).
- **Regime II (Lossy Query-Ready State Archives):** Adaptive SVD-INT8 GDN + channel-centered `gint4` KV + split-stream `lzma-9` (`.q35x` v2) compress 16k–128k documents to **1.58–3.56 MiB** (**413.6×–2,461.6× < Full-KV**, up to **189.5× TTFT speedup**; 9/9 at 16k–32k, 4/4 at 64k, 3/4 at 128k), hot-merge four 16k archives (63.5k tokens) in **244.5 ms (6/6, 75.9× speedup)**, and enable **zero-decompression NoPE-Key semantic search** (**3.99 ms/doc**, **11.1× higher MRR** than raw-text BM25 on 24 paraphrase queries).
- **Structural-vs.-Factual MLP Pruning:** Halving MLPs (`keep=0.50`, 1,260 MiB body) wipes world trivia (**5/12 → 0/12**) while retaining **96.3% of JSON compression (20.90×)** and reaching **903.6 tok/s** decode; at `keep=0.75`, pruned 4B is simultaneously smaller, faster, and higher-ratio on `B=16` JSON (**10.40× vs. 9.15×**, `274.9` vs `269.0 tok/s`, `-290 MiB` VRAM).

---

## 1. Regime I: Bit-Exact Lossless Compression Summary

| Corpus / Domain | Raw (B) | `lzma -9` | 4k Reset (128 MiB) | $O(1)$ Base (22 MiB) | $O(1)$+NPPM (22 MiB) |
|---|---:|---:|---:|---:|---:|
| Structured JSON (24k) | 58,135 | 9.26× (0.864) | 11.03× (0.726) | 18.90× (0.423) | **21.88× (0.366)** |
| Python Codebase (32k) | 110,550 | 4.62× (1.733) | 16.51× (0.484) | 15.32× (0.522) | **17.75× (0.451)** |
| Long-Range XRef (24k) | 67,338 | 4.38× (1.828) | 13.86× (0.577) | 15.43× (0.519) | **16.93× (0.472)** |
| Unseen Prose (32k) | 95,388 | 3.66× (2.188) | 13.40× (0.597) | 13.95× (0.573) | **14.11× (0.567)** |
| Dec-2026 Code (64k, 0% contam.) | 187,012 | 3.39× (2.360) | 13.77× (0.581) | — | **13.95× (0.574)** |
| Dec-2026 Math Traces (32k) | 92,418 | 5.65× (1.416) | — | — | **19.03× (0.420)** |
| Official `enwik8` 1 MB | 1,000,000 | 3.44× (2.326) | **12.27× (0.652)** | 10.47× (0.764) | 10.96× (0.730) |
| 10 MB Mega-Stream (3.94M tok) | 10,000,000 | 4.85× (1.649) | **13.44× (0.595)** | — | 12.08× (0.662) |
| SHA-256 Random Guard (8 kB) | 8,192 | 0.99× (8.059) | 1.00× (8.001) | 1.00× (8.001) | **1.00× (8.001)** |

- **Micro-Packet Batching (`B=64 × 256 B` JSON):** `4,300 B` (**3.81×**) in one GPU pass (`64/64` SHA-256 exact) — **4.14× smaller** than per-packet `lzma -9` (`17,808 B`, 0.92× expansion).
- **Classical ↔ Neural Hybrids:** `csv_columnar_transpose → Neural` beats pure neural by **-6.3%** (`341 B` vs `364 B`); `Neural → gzip/lzma` adds pure header overhead (`+23 B`/`+61 B`).

---

## 2. Bit-Exact Decode Throughput Scaling (RTX 4070 8 GiB)

| Engine / Arm | Domain | Decode (tok/s) | Steady | Speedup | Ratio | VRAM (MiB) | SHA-256 |
|---|---|---:|---:|---:|---:|---:|:---:|
| `B=1` Eager Base | Prose | 20.06 | 20.06 | 1.0× | 12.82× | 2,591 | Exact |
| `B=8` CUDAGraph Base | Prose | 179.90 | 181.2 | 9.0× | 12.49× | 4,054 | Exact |
| `B=8` PrefillEnc / CGDec | Prose | 169.12 | — | 8.4× | 12.50× | 4,095 | **FAIL** |
| `B=8, K=1` Triton GDN | JSON | 232.88 | 234.0 | 11.6× | 9.90× | 3,506 | Exact |
| `B=8, K=4` SSAC (+31%) | JSON | 305.88 | 308.1 | 15.2× | 9.89× | 3,549 | Exact |
| `B=32, K=1` Triton GDN | JSON | 697.84 | 709.0 | 34.8× | 7.57× | 4,706 | Exact |
| `B=64, K=1` Triton (Full 4B) | Prose | 861.17 | 882.1 | 43.1× | 8.58× | 6,310 | Exact |
| `B=64, K=1` Triton (`keep=0.50`) | Prose | 903.63 | 926.0 | 45.2× | 6.19× | 5,730 | Exact |
| **`B=64, K=1` Triton (Self-Healed `keep=0.35`)** | **Real** | **1,012.5** | — | **50.6×** | 6.72× | **5,402** | **Exact** |

- **100 MB (41.46M-token) Zero-Drift Batched Scaling (`B=8`, `C=2048`):** Full 4B hits **0.7648 bpb (10.46×, 1.53× < continuous `lzma -9`)** at `2,434 tok/s`, flat `3,907 MiB` VRAM (`0.0 MiB` drift); `keep=0.50` hits **0.9553 bpb (8.37×)** at `2,927 tok/s`, flat `3,327 MiB` VRAM (`3/3` live AC `SHA-256=True`).
- **Zero-Overhead Teacher-KL Self-Healing (`keep=0.50 & 0.35`, merged into Marlin INT4):** `keep=0.50` (`781.2 MB` packed) jumps `8.06× → 9.32×` on 10 MB, reaches **sub-1.0 bpb on `enwik8 1 MB` (`0.9811 bpb`, `8.15×`, `2.34 GiB` VRAM)**, and holds **10.48× (`0.7634 bpb`) across 50 MB of 100% real corpora** at `2,854 tok/s` (`0.0 MiB` drift); `keep=0.35` (`670.9 MB` packed) jumps `6.86× → 8.50×`, hits `9.72× @ 3,005.8 tok/s` on 10 MB real corpora, sets a **4.166 GB** self-contained `enwik8` break-even, and breaks **1,012.5 tok/s (`50.6×`)** bit-exact decode.

---

## 3. Regime II: Queryable `.q35x` Archives, 64k Hot-Merge & Compressed Search

- **16k–32k (`n=9`):** `2.23 MiB` hits **9/9 (100%)** (`413.6× < Full-KV`, `148.8 ms` = `56.7×` TTFT); `1.58 MiB` (`.q35x` v2 split-stream) hits **8/9**.
- **64k (`n=4`):** `3.56 MiB` hits **4/4 (100%)** (`607.7× < Full-KV`, `152.3 ms` = `128.7×` TTFT).
- **128k (`n=4`, 4,042 MiB Full-KV):** `2.71 MiB` hits **3/4 (75%)** (`1,489.9× < Full-KV`, `167.4×` TTFT); `1.64 MiB` hits **2/4** (`2,461.6× < Full-KV`, `189.5×` TTFT).
- **64k Multi-Doc Hot-Merge (4×16k):** **244.5 ms** (`75.9×` faster than `18,558.9 ms` 64k prefill) → **6/6 (100%)** including 2/2 cross-doc 2-hop via $\sum S_i/\sqrt{N}$.
- **Zero-Decompression Semantic Search (24 docs, 98k tok):** NoPE-Key MaxSim (`3.99 ms/doc`) hits **MRR = 0.344** on 24 paraphrase queries (**11.1× higher than raw-text BM25's 0.031**, +49% over TF-IDF's 0.231).
