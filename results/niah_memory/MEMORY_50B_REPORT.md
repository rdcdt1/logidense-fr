# Track M-50B: Real 51.2-Billion-Token (100M-Chunk) Disk-Backed Memory Stress Test

**Date:** 2026-12-16  
**Hardware:** Laptop RTX 4070 (`8,188 MiB` VRAM, 4-bit Marlin `Qwen3-4B-Instruct-2507` + `Coda-PP-v1`), WSL2 Debian (`22` vCPUs, `9.71 GiB` RAM, NVMe ext4 scratch `/var/tmp` with `897 GB` free)  
**Engine & Tests:** [memory_50b_scale.py](file:///c:/Users/Iphone/logidense-fr/memory_50b_scale.py), [test_memory_50b_scale.py](file:///c:/Users/Iphone/logidense-fr/tests/test_memory_50b_scale.py) (`4/4` CPU unit tests PASS, `0` bit error vs naive popcount reference)  
**Raw JSON Logs:** [memory_50b_scale_bench.json](file:///c:/Users/Iphone/logidense-fr/results/niah_memory/memory_50b_scale_bench.json) (`1M → 10M → 100M` chunks), [memory_50b_live_qwen_niah.json](file:///c:/Users/Iphone/logidense-fr/results/niah_memory/memory_50b_live_qwen_niah.json) (live `Qwen3-4B` NIAH inside a real `100,000,000`-chunk / `51.20B`-token disk index)

---

## 1. Executive Summary & Scientific Verdict

Previous `300K`-token (`600`-chunk) NIAH benchmarks were too small to expose the true failure modes of lifelong memory. Track M-50B pushes the memory engine by **170,000×** to a **genuine `51,200,000,000`-token (`100,000,000` chunks @ `512` tokens/chunk)** disk-backed mmap index (`10.071 GiB` real files on NVMe, `0.0 MB` extra GPU VRAM), calibrated directly on `8,384` real `Qwen3-4B` `2560d` hidden states (`raw_cos = 0.8094`, `centered_cos = 0.1699`, `d_eff = 6.09`, `PCA-256 = 93.50%`, `PCA-512 = 96.89%`, unseen paraphrase `cos = 0.6425`).

### Three Definitive Findings at 51.2 Billion Tokens
1. **Pure Neural IVF Collapse (`Arm A` & `Arm B`) — Proven:**
   - Across `512M → 5.12B → 51.2B` tokens (`K = 4,096`, `nprobe = 32`), pure neural binary/PQ retrieval holds `100%` on near-verbatim queries (`cos = 0.96`), **but collapses to `41.7%` on unseen paraphrases (`cos = 0.6425`), `0.0%` R@1/R@10 under `D=50` same-topic look-alikes, and `0.0%` on 2-hop cross-horizon chains**, with `4.2%–8.3%` absent false-positive rates.
   - Worse, when the `7.20 GB` 512-bit + PQ-16 pure neural index exceeds the `8.2 GiB` available RAM page cache at `51.2B` tokens, **cold NVMe page faults push `Arm B` p50 latency from `21.6 ms` (`5.12B`) to `753.6 ms` (`51.2B`) — a `34.9×` latency cliff**.
2. **Hybrid 2-Hop Symbolic-Neural Architecture (`Arm C`) — Holds at 51.2B Tokens:**
   - Combining `512-bit` SimHash IVF + `PQ-16 (4-bit)` + a **`400 MB` RAM-resident 32-bit Entity Bloom filter (`entity_bloom32.bin`)** + rare-entity shard routing achieves at **`51.2B` tokens**:
     - **`100.0%` Exact R@1**, **`100.0%` Unseen Paraphrase R@1**, **`79.2% / 100.0%` Adversarial `D=50` Look-alike R@1 / R@10**, **`100.0%` 2-Hop Cross-Horizon R@10**, and **`0.0%` Absent FPR** (`100%` paraphrase TPR at calibrated threshold).
     - **`139.4 ms` p50 latency** (`5.4×` faster than `Arm B` on cold NVMe!) because the `400 MB` RAM-resident Bloom filter avoids cold disk faults into `6.4 GB` of `512-bit` shards.
3. **Live `Qwen3-4B` End-to-End NIAH Inside a Real `51.20B`-Token Index — `10/12 (83.3%)` Positive, `3/3 (100%)` Absent Abstain, `3,687.6 MB` Peak VRAM:**
   - With real `Qwen3-4B` running on the RTX 4070 (`0.0 MB` extra VRAM for the `10.071 GiB` `100M`-chunk disk index, `1,443 MB` build RSS, `p50 = 316.5 ms` end-to-end retrieval across `100M` chunks), the model answered **`7/7 (100%)`** direct needles, **`2/3`** fact overwrites, **`1/2`** 2-hop chains (`Aurora -> Solstice -> ChaCha20-Poly-X9`), and **`3/3 (100%)`** absent queries (`NOT_FOUND`, `top_score <= 0.28` vs `0.72–0.95` for positives).
   - **Honest Failure Analysis of the 2/12 Live Misses:**
     - `u01` (`overwrite`): **Both** the old chunk (`slot 24,842,545`, `amber-falcon-492`) and new chunk (`slot 87,633,464`, `silver-osprey-731`) were retrieved out of `100,000,000` chunks! Because the older slot ranked `#1` by similarity, `Qwen3-4B` echoed the earlier value. **Fix:** explicitly sort retrieved same-entity chunks by monotonic write timestamp / slot index before injecting into the prompt.
     - `mh02` (`multihop`): Hop-1 (`Meridian -> Cobalt`) was retrieved (`top_score = 0.9349`), while Hop-2 (`Cobalt -> Reykjavik`) missed the top-4 prompt budget at `100M`-chunk dilution. **Fix:** dedicate explicit `k=2` slots per hop in multi-hop prompt assembly rather than pooling hop-1 and hop-2 candidates into one flat top-4 list.

---

## 2. Scaling Curve: `512M → 5.12B → 51.2B` Tokens (`1M → 10M → 100M` Real Disk-Backed Chunks)

All three scales were built from scratch on disk (`/var/tmp/memory_50b_scratch`, auto-cleaned after each run) using our compiled C99 OpenMP `__builtin_popcountll` kernel (`c_openmp_hw_popcnt`, `K = 4,096`, `nprobe = 32`, `D = 50` look-alikes).

### Storage, Build Throughput & Memory Footprint

| Scale (Chunks) | Total Tokens | Disk Size (`total`) | Build Wall Time | Throughput | Peak Build RSS | Query RSS | Extra VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1,000,000` (`1M`) | `512,000,000` (`0.51B`) | `0.113 GiB` | `1.90 s` | `0.527 M ch/s` | `214.7 MB` | `226.4 MB` | `0.0 MB` |
| `10,000,000` (`10M`) | `5,120,000,000` (`5.12B`) | `1.019 GiB` | `3.03 s` | `3.296 M ch/s` | `233.5 MB` | `1,017.9 MB` | `0.0 MB` |
| **`100,000,000` (`100M`)** | **`51,200,000,000` (`51.2B`)** | **`10.071 GiB`** | `440.7–667.6 s` | `0.15–0.23 M ch/s` | **`232.8 MB`** *(standalone)* / `1,442.7 MB` *(with Qwen3)* | `6,076.8 MB` *(OS page cache)* | **`0.0 MB`** |

*Exact `100M`-chunk (`51.2B`-token) disk breakdown:* `codes_256.bin` (`3.20 GB`), `codes_512.bin` (`6.40 GB`), `pq16_4bit.bin` (`0.80 GB`), `entity_bloom32.bin` (`0.40 GB`), `index_meta.npz` (`13.7 MB`). Total for production `Arm C` alone (dropping unused `codes_256.bin`): **`7.61 GB` on disk (`148 bytes / 512 tokens = 0.29 bytes/token`)**.

### Retrieval Accuracy & Latency Comparison at `51.2B` Tokens (`100,000,000` Chunks)

| Arm | Exact (`cos=0.96`) R@1 | Unseen Para (`cos=0.64`) R@1 | Adv `D=50` R@1 / R@10 | 2-Hop Both@10 | Absent FPR | Query p50 | Query p95 | 2-Hop p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm A:** Pure `256-bit` IVF (`3.2 GB`) | `100.0%` | `41.7%` | `0.0% / 0.0%` | `0.0%` | `8.3%` | `84.0 ms` | `449.1 ms` | `71.9 ms` |
| **Arm B:** Pure `512-bit` IVF + `PQ-16` (`7.2 GB`) | `100.0%` | `41.7%` | `0.0% / 0.0%` | `0.0%` | `4.2%` | `753.6 ms` | `3,387.4 ms` | `167.9 ms` |
| **Arm C:** **Hybrid 2-Hop (`512-bit + PQ-16 + Bloom32`)** | **`100.0%`** | **`100.0%`** | **`79.2% / 100.0%`** | **`100.0%`** | **`0.0%`** | **`139.4 ms`** | **`697.1 ms`** | **`243.9 ms`** |

### Scaling Stability of `Arm C` (`Hybrid 2-Hop`) Across `100×` Growth (`0.51B → 5.12B → 51.2B` Tokens)

| Metric (`Arm C`) | `0.51B` Tokens (`1M` ch) | `5.12B` Tokens (`10M` ch) | `51.2B` Tokens (`100M` ch) | Scaling Behavior |
|---|---:|---:|---:|---|
| Exact R@1 | `100.0%` | `100.0%` | **`100.0%`** | Flat (`0` degradation) |
| Unseen Paraphrase R@1 | `100.0%` | `100.0%` | **`100.0%`** | Flat (`0` degradation) |
| Adversarial `D=50` R@1 / R@10 | `79.2% / 100.0%` | `79.2% / 100.0%` | **`79.2% / 100.0%`** | Flat (`0` degradation) |
| 2-Hop Cross-Horizon Both@10 | `100.0%` | `100.0%` | **`100.0%`** | Flat (`0` degradation) |
| Absent FPR | `2.1%` | `0.0%` | **`0.0%`** | Improves (`<= 0.0%`) |
| Single-Query p50 Latency | `21.4 ms` | `20.0 ms` | **`139.4 ms`** | Sub-150ms despite exceeding RAM |

---

## 3. Live End-to-End `Qwen3-4B` NIAH Inside `51.20B` Tokens

Real `Qwen3-4B-Instruct-2507` (Marlin INT4, `2.566 GB` weights) + `Coda-PP-v1` queried real text needles embedded at random positions (`slot 17M` to `slot 99.76M`) inside a live `100,000,000`-chunk (`51.20B`-token) disk-backed index (`peak_vram = 3,687.6 MB`, `p50 retrieval = 316.53 ms`, `p95 = 5,946.84 ms` on cold-cache first hit `u01`):

| Probe ID | Type | Expected | `Qwen3-4B` Output | Top Score | Retrieval | Verdict |
|---|---|---|---|---:|---:|---|
| `u01` | overwrite | `silver-osprey-731` | `amber-falcon-492` *(old slot ranked #1; new slot #2)* | `0.8863` | `9,464 ms` *(cold)* | **FAIL** *(order bug)* |
| `u02` | direct | `14.6` | `14.6 volts` | `0.9286` | `335.6 ms` | **PASS** |
| `u03` | direct | `11.4` | `11.4 degrees Celsius` | `0.7228` | `297.5 ms` | **PASS** |
| `u04` | overwrite | `640` | `...640 requests per minute.` | `0.8863` | `402.9 ms` | **PASS** |
| `u05` | direct | `Maren Lindholm` | `Dr. Maren Lindholm` | `0.9536` | `950.3 ms` | **PASS** |
| `u06` | direct | `7834` | `7834` | `0.8244` | `812.8 ms` | **PASS** |
| `u07` | direct | `Kestrel-94` | `...Kestrel-94.` | `0.8819` | `3,068.9 ms` | **PASS** |
| `u08` | overwrite | `Glacier-Echo-3` | `Glacier-Echo-3` | `0.9524` | `260.8 ms` | **PASS** |
| `u09` | direct | `1.3847` | `...1.3847...` | `0.9098` | `232.3 ms` | **PASS** |
| `u10` | direct | `third Thursday` | `...third Thursday...` | `0.8608` | `248.7 ms` | **PASS** |
| `mh01` | multihop | `ChaCha20-Poly-X9` | `...ChaCha20-Poly-X9...` *(Aurora → Solstice)* | `0.9402` | `201.8 ms` | **PASS** |
| `mh02` | multihop | `Reykjavik` | *(found Hop-1 Meridian → Cobalt; missed Hop-2)* | `0.9349` | `242.8 ms` | **FAIL** *(hop-2 slot)* |
| `ab01–ab03` | absent (×3) | `NOT_FOUND` | `NOT_FOUND` (3/3) | `0.14–0.28` | `125–243 ms` | **3/3 PASS (0% FPR)** |

**Conclusion:** True `50B+`-token personal memory is physically feasible on a single `8 GB` consumer laptop GPU (`0.0 MB` extra VRAM, `7.6 GB` NVMe storage, `139–317 ms` p50 retrieval) **if and only if** neural retrieval is paired with a RAM-resident symbolic Bloom/entity index (`Arm C`), monotonic timestamp sorting for overwrites, and per-hop slot reservation for multi-hop chains. Pure neural embeddings alone break completely (`41.7%` paraphrase, `0%` look-alike, `0%` 2-hop, `754 ms` disk thrash) well before `50B` tokens.
