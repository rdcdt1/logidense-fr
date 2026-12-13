# Local Inference Optimization Benchmark Report: Qwen 3.5 4B on RTX 4070 Laptop (8 GB)

**Hardware & Runtime Audited:**
- **GPU:** NVIDIA RTX 4070 Laptop (`SM 8.9`, `36 SMs`, `8,188 MiB` VRAM, `~256 GB/s` theoretical / `~224 GB/s` measured Marlin peak, `~6.83 GiB` free after Windows WDDM DWM)
- **Host / WSL:** Windows 11 + WSL2 Debian (`Python 3.13.5`, `torch 2.14.0+cu130`, `triton 3.8.0`, `vllm 0.34.0`, `transformers 5.22.2`, `flash-linear-attention 0.6.1`)
- **Fixed Benchmark Contract:** Sealed Lockbox V2 `math_l5` prompts (`item_messages_v2`), `enable_thinking=False`, greedy decoding (`temperature=0.0`, `do_sample=False`), `max_new_tokens=256` (plus `128`-token eager-vs-CUDAGraph parity check).

---

## 1. Root Causes Confirmed Empirically
1. **Tied BF16 `lm_head` (`248,320 × 2,560 = 1.27 GB`):** Dominated single-token decode latency (`5.48–6.36 ms`/tok alone) and wasted `1.27 GB` VRAM when coupled with `embed_tokens`.
2. **Eager Python Dispatch (`_disable_cudagraph = True`):** Forced `~60–70 ms`/tok CPU dispatch tax across all 32 hybrid layers (`24` Gated-DeltaNet + `8` Full Attention), capping eager `B=1` at `9.5–11.2 tok/s`.
3. **Reference PyTorch `causal_conv1d_update`:** `74.5–85.2 µs`/layer on 24 GDN layers (`~2 ms`/tok) before our fused Triton `K=4` kernel (`31.1–42.3 µs`, `1.76×–2.74×` faster, `0.0` state error).
4. **Silent Windows Shared-GPU (WDDM) Spill Cliff (`>7.8 GB`):**
   - Full-matrix GPU quantization of `[248320, 2560]` spiked to `~10–13 GB`, collapsing `W8 lm_head` to `170.44 ms` (`60×` slowdown). Fixed via `31,040`-row chunked quantization → **`2.86 ms` (`224 GB/s`, `42.75 dB` SNR, 100% argmax match)**.
   - Loading `vLLM` W4A16 target (`3.03 GiB`) + BF16 `DFlash` (`1.35 GiB`) + `1.13 GiB` KV cache + `0.48 GiB` CUDA graphs crossed `7,929 MiB / 8,188 MiB`, dropping GPU power to `29.7 W` (PCIe thrash). Fixed with `kv_cache_dtype="fp8"`, `kv_cache_memory_bytes=600 MiB`, and compact `cudagraph_capture_sizes=[1,2,4,8,16,32]`.

---

## 2. Empirical Results: Baseline → Stage 1 → Stage 2

| Engine / Stage | Batch | Decode / E2E Out (`tok/s`) | Speedup vs `9.52` | Prefill / Total (`tok/s`) | Peak VRAM | Greedy Parity | Research Hooks (`Coda-PP` / `Plastic`)? |
|---|---|---:|---:|---:|---:|---|---|
| **Old Baseline** (`qwen35_pingpong` Eager, BF16 tied `lm_head`) | `B=1` | `9.52` | `1.00×` | — | `3.21 GB` | Reference | Yes |
| **Old Baseline** (Eager, `W8 lm_head` + Triton `conv1d`, no CG) | `B=1` | `11.22` | `1.18×` | — | `2.59 GB` | `128/128` | Yes |
| **Stage 1 (`fast_qwen35_engine.py`, `W8 lm_head`, CPU embed, Triton `conv1d`, 32L Hybrid `CUDAGraph`)** | **`B=1`** | **`62.06`** | **`6.52×`** | `980.6` | **`2.72 GB`** | **`128/128 (100.0%)`** | **Yes** |
| Stage 1 (`W8 lm_head`, Hybrid `CUDAGraph`) | `B=4` | `164.79` | `17.31×` | `2,815.4` | `3.39 GB` | Identical | **Yes** |
| Stage 1 (`W8 lm_head`, Hybrid `CUDAGraph`) | `B=8` | `243.78` | `25.61×` | `1,668.6` | `4.18 GB` | Identical | **Yes** |
| Stage 1 (`W8 lm_head`, Hybrid `CUDAGraph`) | **`B=12`** | **`266.50`** | **`27.99×`** | `2,466.5` | **`4.97 GB`** | Identical | **Yes** |
| Stage 1 (`W4 lm_head`, Hybrid `CUDAGraph`) | `B=1` | `66.18` | `6.95×` | `865.2` | `2.42 GB` | `128/128` vs W4 eager (minor prose drift vs BF16) | **Yes** |
| Stage 1 (`W4 lm_head`, Hybrid `CUDAGraph`) | `B=12` | `274.48` | `28.83×` | `3,025.7` | `4.67 GB` | Same as above | **Yes** |
| **Stage 2 (`vLLM 0.34.0`, `Qwen3.5-4B-AWQ-text-flat`, FP8 KV, `4096` ctx)** | `B=1` | `64.27` | `6.75×` | `92.1` E2E | `5.63 GB` | Word-for-word match w/ Stage 1 `W8` | Base / Teacher only |
| Stage 2 (`vLLM 0.34.0` AWQ + FP8 KV) | `B=4` | `219.62` | `23.07×` | `451.5` E2E | `5.78 GB` | — | Base / Teacher only |
| Stage 2 (`vLLM 0.34.0` AWQ + FP8 KV) | `B=8` | `389.40` | `40.90×` | `736.8` E2E | `5.93 GB` | — | Base / Teacher only |
| **Stage 2 (`vLLM 0.34.0` AWQ + FP8 KV)** | **`B=12`** | **`512.89`** *(514.94 peak)* | **`53.87×`** | **`922.4` E2E** | **`6.10 GB`** | — | **Best for full Lockbox evals** |
| Stage 2 (`vLLM 0.34.0` AWQ + FP8 KV) | `B=16` | `392.48` | `41.23×` | `662.5` E2E | `6.18 GB` | *(KV cache 98.2%, 2 reqs queued)* | Base / Teacher only |
| **Stage 2 (`vLLM 0.34.0` AWQ + `z-lab/Qwen3.5-4B-DFlash`, `k=7`, `1024` ctx)** | **`B=1`** | **`75.15`** | **`7.89×`** | `107.7` E2E | `7.74 GB` | `253/256 (98.8%)` | Base / Teacher only |

---

## 3. Key Takeaways & Recommended Local Operating Modes

1. **For Full Benchmark Runs (`n=50..360` Lockbox / MMLU-Pro / GSM8K on Base or Merged Weights):**
   - Use **`vLLM 0.34.0` + `Qwen3.5-4B-AWQ-text-flat` + `kv_cache_dtype="fp8"` at `B=12` (`512.9–514.9 tok/s`, `6.10 GB` VRAM)**.
   - **Impact:** A full `n=50` `math_l5` (`1536t`) run that previously took `~56 min` now finishes in **`~2.5 min`** (`~22×–54×` faster), eliminating the need for small `n=10..20` subsets!
   - Required WSL env vars: `VLLM_USE_FLASHINFER_SAMPLER=0` and `CPATH=/home/rdcdt/vllm-venv/lib/python3.13/site-packages/nvidia/cu13/include` (for `curand.h` during FlashInfer JIT).
2. **For Custom Research Loops (`Coda-Driven Ping-Pong` `T=3`, `LivingPlasticOverlay`, `Consensus Self-Gate`):**
   - Use **Stage 1 [`fast_qwen35_engine.py`](../../fast_qwen35_engine.py) (`lm_head_mode="w8"`, `cpu_embed_tokens=True`, Hybrid `CUDAGraph`)**:
   - Gives **`62.06 tok/s` (`B=1`, `2.72 GB` VRAM)** — virtually tied with `vLLM 0.34.0` (`64.27 tok/s`) at **half the VRAM** and `128/128 (100.0%)` bit-exact greedy parity — and **`266.50 tok/s` at `B=12` (`4.97 GB` VRAM)** with full access to PyTorch forward hooks and custom loop passes!
3. **Why `DFlash` Only Added `+17%` (`64.3 → 75.2 tok/s`) on This 8 GB Card:**
   - Two verified constraints on `vLLM 0.34.0` + 8 GB Windows WDDM:
     1. `vLLM 0.34.0` explicitly disables CUDA graphs on the `DFlash` draft model under FlashInfer (`DFlash draft attention (FlashInferBackend) does not support full CUDA graphs; running the draft eagerly`), adding Python dispatch overhead on every draft step.
     2. Combining the `3.03 GiB` AWQ target (with BF16 tied `lm_head` + BF16 GDN) and `1.35 GiB` BF16 `DFlash` drafter puts total GPU footprint at **`7.74 / 8.19 GB`** even at `1024` context (`k=15` exceeded the `600 MiB` zero-spill KV cap because it required `0.93 GiB` minimum KV/GDN cache).
   - Reaching `200+ tok/s` at `B=1` with `DFlash` on 8 GB VRAM would require **both** an untied `W8 lm_head` + W4 GDN target (`~2.3 GB`, like our Stage 1 checkpoint) **and** a quantized `DFlash` drafter (`~0.5 GB`) under `SGLang` or a CUDA-graphed `DFlash` draft runner. For our primary goal (fast full benchmarks), **`B=12` batched serving (`513 tok/s` in `vLLM`, `267 tok/s` in Stage 1)** already outperforms `B=1` speculation by **`3.5×–6.8×`**.

---

## 4. Artifacts & Reproducible Scripts
- Stage 1 Custom Fast Engine: `fast_qwen35_engine.py`
- Stage 1 Benchmark Script & JSON: `scripts/bench_stage1_qwen35_speed.py`, `results/speed_opt/stage1_qwen35_marlin_cg_bench.json`
- Stage 2 `vLLM 0.34.0` + `DFlash` Benchmark Script & JSON: `scripts/bench_stage2_vllm_dflash.py`, `results/speed_opt/stage2_vllm_dflash_bench.json`
