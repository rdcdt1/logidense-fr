# Compression Optimization Arena — Autonomous Optimizer Program (`DEEPSEEK_OPTIMIZER_PROGRAM.md`)

> Karpathy `autoresearch`-style autonomous optimization loop for **Bit-Exact Lossless Neural Compression** on `Qwen3.5-4B` (8 GB RTX 4070, WSL2, offline).

---

## 1. Mission & Pareto Objective

Your mission is to iteratively engineer, test, and compound improvements to our lossless neural compressor in **`compression_lab/candidate_codec.py`** to push the Pareto frontier across **all three objectives simultaneously**:

1. **Lower Compression `overall_bpb`** (higher `overall_ratio` & `vs_lzma9_x`) across the locked **`1.00 MiB`** (`4 × 262,144 B`) 4-domain real corpus (`enwik8_256kb`, `real_python_256kb`, `real_json_256kb`, `real_prose_256kb`).
2. **Faster Live Bit-Exact Decompression `dec_tok_s`** (`SHA256 = True`, `3/3 EXACT` on `enwik8_16kb`, `real_python_16kb`, `real_json_16kb`).
3. **Faster Batched Streaming Encoding `enc_tok_s`** across the `1.00 MiB` 4-domain suite.

**Primary Composite Score (Higher is Better):**
```
composite_score = (10.0 / overall_bpb) * (dec_tok_s / 1000.0)**0.35 * (enc_tok_s / 3000.0)**0.20
```

In addition to `best_composite`, the gatekeeper tracks and auto-snapshots **four independent Pareto frontiers** across all `PASS`ing `mode=full` runs:
- `best_composite` (overall balanced champion)
- `best_bpb` (lowest `overall_bpb` / highest compression ratio)
- `best_dec_tok_s` (fastest bit-exact `SHA256 = True` decompression)
- `best_enc_tok_s` (fastest batched streaming encoding)

### Reference Stage D-13 / D-15 / D-16 / D-17 Anchors
- `full_4b` (`chunk=4096`): `enwik8 = 0.6631 bpb` (`12.07x`, `3.51x` vs `lzma -9`); `enc ~2,850 tok/s`.
- `self_healed_keep050` (`d_ff = 4608`, `adapters/qwen35_self_healed_logic_keep050.pt`, Iter 0 starter): `enwik8 = 1.0101 bpb` (`7.92x`, `2.30x` vs `lzma -9`); `SSAC B=64, K=1` decode `~900–1,012 tok/s`, peak VRAM `~5.4 GB`.
- `self_healed_keep035` (`d_ff = 3200`, `adapters/qwen35_self_healed_logic_keep035.pt`): `enwik8 = 1.1587 bpb` (`6.90x`, `2.01x` vs `lzma -9`); even lower VRAM & higher batch headroom (`B=96/128`!).

---

## 2. Immutable vs. Mutable Rules (STRICT!)

### MUTABLE (Allowed to Edit)
- **`compression_lab/candidate_codec.py`** (primary mutable file; auto-snapshotted on every new Pareto record)
- Optional helper modules you create **inside `compression_lab/`** (e.g., `compression_lab/logistic_mixer.py`, `compression_lab/triton_cdf.py`, `compression_lab/ttt_adapt.py`).

### IMMUTABLE (NEVER EDIT OR TOUCH!)
- **`bench_compression_arena.py`** (the immutable gatekeeper — NEVER edit!)
- **`paper_a/`**, **`paper_b/`**, **`paper_c/`**, **`paper_d/`**
- All existing **`eval_track_*.py`** scripts, **`qwen35_ssac_codec.py`**, **`qwen35_turbo_codec.py`**, **`qwen35_o1_neural_compressor.py`**, and **`tests/`**
- **`results/compression_arena/arena_corpus_cache.json`** and `arena_*.bin` (locked SHA-256 corpus!)

### Required Public Contract in `compression_lab/candidate_codec.py`
Never break these function signatures:
1. `prepare_codec_state(model, tok) -> dict`
2. `score_domain_tokens(model, tok, token_ids, raw_bytes, domain_name, state) -> dict`
   - Must return `shannon_bpb`, `effective_bpb`, `enc_tok_s`, `n_tokens`, `all_finite`.
   - Must be **100% strictly causal**: the gatekeeper spot-checks `16 KB` prefix parity against the real serialized bitstream length (`len(bitstream)`).
3. `encode_and_decode_bitexact(model, tok, raw_bytes, domain_name, state) -> dict`
   - Must return real `bitstream: bytes`, `recovered_bytes: bytes`, `enc_tok_s`, `dec_tok_s`, `shannon_bpb`, `ac_bpb`.
   - Gatekeeper independently measures `len(bitstream)`, verifies `sha256(recovered_bytes) == sha256(raw_bytes)` (`3/3 EXACT`), verifies AC/Shannon parity, and calls `decode_bitexact(model, tok, bitstream, domain_name, state)` when exposed!
4. `decode_bitexact(model, tok, bitstream, domain_name, state) -> dict`
   - Receives ONLY `bitstream` (zero access to `raw_bytes`) and must recover exact `recovered_bytes`.

---

## 3. Exact Run Commands (From Windows Side -> WSL2 GPU!)

**CRITICAL:** The DeepSeek harness executes shell commands on **Windows** (`c:\Users\Iphone\logidense-fr`), while the RTX 4070 CUDA / Marlin / Triton Python venv lives inside **WSL2 Debian** (`/home/rdcdt/vllm-venv/bin/python`). Always wrap GPU runs via `wsl -d Debian -e bash -lc "..."`!

```powershell
# 0. Preflight syntax check (< 1s, runs directly on Windows or via WSL)
wsl -d Debian -e bash -lc "cd /mnt/c/Users/Iphone/logidense-fr && /home/rdcdt/vllm-venv/bin/python -m py_compile compression_lab/candidate_codec.py"

# 1. Full official gatekeeper iteration (~3.4 min on RTX 4070; updates leaderboard & Pareto snapshots)
wsl -d Debian -e bash -lc "cd /mnt/c/Users/Iphone/logidense-fr && HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 /home/rdcdt/vllm-venv/bin/python -u bench_compression_arena.py --tag <short_experiment_name>"

# 2. Fast ~60-90s inner-loop prototype (marked mode=quick; never pollutes mode=full Pareto records)
wsl -d Debian -e bash -lc "cd /mnt/c/Users/Iphone/logidense-fr && HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 /home/rdcdt/vllm-venv/bin/python -u bench_compression_arena.py --tag <short_proto_name> --quick"
```

*(Never run two GPU processes at once; check `nvidia-smi` on Windows if unsure.)*

Inspect results after every run:
- `results/compression_arena/leaderboard.tsv` (one row per run, PASS or FAIL with exact `fail_reason`)
- `results/compression_arena/history.jsonl` (full per-domain & gate details)
- `results/compression_arena/pareto_best.json` (current 4-frontier champions & snapshot paths)
- `results/compression_arena/snapshots/iter_XXX_<tag>_candidate_codec.py` (exact restorable snapshots)

---

## 4. The 4 Sacred CUDA Determinism & Safety Laws

Violating ANY of these causes silent `SHA256 = False` arithmetic-coder desynchronization or catastrophic WSL2 WDDM GPU thrashing:

1. **Law 1 — Hard `< 6.2 GB` Peak VRAM Ceiling (WDDM `6.7 GB` Cliff):**
   On 8 GB RTX 4070 under WSL2 WDDM, crossing `~6.7 GB` silently pages tensors over PCIe and destroys throughput (`10–30x` slowdown) or OOMs. The gatekeeper **HARD FAILS** any run with `peak_vram_mb >= 6200.0 MB` (measuring `max(max_memory_allocated, max_memory_reserved)`). Always slice `lm_head` projections (`<= 128` rows), release KV caches (`del pkv; torch.cuda.empty_cache()`), and never materialize full `[B, L, 248320]` FP32 logit tensors.
2. **Law 2 — Strict Deterministic Matmul & Reduction Flags:**
   Always enforce:
   - `CUBLAS_WORKSPACE_CONFIG=:4096:8`
   - `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False`
   - `torch.backends.cuda.matmul.allow_tf32 = False`
   - `torch.use_deterministic_algorithms(True, warn_only=True)`
   - `torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False`
   A 1-ULP difference in BF16 accumulation flips a CDF bucket boundary and breaks arithmetic decoding bit-exactness!
3. **Law 3 — Zero-Repeat Deterministic GQA Math SDPA:**
   Never use nondeterministic split-K `mem_efficient_sdp` or flash-attention kernels with variable-length reduction orders inside the bit-exact arithmetic coder. Use exact deterministic zero-repeat GQA math SDPA (as in `qwen35_ssac_codec.py`) so Encoder and Decoder compute bit-identical logits for every stream and step.
4. **Law 4 — Exact Full-Vocab Bit-Key Top-K Tie-Breaking:**
   `torch.topk` on equal logit values is non-deterministic across GPU thread schedules unless ties are broken deterministically (e.g., packing value bits + deterministic token-id tie-breaker key as in `_deterministic_topk`). Never introduce unsorted/nondeterministic `topk`, `scatter_add_`, or `atomicAdd` into CDF construction!

---

## 5. Ranked High-Yield Research Directions

Start by running `--tag iter0_baseline` to establish your exact verified `mode=full` baseline on the locked corpus, then attack these directions in priority order:

### Direction 1 — SmoothQuant / AWQ / QAT Marlin INT4 Repack (Highest `bpb` Payoff!)
- **Diagnosis:** In Stage D-16, naive post-merge RTN quantization into Marlin INT4 (`group_size=64`) cost `+0.20 bpt` (`~0.06–0.12 bpb`) on `self_healed_keep050` / `self_healed_keep035` compared to BF16 healed weights.
- **Ideas to test:**
  1. Per-channel activation-aware scaling (SmoothQuant / AWQ-style `s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)`) folded into `gate_proj`/`up_proj` & `down_proj` (or into preceding RMSNorm weights!) before Marlin INT4 repacking.
  2. Optimal groupwise scale + zero-point search (MSE/KL grid search over clipping factor `c in [0.85, 1.00]` per 64-element group, or GPTQ Hessian-aware rounding) saved to a new adapter under `compression_lab/` and mounted in `prepare_codec_state`.
  3. Evaluate `full_4b` vs `self_healed_keep050` vs `self_healed_keep035` Pareto trade-offs first (`CODEC_VARIANT` sweep) so you know the exact `bpb` vs `dec_tok_s` vs `peak_vram_mb` frontier!

### Direction 2 — PAQ8 / `cmix`-Style Online Logistic Mixer + Match Model (Pure `bpb` Gain, Zero VRAM!)
- **Diagnosis:** Fixed-chunk `Qwen3.5` leaves substantial local repetition, cross-chunk vocabulary drift, and exact substring match entropy on the table (especially on `real_python_256kb`, `real_json_256kb`, and `enwik8_256kb`).
- **Ideas to test:**
  1. **Strictly causal logit-space / stretched-probability (`logit(p) = log(p/(1-p))`) online logistic mixer** combining:
     - Base neural LLM top-K probabilities (with adaptive online temperature `T_t`!)
     - Online LZ77 / suffix-match model (exact longest-match continuation probability boosted smoothly by match length `L`)
     - Online sparse unigram/bigram/trigram Dirichlet-smoothed PPM expert
     - Adaptive online learning rate (O(1) SGD / AdaGrad on cross-entropy loss AFTER observing each true token `y_t`!).
  2. **CRITICAL:** Must be **100% identical** between `score_domain_tokens` and `encode_and_decode_bitexact` (and strictly causal: update weights ONLY *after* scoring/coding token `t`) so `SHA256 = True` AND `16 KB` prefix parity pass cleanly!

### Direction 3 — Async CPU/GPU Range-Coder Overlap + Fused Triton Top-K/CDF + `B=96/128` on `keep=0.35` (Highest `dec_tok_s` Payoff!)
- **Diagnosis:** In `SSAC B=64, K=1`, CPU range decoding + GPU->CPU syncs + top-K CDF building account for a large share of per-step latency, and `keep=0.35` saves `~190 MB` of weights relative to `keep=0.50`, unlocking higher concurrency!
- **Ideas to test:**
  1. Pipeline CPU range-coder/drafter step `t` with GPU forward pass `t+1` (or Cython/Numba/vectorized C-extension range coder / rANS decoder in `compression_lab/` — pure deterministic integer arithmetic!).
  2. Fused Triton kernel for deterministic tie-free Top-K + integer CDF prefix-sum + binary search (`searchsorted`) in a single kernel launch (eliminating intermediate allocations and Python launch overhead).
  3. Test `B = 96` and `B = 128` streams on `self_healed_keep035` (and `SSAC K = 2` on structured JSON/Python with adaptive speculative K, keeping peak VRAM strictly `< 6,200 MB`!).
  4. Compact header encoding (varint / delta-coded stream lengths) to slash multi-stream container header overhead on small payloads (`16 KB`) while keeping full bit-exactness!

### Direction 4 — Causal Online `TTT-Compress` Chunk-by-Chunk Logit/LoRA Adaptation
- **Diagnosis:** Within a `256 KB` domain (`~65K` tokens = `~32` chunks of `2048` tokens), domain-specific terminology, identifiers, and formatting repeat across chunks, yet standard chunk-reset drops all learned adaptation at every chunk boundary.
- **Ideas to test:**
  1. Strictly causal chunk-by-chunk **online low-rank logit/bias/temperature adaptation** (or tiny rank-4 LoRA on the final layer / `lm_head` residual adapter):
     - Score/encode chunk `i` using parameters `theta_{i-1}` (ZERO leakage into chunk `i`!).
     - AFTER chunk `i` is fully coded/decoded, run 1 deterministic gradient step (fixed FP32 math!) on chunk `i` to produce `theta_i` for chunk `i+1`.
     - Reset `theta` cleanly at the start of each independent domain (`domain_name`)!
  2. Verify deterministic bit-identical parameter updates on Encoder & Decoder (FP32 deterministic gradients, zero non-deterministic `atomicAdd`), and verify VRAM stays strictly `< 6,200 MB`.

---

## 6. Autonomous Loop Discipline (REPEAT INDEFINITELY!)

Follow this exact discipline on EVERY single iteration — never drift, never skip verification, never hoard broken edits:

1. **Hypothesize:** Read `results/compression_arena/leaderboard.tsv` and `pareto_best.json`. Form ONE clear, falsifiable hypothesis targeting a specific bottleneck (`bpb`, `dec_tok_s`, `enc_tok_s`, or `peak_vram_mb`).
2. **Implement:** Make a clean, focused edit to `compression_lab/candidate_codec.py` (or a helper in `compression_lab/`).
3. **Preflight:** Run `python -m py_compile compression_lab/candidate_codec.py`. Fix any syntax/import issues immediately.
4. **Prototype (optional):** For risky or multi-knob sweeps, run `--quick --tag <proto>` (~30s). Only promote promising candidates to `mode=full`.
5. **Evaluate (`mode=full`):** Run `bench_compression_arena.py --tag <short_name>` (~60–90s).
6. **Inspect & Decide:**
   - **KEEP** if `status == PASS` AND the run sets a new record on `best_composite` (or an explicit Pareto frontier you are pushing, verified in `leaderboard.tsv` / `pareto_best.json`).
   - **REVERT** immediately if `status == FAIL` OR the change did not improve the frontier! Restore the exact best snapshot cleanly:
     ```bash
     cp results/compression_arena/<best_snapshot_file> compression_lab/candidate_codec.py
     ```
7. **Compound:** Log what worked and what failed in your reasoning, then start the next hypothesis from the new Pareto champion. Repeat!
