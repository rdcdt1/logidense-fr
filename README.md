# LogiDense Research — Bounded-VRAM Hybrid Gated-DeltaNet Inference

> **Author:** Wandrille du Chalard de Taveau (*Independent Researcher — LogiDense Research, France*) · `wanduchalard@gmail.com`  
> **Hardware Testbed:** Single consumer laptop NVIDIA RTX 4070 (`8,188 MiB` VRAM, SM 8.9, strictly offline)

---

## Paper A (Frozen Release): Bounded-VRAM Hybrid Gated-DeltaNet Inference

**Title:** *Bounded-VRAM Hybrid Gated-DeltaNet Inference: Auditing Eviction, Raw-Text Spill, and Rank-2 State Compression*  
- **PDF (8 pages):** [`paper/paper_a_hybrid_kv_svd.pdf`](paper/paper_a_hybrid_kv_svd.pdf)
- **LaTeX Source & BibTeX:** [`paper/paper_a_hybrid_kv_svd.tex`](paper/paper_a_hybrid_kv_svd.tex) · [`paper/paper_a_references.bib`](paper/paper_a_references.bib)
- **Markdown Summary:** [`paper/paper_a_hybrid_kv_svd.md`](paper/paper_a_hybrid_kv_svd.md)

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

## Reproducibility & Primary Result Logs

### Core Implementation & Evaluation Scripts
- [`qwen35_deltanet_svd.py`](qwen35_deltanet_svd.py) — Per-singular-vector `SVD + INT8` Gated-DeltaNet compression, partial-RoPE shift, and delta-centered superposition.
- [`eval_qwen35_o1_window.py`](eval_qwen35_o1_window.py) — `O(1)` Sink+Window eviction on `Qwen3.5-4B`'s 8 full-attention layers.
- [`eval_qwen35_svd_pareto_n100.py`](eval_qwen35_svd_pareto_n100.py) — High-power `n=100` short-slot Pareto & necessity sweep.
- [`eval_qwen35_o1_32k_selective_m1.py`](eval_qwen35_o1_32k_selective_m1.py) — Selective high-IDF eviction-time spill through `32k` tokens.
- [`eval_paper_a_final_checks.py`](eval_paper_a_final_checks.py) — Warmed 10-run median latency crossover & prompt-removal check.
- [`eval_paper_a_opus_decisive.py`](eval_paper_a_opus_decisive.py) & [`eval_paper_a_exp1_fast.py`](eval_paper_a_exp1_fast.py) — `n=30` long-prefix SVD sweep, untruncated `512`-token prompt control, and 4-arm `1k–32k` NIAH with end-to-end TTFT.

### Verified Raw JSON Artifacts
- `results/intelligence/qwen35_o1_window.json` & `results/intelligence/qwen35_4096_o1_intelligence_i11.json` (Finding 1: NIAH & `MATH Level-5` `n=20/50`)
- `results/intelligence/qwen35_svd_pareto_n100.json`, `results/intelligence/paper_a_reviewer_controls.json`, `results/intelligence/paper_a_final_checks.json` (Short-slot `n=100` & warmed latency)
- `results/intelligence/paper_a_opus_decisive_summary.json` (`n=30` long-prefix `p=3.73e-9`, 4-arm `1k–32k` e2e TTFT, `512`-token prompt control)
- `results/intelligence/qwen35_svd_v2_law19_longdoc.json` & `results/intelligence/qwen35_svd_superposition.json` (Finding 4: 3-hop superposition)
- `results/intelligence/kv_v41_parity_audit.json` & `results/intelligence/base_t1_kv_quant_a1.json` (Appendix A: `T=3` vs `Base T=1` Triton KV quantization)

### Quick Verification
```bash
# Offline unit tests (no GPU / network needed)
python -m pytest tests/test_qwen35_svd.py -v

# Re-run decisive n=30 long-prefix & 4-arm 1k-32k NIAH audit (offline RTX 4070)
HF_HUB_OFFLINE=1 python -u eval_paper_a_exp1_fast.py --out results/intelligence/paper_a_exp1_4arm_niah.json
```

---

## Ongoing Work
- **Paper B (Draft):** [`paper_b/`](paper_b/) — *Learned Future-Attention Salience for $O(1)$ KV Consolidation in Hybrid Linear-Attention LLMs* (zero-spill `2.02 MiB` learned salience module scaling through `10.49M` tokens).
- **Gate 0 Evaluation Harness:** Legacy baseline harness under `eval/` (`python -m pytest tests -q`).
