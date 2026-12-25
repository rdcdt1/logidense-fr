# Paper A: Bounded-VRAM Hybrid Gated-DeltaNet Inference

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25626620.svg)](https://doi.org/10.5281/zenodo.25626620)

**Title:** *Bounded-VRAM Hybrid Gated-DeltaNet Inference: Auditing Eviction, Raw-Text Spill, and Rank-2 State Compression*  
**Author:** Wandrille du Chalard de Taveau (*Independent Researcher — LogiDense Research, France*) · `wanduchalard@gmail.com`  
**Preprint (Zenodo DOI):** https://doi.org/10.5281/zenodo.25626620

## Directory Contents
- `paper/` — Compiled 8-page PDF ([`paper_a_hybrid_kv_svd.pdf`](paper/paper_a_hybrid_kv_svd.pdf)), LaTeX source ([`paper_a_hybrid_kv_svd.tex`](paper/paper_a_hybrid_kv_svd.tex)), BibTeX ([`paper_a_references.bib`](paper/paper_a_references.bib)), and Markdown twin ([`paper_a_hybrid_kv_svd.md`](paper/paper_a_hybrid_kv_svd.md)).
- `code/` — Core `SVD-INT8` + partial-RoPE implementation ([`qwen35_deltanet_svd.py`](code/qwen35_deltanet_svd.py)), Triton/Marlin loader ([`fast_qwen35_engine.py`](code/fast_qwen35_engine.py)), shared utilities ([`paper_a_utils.py`](code/paper_a_utils.py)), and all Paper A evaluation scripts.
- `tests/` — Offline CPU unit tests for `SVD-INT8` compression, partial-RoPE shift (`rotary_dim=64`), and delta-centered superposition ([`test_qwen35_svd.py`](tests/test_qwen35_svd.py)).
- `results/` — All 10 verified raw JSON result logs backing every table, figure, and McNemar p-value in the paper.

## Quickstart

```bash
# 1. Offline CPU unit tests (no GPU or model weights required)
python paper_a/tests/test_qwen35_svd.py

# 2. Re-run decisive n=30 long-prefix & 4-arm 1k-32k NIAH audit
#    (uses Qwen/Qwen3.5-4B by default, or pass --model-dir /path/to/local/Qwen3.5-4B)
python paper_a/code/eval_paper_a_exp1_fast.py \
  --model-dir Qwen/Qwen3.5-4B \
  --out paper_a/results/paper_a_exp1_4arm_niah_repro.json
```
