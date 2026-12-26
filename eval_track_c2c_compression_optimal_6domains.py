"""Stage D-2 (Track C-2c): Compression-Optimal Trained Salience + Deep Online TTT +
6-Domain & Random-Entropy Honesty Benchmark on `Qwen3.5-4B`
(`eval_track_c2c_compression_optimal_6domains.py`).

Saves incrementally via atomic merged JSON (`tmp` + `fsync` + `os.replace`) to
`results/intelligence/qwen35_track_c2c_compression_optimal.json`:

  - **Part 1 — Train Dedicated `2.02 MiB` BF16 Compression-Optimal Multi-Domain Salience Scorer
    (`adapters/qwen35_salience_compression_optimal_c2c.pt`):**
      Constructs `64` strictly held-out-disjoint `2,048t` training chunks spanning `4` real file types:
        * `16` authentic prose chunks from `data/authentic_mix.jsonl` rows `>= 400` (`>= 128`,
          strictly disjoint from Stage 2b eval AND `long_range_crossref_24k`!),
        * `16` Python source chunks from even-indexed `research_archive/scripts/*.py` files,
        * `16` structured JSON/telemetry chunks (strictly train-only namespace + `data/*.manifest.json`),
        * `16` LaTeX/scientific markdown chunks from `paper_c/`, `docs/`, `research_archive/memos/`,
          and `research_archive/misc/stopper_lab/`.
      Trains `Qwen35LearnedKVBank` (`M_sal=64, M_lat=0`, `1,056,800` scorer params = `2.02 MiB` BF16)
      via exact layer-local post-RoPE SDPA distillation (`3` epochs, ZERO synthetic needles).

  - **Part 2 — 6-Domain + Random-Entropy Real-World Lossless Compression Suite (`~300 KB`, 7 Corpora):**
      Strictly zero-overlap with Part 1 training files/records:
        1. `unseen_prose_32k`: exact `4 x 8,192t` unseen prose from `data/authentic_mix.jsonl`
        2. `python_codebase_32k`: strictly held-out odd-indexed `research_archive/scripts/*.py`
        3. `structured_json_logs_24k`: production multi-service JSON API telemetry/audit logs
        4. `latex_math_paper_24k`: scientific LaTeX/markdown papers with equations & tables
        5. `tabular_csv_metrics_24k`: realistic multi-column numeric/categorical CSV telemetry
        6. `long_range_crossref_24k`: exact `4k` schema + `16k` filler + `4k` cross-references
        7. `incompressible_random_8kb`: `8,192` SHA-256 counter-mode random bytes (`8.000 bits/byte`)
           paired with `AdaptiveRawFallbackWrapper` (`0x00 = raw passthrough`, `0x01 = neural compressed`),
           proving strict `+1 byte (+0.012%)` worst-case expansion!

  - **Part 3 — Comprehensive Classical + Neural Comparison & Bit-Exact SHA-256 Round-Trip Proof:**
      * Classical: `gzip -9`, `bz2 -9`, `lzma -9`, plus auto-detected `zstd -19` and `brotli -11`.
      * Neural (`22 MB` fixed GPU KV except `chunk_reset_4k` `128 MB`):
          1. `chunk_reset_4k`
          2. `o1_salience_v2_dedup` (Track C-2 baseline)
          3. `o1_salience_comp_optimal_dedup` (NEW Part 1 Compression-Optimal `2.02 MiB` scorer)
          4. `o1_comp_optimal_full_v2_stack` (+ `CausalOnlineTemperature` + `CausalSuffixMatchMixer`
             + `CausalCacheBias` + `CausalPostNormTTT` `r=16`, plus `r=32` ablation on
             `python_codebase_32k` & `structured_json_logs_24k`!)
      * True bit-exact `SHA-256 == EXACT` round-trip proof via `AdaptiveRawFallbackWrapper` on `3 KB`
        slices of `structured_json_logs`, `tabular_csv`, AND `incompressible_random_8kb`!
"""
from __future__ import annotations

import argparse
import collections
import copy
import glob
import hashlib
import json
import math
import os
import random
import struct
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from qwen35_learned_kv_compressor import (  # noqa: E402
    KVConsolidatorConfig,
    Qwen35LearnedKVBank,
    compute_gqa_sdpa_and_importance,
)
from qwen35_o1_neural_compressor import (  # noqa: E402
    DEFAULT_FREQ_BITS,
    FULL_LAYERS,
    RangeDecoder,
    RangeEncoder,
    StreamingKVConfig,
    StreamingKVController,
    _infer_model_device,
    _measure_cache_kv_bytes,
    _model_forward_step,
    benchmark_classical_compressors,
    probs_to_cdf,
)

try:
    import brotli as _brotli  # type: ignore
except Exception:
    _brotli = None

# ---------------------------------------------------------------------------
# Optional Runtime Import of Track C-2b v2 Causal Modules + Clean Local Fallback
# ---------------------------------------------------------------------------

_USING_V2_MODULE = False
try:
    from qwen35_o1_neural_compressor_v2 import (  # noqa: E402
        CausalCacheBias,
        CausalOnlineTemperature,
        CausalPostNormTTT,
        CausalSuffixMatchMixer,
        CompressionV2Config,
        Qwen35O1ArithmeticCoderV2,
        compress_token_stream_lossless_v2,
        decompress_token_stream_lossless_v2,
        measure_streaming_code_bits_v2,
    )
    _USING_V2_MODULE = True
except Exception:
    # Self-contained fallback implementations (strictly causal, bit-exact) when v2 module is absent
    _STREAM_FB_MAGIC = b"Q35F"
    _STREAM_FB_HEADER_FMT = "<4sBBBBIIHHHH"
    _STREAM_FB_HEADER_SIZE = struct.calcsize(_STREAM_FB_HEADER_FMT)
    _FB_FLAG_TEMP = 1 << 0
    _FB_FLAG_SUFFIX = 1 << 1
    _FB_FLAG_CACHE = 1 << 2
    _FB_FLAG_TTT = 1 << 3

    def _fb_hash_ngram_64(tokens: Sequence[int]) -> int:
        h = 0xCBF29CE484222325
        for tok in tokens:
            x = (int(tok) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            h = ((h ^ x) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        return h

    class CausalOnlineTemperature:  # type: ignore[no-redef]
        """Fallback causal 1D online temperature recalibrator (CPU FP64)."""

        def __init__(
            self,
            *,
            update_every: int = 64,
            t_min: float = 0.65,
            t_max: float = 1.50,
            ema: float = 0.30,
            top_k: int = 256,
            exact_vocab_threshold: int = 2048,
            golden_iters: int = 24,
        ) -> None:
            self.update_every = max(4, int(update_every))
            self.t_min = float(t_min)
            self.t_max = float(t_max)
            self.ema = float(ema)
            self.top_k = max(16, int(top_k))
            self.exact_vocab_threshold = int(exact_vocab_threshold)
            self.golden_iters = max(8, int(golden_iters))
            self.temperature: float = 1.0
            self.updates: int = 0
            self.history: list[float] = [1.0]
            self._buf: list[tuple[torch.Tensor, float, float, int]] = []

        def apply_logits(self, logits: torch.Tensor) -> torch.Tensor:
            if abs(self.temperature - 1.0) < 1e-12:
                return logits
            return logits * (1.0 / self.temperature)

        def _summarize(self, z64: torch.Tensor, target_id: int) -> tuple[torch.Tensor, float, float, int]:
            V = int(z64.numel())
            K = min(self.top_k, V)
            top_v = torch.topk(z64, k=K, largest=True, sorted=False).values
            zm = float(top_v.max().item())
            top_s = top_v - zm
            tgt_s = float(z64[target_id].item()) - zm
            tail_n = V - K
            if tail_n <= 0:
                return top_s, tgt_s, -1e9, 0
            lse_f = float(torch.logsumexp(z64 - zm, dim=0).item())
            lse_t = float(torch.logsumexp(top_s, dim=0).item())
            diff = lse_f - lse_t
            c_tail = (lse_t + math.log(math.expm1(diff)) - math.log(float(tail_n))) if diff > 1e-12 else (float(top_s.min().item()) - 25.0)
            return top_s, tgt_s, c_tail, tail_n

        def _maybe_update(self) -> None:
            if len(self._buf) < self.update_every:
                return
            rows = self._buf[: self.update_every]
            self._buf = self._buf[self.update_every :]
            top_mat = torch.stack([r[0] for r in rows], dim=0)
            tgt_vec = torch.tensor([r[1] for r in rows], dtype=torch.float64)
            c_tail = torch.tensor([r[2] for r in rows], dtype=torch.float64)
            tail_n = rows[0][3]
            log_tail = math.log(float(tail_n)) if tail_n > 0 else 0.0

            def _nll(T: float) -> float:
                inv_t = 1.0 / T
                lt = torch.logsumexp(top_mat * inv_t, dim=-1)
                lse = torch.logaddexp(lt, log_tail + c_tail * inv_t) if tail_n > 0 else lt
                return float((lse - tgt_vec * inv_t).mean().item())

            a, b = self.t_min, self.t_max
            invphi = (math.sqrt(5.0) - 1.0) * 0.5
            invphi2 = (3.0 - math.sqrt(5.0)) * 0.5
            h = b - a
            c, d = a + invphi2 * h, a + invphi * h
            fc, fd = _nll(c), _nll(d)
            for _ in range(self.golden_iters):
                if fc < fd:
                    b, d, fd = d, c, fc
                    h *= invphi
                    c = a + invphi2 * h
                    fc = _nll(c)
                else:
                    a, c, fc = c, d, fd
                    h *= invphi
                    d = a + invphi * h
                    fd = _nll(d)
            t_opt = 0.5 * (a + b)
            t_new = (1.0 - self.ema) * self.temperature + self.ema * t_opt
            self.temperature = max(self.t_min, min(self.t_max, float(t_new)))
            self.updates += 1
            self.history.append(round(self.temperature, 5))

        def observe(self, raw_logits_1d: torch.Tensor, target_id: int) -> None:
            z = raw_logits_1d.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
            self._buf.append(self._summarize(z, int(target_id)))
            self._maybe_update()

        def observe_batch_fast(self, raw_logits_2d: torch.Tensor, target_ids: Sequence[int]) -> None:
            for i, tid in enumerate(target_ids):
                self.observe(raw_logits_2d[i], int(tid))

    class CausalSuffixMatchMixer:  # type: ignore[no-redef]
        """Fallback zero-VRAM causal suffix-hash context mixer."""

        DEFAULT_ALPHA_INIT: dict[int, float] = {2: 0.05, 3: 0.20, 4: 0.45, 6: 0.75, 8: 0.88}

        def __init__(
            self,
            *,
            ks: Sequence[int] = (8, 6, 4, 3, 2),
            alpha_max: float = 0.96,
            eta: float = 0.25,
            recency_w1: float = 0.75,
            max_entries_per_k: int = 65536,
        ) -> None:
            self.ks = tuple(sorted((int(k) for k in ks), reverse=True))
            self.max_k = max(self.ks)
            self.alpha_max = float(alpha_max)
            self.eta = float(eta)
            self.recency_w1 = float(recency_w1)
            self.recency_w2 = 1.0 - self.recency_w1
            self.max_entries_per_k = int(max_entries_per_k)
            self._u_max = math.log(self.alpha_max / max(1e-9, 1.0 - self.alpha_max))
            self._u_min = -8.0
            self._tables: dict[int, dict[int, tuple[int, int, int]]] = {k: {} for k in self.ks}
            self._u_logit = {
                k: max(self._u_min, min(self._u_max, math.log(self.DEFAULT_ALPHA_INIT.get(k, 0.25) / (1.0 - self.DEFAULT_ALPHA_INIT.get(k, 0.25)))))
                for k in self.ks
            }
            self._hist: collections.deque[int] = collections.deque(maxlen=self.max_k)
            self.matches_by_k = {k: 0 for k in self.ks}
            self.hits_by_k = {k: 0 for k in self.ks}
            self.total_tokens = 0
            self._last_query: tuple[int | None, int, int, float] = (None, -1, -1, 0.0)

        def alpha_of(self, k: int) -> float:
            u = self._u_logit[k]
            return 0.0 if u <= self._u_min + 1e-6 else min(self.alpha_max, max(0.0, 1.0 / (1.0 + math.exp(-u))))

        def lookup(self) -> tuple[int | None, int, int, float]:
            hlen = len(self._hist)
            if hlen < self.ks[-1]:
                self._last_query = (None, -1, -1, 0.0)
                return self._last_query
            hl = list(self._hist)
            for k in self.ks:
                if hlen < k:
                    continue
                ent = self._tables[k].get(_fb_hash_ngram_64(hl[hlen - k :]))
                if ent is not None:
                    self._last_query = (k, ent[0], ent[1], self.alpha_of(k))
                    return self._last_query
            self._last_query = (None, -1, -1, 0.0)
            return self._last_query

        def mix_probs_1d(self, p_llm: torch.Tensor) -> tuple[torch.Tensor, tuple[int | None, int, int, float]]:
            q = self.lookup()
            k_m, c1, c2, alpha = q
            if k_m is None or alpha <= 0.0:
                return p_llm, q
            p_mix = p_llm * (1.0 - alpha)
            V = int(p_mix.numel())
            if c2 < 0:
                if 0 <= c1 < V:
                    p_mix[c1] += alpha
            else:
                if 0 <= c1 < V:
                    p_mix[c1] += alpha * self.recency_w1
                if 0 <= c2 < V:
                    p_mix[c2] += alpha * self.recency_w2
            return p_mix, q

        def mix_target_prob_scalar(self, p_llm_target: float, target_id: int) -> tuple[float, tuple[int | None, int, int, float]]:
            q = self.lookup()
            k_m, c1, c2, alpha = q
            if k_m is None or alpha <= 0.0:
                return p_llm_target, q
            p_m = (1.0 if target_id == c1 else 0.0) if c2 < 0 else (self.recency_w1 if target_id == c1 else (self.recency_w2 if target_id == c2 else 0.0))
            return (1.0 - alpha) * p_llm_target + alpha * p_m, q

        def observe(self, target_id: int, p_llm_target: float, query: tuple[int | None, int, int, float] | None = None) -> None:
            tid = int(target_id)
            k_m, c1, c2, alpha = self._last_query if query is None else query
            self.total_tokens += 1
            if k_m is not None:
                self.matches_by_k[k_m] += 1
                p_m = (1.0 if tid == c1 else 0.0) if c2 < 0 else (self.recency_w1 if tid == c1 else (self.recency_w2 if tid == c2 else 0.0))
                if p_m > 0.0:
                    self.hits_by_k[k_m] += 1
                if p_m <= 0.0:
                    grad_u = alpha
                else:
                    ps = max(1e-15, float(p_llm_target))
                    grad_u = -(p_m - ps) * alpha * (1.0 - alpha) / max(1e-15, (1.0 - alpha) * ps + alpha * p_m)
                self._u_logit[k_m] = max(self._u_min, min(self._u_max, self._u_logit[k_m] - self.eta * grad_u))
            hlen = len(self._hist)
            if hlen >= self.ks[-1]:
                hl = list(self._hist)
                for k in self.ks:
                    if hlen < k:
                        continue
                    key = _fb_hash_ngram_64(hl[hlen - k :])
                    tbl = self._tables[k]
                    prev = tbl.get(key)
                    if prev is None:
                        if len(tbl) >= self.max_entries_per_k:
                            del tbl[next(iter(tbl))]
                        tbl[key] = (tid, -1, 1)
                    else:
                        tbl[key] = (prev[0], prev[1], prev[2] + 1) if tid == prev[0] else (tid, prev[0], prev[2] + 1)
            self._hist.append(tid)

        def stats(self) -> dict[str, Any]:
            return {
                "total_tokens": self.total_tokens,
                "final_alphas": {k: round(self.alpha_of(k), 4) for k in self.ks},
                "matches_by_k": dict(self.matches_by_k),
                "hits_by_k": dict(self.hits_by_k),
            }

    class CausalCacheBias:  # type: ignore[no-redef]
        """Fallback causal token-cache logit bias."""

        def __init__(
            self,
            *,
            decay: float = 0.998,
            beta_init: float = 0.05,
            lr_beta: float = 0.04,
            beta_max: float = 1.50,
            max_cache_tokens: int = 4096,
        ) -> None:
            self.decay = float(decay)
            self.beta = float(beta_init)
            self.lr_beta = float(lr_beta)
            self.beta_max = float(beta_max)
            self.max_cache_tokens = int(max_cache_tokens)
            self._global_scale = 1.0
            self._freq: dict[int, float] = {}
            self.total_tokens = 0

        def apply_to_logits_1d(self, logits_f64: torch.Tensor) -> tuple[torch.Tensor, float]:
            if not self._freq or self.beta <= 1e-12:
                return torch.softmax(logits_f64, dim=-1), 0.0
            z = logits_f64.clone()
            s, b_val, V = self._global_scale, self.beta, int(z.numel())
            ids, bs = [], []
            for tid, rc in self._freq.items():
                if 0 <= tid < V:
                    bi = math.log1p(rc * s)
                    z[tid] += b_val * bi
                    ids.append(tid)
                    bs.append(bi)
            p = torch.softmax(z, dim=-1)
            exp_b = float((p[torch.tensor(ids, dtype=torch.long)] * torch.tensor(bs, dtype=torch.float64)).sum().item()) if ids else 0.0
            return p, exp_b

        def apply_sparse_target_prob(self, p0_by_tok: dict[int, float], p0_target: float, target_id: int) -> tuple[float, float]:
            if not self._freq or self.beta <= 1e-12:
                return float(p0_target), 0.0
            s, beta = self._global_scale, self.beta
            zd = 0.0
            neb = 0.0
            for tid, rc in self._freq.items():
                p0_i = p0_by_tok.get(tid, 0.0)
                if p0_i <= 0.0:
                    continue
                bi = math.log1p(rc * s)
                ebi = math.exp(beta * bi)
                zd += p0_i * (ebi - 1.0)
                neb += p0_i * ebi * bi
            zr = max(1e-15, 1.0 + zd)
            rt = self._freq.get(target_id, 0.0)
            bt = math.log1p(rt * s) if rt > 0.0 else 0.0
            return (float(p0_target) * math.exp(beta * bt)) / zr, neb / zr

        def observe(self, target_id: int, expected_b: float) -> None:
            tid = int(target_id)
            s = self._global_scale
            rt = self._freq.get(tid, 0.0)
            by = math.log1p(rt * s) if rt > 0.0 else 0.0
            if self._freq:
                g = max(-5.0, min(5.0, float(expected_b) - by))
                self.beta = max(0.0, min(self.beta_max, self.beta - self.lr_beta * g))
            self._global_scale *= self.decay
            if self._global_scale < 1e-6:
                sc = self._global_scale
                self._freq = {k: v * sc for k, v in self._freq.items() if v * sc > 1e-9}
                self._global_scale = 1.0
            inv_s = 1.0 / self._global_scale
            if tid in self._freq:
                prev = self._freq.pop(tid)
                self._freq[tid] = prev + inv_s
            else:
                if len(self._freq) >= self.max_cache_tokens:
                    del self._freq[next(iter(self._freq))]
                self._freq[tid] = inv_s
            self.total_tokens += 1

        def active_token_ids(self) -> list[int]:
            return list(self._freq.keys())

        def stats(self) -> dict[str, Any]:
            return {"total_tokens": self.total_tokens, "final_beta": round(self.beta, 5), "active_cache_tokens": len(self._freq)}

    class CausalPostNormTTT:  # type: ignore[no-redef]
        """Fallback causal post-norm low-rank residual TTT adapter."""

        def __init__(
            self,
            d_model: int,
            *,
            rank: int = 16,
            update_every: int = 256,
            n_steps: int = 2,
            lr: float = 2e-3,
            weight_decay: float = 1e-2,
            grad_clip: float = 1.0,
            micro_batch: int = 64,
            seed: int = 202604,
            device: str | torch.device = "cpu",
        ) -> None:
            self.d_model = int(d_model)
            self.rank = int(rank)
            self.update_every = max(1, int(update_every))
            self.n_steps = max(1, int(n_steps))
            self.lr = float(lr)
            self.weight_decay = float(weight_decay)
            self.grad_clip = float(grad_clip)
            self.micro_batch = max(1, int(micro_batch))
            self.device = torch.device(device)
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            self.A = (torch.randn((self.d_model, self.rank), generator=g, dtype=torch.float32) / math.sqrt(float(self.d_model))).to(self.device)
            self.B = torch.zeros((self.rank, self.d_model), dtype=torch.float32, device=self.device)
            self._mA = torch.zeros_like(self.A)
            self._vA = torch.zeros_like(self.A)
            self._mB = torch.zeros_like(self.B)
            self._vB = torch.zeros_like(self.B)
            self._opt_step = 0
            self.num_updates = 0
            self.skipped_no_weight = False
            self._h_buf: list[torch.Tensor] = []
            self._t_buf: list[int] = []

        @property
        def num_params(self) -> int:
            return int(self.A.numel() + self.B.numel())

        def apply_hidden(self, h: torch.Tensor) -> torch.Tensor:
            if self._opt_step == 0:
                return h
            hf = h.detach().to(device=self.device, dtype=torch.float32)
            return (hf + (hf @ self.A) @ self.B).to(device=h.device, dtype=h.dtype)

        def _run_update(self, lm_head: Any, h_chunk: torch.Tensor, t_chunk: torch.Tensor) -> None:
            lm_w = getattr(lm_head, "weight", None)
            lm_b = getattr(lm_head, "bias", None)
            if not isinstance(lm_w, torch.Tensor):
                self.skipped_no_weight = True
                return
            dev = lm_w.device
            if self.A.device != dev:
                self.A, self.B = self.A.to(dev), self.B.to(dev)
                self._mA, self._vA = self._mA.to(dev), self._vA.to(dev)
                self._mB, self._vB = self._mB.to(dev), self._vB.to(dev)
                self.device = dev
            hc = h_chunk.to(device=dev, dtype=torch.float32)
            tc = t_chunk.to(device=dev, dtype=torch.long)
            N = int(hc.shape[0])
            for _ in range(self.n_steps):
                gA = torch.zeros_like(self.A)
                gB = torch.zeros_like(self.B)
                for s0 in range(0, N, self.micro_batch):
                    s1 = min(N, s0 + self.micro_batch)
                    hm, tm = hc[s0:s1], tc[s0:s1]
                    zm = hm @ self.A
                    ha = hm + zm @ self.B
                    logits = F.linear(ha.to(lm_w.dtype), lm_w, lm_b).float()
                    probs = torch.softmax(logits, dim=-1)
                    probs[torch.arange(s1 - s0, device=dev), tm] -= 1.0
                    gh = torch.matmul((probs / float(N)).to(lm_w.dtype), lm_w).float()
                    gB += zm.T @ gh
                    gA += hm.T @ (gh @ self.B.T)
                gn = math.sqrt(float((gA * gA).sum().item() + (gB * gB).sum().item()))
                if gn > self.grad_clip and gn > 0.0:
                    sc = self.grad_clip / gn
                    gA.mul_(sc)
                    gB.mul_(sc)
                self._opt_step += 1
                bc1 = 1.0 - 0.9 ** self._opt_step
                bc2 = 1.0 - 0.999 ** self._opt_step
                for p, g, m, v in ((self.A, gA, self._mA, self._vA), (self.B, gB, self._mB, self._vB)):
                    m.mul_(0.9).add_(g, alpha=0.1)
                    v.mul_(0.999).addcmul_(g, g, value=0.001)
                    p.mul_(1.0 - self.lr * self.weight_decay)
                    p.addcdiv_(m / bc1, (v / bc2).sqrt().add_(1e-8), value=-self.lr)
            self.num_updates += 1

        def observe(self, h_vec: torch.Tensor, target_id: int, lm_head: Any) -> None:
            self._h_buf.append(h_vec.detach().to(device="cpu", dtype=torch.float32).reshape(-1))
            self._t_buf.append(int(target_id))
            if len(self._t_buf) >= self.update_every:
                hc = torch.stack(self._h_buf[: self.update_every], dim=0)
                tc = torch.tensor(self._t_buf[: self.update_every], dtype=torch.long)
                self._h_buf = self._h_buf[self.update_every :]
                self._t_buf = self._t_buf[self.update_every :]
                self._run_update(lm_head, hc, tc)

        def observe_batch(self, h_mat: torch.Tensor, target_ids: Sequence[int], lm_head: Any) -> None:
            hc = h_mat.detach().to(device="cpu", dtype=torch.float32)
            for i, tid in enumerate(target_ids):
                self.observe(hc[i], int(tid), lm_head)

        def stats(self) -> dict[str, Any]:
            return {
                "d_model": self.d_model,
                "rank": self.rank,
                "num_params": self.num_params,
                "update_every": self.update_every,
                "num_updates": self.num_updates,
                "b_norm": round(float(self.B.norm().item()), 5),
                "skipped_no_weight": self.skipped_no_weight,
            }

    @dataclass
    class CompressionV2Config:  # type: ignore[no-redef]
        use_causal_temp: bool = True
        temp_update_every: int = 64
        temp_min: float = 0.65
        temp_max: float = 1.50
        temp_ema: float = 0.30
        use_suffix_mixer: bool = True
        suffix_ks: tuple[int, ...] = (8, 6, 4, 3, 2)
        suffix_alpha_max: float = 0.96
        suffix_eta: float = 0.25
        use_cache_bias: bool = True
        cache_decay: float = 0.998
        cache_beta_init: float = 0.05
        cache_lr_beta: float = 0.04
        cache_max_tokens: int = 4096
        use_postnorm_ttt: bool = False
        ttt_rank: int = 16
        ttt_update_every: int = 256
        ttt_steps: int = 2
        ttt_lr: float = 2e-3
        ttt_weight_decay: float = 1e-2
        ttt_grad_clip: float = 1.0

        def to_flags(self) -> int:
            f = 0
            if self.use_causal_temp:
                f |= _FB_FLAG_TEMP
            if self.use_suffix_mixer:
                f |= _FB_FLAG_SUFFIX
            if self.use_cache_bias:
                f |= _FB_FLAG_CACHE
            if self.use_postnorm_ttt:
                f |= _FB_FLAG_TTT
            return f

    def _fb_forward_step(model: Any, input_ids: torch.Tensor, pos_ids: torch.Tensor, pkv: Any, *, ttt: Any = None, is_hybrid_qwen35: bool = True, chunk_logits: bool = False) -> tuple[torch.Tensor, torch.Tensor | None, Any]:
        if (ttt is not None or chunk_logits) and hasattr(model, "model") and hasattr(model, "lm_head"):
            dev = input_ids.device
            clen = int(input_ids.shape[1])
            pos_start = int(pos_ids[0, 0].item())
            cl_now = int(pkv.get_seq_length()) if (pkv is not None and hasattr(pkv, "get_seq_length")) else 0
            amask: Any = None
            if clen > 1 and pos_start > cl_now and pkv is not None:
                kvl = cl_now + clen
                m4d = (torch.arange(kvl, device=dev).view(1, kvl) <= (cl_now + torch.arange(clen, device=dev).view(clen, 1))).view(1, 1, clen, kvl)
                amask = {"full_attention": m4d, "linear_attention": None} if is_hybrid_qwen35 else m4d
            elif clen == 1 and is_hybrid_qwen35 and pkv is not None:
                amask = {"full_attention": None, "linear_attention": None}
            bo = model.model(input_ids=input_ids, attention_mask=amask, position_ids=pos_ids, past_key_values=pkv, use_cache=True)
            hr = bo.last_hidden_state
            he = ttt.apply_hidden(hr) if ttt is not None else hr
            logits = torch.cat([model.lm_head(he[:, c0 : c0 + 64, :]).float() for c0 in range(0, clen, 64)], dim=1)
            return logits, hr, bo.past_key_values
        logits, pkv_new = _model_forward_step(model, input_ids, pos_ids, pkv, is_hybrid_qwen35=is_hybrid_qwen35, chunk_logits=chunk_logits)
        return logits, None, pkv_new

    def _fb_build_mods(model: Any, v2: CompressionV2Config, dev: torch.device) -> tuple[Any, Any, Any, Any]:
        tm = CausalOnlineTemperature(update_every=v2.temp_update_every, t_min=v2.temp_min, t_max=v2.temp_max, ema=v2.temp_ema) if v2.use_causal_temp else None
        mm = CausalSuffixMatchMixer(ks=v2.suffix_ks, alpha_max=v2.suffix_alpha_max, eta=v2.suffix_eta) if v2.use_suffix_mixer else None
        cm = CausalCacheBias(decay=v2.cache_decay, beta_init=v2.cache_beta_init, lr_beta=v2.cache_lr_beta, max_cache_tokens=v2.cache_max_tokens) if v2.use_cache_bias else None
        ttt = None
        if v2.use_postnorm_ttt and hasattr(model, "model") and hasattr(model, "lm_head"):
            w = getattr(model.lm_head, "weight", None)
            dm = int(w.shape[1]) if isinstance(w, torch.Tensor) and w.ndim == 2 else getattr(model.lm_head, "in_features", None)
            if isinstance(dm, int) and dm > 0:
                ttt = CausalPostNormTTT(d_model=dm, rank=v2.ttt_rank, update_every=v2.ttt_update_every, n_steps=v2.ttt_steps, lr=v2.ttt_lr, weight_decay=v2.ttt_weight_decay, grad_clip=v2.ttt_grad_clip, device=dev)
        return tm, mm, cm, ttt

    @torch.no_grad()
    def compress_token_stream_lossless_v2(  # type: ignore[no-redef]
        model: Any,
        token_ids: Sequence[int],
        *,
        kv_cfg: StreamingKVConfig | None = None,
        kv_bank: Any | None = None,
        v2_cfg: CompressionV2Config | None = None,
        bos_token_id: int = 0,
        freq_bits: int = DEFAULT_FREQ_BITS,
        is_hybrid_qwen35: bool = True,
    ) -> tuple[bytes, dict[str, Any]]:
        t0 = time.perf_counter()
        cfg = kv_cfg or StreamingKVConfig(mode="full_kv")
        v2 = v2_cfg or CompressionV2Config()
        dev = _infer_model_device(model)
        total_freq = 1 << int(freq_bits)
        tokens = [int(t) for t in token_ids]
        n_tok = len(tokens)
        ctrl = StreamingKVController(cfg, kv_bank=kv_bank)
        tm, mm, cm, ttt = _fb_build_mods(model, v2, dev)
        enc = RangeEncoder()
        pkv: Any = None
        pos_seen = 0
        chunk_toks = 0
        shannon_bits = 0.0
        quant_cdf_bits = 0.0
        if n_tok > 0:
            logits, hr, pkv = _fb_forward_step(model, torch.tensor([[int(bos_token_id)]], dtype=torch.long, device=dev), torch.tensor([[0]], dtype=torch.long, device=dev), pkv, ttt=ttt, is_hybrid_qwen35=is_hybrid_qwen35)
            pos_seen = 1
            for i, tid in enumerate(tokens):
                zr = logits[0, -1, :].detach().to(device="cpu", dtype=torch.float64)
                zt = tm.apply_logits(zr) if tm is not None else zr
                p_llm, eb = cm.apply_to_logits_1d(zt) if cm is not None else (torch.softmax(zt, dim=-1), 0.0)
                p_llm_t = float(p_llm[tid].item())
                p_fin, qm = mm.mix_probs_1d(p_llm) if mm is not None else (p_llm, (None, -1, -1, 0.0))
                shannon_bits += -math.log2(max(1e-30, float(p_fin[tid].item())))
                cdf = probs_to_cdf(p_fin, is_logits=False, total_freq=total_freq)
                quant_cdf_bits += -math.log2(int(cdf[tid + 1].item() - cdf[tid].item()) / float(total_freq))
                enc.encode_symbol(tid, cdf)
                if tm is not None:
                    tm.observe(zr, tid)
                if cm is not None:
                    cm.observe(tid, eb)
                if mm is not None:
                    mm.observe(tid, p_llm_t, qm)
                if ttt is not None and hr is not None:
                    ttt.observe(hr[0, -1, :], tid, model.lm_head)
                if i == n_tok - 1:
                    break
                chunk_toks += 1
                if cfg.mode == "chunk_reset_4k" and chunk_toks >= int(cfg.chunk_reset_len):
                    pkv, pos_seen, chunk_toks = None, 0, 0
                    ctrl.reset_state()
                    logits, hr, pkv = _fb_forward_step(model, torch.tensor([[int(bos_token_id)]], dtype=torch.long, device=dev), torch.tensor([[0]], dtype=torch.long, device=dev), pkv, ttt=ttt, is_hybrid_qwen35=is_hybrid_qwen35)
                    pos_seen = 1
                else:
                    logits, hr, pkv = _fb_forward_step(model, torch.tensor([[tid]], dtype=torch.long, device=dev), torch.tensor([[pos_seen]], dtype=torch.long, device=dev), pkv, ttt=ttt, is_hybrid_qwen35=is_hybrid_qwen35)
                    pos_seen += 1
                    ctrl.consolidate(pkv)
            ctrl.max_kv_bytes = max(ctrl.max_kv_bytes, _measure_cache_kv_bytes(pkv)["full_attn_kv_bytes"])
        payload = enc.finish()
        hdr = struct.pack(_STREAM_FB_HEADER_FMT, _STREAM_FB_MAGIC, 2, v2.to_flags(), int(freq_bits), 0, n_tok, int(bos_token_id), int(v2.temp_update_every), int(v2.ttt_update_every), int(v2.ttt_rank), 0)
        bs = hdr + payload
        p_bits = len(payload) * 8
        return bs, {
            "version": 2,
            "mode": cfg.mode,
            "n_tokens": n_tok,
            "header_bytes": len(hdr),
            "payload_bytes": len(payload),
            "total_compressed_bytes": len(bs),
            "shannon_bits": round(shannon_bits, 3),
            "quant_cdf_bits": round(quant_cdf_bits, 3),
            "coding_overhead_pct": round(100.0 * (p_bits - shannon_bits) / max(1e-9, shannon_bits), 4) if n_tok > 0 else 0.0,
            "folds": ctrl.folds,
            "resets": ctrl.resets,
            "fixed_kv_mb": round(ctrl.max_kv_bytes / (1024 ** 2), 3),
            "encode_s": round(time.perf_counter() - t0, 3),
        }

    @torch.no_grad()
    def decompress_token_stream_lossless_v2(  # type: ignore[no-redef]
        model: Any,
        bitstream: bytes,
        *,
        kv_cfg: StreamingKVConfig | None = None,
        kv_bank: Any | None = None,
        v2_cfg: CompressionV2Config | None = None,
        is_hybrid_qwen35: bool = True,
    ) -> tuple[list[int], dict[str, Any]]:
        t0 = time.perf_counter()
        magic, ver, flags, freq_bits, _, n_tok, bos_id, temp_every, ttt_every, ttt_rank, _ = struct.unpack(_STREAM_FB_HEADER_FMT, bitstream[:_STREAM_FB_HEADER_SIZE])
        if magic != _STREAM_FB_MAGIC or ver != 2:
            raise ValueError("Invalid Q35F fallback bitstream header")
        cfg = kv_cfg or StreamingKVConfig(mode="full_kv")
        v2 = copy.deepcopy(v2_cfg) if v2_cfg is not None else CompressionV2Config()
        v2.use_causal_temp = bool(flags & _FB_FLAG_TEMP)
        v2.use_suffix_mixer = bool(flags & _FB_FLAG_SUFFIX)
        v2.use_cache_bias = bool(flags & _FB_FLAG_CACHE)
        v2.use_postnorm_ttt = bool(flags & _FB_FLAG_TTT)
        v2.temp_update_every, v2.ttt_update_every, v2.ttt_rank = int(temp_every), int(ttt_every), int(ttt_rank)
        dev = _infer_model_device(model)
        total_freq = 1 << int(freq_bits)
        ctrl = StreamingKVController(cfg, kv_bank=kv_bank)
        tm, mm, cm, ttt = _fb_build_mods(model, v2, dev)
        dec = RangeDecoder(bitstream[_STREAM_FB_HEADER_SIZE:])
        out: list[int] = []
        pkv: Any = None
        pos_seen = 0
        chunk_toks = 0
        if n_tok > 0:
            logits, hr, pkv = _fb_forward_step(model, torch.tensor([[int(bos_id)]], dtype=torch.long, device=dev), torch.tensor([[0]], dtype=torch.long, device=dev), pkv, ttt=ttt, is_hybrid_qwen35=is_hybrid_qwen35)
            pos_seen = 1
            for i in range(n_tok):
                zr = logits[0, -1, :].detach().to(device="cpu", dtype=torch.float64)
                zt = tm.apply_logits(zr) if tm is not None else zr
                p_llm, eb = cm.apply_to_logits_1d(zt) if cm is not None else (torch.softmax(zt, dim=-1), 0.0)
                p_fin, qm = mm.mix_probs_1d(p_llm) if mm is not None else (p_llm, (None, -1, -1, 0.0))
                tid = dec.decode_symbol(probs_to_cdf(p_fin, is_logits=False, total_freq=total_freq))
                out.append(tid)
                if tm is not None:
                    tm.observe(zr, tid)
                if cm is not None:
                    cm.observe(tid, eb)
                if mm is not None:
                    mm.observe(tid, float(p_llm[tid].item()), qm)
                if ttt is not None and hr is not None:
                    ttt.observe(hr[0, -1, :], tid, model.lm_head)
                if i == n_tok - 1:
                    break
                chunk_toks += 1
                if cfg.mode == "chunk_reset_4k" and chunk_toks >= int(cfg.chunk_reset_len):
                    pkv, pos_seen, chunk_toks = None, 0, 0
                    ctrl.reset_state()
                    logits, hr, pkv = _fb_forward_step(model, torch.tensor([[int(bos_id)]], dtype=torch.long, device=dev), torch.tensor([[0]], dtype=torch.long, device=dev), pkv, ttt=ttt, is_hybrid_qwen35=is_hybrid_qwen35)
                    pos_seen = 1
                else:
                    logits, hr, pkv = _fb_forward_step(model, torch.tensor([[tid]], dtype=torch.long, device=dev), torch.tensor([[pos_seen]], dtype=torch.long, device=dev), pkv, ttt=ttt, is_hybrid_qwen35=is_hybrid_qwen35)
                    pos_seen += 1
                    ctrl.consolidate(pkv)
        return out, {"version": 2, "n_tokens": len(out), "decode_s": round(time.perf_counter() - t0, 3)}

    @torch.no_grad()
    def measure_streaming_code_bits_v2(  # type: ignore[no-redef]
        model: Any,
        token_ids: Sequence[int],
        *,
        raw_bytes_len: int | None = None,
        kv_cfg: StreamingKVConfig | None = None,
        kv_bank: Any | None = None,
        v2_cfg: CompressionV2Config | None = None,
        bos_token_id: int = 0,
        prefill_chunk: int = 256,
        freq_bits: int = DEFAULT_FREQ_BITS,
        is_hybrid_qwen35: bool = True,
        tail_window_tokens: int = 0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        cfg = kv_cfg or StreamingKVConfig(mode="o1_salience_v2_dedup")
        v2 = v2_cfg or CompressionV2Config()
        dev = _infer_model_device(model)
        tokens = [int(t) for t in token_ids]
        n_tok = len(tokens)
        total_freq = float(1 << int(freq_bits))
        ctrl = StreamingKVController(cfg, kv_bank=kv_bank)
        tm, mm, cm, ttt = _fb_build_mods(model, v2, dev)
        per_tok_bits: list[float] = []
        per_tok_qbits: list[float] = []

        def _score_seg(seg: list[int]) -> None:
            if not seg:
                return
            full_in = [int(bos_token_id)] + seg[:-1]
            pkv_s: Any = None
            pos_s = 0
            csz = min(max(1, int(prefill_chunk)), int(ttt.update_every)) if ttt is not None else max(1, int(prefill_chunk))
            for s0 in range(0, len(full_in), csz):
                in_c = full_in[s0 : s0 + csz]
                tg_c = seg[s0 : s0 + csz]
                clen = len(in_c)
                inp = torch.tensor([in_c], dtype=torch.long, device=dev)
                pos = torch.arange(pos_s, pos_s + clen, dtype=torch.long, device=dev).unsqueeze(0)
                logits, hr, pkv_s = _fb_forward_step(model, inp, pos, pkv_s, ttt=ttt, is_hybrid_qwen35=is_hybrid_qwen35, chunk_logits=is_hybrid_qwen35)
                zc = logits[0]
                V = int(zc.shape[-1])
                budget = total_freq - V
                sstep = int(tm.update_every) if tm is not None else clen
                for b0 in range(0, clen, sstep):
                    b1 = min(clen, b0 + sstep)
                    zs, ts = zc[b0:b1], tg_c[b0:b1]
                    zt = tm.apply_logits(zs) if tm is not None else zs
                    lse = torch.logsumexp(zt, dim=-1)
                    td = torch.tensor(ts, dtype=torch.long, device=dev)
                    p0_t = torch.exp((zt[torch.arange(b1 - b0, device=dev), td] - lse).double()).detach().cpu().tolist()
                    if cm is not None:
                        uids = sorted(tid for tid in (set(cm.active_token_ids()) | set(ts)) if 0 <= tid < V)
                        p0_m = torch.exp((zt[:, torch.tensor(uids, dtype=torch.long, device=dev)] - lse.unsqueeze(-1)).double()).detach().cpu().tolist() if uids else [[] for _ in range(b1 - b0)]
                    else:
                        uids, p0_m = [], []
                    for j, tid in enumerate(ts):
                        p_llm_t, eb = cm.apply_sparse_target_prob(dict(zip(uids, p0_m[j])), float(p0_t[j]), tid) if cm is not None else (float(p0_t[j]), 0.0)
                        p_fin_t, qm = mm.mix_target_prob_scalar(p_llm_t, tid) if mm is not None else (p_llm_t, (None, -1, -1, 0.0))
                        ps = max(1e-30, float(p_fin_t))
                        per_tok_bits.append(-math.log2(ps))
                        per_tok_qbits.append(-math.log2((max(0.0, math.floor(ps * budget)) + 1.0) / total_freq))
                        if cm is not None:
                            cm.observe(tid, eb)
                        if mm is not None:
                            mm.observe(tid, p_llm_t, qm)
                    if tm is not None:
                        tm.observe_batch_fast(zs, ts)
                if ttt is not None and hr is not None:
                    ttt.observe_batch(hr[0], tg_c, model.lm_head)
                pos_s += clen
                ctrl.consolidate(pkv_s)
                ctrl.max_kv_bytes = max(ctrl.max_kv_bytes, _measure_cache_kv_bytes(pkv_s)["full_attn_kv_bytes"])

        if cfg.mode == "chunk_reset_4k":
            step = max(1, int(cfg.chunk_reset_len))
            for st in range(0, n_tok, step):
                if st > 0:
                    ctrl.reset_state()
                _score_seg(tokens[st : st + step])
        else:
            _score_seg(tokens)

        el = time.perf_counter() - t0
        sb = float(sum(per_tok_bits))
        qb = float(sum(per_tok_qbits))
        eb_bytes = int(math.ceil(qb / 8.0)) + _STREAM_FB_HEADER_SIZE + 2
        mbpt = sb / max(1, n_tok)
        out: dict[str, Any] = {
            "version": 2,
            "mode": cfg.mode,
            "n_tokens": n_tok,
            "raw_bytes": int(raw_bytes_len) if raw_bytes_len is not None else None,
            "shannon_bits": round(sb, 3),
            "shannon_bytes": round(sb / 8.0, 2),
            "quant_cdf_bits": round(qb, 3),
            "est_compressed_bytes": eb_bytes,
            "bits_per_token": round(mbpt, 4),
            "ppl": round(math.exp(min(20.0, mbpt * math.log(2.0))), 4),
            "folds": ctrl.folds,
            "resets": ctrl.resets,
            "fixed_kv_mb": round(ctrl.max_kv_bytes / (1024 ** 2), 3),
            "elapsed_s": round(el, 3),
            "tok_per_s": round(n_tok / max(1e-6, el), 1),
            "final_temperature": round(tm.temperature, 5) if tm is not None else 1.0,
            "suffix_mixer_stats": mm.stats() if mm is not None else None,
            "cache_bias_stats": cm.stats() if cm is not None else None,
            "ttt_stats": ttt.stats() if ttt is not None else None,
        }
        if raw_bytes_len is not None and raw_bytes_len > 0:
            out["compression_ratio"] = round(raw_bytes_len / max(1, eb_bytes), 4)
            out["bits_per_byte"] = round(8.0 * eb_bytes / raw_bytes_len, 4)
        if tail_window_tokens > 0 and n_tok >= tail_window_tokens:
            tb = float(sum(per_tok_bits[-tail_window_tokens:]))
            tqb = float(sum(per_tok_qbits[-tail_window_tokens:]))
            out["tail_window_tokens"] = int(tail_window_tokens)
            out["tail_shannon_bytes"] = round(tb / 8.0, 2)
            out["tail_bits_per_token"] = round(tb / tail_window_tokens, 4)
            out["tail_ppl"] = round(math.exp(min(20.0, (tb / tail_window_tokens) * math.log(2.0))), 4)
            out["tail_est_bytes"] = int(math.ceil(tqb / 8.0))
        return out

    class Qwen35O1ArithmeticCoderV2:  # type: ignore[no-redef]
        def __init__(self, model: Any, tokenizer: Any, *, kv_bank: Any | None = None, kv_cfg: StreamingKVConfig | None = None, v2_cfg: CompressionV2Config | None = None, freq_bits: int = DEFAULT_FREQ_BITS, is_hybrid_qwen35: bool = True) -> None:
            self.model = model
            self.tokenizer = tokenizer
            self.kv_bank = kv_bank
            self.kv_cfg = kv_cfg or StreamingKVConfig(mode="o1_salience_v2_dedup" if kv_bank is not None else "full_kv")
            self.v2_cfg = v2_cfg or CompressionV2Config()
            self.freq_bits = int(freq_bits)
            self.is_hybrid_qwen35 = bool(is_hybrid_qwen35)
            bos = getattr(tokenizer, "bos_token_id", None)
            if bos is None:
                bos = getattr(tokenizer, "eos_token_id", None)
            self.bos_token_id = int(bos) if isinstance(bos, int) and bos >= 0 else 0

        def compress_text(self, text: str) -> tuple[bytes, dict[str, Any]]:
            rb = text.encode("utf-8")
            bs, st = compress_token_stream_lossless_v2(self.model, self.tokenizer.encode(text, add_special_tokens=False), kv_cfg=self.kv_cfg, kv_bank=self.kv_bank, v2_cfg=self.v2_cfg, bos_token_id=self.bos_token_id, freq_bits=self.freq_bits, is_hybrid_qwen35=self.is_hybrid_qwen35)
            st["raw_bytes"] = len(rb)
            st["compression_ratio"] = round(len(rb) / max(1, len(bs)), 4)
            st["bits_per_byte"] = round(8.0 * len(bs) / max(1, len(rb)), 4)
            return bs, st

        def decompress_text(self, bitstream: bytes) -> tuple[str, dict[str, Any]]:
            tids, st = decompress_token_stream_lossless_v2(self.model, bitstream, kv_cfg=self.kv_cfg, kv_bank=self.kv_bank, v2_cfg=self.v2_cfg, is_hybrid_qwen35=self.is_hybrid_qwen35)
            txt = self.tokenizer.decode(tids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            return txt, st


# ---------------------------------------------------------------------------
# Constants, Provenance Guards & Atomic JSON Writer
# ---------------------------------------------------------------------------

QWEN35_NUM_FULL_LAYERS = 8
QWEN35_NUM_KV_HEADS = 4
QWEN35_HEAD_DIM = 256

# Exact Stage 2b unseen 8k eval record IDs (rows 0..40 of data/authentic_mix.jsonl)
STAGE2B_RESERVED_RECORD_IDS: frozenset[str] = frozenset({
    "neg-42-540", "cf-2244", "authmath-3343", "authmath-3397",
    "cf-908", "cf-1289", "logic-42-501", "authmath-1203",
    "authmath-3078", "authmath-389", "authmath-2366", "authmath-333",
    "authmath-2374", "arith-42-298", "authmath-3134", "authmath-2101",
    "logicmc-42-234", "cf-1874", "cf-253", "comp-42-151", "cf-333",
    "cf-1419", "cf-1030", "logicmc-42-647", "cf-305",
    "cf-757", "cf-947", "cf-2180",
    "logic-42-664", "arith-42-634", "authmath-3115", "authmath-3390",
    "neg-42-491", "cf-2450", "logicmc-42-283", "authmath-59",
    "authmath-1863", "authmath-1049", "authmath-2738", "cf-1197",
    "authmath-997",
})

ALLOWED_PROSE_CATEGORIES: frozenset[str] = frozenset({
    "authentic_math",
    "codeforces",
    "authentic_science",
})

FORBIDDEN_NEEDLE_SUBSTRINGS: tuple[str, ...] = (
    "CRITICAL VAULT",
    "override passcode",
    "secret override",
    "ABL-",
    "B1N-",
    "OMEGA-",
    "ORION-",
    "SIGMA-",
    "ARCHIVE NOTE:",
    "PROTOCOL RECORD:",
    "LEMMA BOX:",
    "AUDIT ENTRY:",
    "UUID REGISTRY RECORD",
    "SECURITY ENTRY",
    "pricing_engine.py",
    "compute_fee",
    "Division Borealis",
    "Division Australis",
    "SAFETY DIRECTIVE 7A",
    "AMENDMENT 7B",
    "Valve V-4",
)

# Train vs Eval JSON Telemetry strictly disjoint service namespaces
TRAIN_JSON_SERVICES: tuple[str, ...] = (
    "batch-ingest",
    "model-trainer",
    "checkpoint-sync",
    "metric-aggregator",
    "queue-worker",
    "shard-planner",
)
EVAL_JSON_SERVICES: tuple[str, ...] = (
    "auth-gateway",
    "billing-ledger",
    "order-router",
    "inventory-cache",
    "fraud-scorer",
    "webhook-dispatcher",
    "search-ranker",
    "cdn-edge",
)

# Strictly held-out Eval LaTeX/MD files (NEVER included in Part 1 training!)
EVAL_LATEX_DOC_RELPATHS: tuple[str, ...] = (
    "paper/beyond_kv_cache.tex",
    "paper_b/paper_b_learned_o1_kv.tex",
    "paper_a/paper/paper_a_hybrid_kv_svd.tex",
    "paper/beyond_kv_cache.md",
    "paper_b/paper_b_learned_o1_kv.md",
    "paper_a/paper/paper_a_hybrid_kv_svd.md",
)

# Deterministic fallback technical fillers (for long_range_crossref_24k if needed)
_FALLBACK_TECH_FILLERS: tuple[str, ...] = (
    "Distributed consensus protocols balance state replication latency against fault tolerance across heterogeneous network topologies.",
    "Floating-point accumulation in low-precision matrix kernels benefits from periodic compensated summation and channel-wise scaling.",
    "Streaming telemetry pipelines apply bounded ring buffers and deterministic backpressure to preserve tail latency guarantees.",
    "Spectral decomposition of recurrent state transition operators highlights low-rank energy concentration in long-horizon sequences.",
)


def _norm_relpath(path: str, root: str = ROOT) -> str:
    return os.path.relpath(os.path.abspath(path), os.path.abspath(root)).replace("\\", "/")


def _find_forbidden_needle_matches(text: str) -> list[str]:
    low = text.lower()
    return [m for m in FORBIDDEN_NEEDLE_SUBSTRINGS if m.lower() in low]


def _extract_record_text(obj: dict[str, Any], *, include_system: bool = False) -> str:
    txt = obj.get("text") or obj.get("prompt") or ""
    if txt:
        return str(txt)
    msgs = obj.get("messages", [])
    parts = []
    for m in msgs:
        if (not include_system) and str(m.get("role", "")) == "system":
            continue
        c = str(m.get("content", "")).strip()
        if c:
            parts.append(c)
    return "\n\n".join(parts)


def _save_merged_atomic(path: str, key: str, payload: Any) -> None:
    """Atomically merge `key -> payload` into JSON file at `path` via temp file + `fsync` + `os.replace`."""
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    obj: dict[str, Any] = {}
    if os.path.exists(abs_path):
        try:
            with open(abs_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                obj = loaded
        except Exception:
            obj = {}
    obj[key] = payload
    obj["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp_path = f"{abs_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, abs_path)


# ---------------------------------------------------------------------------
# Extended Classical Baselines (`gzip -9`, `bz2 -9`, `lzma -9`, + auto `zstd -19` & `brotli -11`)
# ---------------------------------------------------------------------------


def benchmark_classical_compressors_extended(raw_bytes: bytes) -> dict[str, Any]:
    """Benchmark `gzip -9`, `bz2 -9`, `lzma -9`, plus auto-detected `zstd -19` and `brotli -11`."""
    res = benchmark_classical_compressors(raw_bytes)
    n_raw = max(1, len(raw_bytes))

    if _brotli is not None:
        t0 = time.perf_counter()
        comp = _brotli.compress(raw_bytes, quality=11)
        enc_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        dec = _brotli.decompress(comp)
        dec_ms = (time.perf_counter() - t1) * 1000.0
        assert dec == raw_bytes, "brotli_11 round-trip mismatch!"
        res["brotli_11"] = {
            "available": True,
            "compressed_bytes": len(comp),
            "compression_ratio": round(n_raw / max(1, len(comp)), 4),
            "bits_per_byte": round(8.0 * len(comp) / n_raw, 4),
            "encode_ms": round(enc_ms, 3),
            "decode_ms": round(dec_ms, 3),
            "bit_exact": True,
        }
    else:
        res["brotli_11"] = {"available": False}

    # Summarize best available classical baseline
    avail = []
    for cname in ("gzip_9", "bz2_9", "lzma_9", "zstd_19", "brotli_11"):
        entry = res.get(cname, {})
        if isinstance(entry, dict) and entry.get("available"):
            avail.append((int(entry["compressed_bytes"]), cname, entry))
    if avail:
        avail.sort(key=lambda x: x[0])
        _, best_name, best_ent = avail[0]
        res["best_classical"] = {
            "codec": best_name,
            "compressed_bytes": int(best_ent["compressed_bytes"]),
            "compression_ratio": float(best_ent["compression_ratio"]),
            "bits_per_byte": float(best_ent["bits_per_byte"]),
        }
    return res


# ---------------------------------------------------------------------------
# Bijective Arbitrary-Binary Byte <-> Token Codec (for Random Binary Inputs)
# ---------------------------------------------------------------------------


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class ByteTokenCodec:
    """Lossless bijective 1-to-1 mapping between raw bytes `0..255` and 256 unique single-token IDs.

    Allows any LLM (Qwen3.5 byte-level BPE or CPU mock LM) to score and arithmetic-code arbitrary
    non-UTF-8 binary data (e.g. `incompressible_random_8kb`) with zero UTF-8 corruption!
    """

    def __init__(self, tokenizer: Any | None = None) -> None:
        self.mode: str = "direct_byte_id"
        self.byte_to_tok: list[int] = list(range(256))
        self.tok_to_byte: dict[int, int] = {b: b for b in range(256)}

        if tokenizer is not None and hasattr(tokenizer, "convert_tokens_to_ids"):
            b2u = _gpt2_bytes_to_unicode()
            unk_id = getattr(tokenizer, "unk_token_id", None)
            cand: list[int] = []
            ok = True
            for b in range(256):
                tid = tokenizer.convert_tokens_to_ids(b2u[b])
                if not isinstance(tid, int) or tid < 0 or (unk_id is not None and tid == unk_id):
                    ok = False
                    break
                cand.append(int(tid))
            if ok and len(set(cand)) == 256:
                self.mode = "bpe_byte_tokens"
                self.byte_to_tok = cand
                self.tok_to_byte = {tid: b for b, tid in enumerate(cand)}

        # Hard self-test of complete 256-byte bijectivity
        probe = bytes(range(256))
        assert self.decode_bytes(self.encode_bytes(probe)) == probe, "ByteTokenCodec bijectivity failed!"

    def encode_bytes(self, raw_bytes: bytes) -> list[int]:
        tbl = self.byte_to_tok
        return [tbl[b] for b in raw_bytes]

    def decode_bytes(self, token_ids: Sequence[int]) -> bytes:
        inv = self.tok_to_byte
        out = bytearray(len(token_ids))
        for i, tid in enumerate(token_ids):
            t = int(tid)
            if t not in inv:
                raise ValueError(f"Token ID {t} is not in ByteTokenCodec vocabulary")
            out[i] = inv[t]
        return bytes(out)


# ---------------------------------------------------------------------------
# Adaptive Incompressibility Guard (`AdaptiveRawFallbackWrapper`)
# ---------------------------------------------------------------------------


class AdaptiveRawFallbackWrapper:
    """Adaptive Incompressibility Guard preventing worst-case expansion on high-entropy data.

    Wire format (1-byte header + payload):
      - `0x00` (`FLAG_RAW_PASSTHROUGH`): followed by verbatim `raw_bytes` (`len == raw_size + 1`).
      - `0x01` (`FLAG_NEURAL_COMPRESSED`): followed by neural compressed bitstream (`len < raw_size + 1`).

    Rule:
      If `len(neural_bytes) >= len(raw_bytes)`, falls back cleanly to `0x00 + raw_bytes` so the
      worst-case expansion on ANY incompressible input (e.g. `8,192` random bytes, Shannon entropy
      `8.000 bits/byte`) is STRICTLY `+1 byte` (`+0.012%` on `8,192 B`)!
    """

    FLAG_RAW_PASSTHROUGH: int = 0x00
    FLAG_NEURAL_COMPRESSED: int = 0x01

    @classmethod
    def wrap_payload(
        cls,
        raw_bytes: bytes,
        neural_bytes: bytes,
        *,
        neural_meta: dict[str, Any] | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Wrap `(raw_bytes, neural_bytes)` with the 1-byte adaptive incompressibility guard."""
        n_raw = len(raw_bytes)
        n_neural = len(neural_bytes)
        use_fallback = n_neural >= n_raw
        if use_fallback:
            archive = bytes([cls.FLAG_RAW_PASSTHROUGH]) + raw_bytes
            header_flag = cls.FLAG_RAW_PASSTHROUGH
        else:
            archive = bytes([cls.FLAG_NEURAL_COMPRESSED]) + neural_bytes
            header_flag = cls.FLAG_NEURAL_COMPRESSED

        n_arch = len(archive)
        expansion_bytes = n_arch - n_raw
        denom = max(1, n_raw)
        shannon_bits = float(neural_meta.get("shannon_bits", n_neural * 8.0)) if neural_meta else float(n_neural * 8.0)

        stats: dict[str, Any] = {
            "raw_bytes": n_raw,
            "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "header_flag": header_flag,
            "header_mode": "raw_passthrough" if use_fallback else "neural_compressed",
            "used_raw_fallback": bool(use_fallback),
            "raw_neural_bytes": n_neural,
            "raw_neural_shannon_bits": round(shannon_bits, 3),
            "raw_neural_bits_per_byte": round(8.0 * n_neural / denom, 4),
            "raw_neural_compression_ratio": round(n_raw / max(1, n_neural), 4),
            "guarded_archive_bytes": n_arch,
            "guarded_bits_per_byte": round(8.0 * n_arch / denom, 4),
            "guarded_compression_ratio": round(n_raw / max(1, n_arch), 4),
            "expansion_bytes": expansion_bytes,
            "expansion_pct": round(100.0 * expansion_bytes / denom, 4),
        }
        if neural_meta:
            stats["neural_encode_meta"] = neural_meta
        return archive, stats

    @classmethod
    def compress(
        cls,
        raw_bytes: bytes,
        neural_encode_fn: Callable[[bytes], tuple[bytes, dict[str, Any]]],
    ) -> tuple[bytes, dict[str, Any]]:
        """Run `neural_encode_fn(raw_bytes)` and apply the 1-byte raw-passthrough guard."""
        t0 = time.perf_counter()
        neural_bytes, enc_meta = neural_encode_fn(raw_bytes)
        archive, stats = cls.wrap_payload(raw_bytes, neural_bytes, neural_meta=enc_meta)
        stats["total_encode_s"] = round(time.perf_counter() - t0, 4)
        return archive, stats

    @classmethod
    def decompress(
        cls,
        archive_bytes: bytes,
        neural_decode_fn: Callable[[bytes], tuple[bytes, dict[str, Any]]],
    ) -> tuple[bytes, dict[str, Any]]:
        """Inspect 1-byte guard header and restore exact `raw_bytes`."""
        t0 = time.perf_counter()
        if len(archive_bytes) < 1:
            raise ValueError("AdaptiveRawFallbackWrapper archive is empty (missing 1-byte header)")
        flag = archive_bytes[0]
        body = archive_bytes[1:]
        if flag == cls.FLAG_RAW_PASSTHROUGH:
            dec_bytes = body
            meta: dict[str, Any] = {
                "header_flag": cls.FLAG_RAW_PASSTHROUGH,
                "header_mode": "raw_passthrough",
                "used_raw_fallback": True,
                "decompressed_bytes": len(dec_bytes),
                "decompressed_sha256": hashlib.sha256(dec_bytes).hexdigest(),
                "total_decode_s": round(time.perf_counter() - t0, 6),
            }
            return dec_bytes, meta
        if flag == cls.FLAG_NEURAL_COMPRESSED:
            dec_bytes, dec_meta = neural_decode_fn(body)
            meta = {
                "header_flag": cls.FLAG_NEURAL_COMPRESSED,
                "header_mode": "neural_compressed",
                "used_raw_fallback": False,
                "decompressed_bytes": len(dec_bytes),
                "decompressed_sha256": hashlib.sha256(dec_bytes).hexdigest(),
                "neural_decode_meta": dec_meta,
                "total_decode_s": round(time.perf_counter() - t0, 4),
            }
            return dec_bytes, meta
        raise ValueError(f"Unknown AdaptiveRawFallbackWrapper header flag: 0x{flag:02x}")

    @classmethod
    def guard_streaming_estimate(
        cls,
        raw_bytes_len: int,
        neural_est_bytes: int,
        neural_shannon_bits: float,
    ) -> dict[str, Any]:
        """Compute guarded archive size & expansion metrics from fast streaming code-length estimates."""
        n_raw = max(1, int(raw_bytes_len))
        n_neural = int(neural_est_bytes)
        use_fallback = n_neural >= n_raw
        guarded_bytes = (n_raw + 1) if use_fallback else (n_neural + 1)
        expansion_bytes = guarded_bytes - n_raw
        return {
            "raw_neural_est_bytes": n_neural,
            "raw_neural_shannon_bits": round(float(neural_shannon_bits), 3),
            "raw_neural_shannon_bpb": round(float(neural_shannon_bits) / n_raw, 4),
            "raw_neural_bits_per_byte": round(8.0 * n_neural / n_raw, 4),
            "raw_neural_compression_ratio": round(n_raw / max(1, n_neural), 4),
            "used_raw_fallback": bool(use_fallback),
            "guarded_archive_bytes": guarded_bytes,
            "guarded_bits_per_byte": round(8.0 * guarded_bytes / n_raw, 4),
            "guarded_compression_ratio": round(n_raw / max(1, guarded_bytes), 4),
            "guarded_expansion_bytes": expansion_bytes,
            "guarded_expansion_pct": round(100.0 * expansion_bytes / n_raw, 4),
        }


# ---------------------------------------------------------------------------
# Deterministic Structured Telemetry, CSV & Incompressible Random Generators
# ---------------------------------------------------------------------------


def build_incompressible_random_bytes(
    n_bytes: int = 8192,
    seed_label: bytes = b"track_c2c_incompressible_sha256_v1",
) -> bytes:
    """Generate `n_bytes` cryptographically pseudo-random bytes via counter-mode SHA-256 (H = 8.000 bpb)."""
    out = bytearray()
    ctr = 0
    while len(out) < n_bytes:
        out.extend(hashlib.sha256(seed_label + struct.pack("<Q", ctr)).digest())
        ctr += 1
    return bytes(out[:n_bytes])


def compute_empirical_byte_entropy(raw_bytes: bytes) -> float:
    """Empirical 0th-order Shannon byte entropy in bits/byte (max 8.0000)."""
    n = len(raw_bytes)
    if n == 0:
        return 0.0
    counts = [0] * 256
    for b in raw_bytes:
        counts[b] += 1
    h = 0.0
    inv_n = 1.0 / float(n)
    for c in counts:
        if c > 0:
            p = c * inv_n
            h -= p * math.log2(p)
    return round(h, 4)


def _generate_train_json_telemetry_records(
    *,
    n_records: int = 400,
    seed: int = 202501,
) -> tuple[list[str], dict[str, Any]]:
    """Deterministic TRAIN-only structured JSON/telemetry records (strictly disjoint from Eval JSON)."""
    rng = random.Random(seed)
    services = list(TRAIN_JSON_SERVICES)
    phases = ("warmup", "steady", "checkpoint", "flush", "compact")
    regions = ("tr-east-1", "tr-west-2", "tr-central-3")
    lines: list[str] = []
    uuids: list[str] = []
    used_services: set[str] = set()

    for idx in range(n_records):
        svc = services[idx % len(services)]
        used_services.add(svc)
        uid = f"1100{idx:04x}-{rng.randint(0x1000, 0x9FFF):04x}-4100-8{rng.randint(0x100, 0x9FF):03x}-{rng.randint(0x100000000000, 0x9FFFFFFFFFFF):012x}"
        uuids.append(uid)
        day = 1 + (idx % 28)
        month = 1 + ((idx // 28) % 6)  # 2025-01 .. 2025-06 (eval is 2026-07..12)
        hour = (idx * 3) % 24
        minute = (idx * 7) % 60
        sec = (idx * 13) % 60
        rec = {
            "job_event_id": uid,
            "ts_utc": f"2025-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{sec:02d}Z",
            "train_service": svc,
            "train_cluster": regions[idx % len(regions)],
            "worker_host": f"tr-node-{(idx % 32):02d}.internal",
            "pipeline_phase": phases[idx % len(phases)],
            "shard_metrics": {
                "shard_id": idx % 64,
                "records_ingested": 2048 + (idx % 17) * 128,
                "bytes_written": 65536 + (idx % 23) * 4096,
                "queue_depth": idx % 19,
                "cpu_util_pct": round(35.0 + rng.uniform(0.0, 52.0), 2),
                "mem_rss_mb": 1420 + (idx % 11) * 64,
            },
            "checkpoint_state": {
                "step": 1000 + idx * 10,
                "loss_ema": round(1.85 - 0.001 * (idx % 300) + rng.uniform(-0.02, 0.02), 4),
                "synced": (idx % 9) != 0,
            },
        }
        lines.append(json.dumps(rec, separators=(",", ":")))

    return lines, {
        "namespace": "train_batch_telemetry",
        "seed": seed,
        "services": sorted(used_services),
        "uuids": uuids,
        "n_records": len(lines),
    }


def build_eval_structured_json_logs(
    tok: Any,
    *,
    target_tokens: int = 24576,
    seed: int = 202609,
) -> tuple[str, list[int], dict[str, Any]]:
    """Part 2 Corpus #3 (`structured_json_logs_24k`): Realistic multi-service production JSON API telemetry/audit logs."""
    rng = random.Random(seed)
    services = list(EVAL_JSON_SERVICES)
    endpoints = {
        "auth-gateway": ("/api/v3/oauth/token", "/api/v3/session/verify", "/api/v3/keys/rotate"),
        "billing-ledger": ("/api/v3/invoices/post", "/api/v3/credits/apply", "/api/v3/ledger/reconcile"),
        "order-router": ("/api/v3/orders/create", "/api/v3/orders/dispatch", "/api/v3/orders/cancel"),
        "inventory-cache": ("/api/v3/sku/reserve", "/api/v3/sku/release", "/api/v3/sku/snapshot"),
        "fraud-scorer": ("/api/v3/risk/evaluate", "/api/v3/risk/feedback", "/api/v3/rules/sync"),
        "webhook-dispatcher": ("/api/v3/hooks/deliver", "/api/v3/hooks/retry", "/api/v3/hooks/ack"),
        "search-ranker": ("/api/v3/query/rank", "/api/v3/index/refresh", "/api/v3/suggest/top"),
        "cdn-edge": ("/api/v3/edge/purge", "/api/v3/edge/origin", "/api/v3/edge/health"),
    }
    methods = ("POST", "GET", "PUT", "PATCH")
    status_pool = (200, 200, 200, 200, 201, 204, 304, 400, 401, 404, 429, 502, 503)
    dcs = ("prod-us-va-1", "prod-eu-de-2", "prod-ap-jp-1", "prod-us-or-2")
    tenants = tuple(f"org_{100 + i:03d}" for i in range(24))

    all_ids: list[int] = []
    uuids: list[str] = []
    used_services: set[str] = set()
    n_records = 0
    idx = 0

    while len(all_ids) < target_tokens:
        svc = services[idx % len(services)]
        used_services.add(svc)
        ep = endpoints[svc][idx % len(endpoints[svc])]
        req_uuid = f"9900{idx:04x}-{rng.randint(0xA000, 0xFFFF):04x}-4900-a{rng.randint(0x100, 0xFFF):03x}-{rng.randint(0xA00000000000, 0xFFFFFFFFFFFF):012x}"
        trace_id = f"trc99-{idx:05d}-{rng.randint(100000, 999999)}"
        uuids.append(req_uuid)
        month = 7 + ((idx // 30) % 6)  # 2026-07 .. 2026-12 (disjoint from train 2025-01..06)
        day = 1 + (idx % 28)
        hour = (idx * 5) % 24
        minute = (idx * 11) % 60
        sec = (idx * 17) % 60
        ms = rng.randint(0, 999)
        status = status_pool[rng.randint(0, len(status_pool) - 1)]
        lat_ms = round(rng.uniform(1.8, 42.5) if status < 400 else rng.uniform(45.0, 480.0), 2)

        record = {
            "schema_ver": "audit.v3",
            "timestamp": f"2026-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{sec:02d}.{ms:03d}Z",
            "event_uuid": req_uuid,
            "trace_id": trace_id,
            "service": svc,
            "datacenter": dcs[idx % len(dcs)],
            "tenant_id": tenants[idx % len(tenants)],
            "http": {
                "method": methods[idx % len(methods)],
                "path": ep,
                "status_code": status,
                "latency_ms": lat_ms,
                "req_bytes": 180 + (idx % 15) * 64,
                "resp_bytes": 512 + (idx % 21) * 128,
            },
            "audit": {
                "actor": f"svc_account_{(idx % 12):02d}",
                "rate_limit_remaining": max(0, 1000 - (idx * 19) % 1000),
                "cache_hit": (status == 200 and (idx % 3 != 0)),
                "retry_count": 0 if status < 500 else (1 + (idx % 3)),
                "tags": [svc, dcs[idx % len(dcs)], "ok" if status < 400 else "degraded"],
            },
        }
        line = json.dumps(record, separators=(",", ":")) + "\n"
        ids = tok.encode(line, add_special_tokens=False)
        need = target_tokens - len(all_ids)
        if len(ids) >= need:
            all_ids.extend(ids[:need])
            n_records += 1
            break
        all_ids.extend(ids)
        n_records += 1
        idx += 1

    text = tok.decode(all_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return text, all_ids, {
        "namespace": "prod_api_audit",
        "seed": seed,
        "services": sorted(used_services),
        "uuids": uuids,
        "n_records": n_records,
        "n_tokens": len(all_ids),
    }


def build_eval_tabular_csv_metrics(
    tok: Any,
    *,
    target_tokens: int = 24576,
    seed: int = 202611,
) -> tuple[str, list[int], dict[str, Any]]:
    """Part 2 Corpus #5 (`tabular_csv_metrics_24k`): Realistic multi-column numeric/categorical CSV telemetry."""
    rng = random.Random(seed)
    header = (
        "timestamp_iso,cluster,region,gpu_sku,run_id,model_family,precision,"
        "seq_len,batch_size,kv_budget_mb,ttft_ms,decode_tok_s,peak_vram_mb,"
        "loss_nll,ppl,power_w,temp_c,status\n"
    )
    clusters = ("hpc-alpha", "hpc-beta", "hpc-gamma", "hpc-delta")
    regions = ("us-east", "us-west", "eu-central", "ap-northeast")
    skus = ("RTX4070-8GB", "RTX4090-24GB", "L40S-48GB", "H100-80GB")
    models = ("qwen35-4b-hybrid", "qwen35-9b-hybrid", "llama3-8b-dense", "gemma3-4b-dense")
    precs = ("bf16", "w4a16-marlin", "fp8-e4m3")
    seq_lens = (4096, 8192, 16384, 32768, 65536)
    statuses = ("PASS", "PASS", "PASS", "PASS", "PASS", "PASS", "THROTTLED", "WARN_VRAM")

    all_ids = tok.encode(header, add_special_tokens=False)
    n_rows = 0
    idx = 0
    while len(all_ids) < target_tokens:
        cl = clusters[idx % len(clusters)]
        reg = regions[idx % len(regions)]
        sku = skus[(idx // 4) % len(skus)]
        mf = models[(idx // 2) % len(models)]
        pr = precs[idx % len(precs)]
        sl = seq_lens[idx % len(seq_lens)]
        bsz = 1 if sl >= 16384 else (2 if sl >= 8192 else 4)
        kv_mb = 22.0 if "hybrid" in mf else round(sl * 0.032, 1)
        ttft = round((sl / 1024.0) * (18.5 if "hybrid" in mf else 31.2) + rng.uniform(-2.0, 3.5), 2)
        dec_tps = round((62.0 if "hybrid" in mf else 41.0) - 0.00015 * sl + rng.uniform(-1.8, 1.8), 2)
        vram = round(2950.0 + kv_mb * 1.4 + rng.uniform(-15.0, 40.0), 1)
        nll = round(1.08 + 0.04 * (idx % 5) - 0.000001 * sl + rng.uniform(-0.015, 0.015), 4)
        ppl = round(math.exp(nll), 4)
        pwr = round(115.0 + (idx % 7) * 14.5 + rng.uniform(-4.0, 4.0), 1)
        temp = round(54.0 + (pwr - 115.0) * 0.19 + rng.uniform(-1.2, 1.2), 1)
        st = statuses[rng.randint(0, len(statuses) - 1)]
        day = 1 + (idx % 28)
        hour = (idx // 60) % 24
        minute = idx % 60
        row = (
            f"2026-10-{day:02d}T{hour:02d}:{minute:02d}:00Z,{cl},{reg},{sku},"
            f"exp_{2600 + (idx // 12):04d}_{idx % 12:02d},{mf},{pr},"
            f"{sl},{bsz},{kv_mb:.1f},{ttft:.2f},{dec_tps:.2f},{vram:.1f},"
            f"{nll:.4f},{ppl:.4f},{pwr:.1f},{temp:.1f},{st}\n"
        )
        ids = tok.encode(row, add_special_tokens=False)
        need = target_tokens - len(all_ids)
        if len(ids) >= need:
            all_ids.extend(ids[:need])
            n_rows += 1
            break
        all_ids.extend(ids)
        n_rows += 1
        idx += 1

    text = tok.decode(all_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return text, all_ids, {
        "seed": seed,
        "columns": header.strip().split(","),
        "n_columns": len(header.strip().split(",")),
        "n_rows": n_rows,
        "n_tokens": len(all_ids),
    }


# ---------------------------------------------------------------------------
# Strict Zero-Overlap Part 1 Multi-Domain Training Corpus Builder (64 x 2,048t)
# ---------------------------------------------------------------------------


def _discover_python_script_pools(root: str = ROOT) -> tuple[list[str], list[str]]:
    """Deterministic strict 2-way split of `research_archive/scripts/*.py` (even=train, odd=eval)."""
    py_glob = os.path.join(root, "research_archive", "scripts", "*.py")
    all_py = sorted(
        (_norm_relpath(p, root) for p in glob.glob(py_glob) if os.path.isfile(p) and os.path.getsize(p) >= 512)
    )
    train_pool = [p for i, p in enumerate(all_py) if i % 2 == 0]
    eval_pool = [p for i, p in enumerate(all_py) if i % 2 == 1]
    assert set(train_pool).isdisjoint(set(eval_pool))
    return train_pool, eval_pool


def _discover_latex_md_pools(root: str = ROOT) -> tuple[list[str], list[str]]:
    """Deterministic strict 2-way split of repo LaTeX/scientific markdown documents."""
    eval_set = {_norm_relpath(os.path.join(root, rel), root) for rel in EVAL_LATEX_DOC_RELPATHS}
    eval_pool = [
        _norm_relpath(os.path.join(root, rel), root)
        for rel in EVAL_LATEX_DOC_RELPATHS
        if os.path.isfile(os.path.join(root, rel))
    ]
    train_globs = (
        os.path.join(root, "paper_c", "*.tex"),
        os.path.join(root, "paper_c", "*.md"),
        os.path.join(root, "docs", "*.md"),
        os.path.join(root, "research_archive", "memos", "*.md"),
        os.path.join(root, "research_archive", "misc", "stopper_lab", "**", "*.md"),
    )
    train_pool = sorted({
        _norm_relpath(p, root)
        for g in train_globs
        for p in glob.glob(g, recursive=True)
        if os.path.isfile(p) and _norm_relpath(p, root) not in eval_set
    })
    assert set(train_pool).isdisjoint(set(eval_pool))
    return train_pool, eval_pool


def build_compression_optimal_train_chunks(
    tok: Any,
    *,
    root: str = ROOT,
    data_path: str | None = None,
    chunks_per_domain: int = 16,
    target_toks: int = 2048,
    min_prose_start_row: int = 400,
    excluded_prose_record_ids: set[str] | frozenset[str] | None = None,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Build `64` strictly held-out-disjoint `2,048t` training chunks spanning `4` real file types:
      1. `16` authentic prose chunks (`data/authentic_mix.jsonl` rows `>= 400`, strictly `>= 128` & disjoint!)
      2. `16` Python source chunks (even-indexed `research_archive/scripts/*.py`)
      3. `16` structured JSON/telemetry chunks (train-only telemetry namespace + `data/*.manifest.json`)
      4. `16` LaTeX/scientific markdown chunks (`paper_c/`, `docs/`, `research_archive/memos/`, `stopper_lab/`)
    """
    if min_prose_start_row < 128:
        raise ValueError(f"min_prose_start_row={min_prose_start_row} must be >= 128")
    mix_path = data_path or os.path.join(root, "data", "authentic_mix.jsonl")
    reserved_ids = set(STAGE2B_RESERVED_RECORD_IDS)
    if excluded_prose_record_ids:
        reserved_ids.update(excluded_prose_record_ids)

    n_per = int(chunks_per_domain)
    L = int(target_toks)
    all_chunks: list[torch.Tensor] = []
    chunk_domains: list[str] = []

    # ---- Domain 1: Authentic Prose (16 x 2,048t, rows >= min_prose_start_row) ----
    prose_chunks: list[torch.Tensor] = []
    prose_rids: list[str] = []
    prose_rows: list[int] = []
    prose_cats: dict[str, int] = {}
    buf_ids: list[int] = []
    buf_rids: list[str] = []
    buf_rows: list[int] = []

    with open(mix_path, "r", encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            if not line.strip() or row_idx < min_prose_start_row:
                continue
            obj = json.loads(line)
            rid = str(obj.get("id", f"row-{row_idx}"))
            if rid in reserved_ids:
                continue
            cat = str(obj.get("category", ""))
            origin = str(obj.get("meta", {}).get("origin", ""))
            if (cat not in ALLOWED_PROSE_CATEGORIES) or ("synthetic" in origin.lower()):
                continue
            txt = _extract_record_text(obj, include_system=False)
            if not txt or _find_forbidden_needle_matches(txt):
                continue
            ids = tok.encode(txt + "\n\n", add_special_tokens=False)
            if not ids:
                continue
            buf_ids.extend(ids)
            buf_rids.append(rid)
            buf_rows.append(row_idx)
            prose_cats[cat] = prose_cats.get(cat, 0) + 1
            if len(buf_ids) >= L:
                prose_chunks.append(torch.tensor([buf_ids[:L]], dtype=torch.long))
                prose_rids.extend(buf_rids)
                prose_rows.extend(buf_rows)
                buf_ids, buf_rids, buf_rows = [], [], []
                if len(prose_chunks) >= n_per:
                    break

    if len(prose_chunks) < n_per:
        raise RuntimeError(f"Only assembled {len(prose_chunks)}/{n_per} prose train chunks from {mix_path}")
    all_chunks.extend(prose_chunks)
    chunk_domains.extend(["prose"] * len(prose_chunks))

    # ---- Domain 2: Repo Python Source Files (16 x 2,048t, strictly even-indexed) ----
    train_py_pool, _ = _discover_python_script_pools(root)
    py_chunks: list[torch.Tensor] = []
    used_py_files: list[str] = []
    buf_ids = []
    for rel in train_py_pool:
        full = os.path.join(root, rel)
        with open(full, "r", encoding="utf-8", errors="ignore") as f:
            src = f.read()
        if _find_forbidden_needle_matches(src):
            continue
        block = f"# FILE: {rel}\n{src}\n\n"
        ids = tok.encode(block, add_special_tokens=False)
        if not ids:
            continue
        used_py_files.append(rel)
        buf_ids.extend(ids)
        while len(buf_ids) >= L and len(py_chunks) < n_per:
            py_chunks.append(torch.tensor([buf_ids[:L]], dtype=torch.long))
            buf_ids = buf_ids[L:]
        if len(py_chunks) >= n_per:
            break

    if len(py_chunks) < n_per:
        raise RuntimeError(f"Only assembled {len(py_chunks)}/{n_per} Python train chunks")
    all_chunks.extend(py_chunks)
    chunk_domains.extend(["python"] * len(py_chunks))

    # ---- Domain 3: Structured JSON / Telemetry (16 x 2,048t, strictly train-only namespace) ----
    json_chunks: list[torch.Tensor] = []
    used_json_files: list[str] = []
    buf_ids = []
    # Include real metadata manifests from data/*.manifest.json first (strictly disjoint from eval)
    for mp in sorted(glob.glob(os.path.join(root, "data", "*.manifest.json"))):
        rel = _norm_relpath(mp, root)
        with open(mp, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        if not txt or _find_forbidden_needle_matches(txt):
            continue
        ids = tok.encode(txt + "\n", add_special_tokens=False)
        if ids:
            used_json_files.append(rel)
            buf_ids.extend(ids)
            while len(buf_ids) >= L and len(json_chunks) < n_per:
                json_chunks.append(torch.tensor([buf_ids[:L]], dtype=torch.long))
                buf_ids = buf_ids[L:]
        if len(json_chunks) >= n_per:
            break

    train_json_lines, train_json_meta = _generate_train_json_telemetry_records(n_records=1200, seed=202501)
    used_json_uuids: list[str] = []
    for rec_idx, jline in enumerate(train_json_lines):
        if len(json_chunks) >= n_per:
            break
        ids = tok.encode(jline + "\n", add_special_tokens=False)
        used_json_uuids.append(train_json_meta["uuids"][rec_idx])
        buf_ids.extend(ids)
        while len(buf_ids) >= L and len(json_chunks) < n_per:
            json_chunks.append(torch.tensor([buf_ids[:L]], dtype=torch.long))
            buf_ids = buf_ids[L:]

    if len(json_chunks) < n_per:
        raise RuntimeError(f"Only assembled {len(json_chunks)}/{n_per} JSON/telemetry train chunks")
    all_chunks.extend(json_chunks)
    chunk_domains.extend(["json_telemetry"] * len(json_chunks))

    # ---- Domain 4: LaTeX / Scientific Markdown Docs (16 x 2,048t, strictly disjoint from eval papers) ----
    train_doc_pool, _ = _discover_latex_md_pools(root)
    doc_chunks: list[torch.Tensor] = []
    used_doc_files: list[str] = []
    buf_ids = []
    for rel in train_doc_pool:
        full = os.path.join(root, rel)
        with open(full, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        if not txt or _find_forbidden_needle_matches(txt):
            continue
        block = f"\n% DOC: {rel}\n{txt}\n\n"
        ids = tok.encode(block, add_special_tokens=False)
        if not ids:
            continue
        used_doc_files.append(rel)
        buf_ids.extend(ids)
        while len(buf_ids) >= L and len(doc_chunks) < n_per:
            doc_chunks.append(torch.tensor([buf_ids[:L]], dtype=torch.long))
            buf_ids = buf_ids[L:]
        if len(doc_chunks) >= n_per:
            break

    if len(doc_chunks) < n_per:
        raise RuntimeError(f"Only assembled {len(doc_chunks)}/{n_per} LaTeX/MD train chunks")
    all_chunks.extend(doc_chunks)
    chunk_domains.extend(["latex_md"] * len(doc_chunks))

    # Interleave deterministically across the 4 domains for balanced optimization
    order = list(range(len(all_chunks)))
    random.Random(20261226).shuffle(order)
    shuffled_chunks = [all_chunks[i] for i in order]
    shuffled_domains = [chunk_domains[i] for i in order]

    provenance: dict[str, Any] = {
        "n_total_chunks": len(shuffled_chunks),
        "chunks_per_domain": n_per,
        "target_toks": L,
        "domain_counts": {
            "prose": len(prose_chunks),
            "python": len(py_chunks),
            "json_telemetry": len(json_chunks),
            "latex_md": len(doc_chunks),
        },
        "chunk_domains": shuffled_domains,
        "min_prose_start_row": int(min_prose_start_row),
        "prose_row_indices": sorted(set(prose_rows)),
        "prose_min_row_actual": min(prose_rows) if prose_rows else None,
        "prose_record_ids": sorted(set(prose_rids)),
        "prose_category_counts": prose_cats,
        "python_files": sorted(set(used_py_files)),
        "json_files": sorted(set(used_json_files)),
        "json_services": train_json_meta["services"],
        "json_uuids": used_json_uuids,
        "latex_md_files": sorted(set(used_doc_files)),
        "verified_zero_needle_strings": True,
        "manifest_sha256": hashlib.sha256(
            json.dumps(
                {
                    "prose": sorted(set(prose_rids)),
                    "py": sorted(set(used_py_files)),
                    "json_files": sorted(set(used_json_files)),
                    "docs": sorted(set(used_doc_files)),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16],
    }
    return shuffled_chunks, provenance


# ---------------------------------------------------------------------------
# Part 2: Deterministic 7-Corpus Eval Suite + Strict Disjointness Verifier
# ---------------------------------------------------------------------------


def _load_authentic_mix_docs_with_provenance(
    tok: Any,
    *,
    data_path: str,
    n_docs: int,
    target_toks: int,
    skip_first: int = 0,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Exact match to `eval_track_b1_frontier45._load_real_prose_docs`, while recording exact row/record provenance."""
    docs: list[list[int]] = []
    buf: list[int] = []
    buf_rids: list[str] = []
    buf_rows: list[int] = []
    used_rids: set[str] = set()
    used_rows: set[int] = set()
    skipped = 0

    with open(data_path, "r", encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            rid = str(obj.get("id", f"row-{row_idx}"))
            txt = obj.get("text") or obj.get("prompt") or ""
            if not txt:
                msgs = obj.get("messages", [])
                txt = "\n".join(str(m.get("content", "")) for m in msgs)
            if not txt:
                continue
            ids = tok.encode(txt + "\n\n", add_special_tokens=False)
            buf.extend(ids)
            buf_rids.append(rid)
            buf_rows.append(row_idx)
            while len(buf) >= target_toks:
                if skipped < skip_first:
                    skipped += 1
                    buf = buf[target_toks:]
                    if not buf:
                        buf_rids, buf_rows = [], []
                    else:
                        # Keep only the last contributing record/row for spillover tracking
                        buf_rids = buf_rids[-1:]
                        buf_rows = buf_rows[-1:]
                    continue
                docs.append(buf[:target_toks])
                used_rids.update(buf_rids)
                used_rows.update(buf_rows)
                buf = buf[target_toks:]
                if not buf:
                    buf_rids, buf_rows = [], []
                else:
                    buf_rids = buf_rids[-1:]
                    buf_rows = buf_rows[-1:]
                if len(docs) >= n_docs:
                    return docs, {
                        "record_ids": sorted(used_rids),
                        "row_indices": sorted(used_rows),
                        "n_docs": len(docs),
                        "target_toks": int(target_toks),
                        "skip_first": int(skip_first),
                    }
    return docs, {
        "record_ids": sorted(used_rids),
        "row_indices": sorted(used_rows),
        "n_docs": len(docs),
        "target_toks": int(target_toks),
        "skip_first": int(skip_first),
    }


def _build_eval_python_codebase(
    tok: Any,
    *,
    root: str = ROOT,
    target_tokens: int = 32768,
) -> tuple[str, list[int], dict[str, Any]]:
    """Part 2 Corpus #2 (`python_codebase_32k`): Strictly held-out odd-indexed `research_archive/scripts/*.py`."""
    _, eval_py_pool = _discover_python_script_pools(root)
    all_ids: list[int] = []
    used_files: list[str] = []
    for rel in eval_py_pool:
        full = os.path.join(root, rel)
        with open(full, "r", encoding="utf-8", errors="ignore") as f:
            src = f.read()
        block = f"# ===== FILE: {rel} =====\n{src}\n\n"
        ids = tok.encode(block, add_special_tokens=False)
        if not ids:
            continue
        used_files.append(rel)
        need = target_tokens - len(all_ids)
        if len(ids) >= need:
            all_ids.extend(ids[:need])
            break
        all_ids.extend(ids)

    text = tok.decode(all_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return text, all_ids, {
        "python_files": sorted(set(used_files)),
        "n_files": len(set(used_files)),
        "n_tokens": len(all_ids),
    }


def _build_eval_latex_math_paper(
    tok: Any,
    *,
    root: str = ROOT,
    target_tokens: int = 24576,
) -> tuple[str, list[int], dict[str, Any]]:
    """Part 2 Corpus #4 (`latex_math_paper_24k`): Scientific LaTeX/markdown prose with equations & tables."""
    _, eval_doc_pool = _discover_latex_md_pools(root)
    all_ids: list[int] = []
    used_files: list[str] = []
    for rel in eval_doc_pool:
        full = os.path.join(root, rel)
        with open(full, "r", encoding="utf-8", errors="ignore") as f:
            src = f.read()
        block = f"% ===== PAPER: {rel} =====\n{src}\n\n"
        ids = tok.encode(block, add_special_tokens=False)
        if not ids:
            continue
        used_files.append(rel)
        need = target_tokens - len(all_ids)
        if len(ids) >= need:
            all_ids.extend(ids[:need])
            break
        all_ids.extend(ids)

    text = tok.decode(all_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return text, all_ids, {
        "latex_md_files": sorted(set(used_files)),
        "n_files": len(set(used_files)),
        "n_tokens": len(all_ids),
    }


def _build_eval_long_range_crossref(
    tok: Any,
    *,
    data_path: str,
    head_tokens: int = 4096,
    mid_tokens: int = 16384,
    tail_tokens: int = 4096,
    seed: int = 202604,
) -> tuple[str, list[int], dict[str, Any]]:
    """Part 2 Corpus #6 (`long_range_crossref_24k`): Exact `4k` schema + `16k` filler + `4k` cross-references."""
    rng = random.Random(seed)
    domains = ["Telemetry", "CryoValve", "OrbitalBus", "PlasmaGrid", "OpticRelay", "NeutronMux", "BioReactor", "AeroServo"]
    units = ["kPa", "mW", "rad/s", "nT", "uSv/h", "mol/L", "dBm", "GHz"]
    schemas: list[dict[str, str]] = []
    head_blocks: list[str] = ["=== SECTION 1: PROTOCOL SCHEMA & REGISTRY DEFINITIONS ===\n"]

    for i in range(36):
        dom = domains[i % len(domains)]
        code = f"{dom[:3].upper()}-{1000 + i * 37}-{rng.choice(['AX', 'BK', 'CM', 'DP', 'EQ', 'FZ'])}"
        endpoint = f"/v2/{dom.lower()}/node_{i:02d}/channel_{rng.randint(10, 99)}"
        field_a = f"{dom.lower()}_flux_{rng.choice(['alpha', 'beta', 'gamma', 'delta'])}"
        field_b = f"threshold_{rng.choice(['nominal', 'critical', 'abort', 'surge'])}_{i:02d}"
        unit = units[i % len(units)]
        magic_hex = f"0x{rng.randint(0x100000, 0xFFFFFF):06X}"
        crc_poly = f"CRC32C-{rng.randint(100, 999)}"
        schemas.append({
            "idx": str(i),
            "dom": dom,
            "code": code,
            "endpoint": endpoint,
            "field_a": field_a,
            "field_b": field_b,
            "unit": unit,
            "magic_hex": magic_hex,
            "crc_poly": crc_poly,
        })
        head_blocks.append(
            f"SCHEMA_DEF[{i:02d}] {dom}FrameSpec (id={code}):\n"
            f"  endpoint: '{endpoint}'\n"
            f"  primary_metric: {field_a} (unit={unit}, magic={magic_hex})\n"
            f"  guard_rail: {field_b} (checksum={crc_poly}, retry_backoff_ms={125 + i * 15})\n"
            f"  invariant: require({field_a} <= {field_b}) else trigger_interlock('{code}', '{endpoint}')\n\n"
        )

    head_ids = tok.encode("".join(head_blocks), add_special_tokens=False)[:head_tokens]

    # Middle 16k: apples-to-apples with Track C-2 (skip_first=12 of 8,192t docs -> strictly < row 300)
    mid_docs, mid_prov = _load_authentic_mix_docs_with_provenance(
        tok, data_path=data_path, n_docs=3, target_toks=8192, skip_first=12
    )
    mid_ids: list[int] = [tid for d in mid_docs for tid in d]
    if len(mid_ids) < mid_tokens:
        filler_txt = "\n".join(_FALLBACK_TECH_FILLERS[k % len(_FALLBACK_TECH_FILLERS)] for k in range(1200))
        mid_ids.extend(tok.encode(filler_txt, add_special_tokens=False))
    mid_ids = mid_ids[:mid_tokens]

    # Tail 4k: dense cross-references echoing exact schemas from 16k tokens earlier
    tail_blocks: list[str] = ["\n=== SECTION 3: LONG-RANGE AUDIT & RUNTIME INSTANTIATION ===\n"]
    order = list(range(len(schemas)))
    rng.shuffle(order)
    for rep in range(3):
        for i in order:
            sc = schemas[i]
            tail_blocks.append(
                f"AUDIT_PASS_{rep} [{sc['code']}] -> Verified {sc['dom']}FrameSpec at endpoint '{sc['endpoint']}': "
                f"measured {sc['field_a']} against {sc['field_b']} ({sc['unit']}, magic={sc['magic_hex']}, "
                f"checksum={sc['crc_poly']}); invariant require({sc['field_a']} <= {sc['field_b']}) "
                f"interlock('{sc['code']}', '{sc['endpoint']}') = OK.\n"
            )
    tail_ids = tok.encode("".join(tail_blocks), add_special_tokens=False)[:tail_tokens]

    all_ids = head_ids + mid_ids + tail_ids
    text = tok.decode(all_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return text, all_ids, {
        "head_tokens": len(head_ids),
        "mid_tokens": len(mid_ids),
        "tail_tokens": len(tail_ids),
        "total_tokens": len(all_ids),
        "mid_record_ids": mid_prov["record_ids"],
        "mid_row_indices": mid_prov["row_indices"],
    }


def build_all_7_eval_corpora(
    tok: Any,
    *,
    root: str = ROOT,
    data_path: str | None = None,
    prose_doc_tokens: int = 8192,
    prose_n_docs: int = 4,
    python_tokens: int = 32768,
    json_tokens: int = 24576,
    latex_tokens: int = 24576,
    csv_tokens: int = 24576,
    long_range_head: int = 4096,
    long_range_mid: int = 16384,
    long_range_tail: int = 4096,
    random_bytes_len: int = 8192,
) -> list[dict[str, Any]]:
    """Build all `7` deterministic, strictly disjoint real-world evaluation corpora (`~300 KB` total)."""
    mix_path = data_path or os.path.join(root, "data", "authentic_mix.jsonl")
    byte_codec = ByteTokenCodec(tok)

    # 1. unseen_prose_32k (4 x 8,192t, exact apples-to-apples with Track C-2)
    prose_docs, prose_prov = _load_authentic_mix_docs_with_provenance(
        tok, data_path=mix_path, n_docs=prose_n_docs, target_toks=prose_doc_tokens, skip_first=0
    )
    prose_ids = [tid for d in prose_docs for tid in d]
    prose_text = tok.decode(prose_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    prose_raw = prose_text.encode("utf-8")

    # 2. python_codebase_32k (strictly odd-indexed research_archive/scripts/*.py)
    py_text, py_ids, py_prov = _build_eval_python_codebase(tok, root=root, target_tokens=python_tokens)
    py_raw = py_text.encode("utf-8")

    # 3. structured_json_logs_24k (production multi-service JSON API audit logs)
    json_text, json_ids, json_prov = build_eval_structured_json_logs(tok, target_tokens=json_tokens, seed=202609)
    json_raw = json_text.encode("utf-8")

    # 4. latex_math_paper_24k (scientific LaTeX papers with equations & tables)
    latex_text, latex_ids, latex_prov = _build_eval_latex_math_paper(tok, root=root, target_tokens=latex_tokens)
    latex_raw = latex_text.encode("utf-8")

    # 5. tabular_csv_metrics_24k (multi-column numeric/categorical CSV telemetry)
    csv_text, csv_ids, csv_prov = build_eval_tabular_csv_metrics(tok, target_tokens=csv_tokens, seed=202611)
    csv_raw = csv_text.encode("utf-8")

    # 6. long_range_crossref_24k (4k schema + 16k filler + 4k cross-references)
    lr_text, lr_ids, lr_prov = _build_eval_long_range_crossref(
        tok,
        data_path=mix_path,
        head_tokens=long_range_head,
        mid_tokens=long_range_mid,
        tail_tokens=long_range_tail,
        seed=202604,
    )
    lr_raw = lr_text.encode("utf-8")

    # 7. incompressible_random_8kb (8,192 SHA-256 random bytes, H = 8.000 bpb)
    rand_raw = build_incompressible_random_bytes(n_bytes=random_bytes_len)
    rand_ids = byte_codec.encode_bytes(rand_raw)
    rand_entropy = compute_empirical_byte_entropy(rand_raw)

    corpora: list[dict[str, Any]] = [
        {
            "name": "unseen_prose_32k",
            "domain": "prose",
            "is_binary": False,
            "raw_bytes": prose_raw,
            "text": prose_text,
            "segments": prose_docs,
            "n_tokens": len(prose_ids),
            "tail_window_tokens": 0,
            "run_ttt_r32_ablation": False,
            "sha256": hashlib.sha256(prose_raw).hexdigest(),
            "empirical_byte_entropy": compute_empirical_byte_entropy(prose_raw),
            "provenance": prose_prov,
        },
        {
            "name": "python_codebase_32k",
            "domain": "python",
            "is_binary": False,
            "raw_bytes": py_raw,
            "text": py_text,
            "segments": [py_ids],
            "n_tokens": len(py_ids),
            "tail_window_tokens": 0,
            "run_ttt_r32_ablation": True,
            "sha256": hashlib.sha256(py_raw).hexdigest(),
            "empirical_byte_entropy": compute_empirical_byte_entropy(py_raw),
            "provenance": py_prov,
        },
        {
            "name": "structured_json_logs_24k",
            "domain": "json_logs",
            "is_binary": False,
            "raw_bytes": json_raw,
            "text": json_text,
            "segments": [json_ids],
            "n_tokens": len(json_ids),
            "tail_window_tokens": 0,
            "run_ttt_r32_ablation": True,
            "sha256": hashlib.sha256(json_raw).hexdigest(),
            "empirical_byte_entropy": compute_empirical_byte_entropy(json_raw),
            "provenance": json_prov,
        },
        {
            "name": "latex_math_paper_24k",
            "domain": "latex_math",
            "is_binary": False,
            "raw_bytes": latex_raw,
            "text": latex_text,
            "segments": [latex_ids],
            "n_tokens": len(latex_ids),
            "tail_window_tokens": 0,
            "run_ttt_r32_ablation": False,
            "sha256": hashlib.sha256(latex_raw).hexdigest(),
            "empirical_byte_entropy": compute_empirical_byte_entropy(latex_raw),
            "provenance": latex_prov,
        },
        {
            "name": "tabular_csv_metrics_24k",
            "domain": "tabular_csv",
            "is_binary": False,
            "raw_bytes": csv_raw,
            "text": csv_text,
            "segments": [csv_ids],
            "n_tokens": len(csv_ids),
            "tail_window_tokens": 0,
            "run_ttt_r32_ablation": False,
            "sha256": hashlib.sha256(csv_raw).hexdigest(),
            "empirical_byte_entropy": compute_empirical_byte_entropy(csv_raw),
            "provenance": csv_prov,
        },
        {
            "name": "long_range_crossref_24k",
            "domain": "long_range_crossref",
            "is_binary": False,
            "raw_bytes": lr_raw,
            "text": lr_text,
            "segments": [lr_ids],
            "n_tokens": len(lr_ids),
            "tail_window_tokens": int(long_range_tail),
            "run_ttt_r32_ablation": False,
            "sha256": hashlib.sha256(lr_raw).hexdigest(),
            "empirical_byte_entropy": compute_empirical_byte_entropy(lr_raw),
            "provenance": lr_prov,
        },
        {
            "name": "incompressible_random_8kb",
            "domain": "incompressible_random",
            "is_binary": True,
            "raw_bytes": rand_raw,
            "text": None,
            "segments": [rand_ids],
            "n_tokens": len(rand_ids),
            "tail_window_tokens": 0,
            "run_ttt_r32_ablation": False,
            "sha256": hashlib.sha256(rand_raw).hexdigest(),
            "empirical_byte_entropy": rand_entropy,
            "provenance": {
                "generator": "sha256_counter_mode",
                "seed_label": "track_c2c_incompressible_sha256_v1",
                "byte_codec_mode": byte_codec.mode,
                "theoretical_entropy_bpb": 8.0,
                "empirical_entropy_bpb": rand_entropy,
            },
        },
    ]
    return corpora


def verify_strict_train_eval_disjointness(
    train_prov: dict[str, Any],
    eval_corpora: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Assert strict ZERO overlap between Part 1 training data and ALL 7 Part 2 evaluation corpora."""
    by_name = {c["name"]: c for c in eval_corpora}

    # 1. Prose record IDs & row indices (vs Stage 2b reserved + unseen_prose_32k + long_range_crossref_24k)
    tr_prose_rids = set(train_prov.get("prose_record_ids", []))
    tr_prose_rows = set(train_prov.get("prose_row_indices", []))
    ev_prose_rids = set(by_name["unseen_prose_32k"]["provenance"].get("record_ids", []))
    ev_prose_rows = set(by_name["unseen_prose_32k"]["provenance"].get("row_indices", []))
    ev_lr_rids = set(by_name["long_range_crossref_24k"]["provenance"].get("mid_record_ids", []))
    ev_lr_rows = set(by_name["long_range_crossref_24k"]["provenance"].get("mid_row_indices", []))

    ov_stage2b = tr_prose_rids & STAGE2B_RESERVED_RECORD_IDS
    ov_prose_rids = tr_prose_rids & (ev_prose_rids | ev_lr_rids)
    ov_prose_rows = tr_prose_rows & (ev_prose_rows | ev_lr_rows)
    if ov_stage2b or ov_prose_rids or ov_prose_rows:
        raise AssertionError(
            f"Prose leakage detected! stage2b={len(ov_stage2b)}, rids={len(ov_prose_rids)}, rows={len(ov_prose_rows)}"
        )
    if tr_prose_rows and min(tr_prose_rows) < 128:
        raise AssertionError(f"Train prose row index {min(tr_prose_rows)} < 128!")

    # 2. Python source files
    tr_py = set(train_prov.get("python_files", []))
    ev_py = set(by_name["python_codebase_32k"]["provenance"].get("python_files", []))
    ov_py = tr_py & ev_py
    if ov_py:
        raise AssertionError(f"Python file overlap detected: {sorted(ov_py)[:5]}")

    # 3. LaTeX / Markdown docs
    tr_docs = set(train_prov.get("latex_md_files", []))
    ev_docs = set(by_name["latex_math_paper_24k"]["provenance"].get("latex_md_files", []))
    ov_docs = tr_docs & ev_docs
    if ov_docs:
        raise AssertionError(f"LaTeX/MD file overlap detected: {sorted(ov_docs)[:5]}")

    # 4. Structured JSON services & UUIDs
    tr_jsvc = set(train_prov.get("json_services", []))
    ev_jsvc = set(by_name["structured_json_logs_24k"]["provenance"].get("services", []))
    tr_juuid = set(train_prov.get("json_uuids", []))
    ev_juuid = set(by_name["structured_json_logs_24k"]["provenance"].get("uuids", []))
    ov_jsvc = tr_jsvc & ev_jsvc
    ov_juuid = tr_juuid & ev_juuid
    if ov_jsvc or ov_juuid:
        raise AssertionError(f"JSON telemetry overlap detected: services={ov_jsvc}, uuids={len(ov_juuid)}")

    if not train_prov.get("verified_zero_needle_strings", False):
        raise AssertionError("Part 1 training provenance did not verify zero synthetic needles!")

    return {
        "strictly_disjoint": True,
        "prose_record_overlap": 0,
        "prose_row_overlap": 0,
        "prose_train_min_row": min(tr_prose_rows) if tr_prose_rows else None,
        "python_file_overlap": 0,
        "latex_md_file_overlap": 0,
        "json_service_overlap": 0,
        "json_uuid_overlap": 0,
        "verified_zero_needle_strings": True,
    }


# ---------------------------------------------------------------------------
# Part 1 GPU Trainer: 2.02 MiB BF16 Compression-Optimal Salience Scorer
# ---------------------------------------------------------------------------


def train_compression_optimal_salience(
    model: Any,
    tok: Any,
    out_ckpt: str,
    *,
    root: str = ROOT,
    data_path: str | None = None,
    chunks_per_domain: int = 16,
    target_toks: int = 2048,
    epochs: int = 3,
    lr: float = 2e-3,
    excluded_prose_record_ids: set[str] | frozenset[str] | None = None,
    reuse_if_exists: bool = False,
) -> tuple[Qwen35LearnedKVBank, dict[str, Any], dict[str, Any]]:
    """Train dedicated `2.02 MiB` BF16 Compression-Optimal Multi-Domain Salience Scorer (`M_sal=64, M_lat=0`)."""
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_qwen35_kvfree_cognitive import _qwen35_device
    from train_eval_kv_compressor_a1 import _capture_layer_qkv_for_seq

    dev = _qwen35_device(model)
    train_chunks, prov = build_compression_optimal_train_chunks(
        tok,
        root=root,
        data_path=data_path,
        chunks_per_domain=chunks_per_domain,
        target_toks=target_toks,
        min_prose_start_row=400,
        excluded_prose_record_ids=excluded_prose_record_ids,
    )

    if reuse_if_exists and os.path.isfile(out_ckpt):
        bank = Qwen35LearnedKVBank.load(out_ckpt, device=dev)
        scorer_params = [p for n, p in bank.named_parameters() if "scorer_" in n]
        active_params = sum(p.numel() for p in scorer_params)
        print(f"  [Part 1] Reused existing Compression-Optimal scorer -> {out_ckpt}", flush=True)
        return bank, {
            "ckpt": out_ckpt,
            "reused_existing": True,
            "use_salience": True,
            "use_latent": False,
            "m_sal": 64,
            "m_lat": 0,
            "active_scorer_params": active_params,
            "active_scorer_bf16_mib": round((active_params * 2) / (1024 ** 2), 3),
            "dataset_summary": {k: v for k, v in prov.items() if k not in ("prose_record_ids", "prose_row_indices", "json_uuids", "chunk_domains")},
        }, prov

    print(
        f"\n=== [Part 1: Training 2.02 MiB BF16 Compression-Optimal Multi-Domain Salience Scorer "
        f"({prov['n_total_chunks']} x {target_toks}t, 4 file types, ZERO needles)] ===",
        flush=True,
    )
    print(
        f"  [Train Mix] domains={prov['domain_counts']} | prose_min_row={prov['prose_min_row_actual']} | "
        f"py_files={len(prov['python_files'])} | doc_files={len(prov['latex_md_files'])} | "
        f"manifest={prov['manifest_sha256']}",
        flush=True,
    )

    t_cap0 = time.perf_counter()
    captured = []
    for i, seq in enumerate(train_chunks, start=1):
        captured.append(_capture_layer_qkv_for_seq(model, seq, FULL_LAYERS, tail_q_len=128))
        if i % 16 == 0 or i == len(train_chunks):
            print(
                f"  [Capture C-2c {i:2d}/{len(train_chunks)}] elapsed={time.perf_counter()-t_cap0:.1f}s | vram={_peak_vram_mb():.0f}MB",
                flush=True,
            )
    _cleanup_cuda()

    cfg = KVConsolidatorConfig(
        full_attn_layer_indices=FULL_LAYERS,
        num_kv_heads=QWEN35_NUM_KV_HEADS,
        num_q_heads=16,
        head_dim=QWEN35_HEAD_DIM,
        rot_dim=64,
        m_salience=64,
        m_latent=0,
    )
    bank = Qwen35LearnedKVBank(cfg).to(dev)
    scorer_params = [p for n, p in bank.named_parameters() if "scorer_" in n]
    active_params = sum(p.numel() for p in scorer_params)
    active_bf16_mib = round((active_params * 2) / (1024 ** 2), 3)

    opt = torch.optim.AdamW(scorer_params, lr=float(lr), weight_decay=1e-4)
    total_steps = int(epochs) * len(captured)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=float(lr) * 0.1)

    t_tr0 = time.perf_counter()
    ep_logs: list[dict[str, Any]] = []
    S, W = 64, 512
    rng = random.Random(20261227)
    domains_per_chunk = prov["chunk_domains"]

    for ep in range(1, int(epochs) + 1):
        bank.train()
        order = list(range(len(captured)))
        rng.shuffle(order)
        kl_sum = 0.0
        sdpa_l_sum = 0.0
        sdpa_r_sum = 0.0
        mse_l_sum = 0.0
        mse_r_sum = 0.0
        n_b = 0
        dom_kl: dict[str, list[float]] = {d: [] for d in ("prose", "python", "json_telemetry", "latex_md")}

        for idx_c in order:
            cap = captured[idx_c]
            d_tag = domains_per_chunk[idx_c]
            opt.zero_grad()
            loss_all = torch.zeros((), device=dev, dtype=torch.float32)
            chunk_kl_vals: list[float] = []
            for l_idx in FULL_LAYERS:
                q_t, k_f, v_f = cap[l_idx]
                L_k = int(k_f.shape[-2])
                if L_k <= S + W + 64:
                    continue
                q_t = q_t.to(dev, non_blocking=True)
                k_f = k_f.to(dev, non_blocking=True)
                v_f = v_f.to(dev, non_blocking=True)
                with torch.no_grad():
                    y_true, imp_full = compute_gqa_sdpa_and_importance(q_t, k_f, v_f, return_importance=True)
                    k_r = torch.cat([k_f[:, :, :S], k_f[:, :, -W:]], dim=-2)
                    v_r = torch.cat([v_f[:, :, :S], v_f[:, :, -W:]], dim=-2)
                    y_roll, _ = compute_gqa_sdpa_and_importance(q_t, k_r, v_r, return_importance=False)
                    r_mse = float(F.mse_loss(y_roll, y_true).item())
                    r_comb = r_mse + 0.5 * (1.0 - float(F.cosine_similarity(y_roll, y_true, dim=-1).mean().item()))
                    mse_r_sum += r_mse
                    sdpa_r_sum += r_comb

                k_ev, v_ev = k_f[:, :, S:-W], v_f[:, :, S:-W]
                imp_ev = imp_full[:, :, S:-W]
                imp_ev = imp_ev / imp_ev.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                s_pred = bank.layers[str(l_idx)].score_tokens(k_ev, v_ev)
                kl = F.kl_div(F.log_softmax(s_pred, dim=-1), imp_ev, reduction="batchmean")
                loss_all = loss_all + kl / float(len(FULL_LAYERS))
                kl_val = float(kl.item())
                kl_sum += kl_val
                chunk_kl_vals.append(kl_val)

                with torch.no_grad():
                    top_idx = torch.topk(s_pred, k=min(64, int(k_ev.shape[-2])), dim=-1).indices
                    g_idx = top_idx.unsqueeze(-1).expand(-1, -1, -1, int(k_ev.shape[-1]))
                    k_c = torch.cat([k_f[:, :, :S], k_ev.gather(-2, g_idx), k_f[:, :, -W:]], dim=-2)
                    v_c = torch.cat([v_f[:, :, :S], v_ev.gather(-2, g_idx), v_f[:, :, -W:]], dim=-2)
                    y_c, _ = compute_gqa_sdpa_and_importance(q_t, k_c, v_c, return_importance=False)
                    l_mse = float(F.mse_loss(y_c, y_true).item())
                    l_comb = l_mse + 0.5 * (1.0 - float(F.cosine_similarity(y_c, y_true, dim=-1).mean().item()))
                    mse_l_sum += l_mse
                    sdpa_l_sum += l_comb
                n_b += 1

            if chunk_kl_vals:
                dom_kl[d_tag].append(sum(chunk_kl_vals) / len(chunk_kl_vals))
            loss_all.backward()
            torch.nn.utils.clip_grad_norm_(scorer_params, 1.0)
            opt.step()
            sched.step()

        red_comb = 100.0 * (1.0 - sdpa_l_sum / max(1e-8, sdpa_r_sum))
        red_mse = 100.0 * (1.0 - mse_l_sum / max(1e-8, mse_r_sum))
        per_dom = {d: round(sum(vs) / max(1, len(vs)), 4) for d, vs in dom_kl.items()}
        rec = {
            "epoch": ep,
            "sal_kl": round(kl_sum / max(1, n_b), 4),
            "per_domain_sal_kl": per_dom,
            "learned_sdpa_loss": round(sdpa_l_sum / max(1, n_b), 5),
            "rolling_sdpa_loss": round(sdpa_r_sum / max(1, n_b), 5),
            "sdpa_reduction_pct": round(red_comb, 2),
            "learned_mse": round(mse_l_sum / max(1, n_b), 5),
            "rolling_mse": round(mse_r_sum / max(1, n_b), 5),
            "mse_reduction_pct": round(red_mse, 2),
            "elapsed_s": round(time.perf_counter() - t_tr0, 2),
        }
        ep_logs.append(rec)
        print(
            f"  [C-2c Epoch {ep}/{epochs}] sal_kl={rec['sal_kl']:.4f} {per_dom} | "
            f"sdpa={rec['learned_sdpa_loss']:.5f} vs roll={rec['rolling_sdpa_loss']:.5f} (-{rec['sdpa_reduction_pct']:.1f}%) | "
            f"mse_red=-{rec['mse_reduction_pct']:.1f}% | {rec['elapsed_s']}s",
            flush=True,
        )

    bank.eval()
    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
    bank.save(out_ckpt)
    del captured
    _cleanup_cuda()

    train_report = {
        "ckpt": out_ckpt,
        "reused_existing": False,
        "use_salience": True,
        "use_latent": False,
        "m_sal": 64,
        "m_lat": 0,
        "active_scorer_params": active_params,
        "active_scorer_bf16_mib": active_bf16_mib,
        "capture_s": round(t_tr0 - t_cap0, 2),
        "train_s": round(time.perf_counter() - t_tr0, 2),
        "epochs": ep_logs,
        "dataset_summary": {k: v for k, v in prov.items() if k not in ("prose_record_ids", "prose_row_indices", "json_uuids", "chunk_domains")},
        "peak_vram_mb": _peak_vram_mb(),
    }
    return bank, train_report, prov


# ---------------------------------------------------------------------------
# Canonical Text Helper for Bit-Exact Round-Trip Proof
# ---------------------------------------------------------------------------


def _canonical_tokenizable_slice(tok: Any, text: str, max_bytes: int = 3072) -> tuple[str, list[int]]:
    """Slice UTF-8 text to `~max_bytes` and stabilize tokenization so UTF-8 round-trip is exact."""
    raw = text.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    ids = tok.encode(raw, add_special_tokens=False)
    canon = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    ids2 = tok.encode(canon, add_special_tokens=False)
    canon2 = tok.decode(ids2, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    assert canon2 == canon, "Tokenizer canonicalization did not stabilize!"
    return canon, ids2


# ---------------------------------------------------------------------------
# Main CLI Orchestrator (Part 1 -> Part 2 & 3 -> Part 3b Round-Trip Proof)
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage D-2 (Track C-2c): Compression-Optimal Salience + Deep Online TTT + 6-Domain & Random-Entropy Honesty Benchmark"
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt-v2", default="adapters/qwen35_salience_v2_prose_2mb_b1.pt")
    ap.add_argument("--ckpt-out", default="adapters/qwen35_salience_compression_optimal_c2c.pt")
    ap.add_argument("--out", default="results/intelligence/qwen35_track_c2c_compression_optimal.json")
    ap.add_argument("--lm-head-mode", default="bf16", choices=("bf16", "w8"), help="'bf16' enables CausalPostNormTTT exact analytical gradient")
    ap.add_argument("--only", default="part1,part2_3,roundtrip", help="Comma-separated subset of part1,part2_3,roundtrip")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--reuse-ckpt", action="store_true", help="Reuse --ckpt-out if it already exists")
    ap.add_argument("--roundtrip-bytes", type=int, default=3072, help="Byte slice size for bit-exact SHA-256 round-trip proof")
    ap.add_argument("--random-roundtrip-bytes", type=int, default=3072, help="Byte slice size for incompressible random round-trip proof")
    args = ap.parse_args()

    selected = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    valid = {"part1", "part2_3", "roundtrip"}
    unknown = selected - valid
    if unknown:
        raise ValueError(f"Unknown --only targets: {sorted(unknown)}; expected subset of {sorted(valid)}")

    # Lazy-import GPU/Triton runtime modules AFTER argparse so `--help` works cleanly on CPU-only hosts
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_qwen35_kvfree_cognitive import _qwen35_device
    from fast_qwen35_engine import load_fast_qwen35_marlin

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model, tok = load_fast_qwen35_marlin(
        args.model_dir,
        lm_head_mode=args.lm_head_mode,
        cpu_embed_tokens=True,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
    )
    model.eval()
    dev = _qwen35_device(model)
    bos_id = (
        int(tok.bos_token_id)
        if isinstance(tok.bos_token_id, int)
        else (int(tok.eos_token_id) if isinstance(tok.eos_token_id, int) else 0)
    )
    can_ttt = hasattr(model, "lm_head") and isinstance(getattr(model.lm_head, "weight", None), torch.Tensor)
    byte_codec = ByteTokenCodec(tok)

    # Build all 7 evaluation corpora upfront so provenance can be cross-verified against Part 1 training!
    eval_corpora = build_all_7_eval_corpora(tok, root=ROOT)
    eval_prose_ids_reserved = set(eval_corpora[0]["provenance"].get("record_ids", [])) | set(
        eval_corpora[5]["provenance"].get("mid_record_ids", [])
    )

    _save_merged_atomic(args.out, "meta", {
        "track": "C-2c (Stage D-2)",
        "using_v2_module": _USING_V2_MODULE,
        "lm_head_mode": args.lm_head_mode,
        "can_ttt": can_ttt,
        "byte_codec_mode": byte_codec.mode,
        "n_eval_corpora": len(eval_corpora),
        "total_eval_raw_bytes": sum(len(c["raw_bytes"]) for c in eval_corpora),
        "corpora_overview": [
            {
                "name": c["name"],
                "domain": c["domain"],
                "raw_bytes": len(c["raw_bytes"]),
                "n_tokens": c["n_tokens"],
                "empirical_byte_entropy": c["empirical_byte_entropy"],
                "sha256": c["sha256"][:16],
            }
            for c in eval_corpora
        ],
    })

    # =========================================================================
    # PART 1: TRAIN DEDICATED 2.02 MiB BF16 COMPRESSION-OPTIMAL SALIENCE SCORER
    # =========================================================================
    bank_v2 = Qwen35LearnedKVBank.load(args.ckpt_v2, device=dev)
    if "part1" in selected:
        bank_c2c, train_report, train_prov = train_compression_optimal_salience(
            model,
            tok,
            args.ckpt_out,
            root=ROOT,
            chunks_per_domain=16,
            target_toks=2048,
            epochs=int(args.epochs),
            excluded_prose_record_ids=eval_prose_ids_reserved,
            reuse_if_exists=bool(args.reuse_ckpt),
        )
        disjoint_audit = verify_strict_train_eval_disjointness(train_prov, eval_corpora)
        train_report["disjointness_audit"] = disjoint_audit
        _save_merged_atomic(args.out, "part1_compression_optimal_salience_training", train_report)
    else:
        if not os.path.isfile(args.ckpt_out):
            raise FileNotFoundError(f"--ckpt-out {args.ckpt_out} not found (run with part1 first!)")
        bank_c2c = Qwen35LearnedKVBank.load(args.ckpt_out, device=dev)

    # =========================================================================
    # PART 2 & 3: 6-DOMAIN + RANDOM-ENTROPY COMPREHENSIVE BENCHMARK (7 CORPORA)
    # =========================================================================
    if "part2_3" in selected:
        print(
            f"\n=== [Part 2 & 3: 6-Domain + Random-Entropy Lossless Benchmark "
            f"({len(eval_corpora)} corpora, {sum(len(c['raw_bytes']) for c in eval_corpora):,}B raw)] ===",
            flush=True,
        )
        kv_cfg_chunk4k = StreamingKVConfig(mode="chunk_reset_4k", chunk_reset_len=4096)
        kv_cfg_o1_22mb = StreamingKVConfig(
            mode="o1_salience_v2_dedup",
            sink=64,
            window=512,
            m_sal=128,
            fold_trigger=128,
            use_dedup_nms=True,
            tau_cos=0.88,
        )
        v2_off = CompressionV2Config(
            use_causal_temp=False,
            use_suffix_mixer=False,
            use_cache_bias=False,
            use_postnorm_ttt=False,
        )
        v2_full_r16 = CompressionV2Config(
            use_causal_temp=True,
            use_suffix_mixer=True,
            use_cache_bias=True,
            use_postnorm_ttt=bool(can_ttt),
            ttt_rank=16,
            ttt_update_every=256,
            ttt_steps=2,
        )
        v2_full_r32 = CompressionV2Config(
            use_causal_temp=True,
            use_suffix_mixer=True,
            use_cache_bias=True,
            use_postnorm_ttt=bool(can_ttt),
            ttt_rank=32,
            ttt_update_every=256,
            ttt_steps=2,
        )

        base_arms: list[tuple[str, StreamingKVConfig, Any, CompressionV2Config]] = [
            ("chunk_reset_4k", kv_cfg_chunk4k, None, v2_off),
            ("o1_salience_v2_dedup", kv_cfg_o1_22mb, bank_v2, v2_off),
            ("o1_salience_comp_optimal_dedup", kv_cfg_o1_22mb, bank_c2c, v2_off),
            ("o1_comp_optimal_full_v2_stack", kv_cfg_o1_22mb, bank_c2c, v2_full_r16),
        ]

        domain_results: dict[str, Any] = {}
        ttt_rank_ablation: dict[str, Any] = {}

        for corpus in eval_corpora:
            cname = corpus["name"]
            raw_b = corpus["raw_bytes"]
            classical = benchmark_classical_compressors_extended(raw_b)
            best_c = classical.get("best_classical", {})
            zstd_str = (
                f" | zstd19={classical['zstd_19']['compression_ratio']:.2f}x"
                if classical.get("zstd_19", {}).get("available")
                else ""
            )
            brotli_str = (
                f" | brotli11={classical['brotli_11']['compression_ratio']:.2f}x"
                if classical.get("brotli_11", {}).get("available")
                else ""
            )
            print(
                f"\n  --- Corpus [{cname}] raw={len(raw_b):,}B ({corpus['n_tokens']:,}t, H0={corpus['empirical_byte_entropy']:.3f} bpb) | "
                f"gzip={classical['gzip_9']['compression_ratio']:.2f}x | bz2={classical['bz2_9']['compression_ratio']:.2f}x | "
                f"lzma={classical['lzma_9']['compression_ratio']:.2f}x{zstd_str}{brotli_str} ---",
                flush=True,
            )

            arms_for_corpus = list(base_arms)
            if corpus.get("run_ttt_r32_ablation") and can_ttt:
                arms_for_corpus.append(("o1_comp_optimal_full_v2_stack_ttt_r32", kv_cfg_o1_22mb, bank_c2c, v2_full_r32))

            neural_res: dict[str, Any] = {}
            for arm_name, kv_cfg, bank_use, v2_cfg in arms_for_corpus:
                tot_shannon_bits = 0.0
                tot_q_bits = 0.0
                tot_est_bytes = 0
                tot_toks = 0
                tot_folds = 0
                tot_resets = 0
                max_kv_mb = 0.0
                tot_s = 0.0
                tail_info: dict[str, Any] = {}
                last_diag: dict[str, Any] = {}

                for seg_ids in corpus["segments"]:
                    r = measure_streaming_code_bits_v2(
                        model,
                        seg_ids,
                        raw_bytes_len=None,
                        kv_cfg=kv_cfg,
                        kv_bank=bank_use,
                        v2_cfg=v2_cfg,
                        bos_token_id=bos_id,
                        prefill_chunk=256,
                        is_hybrid_qwen35=True,
                        tail_window_tokens=int(corpus["tail_window_tokens"]),
                    )
                    tot_shannon_bits += float(r["shannon_bits"])
                    tot_q_bits += float(r["quant_cdf_bits"])
                    tot_est_bytes += int(r["est_compressed_bytes"])
                    tot_toks += int(r["n_tokens"])
                    tot_folds += int(r["folds"])
                    tot_resets += int(r["resets"])
                    max_kv_mb = max(max_kv_mb, float(r["fixed_kv_mb"]))
                    tot_s += float(r["elapsed_s"])
                    last_diag = {
                        "final_temperature": r.get("final_temperature", 1.0),
                        "suffix_mixer_stats": r.get("suffix_mixer_stats"),
                        "cache_bias_stats": r.get("cache_bias_stats"),
                        "ttt_stats": r.get("ttt_stats"),
                    }
                    if "tail_window_tokens" in r:
                        tail_info = {
                            "tail_window_tokens": r["tail_window_tokens"],
                            "tail_shannon_bytes": r["tail_shannon_bytes"],
                            "tail_bits_per_token": r["tail_bits_per_token"],
                            "tail_ppl": r["tail_ppl"],
                            "tail_est_bytes": r["tail_est_bytes"],
                        }
                    _cleanup_cuda()

                guarded = AdaptiveRawFallbackWrapper.guard_streaming_estimate(
                    raw_bytes_len=len(raw_b),
                    neural_est_bytes=tot_est_bytes,
                    neural_shannon_bits=tot_shannon_bits,
                )
                eff_bytes = guarded["guarded_archive_bytes"]
                rec: dict[str, Any] = {
                    "n_tokens": tot_toks,
                    "raw_bytes": len(raw_b),
                    "shannon_bits": round(tot_shannon_bits, 2),
                    "shannon_bytes": round(tot_shannon_bits / 8.0, 2),
                    "raw_neural_est_bytes": tot_est_bytes,
                    "raw_neural_compression_ratio": round(len(raw_b) / max(1, tot_est_bytes), 4),
                    "raw_neural_bits_per_byte": round(8.0 * tot_est_bytes / max(1, len(raw_b)), 4),
                    "guarded_archive": guarded,
                    "effective_bytes": eff_bytes,
                    "compression_ratio": guarded["guarded_compression_ratio"],
                    "bits_per_byte": guarded["guarded_bits_per_byte"],
                    "bits_per_token": round(tot_shannon_bits / max(1, tot_toks), 4),
                    "fixed_kv_mb": round(max_kv_mb, 2),
                    "folds": tot_folds,
                    "resets": tot_resets,
                    "elapsed_s": round(tot_s, 2),
                    "tok_per_s": round(tot_toks / max(1e-6, tot_s), 1),
                    "vs_gzip9_ratio": round(classical["gzip_9"]["compressed_bytes"] / max(1, eff_bytes), 3),
                    "vs_lzma9_ratio": round(classical["lzma_9"]["compressed_bytes"] / max(1, eff_bytes), 3),
                    "vs_best_classical_ratio": round(best_c.get("compressed_bytes", eff_bytes) / max(1, eff_bytes), 3),
                    "diagnostics": last_diag,
                    **tail_info,
                }
                neural_res[arm_name] = rec
                fb_str = " [RAW_FALLBACK +1B]" if guarded["used_raw_fallback"] else ""
                tail_str = f" | tail4k={tail_info['tail_bits_per_token']:.3f} bpt" if tail_info else ""
                print(
                    f"    [{arm_name:37s}] raw_nn={tot_est_bytes:7,}B | guarded={eff_bytes:7,}B "
                    f"({rec['compression_ratio']:6.2f}x, {rec['bits_per_byte']:.3f} bpb) | "
                    f"vs_gzip={rec['vs_gzip9_ratio']:.2f}x vs_best={rec['vs_best_classical_ratio']:.2f}x | "
                    f"KV={max_kv_mb:5.1f}MB | {rec['tok_per_s']:.0f} tok/s{tail_str}{fb_str}",
                    flush=True,
                )

            # Record r=16 vs r=32 ablation comparison if run on this corpus
            if "o1_comp_optimal_full_v2_stack" in neural_res and "o1_comp_optimal_full_v2_stack_ttt_r32" in neural_res:
                r16 = neural_res["o1_comp_optimal_full_v2_stack"]
                r32 = neural_res["o1_comp_optimal_full_v2_stack_ttt_r32"]
                delta_b = r32["effective_bytes"] - r16["effective_bytes"]
                ttt_rank_ablation[cname] = {
                    "r16_bytes": r16["effective_bytes"],
                    "r16_ratio": r16["compression_ratio"],
                    "r16_bpb": r16["bits_per_byte"],
                    "r16_tok_per_s": r16["tok_per_s"],
                    "r32_bytes": r32["effective_bytes"],
                    "r32_ratio": r32["compression_ratio"],
                    "r32_bpb": r32["bits_per_byte"],
                    "r32_tok_per_s": r32["tok_per_s"],
                    "r32_vs_r16_delta_bytes": delta_b,
                    "r32_vs_r16_delta_pct": round(100.0 * delta_b / max(1, r16["effective_bytes"]), 3),
                }

            domain_results[cname] = {
                "domain": corpus["domain"],
                "raw_bytes": len(raw_b),
                "n_tokens": corpus["n_tokens"],
                "sha256": corpus["sha256"],
                "empirical_byte_entropy": corpus["empirical_byte_entropy"],
                "classical": classical,
                "neural": neural_res,
            }
            _save_merged_atomic(args.out, "part2_3_6domains_and_random_benchmark", {
                "domains": domain_results,
                "ttt_rank_ablation_r16_vs_r32": ttt_rank_ablation,
                "peak_vram_mb": _peak_vram_mb(),
            })

    # =========================================================================
    # PART 3b: TRUE BIT-EXACT SHA-256 ROUND-TRIP PROOF (3 KB SLICES!)
    #   structured_json_logs + tabular_csv + incompressible_random_8kb
    # =========================================================================
    if "roundtrip" in selected:
        print("\n=== [Part 3b: True Bit-Exact SHA-256 Round-Trip Proof (JSON + CSV + Incompressible Random)] ===", flush=True)
        by_name = {c["name"]: c for c in eval_corpora}
        kv_cfg_rt = StreamingKVConfig(
            mode="o1_salience_v2_dedup",
            sink=64,
            window=256,
            m_sal=64,
            fold_trigger=64,
            use_dedup_nms=True,
            tau_cos=0.88,
        )
        v2_cfg_rt = CompressionV2Config(
            use_causal_temp=True,
            use_suffix_mixer=True,
            use_cache_bias=True,
            use_postnorm_ttt=bool(can_ttt),
            ttt_rank=16,
            ttt_update_every=256,
            ttt_steps=2,
        )
        coder_c2c = Qwen35O1ArithmeticCoderV2(
            model,
            tok,
            kv_bank=bank_c2c,
            kv_cfg=kv_cfg_rt,
            v2_cfg=v2_cfg_rt,
        )

        rt_rows: list[dict[str, Any]] = []

        # Text slices: structured_json_logs & tabular_csv (compressible -> flag 0x01)
        for s_name, corpus_key in (
            ("structured_json_logs_3kb", "structured_json_logs_24k"),
            ("tabular_csv_3kb", "tabular_csv_metrics_24k"),
        ):
            canon_txt, canon_ids = _canonical_tokenizable_slice(
                tok, str(by_name[corpus_key]["text"]), max_bytes=int(args.roundtrip_bytes)
            )
            raw_b = canon_txt.encode("utf-8")
            orig_sha = hashlib.sha256(raw_b).hexdigest()
            classical = benchmark_classical_compressors_extended(raw_b)

            def _enc_text_bytes(b_in: bytes) -> tuple[bytes, dict[str, Any]]:
                return coder_c2c.compress_text(b_in.decode("utf-8"))

            def _dec_text_bytes(bs_in: bytes) -> tuple[bytes, dict[str, Any]]:
                txt_out, d_meta = coder_c2c.decompress_text(bs_in)
                return txt_out.encode("utf-8"), d_meta

            archive_b, enc_stats = AdaptiveRawFallbackWrapper.compress(raw_b, _enc_text_bytes)
            dec_b, dec_stats = AdaptiveRawFallbackWrapper.decompress(archive_b, _dec_text_bytes)
            dec_sha = hashlib.sha256(dec_b).hexdigest()
            bit_exact = (dec_b == raw_b) and (dec_sha == orig_sha)
            assert bit_exact, f"Bit-exact round-trip FAILED on {s_name}!"
            assert not enc_stats["used_raw_fallback"], f"Expected neural compression (not fallback) on {s_name}!"
            _cleanup_cuda()

            row = {
                "sample": s_name,
                "raw_bytes": len(raw_b),
                "n_tokens": len(canon_ids),
                "sha256": orig_sha,
                "bit_exact_roundtrip": bit_exact,
                "encode": enc_stats,
                "decode": dec_stats,
                "classical": classical,
                "vs_gzip9_size_ratio": round(classical["gzip_9"]["compressed_bytes"] / max(1, len(archive_b)), 3),
                "vs_lzma9_size_ratio": round(classical["lzma_9"]["compressed_bytes"] / max(1, len(archive_b)), 3),
            }
            rt_rows.append(row)
            print(
                f"  [{s_name:26s}] raw={len(raw_b):,}B -> guarded={len(archive_b):,}B "
                f"({enc_stats['guarded_compression_ratio']:.2f}x, fallback={enc_stats['used_raw_fallback']}) | "
                f"gzip={classical['gzip_9']['compressed_bytes']:,}B | lzma={classical['lzma_9']['compressed_bytes']:,}B | "
                f"SHA256_EXACT={bit_exact}",
                flush=True,
            )

        # Binary incompressible slice: incompressible_random_8kb (3 KB slice -> triggers 0x00 raw passthrough, +1 byte!)
        rand_slice = by_name["incompressible_random_8kb"]["raw_bytes"][: int(args.random_roundtrip_bytes)]
        rand_sha = hashlib.sha256(rand_slice).hexdigest()
        rand_classical = benchmark_classical_compressors_extended(rand_slice)

        def _enc_bin_bytes(b_in: bytes) -> tuple[bytes, dict[str, Any]]:
            tids = byte_codec.encode_bytes(b_in)
            return compress_token_stream_lossless_v2(
                model,
                tids,
                kv_cfg=kv_cfg_rt,
                kv_bank=bank_c2c,
                v2_cfg=v2_cfg_rt,
                bos_token_id=bos_id,
                is_hybrid_qwen35=True,
            )

        def _dec_bin_bytes(bs_in: bytes) -> tuple[bytes, dict[str, Any]]:
            tids, d_meta = decompress_token_stream_lossless_v2(
                model,
                bs_in,
                kv_cfg=kv_cfg_rt,
                kv_bank=bank_c2c,
                v2_cfg=v2_cfg_rt,
                is_hybrid_qwen35=True,
            )
            return byte_codec.decode_bytes(tids), d_meta

        rand_archive, rand_enc = AdaptiveRawFallbackWrapper.compress(rand_slice, _enc_bin_bytes)
        rand_dec, rand_dec_meta = AdaptiveRawFallbackWrapper.decompress(rand_archive, _dec_bin_bytes)
        rand_exact = (rand_dec == rand_slice) and (hashlib.sha256(rand_dec).hexdigest() == rand_sha)
        assert rand_exact, "Bit-exact round-trip FAILED on incompressible_random_3kb!"
        assert rand_enc["used_raw_fallback"], "Expected raw passthrough fallback on incompressible random bytes!"
        assert rand_enc["expansion_bytes"] == 1, f"Expected strictly +1 byte expansion, got {rand_enc['expansion_bytes']}!"
        _cleanup_cuda()

        rand_row = {
            "sample": "incompressible_random_3kb",
            "raw_bytes": len(rand_slice),
            "n_tokens": len(rand_slice),
            "sha256": rand_sha,
            "bit_exact_roundtrip": rand_exact,
            "encode": rand_enc,
            "decode": rand_dec_meta,
            "classical": rand_classical,
        }
        rt_rows.append(rand_row)
        print(
            f"  [{'incompressible_random_3kb':26s}] raw={len(rand_slice):,}B | raw_nn={rand_enc['raw_neural_bytes']:,}B -> "
            f"guarded={len(rand_archive):,}B (+{rand_enc['expansion_bytes']}B = +{rand_enc['expansion_pct']:.4f}%, "
            f"fallback={rand_enc['used_raw_fallback']}) | gzip={rand_classical['gzip_9']['compressed_bytes']:,}B | "
            f"SHA256_EXACT={rand_exact}",
            flush=True,
        )

        _save_merged_atomic(args.out, "part3b_bit_exact_roundtrip_proof", {
            "samples": rt_rows,
            "all_sha256_exact": all(r["bit_exact_roundtrip"] for r in rt_rows),
            "peak_vram_mb": _peak_vram_mb(),
            "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        })

    print(f"\n[TRACK C-2c COMPLETE] Elapsed={time.perf_counter()-t_all:.1f}s | Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
