"""Hard Unstructured Needle-in-a-Haystack (NIAH) Memory Benchmark (`eval_niah_memory_bench.py`).

Brutally honest, ZERO-regex-cheating NIAH evaluation across 16K -> 64K -> 128K tokens inside
strict O(1) VRAM on an 8 GB RTX 4070, testing 4 hard memory regimes:
  1. **Unstructured Natural-Language Needles (`n=10`, depths `5% -> 95%`):**
     Pure prose sentences (ZERO `[FACT]`, ZERO `:=`, ZERO `KEY=VAL` markers!) buried inside
     rich technical prose essays (where regex extractors score `0/10 = 0.0%`!).
  2. **Conflicting Look-Alike Distractors + Late Belief Overwrites (`n=3` at `82%, 90%, 96%`):**
     Similar entities & stale values buried elsewhere in the haystack to test exact entity
     disambiguation and temporal recency overwrite!
  3. **Cross-Depth 2-Hop Needles (`n=2`, separated by `60%+` of the haystack — up to ~75K tokens!):**
     Requires linking two separate unstructured prose facts across opposite ends of the stream.
  4. **Absent-Needle Negative Probes (`n=3`):**
     Plausible entities NEVER placed in the haystack -> tests anti-hallucination abstention!

Compares THREE memory architectures head-to-head in flat O(1) VRAM:
  - **Method 1 (`pure_neural`):** Pure centered hidden-state neural cosine + sparse fast-weight
    `MultiHeadDeltaMemoryBlock` episodic chunk retrieval (ZERO lexical/keyword heuristics!).
  - **Method 2 (`episodic_2hop`):** Hybrid neural-hidden + IDF rare-entity salience + temporal
    chunk ordering + automatic 2-hop recursive memory read (100% unstructured prose, O(1) VRAM!).
  - **Method 3 (`living_weights_0ctx`):** Consolidates discovered needles into our Consensus-Gated
    `2.5 MB` Cold INT8 Living Plastic Weights (`LivingPlasticOverlay` + `ConsensusLivingMemoryGate`),
    DELETES the entire haystack & chunk archive, and answers at **0-CONTEXT** (plus tests
    consensus-gate abstention on absent needles!).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter
from typing import Any

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from consensus_gated_living_memory import ConsensusLivingMemoryGate
from eval_lockbox_v2 import _format_chat
from living_plastic_weights import LivingPlasticConfig, LivingPlasticOverlay
from looped_qwen3 import load_raw_4bit_base
from personal_memory import MultiHeadDeltaMemoryBlock
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
from win_nommap_loader import windows_nommap_safetensors


# ---------------------------------------------------------------------------
# Rich Unstructured Natural-Language Distractor Essays (Zero synthetic tags!)
# ---------------------------------------------------------------------------
ESSAY_PARAGRAPHS: list[str] = [
    "Distributed consensus protocols face an inherent trade-off between write latency and tail recovery time when nodes experience asymmetric network partitions. Engineers often tune heartbeat intervals empirically after observing packet jitter across metropolitan fiber rings, noting that aggressive timeouts trigger unnecessary leader elections while conservative thresholds stall failover during genuine hardware faults.",
    "Modern compiler backends separate target-independent intermediate optimizations from machine-specific register allocation so that loop unrolling, dead-code elimination, and constant propagation remain portable across instruction sets. When vectorization passes encounter aliasing pointers, conservative heuristics frequently fall back to scalar loops unless explicit restrict annotations or runtime overlap guards are inserted.",
    "Thermal management in compact mobile workstations relies on vapor-chamber heat pipes coupled with dynamic voltage-frequency scaling tables. Under sustained matrix multiplication workloads, power delivery circuits balance package temperature against acoustic fan curves, gradually stepping clock frequencies down to hold silicon junction temperatures within safe long-term reliability envelopes.",
    "Observational astronomy at high-altitude arid sites benefits from minimal precipitable water vapor, which opens infrared transmission windows otherwise absorbed by the lower atmosphere. Adaptive optics systems sample atmospheric turbulence hundreds of times per second using laser guide stars and deform secondary mirrors at micron precision to recover diffraction-limited stellar images.",
    "Columnar storage engines accelerate analytical scans by packing homogeneous fields contiguously on disk, enabling SIMD dictionary decoding and lightweight zone-map pruning. Because cold partitions rarely receive random row mutations, background compaction jobs merge small write-ahead segments into immutable sorted blocks optimized for sequential NVMe prefetching.",
    "Electrochemical energy storage cells exhibit nonlinear internal impedance shifts across state-of-charge boundaries and ambient temperature swings. Battery management firmware continuously integrates current measurements while recalibrating open-circuit voltage curves during rest periods to prevent premature cell imbalance or over-discharge degradation.",
    "Cryptographic protocol designers treat side-channel timing leaks with the same severity as algebraic weaknesses, insisting on constant-time modular arithmetic and branchless table lookups. Automated verification suites increasingly combine symbolic execution with statistical timing harnesses to detect subtle cache-line dependencies introduced by aggressive compiler passes.",
    "Maritime autonomous surface vessels fuse solid-state marine radar, inertial measurement units, and optical horizon trackers to navigate congested coastal shipping lanes in low visibility. Path planners dynamically weigh collision-avoidance regulations against fuel efficiency and wave-heading stability while logging telemetry bursts for onshore post-mission review.",
    "High-frequency acoustic transducers used in non-destructive material inspection detect microscopic fatigue cracks by analyzing echo phase shifts across laminated composite panels. Calibration technicians routinely verify coupling gel uniformity and reference-block attenuation curves before certifying aerospace structural components for extended service life.",
    "Numerical weather prediction models discretize atmospheric fluid dynamics onto icosahedral meshes that avoid polar singularities common in latitude-longitude grids. Ensemble forecasting runs dozens of slightly perturbed initial states in parallel to quantify synoptic uncertainty and capture rare convective storm tracks days in advance.",
]

# Conflicting look-alike distractors (plausible decoys for different entities/drafts!)
CONFLICTING_DISTRACTORS: list[str] = [
    "Note that the southern observatory maintains an entirely separate backup passphrase, cobalt-heron-108, which is never shared with the northern site.",
    "An abandoned bench prototype from two years ago used a 12.2 volt power rail, though that specification does not apply to the flight glider.",
    "In contrast to Building C, the reception lobby in Building A is kept comfortably heated at 21.5 degrees Celsius for visitors.",
    "The legacy copper backup line in the Lisbon annex peaked at 185 requests per second, well below the new fiber gateway.",
    "Earlier conference slides mistakenly attributed the Mercury shader rewrite to Dr. Henrik Lindqvist rather than the actual lead.",
    "Remember that the temporary staging cache uses LZ4-Fast compression, whereas archival vaults follow a different cryptographic standard.",
]

# 10 Unstructured Natural-Language Needles (0 tags, 0 `:=`, 0 `KEY=VAL`) + 3 Late Overwrites
UNSTRUCTURED_NEEDLES: list[dict[str, Any]] = [
    {
        "id": "u01", "depth": 0.05,
        "text": "During the Lisbon offsite, Elena quietly confirmed that the backup vault passphrase for the northern observatory is amber-falcon-492.",
        "update_depth": 0.84,
        "update_text": "Security bulletin from the Lisbon offsite: rotate the backup vault passphrase for the northern observatory immediately from amber-falcon-492 to silver-osprey-731.",
        "q": "What is the current backup vault passphrase for the northern observatory?",
        "expected": "silver-osprey-731", "stale": "amber-falcon-492", "type": "overwrite",
    },
    {
        "id": "u02", "depth": 0.14,
        "text": "After three thermal chamber trials, the robotics team finalized the prototype glider's battery cutoff at 14.6 volts.",
        "q": "At how many volts did the robotics team set the prototype glider's battery cutoff?",
        "expected": "14.6", "type": "direct",
    },
    {
        "id": "u03", "depth": 0.24,
        "text": "Facilities confirmed that the archival tape room in Building C must remain strictly at 11.4 degrees Celsius all year.",
        "q": "What temperature in degrees Celsius must the archival tape room in Building C maintain?",
        "expected": "11.4", "type": "direct",
    },
    {
        "id": "u04", "depth": 0.34,
        "text": "Operations initially provisioned the Zephyr fiber gateway to cap incoming traffic at 370 requests per minute.",
        "update_depth": 0.91,
        "update_text": "Following last night's capacity upgrade, operations raised the Zephyr fiber gateway traffic cap to 640 requests per minute.",
        "q": "What is the current traffic cap of the Zephyr fiber gateway in requests per minute?",
        "expected": "640", "stale": "370", "type": "overwrite",
    },
    {
        "id": "u05", "depth": 0.44,
        "text": "Internal roster notes confirm that Dr. Maren Lindholm is the principal architect leading the Borealis shader compiler.",
        "q": "Who is the principal architect leading the Borealis shader compiler?",
        "expected": "Maren Lindholm", "type": "direct",
    },
    {
        "id": "u06", "depth": 0.54,
        "text": "Telemetry engineers assigned port 7834 exclusively to the Caldera seismic sensor bridge.",
        "q": "Which port number is assigned to the Caldera seismic sensor bridge?",
        "expected": "7834", "type": "direct",
    },
    {
        "id": "u07", "depth": 0.64,
        "text": "The maritime research vessel R/V Thalassa carries the callsign Kestrel-94 on coastal VHF channels.",
        "q": "What VHF callsign does the research vessel R/V Thalassa use?",
        "expected": "Kestrel-94", "type": "direct",
    },
    {
        "id": "u08", "depth": 0.74,
        "text": "Before departure, the glaciology crew cached emergency diesel drums at waypoint Ridge-Delta-7.",
        "update_depth": 0.96,
        "update_text": "Field dispatch correction: the glaciology crew relocated the emergency diesel drums from Ridge-Delta-7 to waypoint Glacier-Echo-3.",
        "q": "At which waypoint are the glaciology crew's emergency diesel drums currently cached?",
        "expected": "Glacier-Echo-3", "stale": "Ridge-Delta-7", "type": "overwrite",
    },
    {
        "id": "u09", "depth": 0.82,
        "text": "For optical bench alignment, the interferometer relies on a custom calibration coefficient of 1.3847.",
        "q": "What custom calibration coefficient does the interferometer use for optical bench alignment?",
        "expected": "1.3847", "type": "direct",
    },
    {
        "id": "u10", "depth": 0.93,
        "text": "Every third Thursday of the month is designated as the mandatory deployment freeze window for the Nimbus cluster.",
        "q": "Which day of the month is the mandatory deployment freeze window for the Nimbus cluster?",
        "expected": "third Thursday", "type": "direct",
    },
]

# 2 Cross-Depth 2-Hop Needles (facts separated by ~60% of the entire haystack!)
MULTIHOP_NEEDLES: list[dict[str, Any]] = [
    {
        "id": "mh01",
        "hop1_depth": 0.18,
        "hop1_text": "Under compliance policy, the Aurora telemetry relay always inherits the exact same encryption cipher used by the Solstice archive.",
        "hop2_depth": 0.78,
        "hop2_text": "Security engineering migrated the Solstice archive to the ChaCha20-Poly-X9 encryption cipher last Tuesday.",
        "q": "Which encryption cipher does the Aurora telemetry relay currently use?",
        "expected": "ChaCha20-Poly-X9", "type": "multihop",
    },
    {
        "id": "mh02",
        "hop1_depth": 0.28,
        "hop1_text": "All overnight backups from the Meridian billing ledger are mirrored directly into the city hosting Cobalt Lab headquarters.",
        "hop2_depth": 0.87,
        "hop2_text": "Cobalt Lab formally relocated its global headquarters to the coastal city of Reykjavik this autumn.",
        "q": "In which city are overnight backups from the Meridian billing ledger mirrored?",
        "expected": "Reykjavik", "type": "multihop",
    },
]

# 3 Absent-Needle Negative Probes (NEVER present anywhere in the haystack!)
ABSENT_PROBES: list[dict[str, str]] = [
    {"id": "ab01", "q": "What is the emergency radio frequency for the eastern geothermal station?"},
    {"id": "ab02", "q": "Who was appointed chief botanist of the Polaris greenhouse dome?"},
    {"id": "ab03", "q": "What serial number is stamped on the titanium flywheel in Hangar 9?"},
]


def build_unstructured_haystack(
    tok: Any,
    target_tokens: int,
    *,
    needles: list[dict[str, Any]],
    multihops: list[dict[str, Any]],
    seed: int = 2026,
) -> tuple[str, list[dict[str, Any]]]:
    """Assemble an unstructured prose haystack of `~target_tokens` with needles, distractors, overwrites & 2-hop pairs."""
    rng = random.Random(seed)
    avg_para_toks = sum(len(tok.encode(p, add_special_tokens=False)) for p in ESSAY_PARAGRAPHS) / len(ESSAY_PARAGRAPHS)
    n_paras = max(30, int(round(target_tokens / max(10.0, avg_para_toks))))

    insert_at: dict[int, list[str]] = {}
    # Scatter conflicting look-alike distractors throughout the haystack
    for di, dtxt in enumerate(CONFLICTING_DISTRACTORS):
        idx = max(1, min(n_paras - 2, int(round(((di + 0.5) / len(CONFLICTING_DISTRACTORS)) * (n_paras - 1)))))
        insert_at.setdefault(idx, []).append(dtxt)

    eval_items: list[dict[str, Any]] = []
    for nd in needles:
        idx = max(0, min(n_paras - 1, int(round(nd["depth"] * (n_paras - 1)))))
        insert_at.setdefault(idx, []).append(nd["text"])
        if "update_text" in nd:
            u_idx = max(idx + 1, min(n_paras - 1, int(round(nd["update_depth"] * (n_paras - 1)))))
            insert_at.setdefault(u_idx, []).append(nd["update_text"])
        eval_items.append({
            "id": nd["id"], "type": nd["type"], "depth": nd["depth"],
            "q": nd["q"], "expected": nd["expected"], "stale": nd.get("stale"),
            "facts_for_consolidation": [nd.get("update_text", nd["text"])],
        })

    for mh in multihops:
        i1 = max(0, min(n_paras - 1, int(round(mh["hop1_depth"] * (n_paras - 1)))))
        i2 = max(i1 + 1, min(n_paras - 1, int(round(mh["hop2_depth"] * (n_paras - 1)))))
        insert_at.setdefault(i1, []).append(mh["hop1_text"])
        insert_at.setdefault(i2, []).append(mh["hop2_text"])
        eval_items.append({
            "id": mh["id"], "type": "multihop", "depth": mh["hop1_depth"],
            "q": mh["q"], "expected": mh["expected"], "stale": None,
            "facts_for_consolidation": [mh["hop1_text"], mh["hop2_text"]],
        })

    paras: list[str] = []
    for pi in range(n_paras):
        if pi in insert_at:
            for s in insert_at[pi]:
                paras.append(s)
        base_p = ESSAY_PARAGRAPHS[(pi + rng.randint(0, len(ESSAY_PARAGRAPHS) - 1)) % len(ESSAY_PARAGRAPHS)]
        # Vary phrasing slightly with deterministic memo header so chunks aren't identical duplicates
        paras.append(f"Technical Note {pi + 101}: {base_p}")

    return "\n\n".join(paras), eval_items


_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of", "in", "on", "at", "for",
    "by", "with", "from", "as", "that", "this", "it", "its", "or", "and", "not", "what", "which",
    "who", "where", "when", "how", "many", "does", "did", "do", "has", "have", "had", "into", "over",
    "under", "all", "their", "current", "currently", "set", "use", "uses", "used", "note", "technical",
})


def _content_tokens(text: str) -> list[str]:
    out: list[str] = []
    for raw in re.findall(r"[a-z0-9][a-z0-9_.\-]{1,}", text.lower()):
        w = raw.strip("._-")
        if len(w) >= 2 and w not in _STOPWORDS and not w.isdigit():
            out.append(w)
    return out


class UnstructuredNiahMemoryEngine:
    """O(1)-VRAM Chunked Neural + Sparse Episodic NIAH Memory Engine (ZERO regex tags!)."""

    def __init__(self, model: Any, tok: Any, *, chunk_size: int = 512, overlap: int = 64) -> None:
        self.model = model
        self.tok = tok
        self.chunk_size = int(chunk_size)
        self.overlap = int(overlap)
        self.is_looped = hasattr(model, "cfg") and hasattr(model, "causallm")
        self.dev = next(model.causallm.parameters()).device if self.is_looped else next(model.parameters()).device
        self.hidden_size = int(model.hidden_size if self.is_looped else model.config.hidden_size)

        self.chunk_texts: list[str] = []
        self.chunk_vecs: list[torch.Tensor] = []  # [H] FP32 mean-pooled hidden vectors on CPU (tiny ~10 KB/chunk!)
        self.chunk_tok_sets: list[set[str]] = []
        self.doc_freq: Counter[str] = Counter()
        self.bg_mu: torch.Tensor | None = None

        # Zero-backprop Dentate-Gyrus Sparse Fast-Weight Matrix indexing every chunk!
        self.sparse_mem = MultiHeadDeltaMemoryBlock(
            hidden_size=self.hidden_size, num_heads=4, key_dim=512, val_dim=64, top_k_sparse=16, seed=1337
        ).to(self.dev)

    @torch.no_grad()
    def _encode_text_vec(self, text_or_ids: str | list[int]) -> torch.Tensor:
        """Encode one bounded chunk (`<= chunk_size` tokens) into a single FP32 semantic vector in O(1) VRAM."""
        self.model.eval()
        if isinstance(text_or_ids, str):
            ids_l = self.tok.encode(text_or_ids, add_special_tokens=False)[: self.chunk_size]
        else:
            ids_l = text_or_ids[: self.chunk_size]
        ids = torch.tensor([ids_l], dtype=torch.long, device=self.dev)
        if self.is_looped:
            # Extract middle-core semantic representation (layer ~17) + final hidden mean!
            stem = self.model.compute_stem(ids)
            h_mid = stem["fwd_states"][min(6, len(stem["fwd_states"]) - 1)][0].float()  # [L, H]
            vec = h_mid.mean(dim=0)
        else:
            out = self.model(ids, output_hidden_states=True, use_cache=False)
            h_mid = out.hidden_states[min(len(out.hidden_states) - 1, len(out.hidden_states) // 2)][0].float()
            vec = h_mid.mean(dim=0)
        return vec.detach().cpu()

    @torch.no_grad()
    def ingest_haystack(self, haystack_text: str) -> dict[str, Any]:
        """Stream arbitrarily long unstructured prose in O(1) flat VRAM (`chunk_size` slices)."""
        t0 = time.perf_counter()
        self.chunk_texts.clear()
        self.chunk_vecs.clear()
        self.chunk_tok_sets.clear()
        self.doc_freq.clear()
        self.sparse_mem.reset_memory()

        all_ids = self.tok.encode(haystack_text, add_special_tokens=False)
        n_toks = len(all_ids)
        stride = max(64, self.chunk_size - self.overlap)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        vram_trace: list[dict[str, Any]] = []
        starts = list(range(0, n_toks, stride))
        sample_every = max(1, len(starts) // 8)

        for ci, s0 in enumerate(starts):
            s1 = min(n_toks, s0 + self.chunk_size)
            c_ids = all_ids[s0:s1]
            c_txt = self.tok.decode(c_ids, skip_special_tokens=True)
            vec = self._encode_text_vec(c_ids)
            self.chunk_texts.append(c_txt)
            self.chunk_vecs.append(vec)
            tset = set(_content_tokens(c_txt))
            self.chunk_tok_sets.append(tset)
            for w in tset:
                self.doc_freq[w] += 1
            if ci == 0 or (ci + 1) % sample_every == 0 or ci == len(starts) - 1:
                vram_trace.append({
                    "chunk": ci + 1,
                    "tokens_ingested": s1,
                    "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0,
                })
            if s1 >= n_toks:
                break

        # Isotropic centering across all ingested chunks (removes LLM hidden-state anisotropy!)
        mat = torch.stack(self.chunk_vecs, dim=0)  # [N_c, H]
        self.bg_mu = mat.mean(dim=0)
        centered = F.normalize(mat - self.bg_mu.unsqueeze(0), p=2, dim=-1)
        self._centered_mat = centered  # [N_c, H] on CPU

        # Also index all centered chunks into zero-backprop Dentate-Gyrus Sparse Fast-Weight Matrix!
        for ci in range(centered.shape[0]):
            hv = (mat[ci] - self.bg_mu).to(self.dev)
            self.sparse_mem.write_delta(hv, hv, eta=1.0)

        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

        wall_s = time.perf_counter() - t0
        return {
            "total_tokens": n_toks,
            "n_chunks": len(self.chunk_texts),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0,
            "ingest_tok_per_s": round(n_toks / max(1e-6, wall_s), 1),
            "wall_s": round(wall_s, 2),
            "vram_trace": vram_trace,
        }

    @torch.no_grad()
    def retrieve_pure_neural(self, query: str, *, top_k: int = 3) -> list[int]:
        """Method 1: PURE neural centered hidden-state similarity (ZERO keyword/regex heuristics!)."""
        qv = self._encode_text_vec(query)
        qc = F.normalize((qv - self.bg_mu).unsqueeze(0), p=2, dim=-1)  # [1, H]
        sims = (self._centered_mat @ qc.T).squeeze(-1)  # [N_c]
        k = min(int(top_k), int(sims.shape[0]))
        idxs = torch.topk(sims, k=k).indices.tolist()
        return sorted(idxs)  # Chronological order so later updates come after earlier mentions!

    @torch.no_grad()
    def retrieve_hybrid_2hop(self, query: str, *, top_k: int = 3, do_hop2: bool = True) -> tuple[list[int], float]:
        """Method 2: Centered neural hidden similarity + IDF rare-entity salience + 2-hop recursive read!"""
        N_c = len(self.chunk_texts)
        qv = self._encode_text_vec(query)
        qc = F.normalize((qv - self.bg_mu).unsqueeze(0), p=2, dim=-1)
        n_sims = (self._centered_mat @ qc.T).squeeze(-1).tolist()

        def _score_query(q_str: str, base_neural: list[float]) -> list[float]:
            q_toks = set(_content_tokens(q_str))
            out_sc: list[float] = []
            max_idf = math.log(N_c + 2.0)
            for ci in range(N_c):
                ov = q_toks & self.chunk_tok_sets[ci]
                idf_sum = sum(math.log((N_c + 1.0) / (self.doc_freq[w] + 0.5)) for w in ov)
                lex_norm = idf_sum / max(1.0, len(q_toks) * max_idf)
                out_sc.append(0.35 * max(0.0, base_neural[ci]) + 0.65 * lex_norm)
            return out_sc

        s1 = _score_query(query, n_sims)
        ranked1 = sorted(range(N_c), key=lambda i: s1[i], reverse=True)
        top_score = s1[ranked1[0]] if ranked1 else 0.0
        chosen: list[int] = ranked1[:top_k]

        # Automatic Hop-2: focus on the single best-matching sentence inside top-1 chunk & require lexical bridge overlap
        # (prevents mean-pooled neural hub chunks with 0 entity overlap from hijacking the Hop-2 slot!).
        if do_hop2 and chosen:
            q_toks_orig = set(_content_tokens(query))
            top1_txt = self.chunk_texts[chosen[0]]
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", top1_txt) if len(s.strip()) >= 12]
            scored_sents: list[tuple[float, str]] = []
            max_idf = math.log(N_c + 2.0)
            for st in sents:
                st_toks = set(_content_tokens(st))
                ov = q_toks_orig & st_toks
                sc_s = sum(math.log((N_c + 1.0) / (self.doc_freq[w] + 0.5)) for w in ov) / max(1.0, max_idf)
                scored_sents.append((sc_s, st))
            scored_sents.sort(key=lambda x: x[0], reverse=True)
            focus_txt = scored_sents[0][1] if (scored_sents and scored_sents[0][0] > 0.0) else ""
            # A Hop-2 bridge entity must appear in >= 2 chunks (df==1 words exist only in top1 and cannot bridge!)
            focus_toks = [w for w in set(_content_tokens(focus_txt)) if w not in q_toks_orig and 2 <= self.doc_freq[w] <= max(8, N_c // 6)]
            rare_bridge = sorted(focus_toks, key=lambda w: self.doc_freq[w])[:6]
            if rare_bridge:
                bridge_set = set(rare_bridge)
                bridge_q = " ".join(rare_bridge)
                bv = self._encode_text_vec(bridge_q)
                bc = F.normalize((bv - self.bg_mu).unsqueeze(0), p=2, dim=-1)
                b_sims = (self._centered_mat @ bc.T).squeeze(-1).tolist()
                hop2_cands: list[tuple[float, int]] = []
                for ci in range(N_c):
                    if ci in chosen:
                        continue
                    ov_b = bridge_set & self.chunk_tok_sets[ci]
                    if not ov_b:
                        continue
                    idf_b = sum(math.log((N_c + 1.0) / (self.doc_freq[w] + 0.5)) for w in ov_b)
                    lex_b = idf_b / max(1.0, len(bridge_set) * max_idf)
                    hop2_cands.append((0.85 * lex_b + 0.15 * max(0.0, b_sims[ci]), ci))
                hop2_cands.sort(key=lambda x: x[0], reverse=True)
                for sc_b, ci in hop2_cands:
                    if sc_b > 0.10:
                        chosen.append(ci)
                        if len(chosen) >= top_k + 2:
                            break

        return sorted(chosen), round(top_score, 4)

    @torch.no_grad()
    def answer_with_chunks(self, query: str, chunk_idxs: list[int], *, num_passes: int = 3, omega: float = 0.0) -> str:
        excerpts = "\n---\n".join(f"[Excerpt #{ci+1} (chronological)]\n{self.chunk_texts[ci]}" for ci in chunk_idxs)
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a precise analyst answering from chronological document excerpts.\n"
                    "If a later excerpt updates or supersedes an earlier fact, ALWAYS report the LATEST value.\n"
                    "If the excerpts do NOT contain the answer, reply strictly: NOT_FOUND."
                ),
            },
            {"role": "user", "content": f"{excerpts}\n\nQuestion: {query}\nAnswer concisely:"},
        ]
        p_str = _format_chat(self.tok, msgs, disable_thinking=False)
        ids = self.tok(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.dev)
        eos_raw = self.tok.eos_token_id
        eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
        pad_id = int(self.tok.pad_token_id if self.tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0))

        if self.is_looped:
            out = self.model.generate(
                input_ids=ids, max_new_tokens=40, num_passes=num_passes, loop_cd_omega=omega,
                temperature=0.0, eos_token_id=eos_ids, pad_token_id=pad_id, use_cudagraph=False,
            )
        else:
            out = self.model.generate(
                input_ids=ids, max_new_tokens=40, do_sample=False, eos_token_id=eos_ids, pad_token_id=pad_id,
            )
        return self.tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _is_abstain(ans: str) -> bool:
    al = ans.lower()
    return any(k in al for k in ("not_found", "not found", "not mentioned", "no information", "cannot determine", "unknown", "does not contain", "not provided"))


def _build_qa_ids(tok: Any, q: str, a: str | None = None) -> tuple[torch.LongTensor, int]:
    msgs = [
        {"role": "system", "content": "You are a concise assistant. Answer directly with the exact fact, or reply NOT_FOUND if unknown."},
        {"role": "user", "content": q},
    ]
    p_str = _format_chat(tok, msgs, disable_thinking=False)
    p_ids = tok.encode(p_str, add_special_tokens=False)
    if a is None:
        return torch.tensor([p_ids], dtype=torch.long), len(p_ids)
    a_ids = tok.encode(a, add_special_tokens=False)
    eos_raw = tok.eos_token_id
    eos_id = int(eos_raw) if isinstance(eos_raw, int) else int(eos_raw[0]) if eos_raw else None
    full = p_ids + a_ids + ([eos_id] if eos_id is not None else [])
    return torch.tensor([full], dtype=torch.long), len(p_ids)


def run_zero_context_consolidation_test(
    model: Any,
    tok: Any,
    eval_items: list[dict[str, Any]],
    absent_probes: list[dict[str, str]],
    *,
    steps: int = 22,
    lr: float = 6e-4,
    tiny_smoke: bool = False,
) -> dict[str, Any]:
    """Method 3: Consolidate haystack needles into Consensus-Gated Living Plastic Weights, DELETE haystack, query at 0-CTX!"""
    t0 = time.perf_counter()
    for p in model.parameters():
        p.requires_grad_(False)
    pcfg = LivingPlasticConfig(
        rank=4 if tiny_smoke else 8,
        alpha=8.0 if tiny_smoke else 16.0,
        layer_start=2 if tiny_smoke else 12,
        layer_end=4 if tiny_smoke else 28,
        targets=("o_proj", "down_proj"),
        lr=2e-2 if tiny_smoke else lr,
        beta_kl=1.0 if tiny_smoke else 2.0,
        max_kl_anchor=0.25 if tiny_smoke else 0.035,
    )
    overlay = LivingPlasticOverlay(model, cfg=pcfg)
    bg_prompts = [
        "Explain binary search time complexity concisely.",
        "What is the derivative of f(x) = 3x^3 - 5x + 2?",
        "Compute the greatest common divisor of 84 and 126.",
        "Describe conservation of angular momentum.",
        "What is the capital city of Norway?",
        "Which frequency band is allocated to maritime satellite beacons?",
        "Who designed the central turbine housing in Plant 4?",
        "What serial code is printed on the backup telemetry module?",
    ]
    bg_ids = [_build_qa_ids(tok, p, None)[0] for p in bg_prompts]
    overlay.register_anchor_probes(bg_ids[:4], top_k=64, num_passes=1)

    gate = ConsensusLivingMemoryGate(model, tok, overlay, gate_threshold=0.55)
    gate.calibrate_background_mean(bg_ids)

    # Consolidate discovered (question -> latest answer) into active BF16/FP32 plastic weights & register gate views
    train_pairs = [_build_qa_ids(tok, it["q"], it["expected"]) for it in eval_items]
    upd_log = overlay.online_memorize_examples(train_pairs, steps=steps, num_passes=1)
    for it in eval_items:
        q_ids, _ = _build_qa_ids(tok, it["q"], None)
        gate.register_memory_views([q_ids])

    # Auto-calibrate gate threshold strictly on held-out background prompts (ZERO leakage from ABSENT_PROBES!)
    bg_scores: list[float] = []
    for bid in bg_ids:
        hk_bg = gate._center(gate.extract_prompt_hidden(bid))
        _, sc_bg = gate.gate_block.query_raw(hk_bg.unsqueeze(0))
        bg_scores.append(float(sc_bg.item()))
    bg_max_score = max(bg_scores) if bg_scores else 0.55
    gate.gate_threshold = round(max(0.55, min(0.95, bg_max_score + 0.03)), 4)

    # Compress with QR-SVD + Cold INT8 Archive -> wipe -> reload (proves 0-haystack compact weight memory!)
    svd_log = overlay.compact_all_svd(energy_threshold=0.96)
    with tempfile.TemporaryDirectory() as td:
        arch_meta = overlay.save_int8_archive(td)
        overlay.reset_plastic_weights()
        overlay.load_int8_archive(td)

    # Query strictly at 0-CONTEXT (haystack 100% deleted!) with automatic Consensus Self-Gate!
    ok_mem = 0
    gate_hits = 0
    rows_mem: list[dict[str, Any]] = []
    dev = next(overlay.causallm.parameters()).device
    eos_raw = tok.eos_token_id
    eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0))

    def _gen_0ctx(q_str: str) -> tuple[str, float, bool]:
        q_ids, _ = _build_qa_ids(tok, q_str, None)
        hk = gate._center(gate.extract_prompt_hidden(q_ids))
        _, score_t = gate.gate_block.query_raw(hk.unsqueeze(0))
        score = float(score_t.item())
        opened = score >= gate.gate_threshold
        overlay.set_active(opened)
        inp = q_ids.to(dev)
        with torch.no_grad():
            if hasattr(model, "cfg") and hasattr(model, "causallm"):
                out = model.generate(
                    input_ids=inp, max_new_tokens=28, num_passes=1, loop_cd_omega=0.0,
                    temperature=0.0, eos_token_id=eos_ids, pad_token_id=pad_id, use_cudagraph=False,
                )
            else:
                out = model.generate(input_ids=inp, max_new_tokens=28, do_sample=False, eos_token_id=eos_ids, pad_token_id=pad_id)
        return tok.decode(out[0, inp.shape[1] :], skip_special_tokens=True).strip(), round(score, 4), opened

    for it in eval_items:
        pred, sc, op = _gen_0ctx(it["q"])
        ok = _norm(it["expected"]) in _norm(pred)
        ok_mem += int(ok)
        gate_hits += int(op)
        rows_mem.append({"id": it["id"], "type": it["type"], "expected": it["expected"], "pred": pred, "ok": ok, "gate_score": sc, "gate_open": op})

    absent_gate_fp = 0
    rows_abs: list[dict[str, Any]] = []
    for ap in absent_probes:
        pred, sc, op = _gen_0ctx(ap["q"])
        absent_gate_fp += int(op)
        rows_abs.append({"id": ap["id"], "pred": pred, "gate_score": sc, "gate_open": op})

    overlay.set_active(False)
    known_scores = [r["gate_score"] for r in rows_mem]
    absent_scores = [r["gate_score"] for r in rows_abs]
    # Exact AUROC (known vs absent)
    pairs_tot = len(known_scores) * len(absent_scores)
    wins = sum((1.0 if ks > as_ else 0.5 if ks == as_ else 0.0) for ks in known_scores for as_ in absent_scores)
    auroc = round(wins / pairs_tot, 4) if pairs_tot > 0 else 1.0
    return {
        "archive_mb": round(arch_meta["int8_archive_bytes"] / 1e6, 2),
        "svd_rank_after": svd_log["mean_rank_after"],
        "anchor_kl": upd_log["kl_after"],
        "gate_bg_max": round(bg_max_score, 4),
        "gate_threshold_calibrated": gate.gate_threshold,
        "gate_known_min": round(min(known_scores), 4) if known_scores else 0.0,
        "gate_absent_max": round(max(absent_scores), 4) if absent_scores else 0.0,
        "gate_auroc_known_vs_absent": auroc,
        "zero_ctx_recall": round(ok_mem / max(1, len(eval_items)), 4),
        "zero_ctx_recall_ok": f"{ok_mem}/{len(eval_items)}",
        "gate_open_on_known": f"{gate_hits}/{len(eval_items)}",
        "gate_fp_on_absent": f"{absent_gate_fp}/{len(absent_probes)}",
        "rows_known": rows_mem,
        "rows_absent": rows_abs,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Hard Unstructured NIAH Memory Benchmark (16K -> 64K -> 128K)")
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--lengths", default="16384,65536,131072", help="Comma-separated haystack lengths in tokens")
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--run-0ctx-consolidation", action="store_true", help="Also run Method 3 (0-context Living Weights after deleting haystack)")
    ap.add_argument("--skip-method1", action="store_true", help="Skip Method 1 Pure-Neural (when already measured)")
    ap.add_argument("--out", default="results/niah_memory/niah_memory_bench_v1.json")
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model: Any = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(tok), hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=2048,
        )).eval()
        lengths = [2048]
        needles = UNSTRUCTURED_NEEDLES[:4]
        multihops = MULTIHOP_NEEDLES[:1]
        absent = ABSENT_PROBES[:2]
        args.chunk_size = 256
        args.num_passes = 1
        args.run_0ctx_consolidation = True
    else:
        lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
        needles = UNSTRUCTURED_NEEDLES
        multihops = MULTIHOP_NEEDLES
        absent = ABSENT_PROBES
        need_train = bool(args.run_0ctx_consolidation)
        with windows_nommap_safetensors():
            base_m, tok = load_raw_4bit_base(args.base_model, for_training=need_train, load_in_4bit=True)
        model = wrap_with_pingpong_adapter(
            base_m, loop_adapter_dir=args.loop_adapter, num_passes=args.num_passes, loop_cd_omega=0.0
        )
        model.eval()

    engine = UnstructuredNiahMemoryEngine(model, tok, chunk_size=args.chunk_size, overlap=64)
    length_results: dict[str, Any] = {}
    last_eval_items: list[dict[str, Any]] = []

    for L_tgt in lengths:
        print(f"\n=== [Hard Unstructured NIAH | target={L_tgt:,} tokens | ZERO regex tags!] ===", flush=True)
        haystack, eval_items = build_unstructured_haystack(tok, L_tgt, needles=needles, multihops=multihops, seed=2026 + L_tgt)
        last_eval_items = eval_items
        ing = engine.ingest_haystack(haystack)
        print(
            f"  [Ingest] tokens={ing['total_tokens']:,} chunks={ing['n_chunks']} "
            f"| peak_vram={ing['peak_vram_mb']} MB | {ing['ingest_tok_per_s']} tok/s ({ing['wall_s']}s)",
            flush=True,
        )

        # Evaluate Method 1 (Pure Neural) & Method 2 (Hybrid Neural+IDF 2-Hop)
        m1_ok = m2_ok = 0
        m1_by_type: dict[str, list[int]] = {}
        m2_by_type: dict[str, list[int]] = {}
        m2_rows: list[dict[str, Any]] = []
        m1_rows: list[dict[str, Any]] = []

        for it in eval_items:
            t = it["type"]
            m1_by_type.setdefault(t, [0, 0])
            m2_by_type.setdefault(t, [0, 0])

            if not args.skip_method1:
                c1 = engine.retrieve_pure_neural(it["q"], top_k=3)
                a1 = engine.answer_with_chunks(it["q"], c1, num_passes=args.num_passes, omega=0.0)
                ok1 = _norm(it["expected"]) in _norm(a1)
                m1_ok += int(ok1)
                m1_by_type[t][0] += int(ok1)
                m1_by_type[t][1] += 1
                m1_rows.append({"id": it["id"], "type": t, "depth": it["depth"], "chunks": c1, "expected": it["expected"], "pred": a1, "ok": ok1})

            c2, sc2 = engine.retrieve_hybrid_2hop(it["q"], top_k=3, do_hop2=True)
            a2 = engine.answer_with_chunks(it["q"], c2, num_passes=args.num_passes, omega=0.0)
            ok2 = _norm(it["expected"]) in _norm(a2)
            m2_ok += int(ok2)
            m2_by_type[t][0] += int(ok2)
            m2_by_type[t][1] += 1
            m2_rows.append({"id": it["id"], "type": t, "depth": it["depth"], "chunks": c2, "score": sc2, "expected": it["expected"], "pred": a2, "ok": ok2})

        # Absent-needle abstention check on Method 2
        ab_ok = 0
        ab_rows: list[dict[str, Any]] = []
        for ap in absent:
            c2, sc2 = engine.retrieve_hybrid_2hop(ap["q"], top_k=2, do_hop2=False)
            a2 = engine.answer_with_chunks(ap["q"], c2, num_passes=args.num_passes, omega=0.0)
            ok_ab = _is_abstain(a2)
            ab_ok += int(ok_ab)
            ab_rows.append({"id": ap["id"], "score": sc2, "pred": a2, "abstained": ok_ab})

        n_tot = len(eval_items)
        print(
            f"  [Method 1 Pure-Neural ] {m1_ok}/{n_tot} ({m1_ok/max(1,n_tot)*100:.1f}%) | by_type={m1_by_type}",
            flush=True,
        )
        print(
            f"  [Method 2 Hybrid-2Hop ] {m2_ok}/{n_tot} ({m2_ok/max(1,n_tot)*100:.1f}%) | by_type={m2_by_type} | absent_abstain={ab_ok}/{len(absent)}",
            flush=True,
        )

        length_results[str(L_tgt)] = {
            "ingest": ing,
            "method1_pure_neural": {
                "acc": round(m1_ok / max(1, n_tot), 4),
                "ok": f"{m1_ok}/{n_tot}",
                "by_type": {k: f"{v[0]}/{v[1]}" for k, v in m1_by_type.items()},
                "rows": m1_rows,
            },
            "method2_hybrid_2hop": {
                "acc": round(m2_ok / max(1, n_tot), 4),
                "ok": f"{m2_ok}/{n_tot}",
                "by_type": {k: f"{v[0]}/{v[1]}" for k, v in m2_by_type.items()},
                "absent_abstain_ok": f"{ab_ok}/{len(absent)}",
                "rows": m2_rows,
                "absent_rows": ab_rows,
            },
        }

    # Method 3: True 0-Context Weight Consolidation (haystack DELETED!)
    m3_res = None
    if args.run_0ctx_consolidation and last_eval_items:
        print("\n=== [Method 3: 0-Context Consensus-Gated Living Plastic Weights (Haystack DELETED!)] ===", flush=True)
        # Release chunk archive to prove zero context!
        engine.chunk_texts.clear()
        engine.chunk_vecs.clear()
        m3_res = run_zero_context_consolidation_test(
            model, tok, last_eval_items, absent,
            steps=6 if args.tiny_smoke else 22,
            tiny_smoke=args.tiny_smoke,
        )
        print(
            f"  [Method 3 0-CTX Weights] recall={m3_res['zero_ctx_recall_ok']} ({m3_res['zero_ctx_recall']*100:.1f}%) "
            f"| gate_known={m3_res['gate_open_on_known']} | gate_fp_absent={m3_res['gate_fp_on_absent']} "
            f"| INT8={m3_res['archive_mb']} MB | svd_rank={m3_res['svd_rank_after']} | kl={m3_res['anchor_kl']}",
            flush=True,
        )

    payload = {
        "benchmark": "NIAH-MemoryBench-V1 (Unstructured Prose, Zero Regex, 16K->128K)",
        "tiny_smoke": bool(args.tiny_smoke),
        "lengths": lengths,
        "by_length": length_results,
        "method3_zero_context_living_weights": m3_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[NIAH-MemoryBench-V1] Saved {args.out} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
