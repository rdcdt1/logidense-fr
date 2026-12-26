"""Paper B Reviewer Controls v2 (`eval_paper_b_reviewer_controls_b2.py`):
Two surgical, high-impact reviewer controls on `Qwen3.5-4B` (~7–10 min total on RTX 4070, `< 3.5 GB` VRAM),
saving incrementally via atomic merged JSON writes to `results/intelligence/qwen35_paper_b_reviewer_v2.json`:

  - **Control B-1 — Zero-Needle Pure-Prose OOD Control (~3 min on GPU):**
      1. Trains a fresh `2.02 MiB` BF16 `learned_salience_only` (`M_sal=64, M_lat=0`, `1,056,800` active params)
         scorer PURELY on natural authentic prose documents from `data/authentic_mix.jsonl`
         (`authentic_math`, `codeforces`, `authentic_science` only — ZERO synthetic needles, ZERO passcodes,
         ZERO retrieval templates, ZERO `verified_logic` synthetic syllogisms, and STRICTLY DISJOINT from the
         4 unseen `8k` Stage 2b evaluation documents!).
      2. Uses the exact self-supervised next-chunk post-RoPE SDPA attention distillation objective
         and saves checkpoint -> `adapters/qwen35_salience_pure_prose_zero_needle_b1.pt`.
      3. Evaluates BOTH raw AND zero-retrain NoPE Cosine-Dedup NMS (`tau_cos=0.88, penalty=50.0`) on:
         (a) Exact Track A-1c/A-1d evicted `4k–32k` NIAH (`n=12`, `m_sal=64`),
         (b) Exact Track A-1c/A-1d real `16k–64k` Multi-Hop QA (`n=9`, `max_new=512`, `m_sal=128`),
         (c) Exact Stage 2b 4-doc `8k` real-doc PPL split (with same-run `naive_rolling` & `v1_a1_salonly` refs).

  - **Control B-2 — Equalized-Budget Table 1 (`M=64`, `C_total=640`) + Fine-Grained 8-Token-Block `DeltaS` (~5 min):**
      - **Part 2a (Equalized-Budget Table 1, `C_total = 640` KV slots/layer across ALL 6 arms, `20.00 MiB` steady / `21.19 MiB` post-prefill peak):**
          1. `naive_rolling`:         `sink=64, win=576, m_sal=0,  m_lat=0`  (`640` slots)
          2. `heuristic_kv_norm`:     `sink=64, win=512, m_sal=64, m_lat=0`  (`640` slots)
          3. `heuristic_h2o_snapkv`:  `sink=64, win=512, m_sal=64, m_lat=0`  (`640` slots)
          4. `learned_latent_only`:   `sink=64, win=512, m_sal=0,  m_lat=64` (`640` slots, matched `M_lat=64` ckpt)
          5. `learned_dual_channel`:  `sink=64, win=512, m_sal=32, m_lat=32` (`640` slots, existing A-1 ckpt)
          6. `learned_salience_only`: `sink=64, win=512, m_sal=64, m_lat=0`  (`640` slots, existing A-1 ckpt)
        Evaluated on BOTH exact held-out SDPA attention error (`16` unseen `2k` seqs) AND exact evicted `4k–32k` NIAH (`n=12`).
      - **Part 2b (Fine-Grained 8-Token-Block `DeltaS` — arXiv:2609.27470):**
        Computes exact `block_size=8` GDN state drift `||S_after - S_before||_F / (||S_before||_F + 1e-6)`
        across the 8 GDN layers `[2, 6, 10, 14, 18, 22, 26, 30]` via a memory-safe rolling `Sink64+Win512`
        chunked prepass (`< 3.5 GB` VRAM), selecting `8` distinct 8-token blocks at `m_sal=64` on evicted
        `4k–32k` NIAH (`n=12`) and `16` distinct 8-token blocks at `m_sal=128` on real `16k–64k` Multi-Hop QA (`n=9`).

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u \\
      eval_paper_b_reviewer_controls_b2.py --only b1,b2 \\
      --out results/intelligence/qwen35_paper_b_reviewer_v2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
for p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from qwen35_kv_v2_dedup_pyramid import dedup_nms_topk_salience
from qwen35_learned_kv_compressor import (
    KVConsolidatorConfig,
    LayerKVConsolidator,
    Qwen35LearnedKVBank,
    compute_gqa_sdpa_and_importance,
)

# ---------------------------------------------------------------------------
# Architecture & Benchmark Constants (Exact Paper B / Track A-1c / A-1d Match)
# ---------------------------------------------------------------------------

FULL_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31)
DELTAS_GDN_LAYERS: tuple[int, ...] = (2, 6, 10, 14, 18, 22, 26, 30)

QWEN35_NUM_FULL_LAYERS = 8
QWEN35_NUM_KV_HEADS = 4
QWEN35_HEAD_DIM = 256
QWEN35_BF16_BYTES = 2
QWEN35_BYTES_PER_SLOT = QWEN35_NUM_FULL_LAYERS * 2 * QWEN35_NUM_KV_HEADS * QWEN35_HEAD_DIM * QWEN35_BF16_BYTES  # 32,768 B = 32 KiB

# Exact 4 Stage 2b unseen 8,192-token evaluation documents (rows 0..40 of data/authentic_mix.jsonl)
STAGE2B_EVAL_DOC_RECORD_IDS: tuple[tuple[str, ...], ...] = (
    (
        "neg-42-540", "cf-2244", "authmath-3343", "authmath-3397",
        "cf-908", "cf-1289", "logic-42-501", "authmath-1203",
        "authmath-3078", "authmath-389", "authmath-2366", "authmath-333",
    ),
    (
        "authmath-2374", "arith-42-298", "authmath-3134", "authmath-2101",
        "logicmc-42-234", "cf-1874", "cf-253", "comp-42-151", "cf-333",
    ),
    (
        "cf-1419", "cf-1030", "logicmc-42-647", "cf-305",
        "cf-757", "cf-947", "cf-2180",
    ),
    (
        "logic-42-664", "arith-42-634", "authmath-3115", "authmath-3390",
        "neg-42-491", "cf-2450", "logicmc-42-283", "authmath-59",
        "authmath-1863", "authmath-1049", "authmath-2738", "cf-1197",
        "authmath-997",
    ),
)
STAGE2B_RESERVED_RECORD_ID_SET: frozenset[str] = frozenset(
    rid for grp in STAGE2B_EVAL_DOC_RECORD_IDS for rid in grp
)

# Strictly authentic natural-prose categories (excludes synthetic-z3-verified `verified_logic`!)
ALLOWED_PURE_PROSE_CATEGORIES: frozenset[str] = frozenset({
    "authentic_math",
    "codeforces",
    "authentic_science",
})

# Forbidden synthetic needle / passcode / QA / retrieval template strings (verified 0 hits in pure-prose training!)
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

STAGE2B_PPL_REFERENCE: dict[str, float] = {
    "full_kv": 2.9899,
    "naive_rolling": 3.1728,
    "heuristic_deltas_blk64": 3.1639,
    "heuristic_h2o_accum": 3.1566,
    "paper_b_v1_salience_only": 3.2212,
    "track_b1_v2_prose_retr_dedup": 3.2091,
}


# ---------------------------------------------------------------------------
# Equalized-Budget Table 1 Specification & Slot Accounting (C_total = 640)
# ---------------------------------------------------------------------------

def kv_mib_for_slots(
    slots_per_layer: int,
    *,
    num_full_layers: int = QWEN35_NUM_FULL_LAYERS,
    num_kv_heads: int = QWEN35_NUM_KV_HEADS,
    head_dim: int = QWEN35_HEAD_DIM,
    dtype_bytes: int = QWEN35_BF16_BYTES,
) -> float:
    """Exact BF16 full-attention KV footprint in MiB for `slots_per_layer` retained slots."""
    total_bytes = int(slots_per_layer) * int(num_full_layers) * 2 * int(num_kv_heads) * int(head_dim) * int(dtype_bytes)
    return round(total_bytes / (1024 ** 2), 4)


@dataclass(frozen=True)
class EqualizedArmSpec:
    arm: str
    sink: int
    window: int
    m_sal: int
    m_lat: int
    fold_trigger: int = 128

    @property
    def total_kv_slots(self) -> int:
        return int(self.sink) + int(self.window) + int(self.m_sal) + int(self.m_lat)

    @property
    def extra_memory_slots(self) -> int:
        return int(self.m_sal) + int(self.m_lat)

    @property
    def steady_kv_mib(self) -> float:
        return kv_mib_for_slots(self.total_kv_slots)

    @property
    def max_prefold_kv_mib(self) -> float:
        return kv_mib_for_slots(self.total_kv_slots + int(self.fold_trigger))

    def to_budget_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "total_slots_per_layer": self.total_kv_slots,
            "extra_memory_slots": self.extra_memory_slots,
            "steady_kv_mib": self.steady_kv_mib,
            "max_prefold_kv_mib": self.max_prefold_kv_mib,
        }


TABLE1_EQUALIZED_ARMS: tuple[EqualizedArmSpec, ...] = (
    EqualizedArmSpec(arm="naive_rolling",         sink=64, window=576, m_sal=0,  m_lat=0,  fold_trigger=128),
    EqualizedArmSpec(arm="heuristic_kv_norm",     sink=64, window=512, m_sal=64, m_lat=0,  fold_trigger=128),
    EqualizedArmSpec(arm="heuristic_h2o_snapkv",  sink=64, window=512, m_sal=64, m_lat=0,  fold_trigger=128),
    EqualizedArmSpec(arm="learned_latent_only",   sink=64, window=512, m_sal=0,  m_lat=64, fold_trigger=128),
    EqualizedArmSpec(arm="learned_dual_channel",  sink=64, window=512, m_sal=32, m_lat=32, fold_trigger=128),
    EqualizedArmSpec(arm="learned_salience_only", sink=64, window=512, m_sal=64, m_lat=0,  fold_trigger=128),
)


def validate_equalized_table1_specs(
    specs: tuple[EqualizedArmSpec, ...] = TABLE1_EQUALIZED_ARMS,
    expected_total_slots: int = 640,
) -> dict[str, Any]:
    """Assert every Table 1 arm has identical `total_kv_slots` and identical steady/cap KV MiB."""
    arm_names = [s.arm for s in specs]
    if len(arm_names) != len(set(arm_names)):
        raise ValueError(f"Duplicate arm names in Table 1 specs: {arm_names}")
    for s in specs:
        if s.total_kv_slots != int(expected_total_slots):
            raise ValueError(
                f"Arm {s.arm!r} has total_kv_slots={s.total_kv_slots}, expected {expected_total_slots}"
            )
    steady_set = {s.steady_kv_mib for s in specs}
    cap_set = {s.max_prefold_kv_mib for s in specs}
    if len(steady_set) != 1 or len(cap_set) != 1:
        raise ValueError(f"Unequal KV MiB across arms: steady={steady_set}, cap={cap_set}")
    return {
        "n_arms": len(specs),
        "equalized_total_slots_per_layer": int(expected_total_slots),
        "equalized_steady_kv_mib": next(iter(steady_set)),
        "equalized_prefold_cap_kv_mib": next(iter(cap_set)),
        "arms": {s.arm: s.to_budget_dict() for s in specs},
    }


# ---------------------------------------------------------------------------
# Atomic Incremental JSON Writer
# ---------------------------------------------------------------------------

def _save_merged_atomic(path: str, key: str, payload: Any) -> None:
    """Atomically merge `key -> payload` into JSON file at `path` via temp file + `os.replace`."""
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
# Zero-Needle Pure-Prose Dataset & Exact Stage 2b 4-Doc 8k Eval Split
# ---------------------------------------------------------------------------

def extract_record_text(obj: dict[str, Any], *, include_system: bool = False) -> str:
    """Extract clean prose text from an `authentic_mix.jsonl` record."""
    txt = obj.get("text") or obj.get("prompt") or ""
    if txt:
        return str(txt)
    msgs = obj.get("messages", [])
    parts = []
    for m in msgs:
        role = str(m.get("role", ""))
        if (not include_system) and role == "system":
            continue
        content = str(m.get("content", "")).strip()
        if content:
            parts.append(content)
    return "\n\n".join(parts)


def find_forbidden_needle_matches(text: str) -> list[str]:
    """Return any forbidden synthetic needle/passcode/template substrings present in `text`."""
    low = text.lower()
    return [marker for marker in FORBIDDEN_NEEDLE_SUBSTRINGS if marker.lower() in low]


def load_stage2b_eval_doc_records(data_path: str) -> list[dict[str, Any]]:
    """Load the EXACT 4 Stage 2b unseen 8k evaluation documents by their exact record IDs."""
    by_id: dict[str, dict[str, Any]] = {}
    needed = set(STAGE2B_RESERVED_RECORD_ID_SET)
    with open(data_path, "r", encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            rid = str(obj.get("id", ""))
            if rid in needed:
                by_id[rid] = {"row_idx": row_idx, "obj": obj}
                if len(by_id) == len(needed):
                    break

    missing = sorted(needed - set(by_id.keys()))
    if missing:
        raise RuntimeError(f"Missing Stage 2b eval record IDs in {data_path}: {missing[:8]}")

    docs_meta: list[dict[str, Any]] = []
    for doc_idx, id_group in enumerate(STAGE2B_EVAL_DOC_RECORD_IDS):
        texts = []
        cats = set()
        for rid in id_group:
            rec = by_id[rid]["obj"]
            cats.add(str(rec.get("category", "unknown")))
            # Match Stage 2b / Track B-1 full-record concatenation
            msgs = rec.get("messages", [])
            t_rec = "\n".join(str(m.get("content", "")) for m in msgs) if msgs else extract_record_text(rec, include_system=True)
            texts.append(t_rec + "\n\n")
        joined = "".join(texts)
        docs_meta.append({
            "doc_idx": doc_idx,
            "record_ids": list(id_group),
            "categories": sorted(cats),
            "text": joined,
            "sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16],
        })
    return docs_meta


def load_stage2b_eval_docs_tokens(
    tok: Any,
    data_path: str,
    target_toks: int = 8192,
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Tokenize the EXACT 4 Stage 2b unseen 8k evaluation documents (truncating each to `target_toks`)."""
    docs_raw = load_stage2b_eval_doc_records(data_path)
    tensors: list[torch.Tensor] = []
    meta_out: list[dict[str, Any]] = []
    for d in docs_raw:
        ids = tok.encode(d["text"], add_special_tokens=False)
        raw_len = len(ids)
        if raw_len < target_toks:
            raise RuntimeError(
                f"Stage 2b eval doc {d['doc_idx']} tokenized to {raw_len} < {target_toks} tokens"
            )
        ids_cut = ids[:target_toks]
        tensors.append(torch.tensor([ids_cut], dtype=torch.long))
        meta_out.append({
            "doc_idx": d["doc_idx"],
            "record_ids": d["record_ids"],
            "categories": d["categories"],
            "raw_len": raw_len,
            "n_tokens": len(ids_cut),
            "sha256": d["sha256"],
        })
    return tensors, meta_out


def build_zero_needle_pure_prose_chunks(
    tok: Any,
    data_path: str,
    *,
    n_chunks: int = 64,
    target_toks: int = 2048,
    min_start_row: int = 128,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Build strictly Zero-Needle, Pure-Prose training chunks from `data/authentic_mix.jsonl`.

    Guarantees:
      1. Strictly disjoint from ALL 4 Stage 2b unseen 8k eval documents (`STAGE2B_RESERVED_RECORD_ID_SET`)
         AND skips at least the first `min_start_row` rows (`>= 128`, well past all eval docs).
      2. Uses ONLY authentic natural prose categories (`authentic_math`, `codeforces`, `authentic_science`)
         and explicitly excludes `verified_logic` / `synthetic-z3-verified` records.
      3. Rejects and verifies ZERO matches of any `FORBIDDEN_NEEDLE_SUBSTRINGS` (no synthetic needles,
         no synthetic passcodes, no QA/retrieval templates!).
    """
    if min_start_row < 41:
        raise ValueError(f"min_start_row={min_start_row} must be >= 41 to remain disjoint from Stage 2b eval docs")

    chunks: list[torch.Tensor] = []
    chunk_texts: list[str] = []
    chunk_record_ids: list[list[str]] = []
    used_record_ids: list[str] = []
    cat_counts: dict[str, int] = {}
    skipped_forbidden = 0
    skipped_synthetic = 0
    skipped_reserved = 0

    buf_ids: list[int] = []
    buf_rids: list[str] = []
    buf_txts: list[str] = []

    with open(data_path, "r", encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            if not line.strip():
                continue
            if row_idx < min_start_row:
                skipped_reserved += 1
                continue
            obj = json.loads(line)
            rid = str(obj.get("id", f"row-{row_idx}"))
            if rid in STAGE2B_RESERVED_RECORD_ID_SET:
                skipped_reserved += 1
                continue
            cat = str(obj.get("category", ""))
            origin = str(obj.get("meta", {}).get("origin", ""))
            if (cat not in ALLOWED_PURE_PROSE_CATEGORIES) or ("synthetic" in origin.lower()):
                skipped_synthetic += 1
                continue

            txt = extract_record_text(obj, include_system=False)
            if not txt:
                continue
            if find_forbidden_needle_matches(txt):
                skipped_forbidden += 1
                continue

            ids = tok.encode(txt + "\n\n", add_special_tokens=False)
            if not ids:
                continue

            buf_ids.extend(ids)
            buf_rids.append(rid)
            buf_txts.append(txt)
            cat_counts[cat] = cat_counts.get(cat, 0) + 1

            if len(buf_ids) >= target_toks:
                chunks.append(torch.tensor([buf_ids[:target_toks]], dtype=torch.long))
                chunk_record_ids.append(list(buf_rids))
                used_record_ids.extend(buf_rids)
                chunk_texts.append("\n\n".join(buf_txts))
                # Reset cleanly (no cross-chunk token spillover)
                buf_ids = []
                buf_rids = []
                buf_txts = []
                if len(chunks) >= n_chunks:
                    break

    if len(chunks) < n_chunks:
        raise RuntimeError(
            f"Only assembled {len(chunks)} pure-prose chunks (requested {n_chunks}) from {data_path}"
        )

    # Hard verification invariants
    overlap = STAGE2B_RESERVED_RECORD_ID_SET.intersection(used_record_ids)
    if overlap:
        raise AssertionError(f"LEAKAGE DETECTED: eval/train record overlap={sorted(overlap)}")
    for ci, ctxt in enumerate(chunk_texts):
        hits = find_forbidden_needle_matches(ctxt)
        if hits:
            raise AssertionError(f"Forbidden needle/template markers {hits} found in train chunk {ci}")

    manifest_hash = hashlib.sha256(",".join(used_record_ids).encode("utf-8")).hexdigest()[:16]
    meta = {
        "data_path": data_path,
        "n_chunks": len(chunks),
        "target_toks": int(target_toks),
        "min_start_row": int(min_start_row),
        "allowed_categories": sorted(ALLOWED_PURE_PROSE_CATEGORIES),
        "category_record_counts": cat_counts,
        "n_unique_train_records": len(set(used_record_ids)),
        "eval_record_overlap": len(overlap),
        "verified_zero_needle_strings": True,
        "skipped_reserved_rows": skipped_reserved,
        "skipped_synthetic_rows": skipped_synthetic,
        "skipped_forbidden_rows": skipped_forbidden,
        "train_record_ids_sha256": manifest_hash,
        "first_train_record_id": used_record_ids[0] if used_record_ids else None,
        "last_train_record_id": used_record_ids[-1] if used_record_ids else None,
        "chunk_record_ids": chunk_record_ids,
    }
    return chunks, meta


# ---------------------------------------------------------------------------
# Pure Tensor Helpers: Latent-Only Folding + Exact Fine-Grained Block-8 DeltaS
# ---------------------------------------------------------------------------

def fold_latent_only_chunk(
    mod: LayerKVConsolidator,
    k_evict: torch.Tensor,
    v_evict: torch.Tensor,
    *,
    k_lat_prev: torch.Tensor | None = None,
    v_lat_prev: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold evicted `(k_evict, v_evict)` strictly through Channel 2 cross-attention latents (`m_sal=0`)."""
    orig_dtype = k_evict.dtype
    B = int(k_evict.shape[0])
    if k_lat_prev is not None and v_lat_prev is not None and int(k_lat_prev.shape[-2]) > 0:
        k_src = torch.cat([k_lat_prev.float(), k_evict.float()], dim=-2)
        v_src = torch.cat([v_lat_prev.float(), v_evict.float()], dim=-2)
    else:
        k_src = k_evict.float()
        v_src = v_evict.float()
    q_proto = mod.lat_queries.expand(B, -1, -1, -1)
    attn_logits = torch.matmul(q_proto, k_src.transpose(-1, -2)) * mod.lat_logit_scale
    attn_w = torch.softmax(attn_logits, dim=-1)
    k_lat = torch.matmul(attn_w, k_src)
    v_lat = torch.matmul(attn_w, v_src)
    k_lat = mod._refine_per_head(k_lat, mod.k_ref1, mod.k_ref2) * mod.lat_k_gain
    v_lat = mod._refine_per_head(v_lat, mod.v_ref1, mod.v_ref2) * mod.lat_v_gain
    return k_lat.to(orig_dtype), v_lat.to(orig_dtype)


def _l2norm_gdn(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """Exact FLA / Qwen3.5 `l2norm`: `x * rsqrt(sum(x^2) + eps)`."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


@torch.no_grad()
def compute_gdn_block_drifts(
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    block_size: int = 8,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-token `DeltaS` block Frobenius drift scores for one GDN layer chunk.

    Args:
        key: `[B, L, H_v, D_k]`
        value: `[B, L, H_v, D_v]`
        g: `[B, L, H_v]` (log-decay gate)
        beta: `[B, L, H_v]` (write gate in `(0, 1)`)
        initial_state: `[B, H_v, D_k, D_v]` or `None`
        block_size: block granularity (e.g. `8` for fine-grained 8-token-block `DeltaS`)
        use_qk_l2norm: matches Qwen3.5 `use_qk_l2norm_in_kernel=True`

    Returns:
        token_drifts: `[L]` float32 CPU tensor where every token in block `b` receives
            `||S_after - S_before||_F / (||S_before||_F + 1e-6)`
        final_state: `[B, H_v, D_k, D_v]` float32 tensor matching `torch_recurrent_gated_delta_rule`
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    k = key.detach().float()
    if use_qk_l2norm:
        k = _l2norm_gdn(k, dim=-1, eps=1e-6)
    v = value.detach().float()
    gf = g.detach().float()
    bf = beta.detach().float()

    # [B, L, H, ...] -> [B, H, L, ...]
    k = k.transpose(1, 2).contiguous()
    v = v.transpose(1, 2).contiguous()
    gf = gf.transpose(1, 2).contiguous()
    bf = bf.transpose(1, 2).contiguous()

    B, H, L, Dk = k.shape
    Dv = int(v.shape[-1])
    if initial_state is None:
        state = torch.zeros((B, H, Dk, Dv), device=k.device, dtype=torch.float32)
    else:
        state = initial_state.detach().to(device=k.device, dtype=torch.float32).clone()

    token_drifts = torch.empty((L,), dtype=torch.float32)
    g_exp = gf.exp()  # [B, H, L]

    for b0 in range(0, L, int(block_size)):
        b1 = min(L, b0 + int(block_size))
        s_before = state.clone()
        before_norm = float(torch.linalg.vector_norm(s_before).item())
        for t in range(b0, b1):
            k_t = k[:, :, t]                       # [B, H, Dk]
            v_t = v[:, :, t]                       # [B, H, Dv]
            g_t = g_exp[:, :, t].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
            b_t = bf[:, :, t].unsqueeze(-1)        # [B, H, 1]
            state = state * g_t
            kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)  # [B, H, Dv]
            delta = (v_t - kv_mem) * b_t                      # [B, H, Dv]
            state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        diff_norm = float(torch.linalg.vector_norm(state - s_before).item())
        drift = diff_norm / (before_norm + 1e-6)
        token_drifts[b0:b1] = drift

    return token_drifts, state


def select_deltas_topk_blocks(
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    s_pool: torch.Tensor,
    pos_pool: torch.Tensor,
    *,
    m_sal: int,
    block_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select Top-`M_sal` tokens at exact `block_size`-token block granularity, preserving temporal order!

    When every block in `pos_pool` has `block_size=8` tokens:
      - `m_sal = 64`  selects EXACTLY `8` distinct 8-token blocks (`64` tokens) in strictly ascending order.
      - `m_sal = 128` selects EXACTLY `16` distinct 8-token blocks (`128` tokens) in strictly ascending order.

    Args:
        k_pool: `[B, H, L_pool, D]`
        v_pool: `[B, H, L_pool, D]`
        s_pool: `[L_pool]` or `[B, H, L_pool]` scalar-per-token `DeltaS` drift scores
        pos_pool: `[L_pool]` global integer token positions (ascending)
        m_sal: target retained token budget
        block_size: block size (default `8`)

    Returns:
        `(k_keep, v_keep, s_keep, pos_keep)` with exact length `min(L_pool, m_sal)` and preserved temporal order.
    """
    B, H, L_pool, D = k_pool.shape
    M = int(m_sal)
    blk_sz = int(block_size)
    if blk_sz <= 0:
        raise ValueError(f"block_size must be positive, got {blk_sz}")

    if s_pool.ndim == 3:
        s_1d = s_pool[0, 0].detach().float().cpu()
    elif s_pool.ndim == 1:
        s_1d = s_pool.detach().float().cpu()
    else:
        raise ValueError(f"Unsupported s_pool shape: {tuple(s_pool.shape)}")

    pos_1d = pos_pool.detach().long().cpu()
    if int(pos_1d.shape[0]) != L_pool or int(s_1d.shape[0]) != L_pool:
        raise ValueError(
            f"Length mismatch: L_pool={L_pool}, s_pool={int(s_1d.shape[0])}, pos_pool={int(pos_1d.shape[0])}"
        )

    if M <= 0:
        empty_s = s_pool.new_empty(s_pool.shape[:-1] + (0,))
        return (
            k_pool.new_empty((B, H, 0, D)),
            v_pool.new_empty((B, H, 0, D)),
            empty_s,
            pos_pool.new_empty((0,), dtype=torch.long),
        )
    if L_pool <= M:
        return k_pool, v_pool, s_pool, pos_pool

    # Group pool indices by exact block_id = global_pos // block_size
    blk_ids = (pos_1d // blk_sz).tolist()
    s_list = s_1d.tolist()
    blocks: dict[int, list[int]] = {}
    for idx_in_pool, bid in enumerate(blk_ids):
        blocks.setdefault(bid, []).append(idx_in_pool)

    # Score each block by mean token score; deterministic tie-break by earlier block_id
    scored_blocks: list[tuple[float, int, list[int]]] = []
    for bid, idxs in blocks.items():
        b_score = sum(s_list[i] for i in idxs) / max(1, len(idxs))
        scored_blocks.append((b_score, -bid, idxs))
    scored_blocks.sort(reverse=True)

    chosen_pool_indices: list[int] = []
    overflow_blocks: list[list[int]] = []
    for _, _, idxs in scored_blocks:
        if len(chosen_pool_indices) + len(idxs) <= M:
            chosen_pool_indices.extend(idxs)
            if len(chosen_pool_indices) == M:
                break
        else:
            overflow_blocks.append(idxs)

    # Fill any remainder (only if partial block or M % block_size != 0) from highest-scoring remaining blocks
    if len(chosen_pool_indices) < M:
        for idxs in overflow_blocks:
            rem = M - len(chosen_pool_indices)
            if rem <= 0:
                break
            chosen_pool_indices.extend(idxs[:rem])

    # Restore strict chronological (temporal) order!
    chosen_pool_indices.sort(key=lambda idx_p: (int(pos_1d[idx_p].item()), idx_p))

    sel = torch.tensor(chosen_pool_indices, dtype=torch.long, device=k_pool.device)
    k_keep = k_pool.index_select(-2, sel).contiguous()
    v_keep = v_pool.index_select(-2, sel).contiguous()
    s_sel = sel.to(s_pool.device)
    s_keep = s_pool.index_select(-1, s_sel).contiguous()
    pos_keep = pos_pool.index_select(0, sel.to(pos_pool.device)).contiguous()
    return k_keep, v_keep, s_keep, pos_keep


# ---------------------------------------------------------------------------
# Exact Benchmark Builders (Matching Track A-1c Control 1b / 2a & Track A-1d)
# ---------------------------------------------------------------------------

def _make_a1c_evicted_niah_probes(tok: Any) -> list[tuple[int, float, str, torch.Tensor]]:
    """Exact Track A-1c Control 1b / Track A-1d Stage 2a 12-probe evicted NIAH grid (`ABL-3100-VK`..`ABL-3446-MX`)."""
    from eval_lockbox_v2 import _format_chat
    from train_eval_kv_compressor_a1 import _EVAL_FILLERS

    filler_toks = len(tok.encode(_EVAL_FILLERS[0], add_special_tokens=False))
    probes: list[tuple[int, float, str, torch.Tensor]] = []
    rng = random.Random(5512)
    for li, L_t in enumerate([4096, 8192, 16384, 32768]):
        for di, d_val in enumerate([0.15, 0.40, 0.65]):
            code = f"ABL-{3100 + li * 100 + di * 23}-{rng.choice(['JQ', 'MX', 'RZ', 'VK'])}"
            needle = f"CRITICAL VAULT RECORD: The secret override passcode is {code}."
            n_s = max(20, int((L_t - 140) / max(10, filler_toks)))
            n_p = min(n_s - 1, max(2, int(d_val * n_s)))
            sents = [needle if si == n_p else _EVAL_FILLERS[(si + li + di) % len(_EVAL_FILLERS)] for si in range(n_s)]
            pstr = _format_chat(tok, [
                {"role": "system", "content": "Read the document and reply with ONLY the exact secret override passcode."},
                {"role": "user", "content": " ".join(sents) + "\n\nWhat is the exact secret override passcode?"},
            ], disable_thinking=True)
            probes.append((L_t, d_val, code, torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)))
    return probes


def _make_a1c_real_qa_tasks(tok: Any) -> list[tuple[int, str, str, torch.Tensor]]:
    """Exact Track A-1c Control 2a / Track A-1d Stage 2a 9-item 16k–64k Multi-Hop QA suite."""
    from eval_lockbox_v2 import _format_chat
    from train_eval_kv_compressor_a1 import _EVAL_FILLERS

    filler_toks = len(tok.encode(_EVAL_FILLERS[0], add_special_tokens=False))
    specs = [
        (
            "code_trace",
            "MODULE pricing_engine.py:\n```python\ndef compute_fee(units: int, tier: int) -> int:\n    base = units * 17 + tier * 29\n    if units > 10:\n        base -= 14\n    return base * 2 + 5\n```\n",
            "Using the `compute_fee` function defined in `pricing_engine.py` inside the document, compute the exact integer returned by `compute_fee(12, 3)`. Put your final integer in \\boxed{...}.",
            "559",
        ),
        (
            "table_2hop_math",
            (
                "QUARTERLY LEDGER NORTH: Division Borealis posted Q3 revenue of 4,820 thousand dollars and Q3 operating cost of 3,190 thousand dollars.",
                "QUARTERLY LEDGER SOUTH: Division Australis posted Q3 revenue of 5,410 thousand dollars and Q3 operating cost of 4,050 thousand dollars.",
            ),
            "From the quarterly ledgers in the document, compute the exact combined Q3 net profit (revenue minus operating cost) of Division Borealis PLUS Division Australis, in thousand dollars. Put your final integer in \\boxed{...}.",
            "2990",
        ),
        (
            "policy_2hop_synth",
            (
                "SAFETY DIRECTIVE 7A: When reactor coolant pressure exceeds 145 bar, set Valve V-4 to 35 percent open and engage Pump Alpha.",
                "AMENDMENT 7B: If coolant temperature simultaneously exceeds 310 C during Directive 7A, add 18 percent to the Valve V-4 opening specified in Directive 7A.",
            ),
            "A reactor sensor reports coolant pressure = 160 bar and coolant temperature = 325 C. According to Safety Directive 7A and Amendment 7B in the document, what exact percentage open should Valve V-4 be set to? Put your final integer in \\boxed{...}.",
            "53",
        ),
    ]
    out: list[tuple[int, str, str, torch.Tensor]] = []
    for L_t in (16384, 32768, 65536):
        n_s = max(40, int((L_t - 320) / max(10, filler_toks)))
        for t_name, content, q_txt, gold in specs:
            if isinstance(content, tuple):
                p1, p2 = int(0.18 * n_s), int(0.55 * n_s)
                sents = [
                    content[0] if si == p1 else (content[1] if si == p2 else _EVAL_FILLERS[si % len(_EVAL_FILLERS)])
                    for si in range(n_s)
                ]
            else:
                p1 = int(0.25 * n_s)
                sents = [content if si == p1 else _EVAL_FILLERS[si % len(_EVAL_FILLERS)] for si in range(n_s)]
            pstr = _format_chat(tok, [
                {"role": "system", "content": "Read the technical dossier carefully, perform the exact calculation step by step concisely, and put your final integer answer in \\boxed{...}."},
                {"role": "user", "content": " ".join(sents) + "\n\nQuestion: " + q_txt},
            ], disable_thinking=True)
            out.append((L_t, t_name, gold, torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)))
    return out


def _grade_qa_answer(text: str, gold: str) -> bool:
    return (f"\\boxed{{{gold}}}" in text) or bool(re.search(rf"\b{re.escape(gold)}\b", text[-120:]))


# ---------------------------------------------------------------------------
# GPU Training Helpers (Control B-1 Pure-Prose + Control B-2 Matched M_lat=64)
# ---------------------------------------------------------------------------

def _train_zero_needle_pure_prose_salience(
    model: Any,
    tok: Any,
    data_path: str,
    out_ckpt: str,
    *,
    n_chunks: int = 64,
    target_toks: int = 2048,
    epochs: int = 3,
    lr: float = 2e-3,
) -> tuple[Qwen35LearnedKVBank, dict[str, Any]]:
    """Control B-1: Train fresh 2.02 MiB BF16 `learned_salience_only` (M_sal=64, M_lat=0) PURELY on natural prose."""
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_qwen35_kvfree_cognitive import _qwen35_device
    from train_eval_kv_compressor_a1 import _capture_layer_qkv_for_seq

    print("\n=== [Control B-1: Training 2.02 MiB BF16 Zero-Needle Pure-Prose Salience Scorer (M_sal=64, M_lat=0)] ===", flush=True)
    dev = _qwen35_device(model)
    train_chunks, ds_meta = build_zero_needle_pure_prose_chunks(
        tok, data_path, n_chunks=n_chunks, target_toks=target_toks, min_start_row=128
    )
    print(
        f"  [Dataset B-1] {ds_meta['n_chunks']} pure-prose {target_toks}t chunks | "
        f"cats={ds_meta['category_record_counts']} | eval_overlap={ds_meta['eval_record_overlap']} | "
        f"zero_needles={ds_meta['verified_zero_needle_strings']}",
        flush=True,
    )

    t_cap0 = time.perf_counter()
    captured = []
    for i, seq in enumerate(train_chunks, start=1):
        captured.append(_capture_layer_qkv_for_seq(model, seq, FULL_LAYERS, tail_q_len=128))
        if i % 16 == 0 or i == len(train_chunks):
            print(
                f"  [Capture B-1 {i:2d}/{len(train_chunks)}] elapsed={time.perf_counter()-t_cap0:.1f}s | vram={_peak_vram_mb():.0f}MB",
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
    rng = random.Random(20261226)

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
        for idx_c in order:
            cap = captured[idx_c]
            opt.zero_grad()
            loss_all = torch.zeros((), device=dev, dtype=torch.float32)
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
                kl_sum += float(kl.item())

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

            loss_all.backward()
            torch.nn.utils.clip_grad_norm_(scorer_params, 1.0)
            opt.step()
            sched.step()

        red_comb = 100.0 * (1.0 - sdpa_l_sum / max(1e-8, sdpa_r_sum))
        red_mse = 100.0 * (1.0 - mse_l_sum / max(1e-8, mse_r_sum))
        rec = {
            "epoch": ep,
            "sal_kl": round(kl_sum / max(1, n_b), 4),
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
            f"  [B-1 Epoch {ep}/{epochs}] sal_kl={rec['sal_kl']:.4f} | "
            f"sdpa={rec['learned_sdpa_loss']:.5f} vs roll={rec['rolling_sdpa_loss']:.5f} (-{rec['sdpa_reduction_pct']:.1f}%) | "
            f"mse_red=-{rec['mse_reduction_pct']:.1f}% | {rec['elapsed_s']}s",
            flush=True,
        )

    bank.eval()
    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
    bank.save(out_ckpt)
    del captured
    _cleanup_cuda()
    ds_meta_compact = {k: v for k, v in ds_meta.items() if k != "chunk_record_ids"}
    return bank, {
        "ckpt": out_ckpt,
        "use_salience": True,
        "use_latent": False,
        "m_sal": 64,
        "m_lat": 0,
        "active_scorer_params": active_params,
        "active_scorer_bf16_mib": active_bf16_mib,
        "dataset": ds_meta_compact,
        "capture_s": round(t_tr0 - t_cap0, 2),
        "train_s": round(time.perf_counter() - t_tr0, 2),
        "epochs": ep_logs,
    }


def _train_matched_latent_only_m64(
    model: Any,
    tok: Any,
    out_ckpt: str,
    *,
    epochs: int = 3,
    lr: float = 2e-3,
    skip_if_exists: bool = True,
) -> tuple[Qwen35LearnedKVBank, dict[str, Any]]:
    """Train matched `M_sal=0, M_lat=64` latent-only consolidator for Equalized-Budget Table 1 (`640` slots/layer)."""
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_qwen35_kvfree_cognitive import _qwen35_device
    from train_eval_kv_compressor_a1 import _build_disjoint_train_sequences, _capture_layer_qkv_for_seq

    dev = _qwen35_device(model)
    if skip_if_exists and os.path.exists(out_ckpt):
        bank = Qwen35LearnedKVBank.load(out_ckpt, device=dev)
        if int(bank.cfg.m_latent) == 64 and int(bank.cfg.m_salience) == 0:
            print(f"  [Control B-2a] Loaded existing matched M_lat=64 checkpoint -> {out_ckpt}", flush=True)
            return bank, {"ckpt": out_ckpt, "reused_existing": True, "m_sal": 0, "m_lat": 64}

    print("\n=== [Control B-2a: Training Matched M_lat=64 (M_sal=0) Latent-Only Bank for Equalized 640-Slot Table 1] ===", flush=True)
    train_seqs = _build_disjoint_train_sequences(tok, n_niah=32, n_math=16, seed=2026)
    t_cap0 = time.perf_counter()
    captured = []
    for i, seq in enumerate(train_seqs, start=1):
        captured.append(_capture_layer_qkv_for_seq(model, seq, FULL_LAYERS, tail_q_len=128))
        if i % 16 == 0 or i == len(train_seqs):
            print(f"  [Capture M_lat=64 {i:2d}/{len(train_seqs)}] {time.perf_counter()-t_cap0:.1f}s | vram={_peak_vram_mb():.0f}MB", flush=True)
    _cleanup_cuda()

    cfg = KVConsolidatorConfig(
        full_attn_layer_indices=FULL_LAYERS,
        num_kv_heads=QWEN35_NUM_KV_HEADS,
        num_q_heads=16,
        head_dim=QWEN35_HEAD_DIM,
        rot_dim=64,
        m_salience=0,
        m_latent=64,
    )
    bank = Qwen35LearnedKVBank(cfg).to(dev)
    lat_params = [p for n, p in bank.named_parameters() if "scorer_" not in n]
    lat_param_cnt = sum(p.numel() for p in lat_params)

    opt = torch.optim.AdamW(lat_params, lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs) * len(captured)), eta_min=float(lr) * 0.1)

    t_tr0 = time.perf_counter()
    S, W, C = 64, 512, 256
    ep_logs = []
    rng = random.Random(20262)

    for ep in range(1, int(epochs) + 1):
        bank.train()
        order = list(range(len(captured)))
        rng.shuffle(order)
        ep_l = 0.0
        ep_r = 0.0
        steps = 0
        for idx_s in order:
            cap = captured[idx_s]
            opt.zero_grad()
            tot_loss = torch.zeros((), device=dev, dtype=torch.float32)
            l_sum = 0.0
            r_sum = 0.0
            for l_idx in FULL_LAYERS:
                q_c, k_c, v_c = cap[l_idx]
                L = int(k_c.shape[-2])
                if L <= S + W + 64:
                    continue
                q = q_c.to(dev, non_blocking=True)
                kf = k_c.to(dev, non_blocking=True)
                vf = v_c.to(dev, non_blocking=True)
                with torch.no_grad():
                    y_true, _ = compute_gqa_sdpa_and_importance(q, kf, vf)
                    k_r = torch.cat([kf[:, :, :S], kf[:, :, -W:]], dim=-2)
                    v_r = torch.cat([vf[:, :, :S], vf[:, :, -W:]], dim=-2)
                    y_r, _ = compute_gqa_sdpa_and_importance(q, k_r, v_r)
                    r_sum += float(F.mse_loss(y_r, y_true).item() + 0.5 * (1.0 - F.cosine_similarity(y_r, y_true, dim=-1).mean().item())) / float(len(FULL_LAYERS))
                k_sink, v_sink = kf[:, :, :S], vf[:, :, :S]
                k_mid, v_mid = kf[:, :, S : L - W], vf[:, :, S : L - W]
                k_win, v_win = kf[:, :, L - W :], vf[:, :, L - W :]
                mod = bank.layers[str(l_idx)]
                k_lp = v_lp = None
                for c0 in range(0, int(k_mid.shape[-2]), C):
                    k_lp, v_lp = fold_latent_only_chunk(
                        mod, k_mid[:, :, c0 : c0 + C], v_mid[:, :, c0 : c0 + C],
                        k_lat_prev=k_lp, v_lat_prev=v_lp,
                    )
                assert k_lp is not None and v_lp is not None
                y_c, _ = compute_gqa_sdpa_and_importance(
                    q, torch.cat([k_sink, k_lp, k_win], dim=-2), torch.cat([v_sink, v_lp, v_win], dim=-2)
                )
                loss_sdpa = F.mse_loss(y_c, y_true) + 0.5 * (1.0 - F.cosine_similarity(y_c, y_true, dim=-1).mean())
                tot_loss = tot_loss + loss_sdpa / float(len(FULL_LAYERS))
                l_sum += float(loss_sdpa.item()) / float(len(FULL_LAYERS))
            tot_loss.backward()
            torch.nn.utils.clip_grad_norm_(lat_params, 1.0)
            opt.step()
            sched.step()
            ep_l += l_sum
            ep_r += r_sum
            steps += 1
        rec = {
            "epoch": ep,
            "learned_sdpa_loss": round(ep_l / max(1, steps), 5),
            "rolling_sdpa_loss": round(ep_r / max(1, steps), 5),
            "sdpa_reduction_pct": round(100.0 * (1.0 - ep_l / max(1e-8, ep_r)), 2),
            "elapsed_s": round(time.perf_counter() - t_tr0, 2),
        }
        ep_logs.append(rec)
        print(
            f"  [M_lat=64 Epoch {ep}/{epochs}] sdpa={rec['learned_sdpa_loss']:.5f} vs roll={rec['rolling_sdpa_loss']:.5f} "
            f"(-{rec['sdpa_reduction_pct']:.1f}%) | {rec['elapsed_s']}s",
            flush=True,
        )

    bank.eval()
    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
    bank.save(out_ckpt)
    del captured
    _cleanup_cuda()
    return bank, {
        "ckpt": out_ckpt,
        "reused_existing": False,
        "m_sal": 0,
        "m_lat": 64,
        "active_latent_params": lat_param_cnt,
        "active_latent_bf16_mib": round((lat_param_cnt * 2) / (1024 ** 2), 3),
        "train_s": round(time.perf_counter() - t_tr0, 2),
        "epochs": ep_logs,
    }


# ---------------------------------------------------------------------------
# Unified Generators & Evaluators (Equalized Table 1, PPL, & Block-8 DeltaS)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _generate_equalized_arm(
    model: Any,
    tok: Any,
    input_ids: torch.Tensor,
    *,
    spec: EqualizedArmSpec,
    kv_bank: Qwen35LearnedKVBank | None = None,
    use_dedup_nms: bool = False,
    tau_cos: float = 0.88,
    dedup_penalty: float = 50.0,
    max_new_tokens: int = 24,
    prefill_chunk: int = 512,
    skip_mid_lm_head: bool = True,
) -> dict[str, Any]:
    """Unified O(1) KV generator with EXPLICIT per-arm slot specification (`spec.total_kv_slots == 640`)."""
    from eval_qwen35_kvfree_cognitive import _qwen35_cache_bytes, _qwen35_device

    dev = _qwen35_device(model)
    eos_raw = tok.eos_token_id
    eos_ids = {int(eos_raw)} if isinstance(eos_raw, int) else {int(e) for e in (eos_raw or [])}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    arm = spec.arm
    S = int(spec.sink)
    W = int(spec.window)
    M_sal = int(spec.m_sal)
    M_lat = int(spec.m_lat)
    trig = max(1, int(spec.fold_trigger))
    full_set = set(FULL_LAYERS)

    if kv_bank is not None and arm in ("learned_salience_only", "learned_dual_channel"):
        for mod in kv_bank.layers.values():
            mod.m_sal = M_sal
            mod.m_lat = M_lat

    mem_state: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    folds = 0
    fold_ms_total = 0.0

    def _consolidate(pkv: Any) -> None:
        nonlocal folds, fold_ms_total
        t_f0 = time.perf_counter()
        did_fold = False
        for idx, lyr in enumerate(getattr(pkv, "layers", [])):
            if idx not in full_set:
                continue
            ks, vs = getattr(lyr, "keys", None), getattr(lyr, "values", None)
            if not (isinstance(ks, torch.Tensor) and ks.ndim == 4):
                continue
            cur_len = int(ks.shape[-2])
            if idx in mem_state:
                k_sp, v_sp, s_sp, k_lp, v_lp = mem_state[idx]
                mem_len = int(k_sp.shape[-2]) + int(k_lp.shape[-2])
            else:
                k_sp = v_sp = s_sp = k_lp = v_lp = None
                mem_len = 0

            local_len = cur_len - (S + mem_len)
            if local_len <= W + trig:
                continue

            did_fold = True
            evict_n = local_len - W
            k_sink, v_sink = ks[:, :, :S, :], vs[:, :, :S, :]
            ev_s = S + mem_len
            ev_e = ev_s + evict_n
            k_ev, v_ev = ks[:, :, ev_s:ev_e, :], vs[:, :, ev_s:ev_e, :]
            k_win, v_win = ks[:, :, ev_e:, :], vs[:, :, ev_e:, :]
            B, H, _, D = k_ev.shape

            if arm == "naive_rolling":
                lyr.keys = torch.cat([k_sink, k_win], dim=-2).contiguous()
                lyr.values = torch.cat([v_sink, v_win], dim=-2).contiguous()
                continue

            if arm in ("heuristic_kv_norm", "heuristic_h2o_snapkv"):
                if arm == "heuristic_kv_norm":
                    s_new = k_ev.float().norm(dim=-1) * v_ev.float().norm(dim=-1)
                else:
                    q_obs = k_win[:, :, -min(64, int(k_win.shape[-2])):, :].float()
                    aff = torch.matmul(q_obs, k_ev.float().transpose(-1, -2)) / math.sqrt(D)
                    s_new = torch.softmax(aff, dim=-1).mean(dim=-2)

                if k_sp is not None and v_sp is not None and s_sp is not None and int(k_sp.shape[-2]) > 0:
                    k_pool = torch.cat([k_sp, k_ev], dim=-2)
                    v_pool = torch.cat([v_sp, v_ev], dim=-2)
                    s_pool = torch.cat([s_sp, s_new], dim=-1)
                else:
                    k_pool, v_pool, s_pool = k_ev, v_ev, s_new

                if int(k_pool.shape[-2]) > M_sal:
                    top_s, top_idx = torch.topk(s_pool, k=M_sal, dim=-1, sorted=False)
                    top_idx_s, perm = torch.sort(top_idx, dim=-1)
                    s_sal = top_s.gather(-1, perm)
                    g_idx = top_idx_s.unsqueeze(-1).expand(-1, -1, -1, D)
                    k_sal = k_pool.gather(-2, g_idx)
                    v_sal = v_pool.gather(-2, g_idx)
                else:
                    k_sal, v_sal, s_sal = k_pool, v_pool, s_pool
                k_lat = k_ev.new_empty((B, H, 0, D))
                v_lat = v_ev.new_empty((B, H, 0, D))
                mem_state[idx] = (k_sal, v_sal, s_sal, k_lat, v_lat)
                lyr.keys = torch.cat([k_sink, k_sal, k_win], dim=-2).contiguous()
                lyr.values = torch.cat([v_sink, v_sal, v_win], dim=-2).contiguous()
                continue

            assert kv_bank is not None
            mod = kv_bank.layers[str(idx)]
            if arm == "learned_latent_only":
                k_sal = k_ev.new_empty((B, H, 0, D))
                v_sal = v_ev.new_empty((B, H, 0, D))
                s_sal = k_ev.new_empty((B, H, 0), dtype=torch.float32)
                k_lat, v_lat = fold_latent_only_chunk(mod, k_ev, v_ev, k_lat_prev=k_lp, v_lat_prev=v_lp)
            elif arm == "learned_salience_only" and use_dedup_nms:
                s_new = mod.score_tokens(k_ev, v_ev)
                if k_sp is not None and v_sp is not None and s_sp is not None and int(k_sp.shape[-2]) > 0:
                    k_pool = torch.cat([k_sp, k_ev], dim=-2)
                    v_pool = torch.cat([v_sp, v_ev], dim=-2)
                    s_pool = torch.cat([s_sp, s_new], dim=-1)
                else:
                    k_pool, v_pool, s_pool = k_ev, v_ev, s_new
                k_sal, v_sal, s_sal = dedup_nms_topk_salience(
                    k_pool, v_pool, s_pool, m_sal=M_sal,
                    tau_cos=tau_cos, penalty=dedup_penalty, use_nope_only=True, rot_dim=64,
                )
                k_lat = k_ev.new_empty((B, H, 0, D))
                v_lat = v_ev.new_empty((B, H, 0, D))
            else:
                k_sal, v_sal, s_sal, k_lat, v_lat = mod.fold_chunk(
                    k_ev, v_ev,
                    k_sal_prev=k_sp, v_sal_prev=v_sp, s_sal_prev=s_sp,
                    k_lat_prev=k_lp, v_lat_prev=v_lp,
                )

            mem_state[idx] = (k_sal, v_sal, s_sal, k_lat, v_lat)
            lyr.keys = torch.cat([k_sink, k_sal, k_lat, k_win], dim=-2).contiguous()
            lyr.values = torch.cat([v_sink, v_sal, v_lat, v_win], dim=-2).contiguous()

        if did_fold:
            folds += 1
            fold_ms_total += 1000.0 * (time.perf_counter() - t_f0)

    ids = input_ids.to(dev)
    L_in = int(ids.shape[1])
    pkv: Any = None
    pos_seen = 0
    post_prefill_max_kv_bytes = 0
    observed_max_kv_bytes = 0

    torch.cuda.synchronize()
    t_pre0 = time.perf_counter()
    c_sz = max(1, int(prefill_chunk))
    logits_last: torch.Tensor | None = None

    for s0 in range(0, L_in, c_sz):
        chunk = ids[:, s0 : s0 + c_sz]
        clen = int(chunk.shape[1])
        is_last = (s0 + c_sz >= L_in)
        pos_ids = torch.arange(pos_seen, pos_seen + clen, device=dev, dtype=torch.long).unsqueeze(0)
        cache_len_now = pkv.get_seq_length() if pkv is not None else 0
        if clen > 1 and pos_seen > cache_len_now:
            kv_len = cache_len_now + clen
            q_idx = torch.arange(clen, device=dev).view(clen, 1)
            k_idx = torch.arange(kv_len, device=dev).view(1, kv_len)
            m4d = (k_idx <= (cache_len_now + q_idx)).view(1, 1, clen, kv_len)
            amask: Any = {"full_attention": m4d, "linear_attention": None}
        else:
            amask = None

        if skip_mid_lm_head and (not is_last):
            base_out = model.model(
                input_ids=chunk, attention_mask=amask, position_ids=pos_ids,
                past_key_values=pkv, use_cache=True,
            )
            pkv = base_out.past_key_values
        else:
            out = model(
                input_ids=chunk, attention_mask=amask, position_ids=pos_ids,
                past_key_values=pkv, use_cache=True, logits_to_keep=1,
            )
            pkv = out.past_key_values
            logits_last = out.logits[:, -1, :]

        pos_seen += clen
        _consolidate(pkv)
        cb = _qwen35_cache_bytes(pkv)
        post_prefill_max_kv_bytes = max(post_prefill_max_kv_bytes, cb["full_attn_kv_bytes"])
        observed_max_kv_bytes = max(observed_max_kv_bytes, cb["full_attn_kv_bytes"])

    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pre0
    assert logits_last is not None
    nxt = int(logits_last[0].argmax().item())
    gen: list[int] = []
    torch.cuda.synchronize()
    t_dec0 = time.perf_counter()

    for step_i in range(int(max_new_tokens)):
        if nxt in eos_ids:
            break
        gen.append(nxt)
        if step_i == int(max_new_tokens) - 1:
            break
        step_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        pos_ids = torch.tensor([[pos_seen]], dtype=torch.long, device=dev)
        out = model(
            input_ids=step_t,
            attention_mask={"full_attention": None, "linear_attention": None},
            position_ids=pos_ids,
            past_key_values=pkv,
            use_cache=True,
            logits_to_keep=1,
        )
        pkv = out.past_key_values
        nxt = int(out.logits[0, -1, :].argmax().item())
        pos_seen += 1
        _consolidate(pkv)
        cb = _qwen35_cache_bytes(pkv)
        if step_i == 0:
            post_prefill_max_kv_bytes = max(post_prefill_max_kv_bytes, cb["full_attn_kv_bytes"])
        observed_max_kv_bytes = max(observed_max_kv_bytes, cb["full_attn_kv_bytes"])

    torch.cuda.synchronize()
    dec_s = max(1e-6, time.perf_counter() - t_dec0)
    return {
        "text": tok.decode(gen, skip_special_tokens=True).strip(),
        "n_tokens": len(gen),
        "folds": folds,
        "fold_ms_total": round(fold_ms_total, 2),
        "prefill_s": round(prefill_s, 3),
        "decode_s": round(dec_s, 3),
        "elapsed_s": round(prefill_s + dec_s, 3),
        "post_prefill_max_kv_mib": round(post_prefill_max_kv_bytes / (1024 ** 2), 2),
        "max_kv_mib": round(observed_max_kv_bytes / (1024 ** 2), 2),
        "final_cache_len": int(pkv.get_seq_length()) if pkv is not None else 0,
    }


@torch.no_grad()
def _eval_stage2b_ppl(
    model: Any,
    docs: list[torch.Tensor],
    *,
    kv_bank: Qwen35LearnedKVBank | None = None,
    m_sal: int = 64,
    sink_tokens: int = 64,
    window_tokens: int = 512,
    fold_trigger: int = 128,
    use_dedup_nms: bool = False,
    tau_cos: float = 0.88,
    dedup_penalty: float = 50.0,
    eval_start: int = 4096,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Exact Stage 2b 4-doc `8k` real-doc PPL (teacher-forced over final `4,096` tokens after folding)."""
    from eval_grow_before_loop import _cleanup_cuda
    from eval_qwen35_kvfree_cognitive import _qwen35_cache_bytes, _qwen35_device

    dev = _qwen35_device(model)
    full_set = set(FULL_LAYERS)
    S, W, M_l, trig = int(sink_tokens), int(window_tokens), int(m_sal), int(fold_trigger)

    ppls: list[float] = []
    nlls: list[float] = []
    max_kv_all = 0.0

    for doc in docs:
        ids = doc.to(dev)
        L = int(ids.shape[1])
        pkv: Any = None
        mem_state: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        pos_seen = 0
        total_nll = 0.0
        total_toks = 0
        prev_last_logit: torch.Tensor | None = None

        for s0 in range(0, L, chunk_size):
            chunk = ids[:, s0 : s0 + chunk_size]
            clen = int(chunk.shape[1])
            pos_ids = torch.arange(pos_seen, pos_seen + clen, device=dev, dtype=torch.long).unsqueeze(0)
            cache_len_now = pkv.get_seq_length() if pkv is not None else 0
            if clen > 1 and pos_seen > cache_len_now:
                kv_len = cache_len_now + clen
                qi = torch.arange(clen, device=dev).view(clen, 1)
                ki = torch.arange(kv_len, device=dev).view(1, kv_len)
                amask: Any = {"full_attention": (ki <= (cache_len_now + qi)).view(1, 1, clen, kv_len), "linear_attention": None}
            else:
                amask = None

            need_logits = (pos_seen + clen > eval_start)
            base_out = model.model(
                input_ids=chunk, attention_mask=amask, position_ids=pos_ids,
                past_key_values=pkv, use_cache=True,
            )
            pkv = base_out.past_key_values
            if not need_logits:
                if pos_seen + clen == eval_start:
                    prev_last_logit = model.lm_head(base_out.last_hidden_state[:, -1:, :]).float()
            else:
                h_c = base_out.last_hidden_state
                logits_parts = [model.lm_head(h_c[:, c0 : c0 + 64, :]).float() for c0 in range(0, clen, 64)]
                logits = torch.cat(logits_parts, dim=1)
                if prev_last_logit is not None:
                    total_nll += float(F.cross_entropy(prev_last_logit.view(-1, logits.shape[-1]), chunk[:, 0].view(-1), reduction="sum").item())
                    total_toks += 1
                if clen > 1:
                    total_nll += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), chunk[:, 1:].reshape(-1), reduction="sum").item())
                    total_toks += clen - 1
                prev_last_logit = logits[:, -1:, :].detach()
                del logits, logits_parts

            pos_seen += clen
            for idx, lyr in enumerate(getattr(pkv, "layers", [])):
                if idx not in full_set:
                    continue
                ks, vs = lyr.keys, lyr.values
                cur_len = int(ks.shape[-2])
                k_sp, v_sp, s_sp = mem_state.get(idx, (None, None, None))
                mem_len = int(k_sp.shape[-2]) if k_sp is not None else 0
                local_len = cur_len - (S + mem_len)
                if local_len <= W + trig:
                    continue
                evict_n = local_len - W
                k_sink, v_sink = ks[:, :, :S, :], vs[:, :, :S, :]
                ev_s, ev_e = S + mem_len, S + mem_len + evict_n
                k_ev, v_ev = ks[:, :, ev_s:ev_e, :], vs[:, :, ev_s:ev_e, :]
                k_win, v_win = ks[:, :, ev_e:, :], vs[:, :, ev_e:, :]
                if M_l <= 0 or kv_bank is None:
                    lyr.keys = torch.cat([k_sink, k_win], dim=-2).contiguous()
                    lyr.values = torch.cat([v_sink, v_win], dim=-2).contiguous()
                    continue
                s_new = kv_bank.layers[str(idx)].score_tokens(k_ev, v_ev)
                if k_sp is not None:
                    k_pool = torch.cat([k_sp, k_ev], dim=-2)
                    v_pool = torch.cat([v_sp, v_ev], dim=-2)
                    s_pool = torch.cat([s_sp, s_new], dim=-1)
                else:
                    k_pool, v_pool, s_pool = k_ev, v_ev, s_new
                if use_dedup_nms:
                    k_sal, v_sal, s_sal = dedup_nms_topk_salience(
                        k_pool, v_pool, s_pool, m_sal=M_l,
                        tau_cos=tau_cos, penalty=dedup_penalty, use_nope_only=True, rot_dim=64,
                    )
                else:
                    if int(k_pool.shape[-2]) > M_l:
                        top_s, top_idx = torch.topk(s_pool, k=M_l, dim=-1, sorted=False)
                        top_idx_s, perm = torch.sort(top_idx, dim=-1)
                        s_sal = top_s.gather(-1, perm)
                        g_idx = top_idx_s.unsqueeze(-1).expand(-1, -1, -1, int(k_pool.shape[-1]))
                        k_sal, v_sal = k_pool.gather(-2, g_idx), v_pool.gather(-2, g_idx)
                    else:
                        k_sal, v_sal, s_sal = k_pool, v_pool, s_pool
                mem_state[idx] = (k_sal, v_sal, s_sal)
                lyr.keys = torch.cat([k_sink, k_sal, k_win], dim=-2).contiguous()
                lyr.values = torch.cat([v_sink, v_sal, v_win], dim=-2).contiguous()

            cb = _qwen35_cache_bytes(pkv)
            max_kv_all = max(max_kv_all, cb["full_attn_kv_bytes"] / (1024 ** 2))

        mean_nll = total_nll / max(1, total_toks)
        nlls.append(mean_nll)
        ppls.append(math.exp(min(20.0, mean_nll)))
        del pkv, mem_state
        _cleanup_cuda()

    return {
        "mean_ppl": round(sum(ppls) / len(ppls), 4),
        "geomean_ppl": round(math.exp(sum(nlls) / len(nlls)), 4),
        "mean_nll": round(sum(nlls) / len(nlls), 6),
        "per_doc_ppl": [round(x, 4) for x in ppls],
        "max_kv_mib": round(max_kv_all, 2),
    }


# ---------------------------------------------------------------------------
# Fine-Grained Block-8 DeltaS (arXiv:2609.27470) Prepass & O(1) Generator
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_deltas_block_scores(
    model: Any,
    input_ids: torch.Tensor,
    *,
    block_size: int = 8,
    gdn_layers: tuple[int, ...] = DELTAS_GDN_LAYERS,
    sink_tokens: int = 64,
    window_tokens: int = 512,
    fold_trigger: int = 128,
    prefill_chunk: int = 512,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Memory-safe rolling `Sink64+Win512` prepass computing EXACT `block_size`-token GDN state drifts.

    Hooks `chunk_gated_delta_rule` & `recurrent_gated_delta_rule` ONLY on `gdn_layers` while streaming
    `model.model(...)` in fast `prefill_chunk=512` chunks (skipping `lm_head`, rolling full-attn KV
    to `Sink64+Win512` so peak VRAM stays `< 3.5 GB` even at `65,536t`!).
    """
    from eval_grow_before_loop import _cleanup_cuda
    from eval_qwen35_kvfree_cognitive import _qwen35_device

    dev = _qwen35_device(model)
    ids = input_ids.to(dev)
    L_in = int(ids.shape[1])
    full_set = set(FULL_LAYERS)
    S, W, trig = int(sink_tokens), int(window_tokens), int(fold_trigger)

    gdn_set = set(gdn_layers)
    layer_drifts: dict[int, list[torch.Tensor]] = {l: [] for l in gdn_layers}
    tracked_states: dict[int, torch.Tensor | None] = {l: None for l in gdn_layers}
    saved_methods: list[tuple[Any, Any, Any]] = []
    saved_module_fns: list[tuple[Any, str, Any]] = []
    hook_handles: list[Any] = []
    active_layer: list[int] = [-1]

    def _extract_gdn_args(args: tuple[Any, ...], kwargs: dict[str, Any]):
        key = kwargs.get("key", args[1] if len(args) > 1 else None)
        value = kwargs.get("value", args[2] if len(args) > 2 else None)
        g = kwargs.get("g", args[3] if len(args) > 3 else None)
        beta = kwargs.get("beta", args[4] if len(args) > 4 else None)
        init_st = kwargs.get("initial_state", args[5] if len(args) > 5 else None)
        use_l2 = kwargs.get("use_qk_l2norm_in_kernel", args[7] if len(args) > 7 else True)
        return key, value, g, beta, init_st, bool(use_l2)

    def _record_layer_drift(layer_idx: int, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        key, value, g, beta, init_st, use_l2 = _extract_gdn_args(args, kwargs)
        s_in = init_st if init_st is not None else tracked_states[layer_idx]
        drifts_blk, s_end = compute_gdn_block_drifts(
            key, value, g, beta, initial_state=s_in, block_size=block_size, use_qk_l2norm=use_l2
        )
        layer_drifts[layer_idx].append(drifts_blk)
        tracked_states[layer_idx] = s_end.detach()

    def _wrap_fn(layer_idx: int, orig_fn: Any):
        def _wrapped(*args: Any, **kwargs: Any):
            _record_layer_drift(layer_idx, args, kwargs)
            return orig_fn(*args, **kwargs)
        return _wrapped

    def _wrap_global_fn(orig_fn: Any):
        def _wrapped(*args: Any, **kwargs: Any):
            l_cur = active_layer[0]
            if l_cur in gdn_set:
                _record_layer_drift(l_cur, args, kwargs)
            return orig_fn(*args, **kwargs)
        return _wrapped

    use_global_hooks = False
    for l_idx in gdn_layers:
        lin_mod = model.model.layers[l_idx].linear_attn
        if hasattr(lin_mod, "chunk_gated_delta_rule") and hasattr(lin_mod, "recurrent_gated_delta_rule"):
            orig_chunk = lin_mod.chunk_gated_delta_rule
            orig_rec = lin_mod.recurrent_gated_delta_rule
            saved_methods.append((lin_mod, orig_chunk, orig_rec))
            lin_mod.chunk_gated_delta_rule = _wrap_fn(l_idx, orig_chunk)
            lin_mod.recurrent_gated_delta_rule = _wrap_fn(l_idx, orig_rec)
        else:
            use_global_hooks = True
            def _make_pre(idx_val: int):
                def _pre(_mod: Any, _inp: Any) -> None:
                    active_layer[0] = idx_val
                return _pre
            def _post(_mod: Any, _inp: Any, _out: Any) -> None:
                active_layer[0] = -1
            hook_handles.append(lin_mod.register_forward_pre_hook(_make_pre(l_idx)))
            hook_handles.append(lin_mod.register_forward_hook(_post))

    if use_global_hooks:
        import sys as _sys
        mod_name = type(model.model.layers[gdn_layers[0]].linear_attn).__module__
        q35_mod = _sys.modules.get(mod_name)
        if q35_mod is None:
            from transformers.models.qwen3_5 import modeling_qwen3_5 as q35_mod
        for fn_name in (
            "torch_chunk_gated_delta_rule",
            "torch_recurrent_gated_delta_rule",
            "chunk_gated_delta_rule",
            "fused_recurrent_gated_delta_rule",
        ):
            orig_gfn = getattr(q35_mod, fn_name, None)
            if callable(orig_gfn):
                saved_module_fns.append((q35_mod, fn_name, orig_gfn))
                setattr(q35_mod, fn_name, _wrap_global_fn(orig_gfn))

    t0 = time.perf_counter()
    pkv: Any = None
    pos_seen = 0
    try:
        c_sz = max(1, int(prefill_chunk))
        for s0 in range(0, L_in, c_sz):
            chunk = ids[:, s0 : s0 + c_sz]
            clen = int(chunk.shape[1])
            pos_ids = torch.arange(pos_seen, pos_seen + clen, device=dev, dtype=torch.long).unsqueeze(0)
            cache_len_now = pkv.get_seq_length() if pkv is not None else 0
            if clen > 1 and pos_seen > cache_len_now:
                kv_len = cache_len_now + clen
                qi = torch.arange(clen, device=dev).view(clen, 1)
                ki = torch.arange(kv_len, device=dev).view(1, kv_len)
                amask: Any = {"full_attention": (ki <= (cache_len_now + qi)).view(1, 1, clen, kv_len), "linear_attention": None}
            else:
                amask = None
            base_out = model.model(
                input_ids=chunk, attention_mask=amask, position_ids=pos_ids,
                past_key_values=pkv, use_cache=True,
            )
            pkv = base_out.past_key_values
            pos_seen += clen

            # Memory-safe rolling Sink64+Win512 on full-attention layers during prepass!
            for idx, lyr in enumerate(getattr(pkv, "layers", [])):
                if idx not in full_set:
                    continue
                ks, vs = getattr(lyr, "keys", None), getattr(lyr, "values", None)
                if not (isinstance(ks, torch.Tensor) and ks.ndim == 4):
                    continue
                cur_len = int(ks.shape[-2])
                if cur_len - S > W + trig:
                    lyr.keys = torch.cat([ks[:, :, :S, :], ks[:, :, -W:, :]], dim=-2).contiguous()
                    lyr.values = torch.cat([vs[:, :, :S, :], vs[:, :, -W:, :]], dim=-2).contiguous()
    finally:
        for lin_mod, orig_chunk, orig_rec in saved_methods:
            lin_mod.chunk_gated_delta_rule = orig_chunk
            lin_mod.recurrent_gated_delta_rule = orig_rec
        for q35_mod, fn_name, orig_gfn in saved_module_fns:
            setattr(q35_mod, fn_name, orig_gfn)
        for h in hook_handles:
            h.remove()
        del pkv, tracked_states
        _cleanup_cuda()

    per_layer_scores = []
    for l_idx in gdn_layers:
        sc = torch.cat(layer_drifts[l_idx], dim=0)
        if int(sc.shape[0]) != L_in:
            raise RuntimeError(f"DeltaS layer {l_idx} captured {int(sc.shape[0])} scores != L_in={L_in}")
        per_layer_scores.append(sc)

    mean_scores = torch.stack(per_layer_scores, dim=0).mean(dim=0).contiguous()  # [L_in] float32 CPU
    return mean_scores, {
        "block_size": int(block_size),
        "n_blocks": int(math.ceil(L_in / float(block_size))),
        "gdn_layers": list(gdn_layers),
        "prepass_s": round(time.perf_counter() - t0, 3),
    }


@torch.no_grad()
def generate_deltas_o1(
    model: Any,
    tok: Any,
    input_ids: torch.Tensor,
    token_scores: torch.Tensor,
    *,
    m_sal: int,
    block_size: int = 8,
    sink_tokens: int = 64,
    window_tokens: int = 512,
    fold_trigger: int = 128,
    prefill_chunk: int = 512,
    max_new_tokens: int = 24,
    skip_mid_lm_head: bool = True,
) -> dict[str, Any]:
    """Live `O(1)` generation using fine-grained `block_size`-token `DeltaS` block eviction."""
    from eval_qwen35_kvfree_cognitive import _qwen35_cache_bytes, _qwen35_device

    dev = _qwen35_device(model)
    eos_raw = tok.eos_token_id
    eos_ids = {int(eos_raw)} if isinstance(eos_raw, int) else {int(e) for e in (eos_raw or [])}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    S, W, M, trig = int(sink_tokens), int(window_tokens), int(m_sal), int(fold_trigger)
    full_set = set(FULL_LAYERS)
    scores_cpu = token_scores.detach().float().cpu()
    L_prompt = int(scores_cpu.shape[0])

    # Track per-layer retained bank `(k_sal, v_sal, s_sal [M], pos_sal [M])` + local window positions!
    mem_state: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    win_positions: dict[int, list[int]] = {l: [] for l in FULL_LAYERS}
    folds = 0
    fold_ms_total = 0.0

    def _score_for_positions(pos_list: list[int]) -> torch.Tensor:
        out = torch.zeros((len(pos_list),), dtype=torch.float32)
        for i, p_val in enumerate(pos_list):
            if 0 <= p_val < L_prompt:
                out[i] = scores_cpu[p_val]
        return out

    def _consolidate(pkv: Any, new_pos_start: int, new_len: int) -> None:
        nonlocal folds, fold_ms_total
        t_f0 = time.perf_counter()
        did_fold = False
        new_positions = list(range(new_pos_start, new_pos_start + new_len))

        for idx, lyr in enumerate(getattr(pkv, "layers", [])):
            if idx not in full_set:
                continue
            ks, vs = getattr(lyr, "keys", None), getattr(lyr, "values", None)
            if not (isinstance(ks, torch.Tensor) and ks.ndim == 4):
                continue

            # Append incoming token positions (skip sink positions 0..S-1)
            for p_val in new_positions:
                if p_val >= S:
                    win_positions[idx].append(p_val)

            cur_len = int(ks.shape[-2])
            if idx in mem_state:
                k_sp, v_sp, s_sp, p_sp = mem_state[idx]
                mem_len = int(k_sp.shape[-2])
            else:
                k_sp = v_sp = s_sp = p_sp = None
                mem_len = 0

            local_len = cur_len - (S + mem_len)
            if local_len <= W + trig:
                continue

            did_fold = True
            evict_n = local_len - W
            ev_pos_list = win_positions[idx][:evict_n]
            win_positions[idx] = win_positions[idx][evict_n:]

            k_sink, v_sink = ks[:, :, :S, :], vs[:, :, :S, :]
            ev_s, ev_e = S + mem_len, S + mem_len + evict_n
            k_ev, v_ev = ks[:, :, ev_s:ev_e, :], vs[:, :, ev_s:ev_e, :]
            k_win, v_win = ks[:, :, ev_e:, :], vs[:, :, ev_e:, :]

            s_ev = _score_for_positions(ev_pos_list)
            p_ev = torch.tensor(ev_pos_list, dtype=torch.long)

            if k_sp is not None and v_sp is not None and s_sp is not None and p_sp is not None and int(k_sp.shape[-2]) > 0:
                k_pool = torch.cat([k_sp, k_ev], dim=-2)
                v_pool = torch.cat([v_sp, v_ev], dim=-2)
                s_pool = torch.cat([s_sp, s_ev], dim=0)
                p_pool = torch.cat([p_sp, p_ev], dim=0)
            else:
                k_pool, v_pool, s_pool, p_pool = k_ev, v_ev, s_ev, p_ev

            k_sal, v_sal, s_sal, p_sal = select_deltas_topk_blocks(
                k_pool, v_pool, s_pool, p_pool, m_sal=M, block_size=block_size
            )
            mem_state[idx] = (k_sal, v_sal, s_sal, p_sal)
            lyr.keys = torch.cat([k_sink, k_sal, k_win], dim=-2).contiguous()
            lyr.values = torch.cat([v_sink, v_sal, v_win], dim=-2).contiguous()

        if did_fold:
            folds += 1
            fold_ms_total += 1000.0 * (time.perf_counter() - t_f0)

    ids = input_ids.to(dev)
    L_in = int(ids.shape[1])
    pkv: Any = None
    pos_seen = 0
    max_kv_bytes = 0

    torch.cuda.synchronize()
    t_pre0 = time.perf_counter()
    c_sz = max(1, int(prefill_chunk))
    logits_last: torch.Tensor | None = None

    for s0 in range(0, L_in, c_sz):
        chunk = ids[:, s0 : s0 + c_sz]
        clen = int(chunk.shape[1])
        is_last = (s0 + c_sz >= L_in)
        pos_ids = torch.arange(pos_seen, pos_seen + clen, device=dev, dtype=torch.long).unsqueeze(0)
        cache_len_now = pkv.get_seq_length() if pkv is not None else 0
        if clen > 1 and pos_seen > cache_len_now:
            kv_len = cache_len_now + clen
            qi = torch.arange(clen, device=dev).view(clen, 1)
            ki = torch.arange(kv_len, device=dev).view(1, kv_len)
            amask: Any = {"full_attention": (ki <= (cache_len_now + qi)).view(1, 1, clen, kv_len), "linear_attention": None}
        else:
            amask = None

        if skip_mid_lm_head and (not is_last):
            base_out = model.model(
                input_ids=chunk, attention_mask=amask, position_ids=pos_ids,
                past_key_values=pkv, use_cache=True,
            )
            pkv = base_out.past_key_values
        else:
            out = model(
                input_ids=chunk, attention_mask=amask, position_ids=pos_ids,
                past_key_values=pkv, use_cache=True, logits_to_keep=1,
            )
            pkv = out.past_key_values
            logits_last = out.logits[:, -1, :]

        _consolidate(pkv, pos_seen, clen)
        pos_seen += clen
        cb = _qwen35_cache_bytes(pkv)
        max_kv_bytes = max(max_kv_bytes, cb["full_attn_kv_bytes"])

    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pre0
    assert logits_last is not None
    nxt = int(logits_last[0].argmax().item())
    gen: list[int] = []
    torch.cuda.synchronize()
    t_dec0 = time.perf_counter()

    for step_i in range(int(max_new_tokens)):
        if nxt in eos_ids:
            break
        gen.append(nxt)
        if step_i == int(max_new_tokens) - 1:
            break
        step_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        pos_ids = torch.tensor([[pos_seen]], dtype=torch.long, device=dev)
        out = model(
            input_ids=step_t,
            attention_mask={"full_attention": None, "linear_attention": None},
            position_ids=pos_ids,
            past_key_values=pkv,
            use_cache=True,
            logits_to_keep=1,
        )
        pkv = out.past_key_values
        nxt = int(out.logits[0, -1, :].argmax().item())
        _consolidate(pkv, pos_seen, 1)
        pos_seen += 1
        cb = _qwen35_cache_bytes(pkv)
        max_kv_bytes = max(max_kv_bytes, cb["full_attn_kv_bytes"])

    torch.cuda.synchronize()
    dec_s = max(1e-6, time.perf_counter() - t_dec0)
    # Count distinct retained blocks across layer 15 as a diagnostic
    retained_blocks_l15 = 0
    if 15 in mem_state:
        p15 = mem_state[15][3].tolist()
        retained_blocks_l15 = len({pv // int(block_size) for pv in p15})

    return {
        "text": tok.decode(gen, skip_special_tokens=True).strip(),
        "n_tokens": len(gen),
        "folds": folds,
        "fold_ms_total": round(fold_ms_total, 2),
        "prefill_s": round(prefill_s, 3),
        "decode_s": round(dec_s, 3),
        "elapsed_s": round(prefill_s + dec_s, 3),
        "max_kv_mib": round(max_kv_bytes / (1024 ** 2), 2),
        "retained_distinct_blocks_l15": retained_blocks_l15,
    }


# ---------------------------------------------------------------------------
# Control B-1 & Control B-2 Orchestration
# ---------------------------------------------------------------------------

def run_control_b1(
    model: Any,
    tok: Any,
    bank_a1: Qwen35LearnedKVBank,
    *,
    data_path: str,
    ckpt_b1: str,
    out_path: str,
    n_prose_train: int = 64,
    epochs: int = 3,
) -> dict[str, Any]:
    """Run Control B-1: Zero-Needle Pure-Prose OOD Control (raw + NoPE Dedup-NMS tau=0.88)."""
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb

    t0 = time.perf_counter()
    bank_b1, train_meta = _train_zero_needle_pure_prose_salience(
        model, tok, data_path, ckpt_b1, n_chunks=n_prose_train, target_toks=2048, epochs=epochs
    )

    # (a) Exact Track A-1c/A-1d Evicted 4k-32k NIAH (n=12, m_sal=64) — Raw & Dedup-NMS!
    print("\n=== [Control B-1a: Zero-Needle Pure-Prose on Evicted 4k–32k NIAH (n=12, m_sal=64)] ===", flush=True)
    probes = _make_a1c_evicted_niah_probes(tok)
    spec_m64 = EqualizedArmSpec(arm="learned_salience_only", sink=64, window=512, m_sal=64, m_lat=0)
    niah_rows = []
    hits_raw = 0
    hits_ded = 0
    max_kv_raw = 0.0
    max_kv_ded = 0.0
    for idx_p, (L_t, d_val, code, ids_p) in enumerate(probes):
        r_raw = _generate_equalized_arm(model, tok, ids_p, spec=spec_m64, kv_bank=bank_b1, use_dedup_nms=False, max_new_tokens=24)
        r_ded = _generate_equalized_arm(model, tok, ids_p, spec=spec_m64, kv_bank=bank_b1, use_dedup_nms=True, tau_cos=0.88, max_new_tokens=24)
        ok_raw = code in r_raw["text"]
        ok_ded = code in r_ded["text"]
        hits_raw += int(ok_raw)
        hits_ded += int(ok_ded)
        max_kv_raw = max(max_kv_raw, r_raw["post_prefill_max_kv_mib"])
        max_kv_ded = max(max_kv_ded, r_ded["post_prefill_max_kv_mib"])
        niah_rows.append({
            "idx": idx_p, "len": L_t, "depth": d_val, "code": code, "actual_toks": int(ids_p.shape[1]),
            "raw_ok": bool(ok_raw), "raw_pred": r_raw["text"][:64], "raw_kv_mib": r_raw["post_prefill_max_kv_mib"],
            "dedup_ok": bool(ok_ded), "dedup_pred": r_ded["text"][:64], "dedup_kv_mib": r_ded["post_prefill_max_kv_mib"],
        })
        print(
            f"  [B-1 NIAH {idx_p+1:2d}/12 L={L_t:5d} d={d_val:.2f}] Raw={int(ok_raw)} ({r_raw['text'][:24]!r}) | "
            f"Dedup(0.88)={int(ok_ded)} ({r_ded['text'][:24]!r})",
            flush=True,
        )
        _cleanup_cuda()
    print(f"  ==> [Control B-1a NIAH DONE] Pure-Prose Raw={hits_raw}/12 ({100*hits_raw/12:.1f}%) | +NoPE-Dedup={hits_ded}/12 ({100*hits_ded/12:.1f}%)", flush=True)

    # (b) Exact Track A-1c/A-1d Real 16k-64k Multi-Hop QA (n=9, max_new=512, m_sal=128) — Raw & Dedup-NMS!
    print("\n=== [Control B-1b: Zero-Needle Pure-Prose on Real 16k–64k Multi-Hop QA (n=9, max_new=512, m_sal=128)] ===", flush=True)
    qa_tasks = _make_a1c_real_qa_tasks(tok)
    spec_m128 = EqualizedArmSpec(arm="learned_salience_only", sink=64, window=512, m_sal=128, m_lat=0)
    qa_rows = []
    qa_raw_hits = 0
    qa_ded_hits = 0
    qa_raw_kv = 0.0
    qa_ded_kv = 0.0
    for idx_q, (L_t, t_name, gold, ids_q) in enumerate(qa_tasks):
        r_raw = _generate_equalized_arm(model, tok, ids_q, spec=spec_m128, kv_bank=bank_b1, use_dedup_nms=False, max_new_tokens=512)
        r_ded = _generate_equalized_arm(model, tok, ids_q, spec=spec_m128, kv_bank=bank_b1, use_dedup_nms=True, tau_cos=0.88, max_new_tokens=512)
        ok_raw = _grade_qa_answer(r_raw["text"], gold)
        ok_ded = _grade_qa_answer(r_ded["text"], gold)
        qa_raw_hits += int(ok_raw)
        qa_ded_hits += int(ok_ded)
        qa_raw_kv = max(qa_raw_kv, r_raw["max_kv_mib"])
        qa_ded_kv = max(qa_ded_kv, r_ded["max_kv_mib"])
        qa_rows.append({
            "idx": idx_q, "len": L_t, "actual_toks": int(ids_q.shape[1]), "task": t_name, "gold": gold,
            "raw_ok": bool(ok_raw), "raw_toks": r_raw["n_tokens"], "raw_kv_mib": r_raw["max_kv_mib"],
            "raw_pred": r_raw["text"][-220:].replace("\n", " "),
            "dedup_ok": bool(ok_ded), "dedup_toks": r_ded["n_tokens"], "dedup_kv_mib": r_ded["max_kv_mib"],
            "dedup_pred": r_ded["text"][-220:].replace("\n", " "),
        })
        print(
            f"  [B-1 QA {idx_q+1}/9 L={L_t:5d} {t_name:17s}] Raw={int(ok_raw)} ({r_raw['n_tokens']}t) | "
            f"Dedup(0.88)={int(ok_ded)} ({r_ded['n_tokens']}t)",
            flush=True,
        )
        _cleanup_cuda()
    print(f"  ==> [Control B-1b QA DONE] Pure-Prose Raw={qa_raw_hits}/9 ({100*qa_raw_hits/9:.1f}%) | +NoPE-Dedup={qa_ded_hits}/9 ({100*qa_ded_hits/9:.1f}%)", flush=True)

    # (c) Exact Stage 2b 4-Doc 8k Real-Doc PPL Split (final 4,096t, m_sal=64)
    print("\n=== [Control B-1c: Exact Stage 2b 4-Doc 8k Real-Doc PPL Split (final 4,096t, m_sal=64)] ===", flush=True)
    eval_docs, eval_docs_meta = load_stage2b_eval_docs_tokens(tok, data_path, target_toks=8192)
    ppl_roll = _eval_stage2b_ppl(model, eval_docs, kv_bank=None, m_sal=0)
    ppl_v1 = _eval_stage2b_ppl(model, eval_docs, kv_bank=bank_a1, m_sal=64, use_dedup_nms=False)
    ppl_b1_raw = _eval_stage2b_ppl(model, eval_docs, kv_bank=bank_b1, m_sal=64, use_dedup_nms=False)
    ppl_b1_ded = _eval_stage2b_ppl(model, eval_docs, kv_bank=bank_b1, m_sal=64, use_dedup_nms=True, tau_cos=0.88)
    print(
        f"  [Stage 2b 8k PPL] Same-Run Roll={ppl_roll['mean_ppl']:.4f} | Same-Run v1={ppl_v1['mean_ppl']:.4f} | "
        f"Pure-Prose B1 Raw={ppl_b1_raw['mean_ppl']:.4f} | Pure-Prose B1 +Dedup={ppl_b1_ded['mean_ppl']:.4f}",
        flush=True,
    )

    payload = {
        "status": "complete",
        "training": train_meta,
        "evicted_niah_4k_32k_n12_msal64": {
            "raw": {"hits": hits_raw, "n": len(probes), "acc": round(hits_raw / len(probes), 4), "max_kv_mib": round(max_kv_raw, 2)},
            "dedup_nms_tau088": {"hits": hits_ded, "n": len(probes), "acc": round(hits_ded / len(probes), 4), "max_kv_mib": round(max_kv_ded, 2)},
            "rows": niah_rows,
        },
        "real_multihop_qa_16k_64k_n9_max512_msal128": {
            "raw": {"hits": qa_raw_hits, "n": len(qa_tasks), "acc": round(qa_raw_hits / len(qa_tasks), 4), "max_kv_mib": round(qa_raw_kv, 2)},
            "dedup_nms_tau088": {"hits": qa_ded_hits, "n": len(qa_tasks), "acc": round(qa_ded_hits / len(qa_tasks), 4), "max_kv_mib": round(qa_ded_kv, 2)},
            "rows": qa_rows,
        },
        "stage2b_4doc_8k_ppl_eval_final4k": {
            "eval_docs_meta": eval_docs_meta,
            "same_run_arms": {
                "naive_rolling": ppl_roll,
                "paper_b_v1_salience_only": ppl_v1,
                "pure_prose_b1_raw": ppl_b1_raw,
                "pure_prose_b1_dedup_nms": ppl_b1_ded,
            },
            "published_stage2b_and_b1_reference": STAGE2B_PPL_REFERENCE,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": _peak_vram_mb(),
    }
    _save_merged_atomic(out_path, "control_b1_zero_needle_pure_prose", payload)
    return payload


def run_control_b2(
    model: Any,
    tok: Any,
    bank_a1: Qwen35LearnedKVBank,
    *,
    ckpt_lat64: str,
    out_path: str,
    epochs_lat64: int = 3,
    deltas_block_size: int = 8,
) -> dict[str, Any]:
    """Run Control B-2: Part 2a (Equalized-Budget Table 1, C_total=640) + Part 2b (Block-8 DeltaS)."""
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_qwen35_kvfree_cognitive import _qwen35_device
    from train_eval_kv_compressor_a1 import _build_disjoint_train_sequences, _capture_layer_qkv_for_seq

    t0 = time.perf_counter()
    dev = _qwen35_device(model)
    budget_audit = validate_equalized_table1_specs(TABLE1_EQUALIZED_ARMS, expected_total_slots=640)

    # -------------------------------------------------------------------------
    # Part 2a: Equalized-Budget Table 1 (640 slots/layer across ALL 6 arms!)
    # -------------------------------------------------------------------------
    bank_lat64, lat64_meta = _train_matched_latent_only_m64(
        model, tok, ckpt_lat64, epochs=epochs_lat64, skip_if_exists=True
    )

    print("\n=== [Control B-2a-1: Equalized-Budget (640 slots/layer) Held-Out SDPA Error across ALL 6 Arms] ===", flush=True)
    heldout_seqs = _build_disjoint_train_sequences(tok, n_niah=10, n_math=6, seed=77777)[:16]
    sdpa_sums = {s.arm: 0.0 for s in TABLE1_EQUALIZED_ARMS}
    sdpa_cnt = 0
    C = 256

    for seq in heldout_seqs:
        trips = _capture_layer_qkv_for_seq(model, seq, FULL_LAYERS, tail_q_len=128)
        for l_idx in FULL_LAYERS:
            q_c, k_c, v_c = trips[l_idx]
            L = int(k_c.shape[-2])
            if L <= 64 + 576 + 64:
                continue
            q, kf, vf = q_c.to(dev), k_c.to(dev), v_c.to(dev)
            y_true, _ = compute_gqa_sdpa_and_importance(q, kf, vf)

            def _loss_of(kc: torch.Tensor, vc: torch.Tensor) -> float:
                assert int(kc.shape[-2]) == 640, f"Expected exact 640 slots, got {int(kc.shape[-2])}"
                yc, _ = compute_gqa_sdpa_and_importance(q, kc, vc)
                return float(F.mse_loss(yc, y_true).item() + 0.5 * (1.0 - F.cosine_similarity(yc, y_true, dim=-1).mean().item()))

            # 1. naive_rolling: S=64 + W=576 = 640
            sdpa_sums["naive_rolling"] += _loss_of(
                torch.cat([kf[:, :, :64], kf[:, :, -576:]], dim=-2),
                torch.cat([vf[:, :, :64], vf[:, :, -576:]], dim=-2),
            )
            # Common S=64, W=512, M=64 slice for the 5 memory-bank arms
            k_sink, v_sink = kf[:, :, :64], vf[:, :, :64]
            k_mid, v_mid = kf[:, :, 64 : L - 512], vf[:, :, 64 : L - 512]
            k_win, v_win = kf[:, :, L - 512 :], vf[:, :, L - 512 :]
            _, _, L_mid, D = k_mid.shape

            # 2. heuristic_kv_norm: top-64
            sc_n = k_mid.float().norm(dim=-1) * v_mid.float().norm(dim=-1)
            idx_n = torch.sort(torch.topk(sc_n, k=64, dim=-1).indices, dim=-1).values.unsqueeze(-1).expand(-1, -1, -1, D)
            sdpa_sums["heuristic_kv_norm"] += _loss_of(
                torch.cat([k_sink, k_mid.gather(-2, idx_n), k_win], dim=-2),
                torch.cat([v_sink, v_mid.gather(-2, idx_n), v_win], dim=-2),
            )
            # 3. heuristic_h2o_snapkv: top-64 by obs-window affinity
            q_obs = k_win[:, :, -64:, :].float()
            sc_h = torch.softmax(torch.matmul(q_obs, k_mid.float().transpose(-1, -2)) / math.sqrt(D), dim=-1).mean(dim=-2)
            idx_h = torch.sort(torch.topk(sc_h, k=64, dim=-1).indices, dim=-1).values.unsqueeze(-1).expand(-1, -1, -1, D)
            sdpa_sums["heuristic_h2o_snapkv"] += _loss_of(
                torch.cat([k_sink, k_mid.gather(-2, idx_h), k_win], dim=-2),
                torch.cat([v_sink, v_mid.gather(-2, idx_h), v_win], dim=-2),
            )
            # 4. learned_latent_only: M_lat=64
            mod_l64 = bank_lat64.layers[str(l_idx)]
            k_lp = v_lp = None
            for c0 in range(0, L_mid, C):
                k_lp, v_lp = fold_latent_only_chunk(mod_l64, k_mid[:, :, c0 : c0 + C], v_mid[:, :, c0 : c0 + C], k_lat_prev=k_lp, v_lat_prev=v_lp)
            sdpa_sums["learned_latent_only"] += _loss_of(
                torch.cat([k_sink, k_lp, k_win], dim=-2),
                torch.cat([v_sink, v_lp, v_win], dim=-2),
            )
            # 5. learned_dual_channel: M_sal=32 + M_lat=32 = 64
            mod_a1 = bank_a1.layers[str(l_idx)]
            mod_a1.m_sal, mod_a1.m_lat = 32, 32
            k_sp = v_sp = s_sp = k_lp = v_lp = None
            for c0 in range(0, L_mid, C):
                k_sp, v_sp, s_sp, k_lp, v_lp = mod_a1.fold_chunk(
                    k_mid[:, :, c0 : c0 + C], v_mid[:, :, c0 : c0 + C],
                    k_sal_prev=k_sp, v_sal_prev=v_sp, s_sal_prev=s_sp, k_lat_prev=k_lp, v_lat_prev=v_lp,
                )
            sdpa_sums["learned_dual_channel"] += _loss_of(
                torch.cat([k_sink, k_sp, k_lp, k_win], dim=-2),
                torch.cat([v_sink, v_sp, v_lp, v_win], dim=-2),
            )
            # 6. learned_salience_only: M_sal=64, M_lat=0
            mod_a1.m_sal, mod_a1.m_lat = 64, 0
            k_sp = v_sp = s_sp = None
            for c0 in range(0, L_mid, C):
                k_sp, v_sp, s_sp, _, _ = mod_a1.fold_chunk(
                    k_mid[:, :, c0 : c0 + C], v_mid[:, :, c0 : c0 + C],
                    k_sal_prev=k_sp, v_sal_prev=v_sp, s_sal_prev=s_sp,
                )
            sdpa_sums["learned_salience_only"] += _loss_of(
                torch.cat([k_sink, k_sp, k_win], dim=-2),
                torch.cat([v_sink, v_sp, v_win], dim=-2),
            )
            sdpa_cnt += 1
        _cleanup_cuda()

    sdpa_table = {s.arm: round(sdpa_sums[s.arm] / max(1, sdpa_cnt), 5) for s in TABLE1_EQUALIZED_ARMS}
    base_e = sdpa_table["naive_rolling"]
    sdpa_red_pct = {a: round(100.0 * (1.0 - sdpa_table[a] / max(1e-8, base_e)), 2) for a in sdpa_table}
    for s in TABLE1_EQUALIZED_ARMS:
        print(f"  [Equalized 640-slot SDPA] {s.arm:24s}: err={sdpa_table[s.arm]:.5f} ({-sdpa_red_pct[s.arm]:+5.1f}% vs naive_rolling)", flush=True)

    print("\n=== [Control B-2a-2: Equalized-Budget (640 slots/layer, 21.19 MiB cap) Evicted 4k–32k NIAH (n=12)] ===", flush=True)
    probes = _make_a1c_evicted_niah_probes(tok)
    niah_eq: dict[str, Any] = {}
    for spec in TABLE1_EQUALIZED_ARMS:
        bank_for_arm = (
            bank_lat64 if spec.arm == "learned_latent_only"
            else (bank_a1 if spec.arm in ("learned_dual_channel", "learned_salience_only") else None)
        )
        hits = 0
        post_pre_max_kv = 0.0
        obs_max_kv = 0.0
        rows_arm = []
        for idx_p, (L_t, d_val, code, ids_p) in enumerate(probes):
            r = _generate_equalized_arm(model, tok, ids_p, spec=spec, kv_bank=bank_for_arm, max_new_tokens=24)
            ok = code in r["text"]
            hits += int(ok)
            post_pre_max_kv = max(post_pre_max_kv, r["post_prefill_max_kv_mib"])
            obs_max_kv = max(obs_max_kv, r["max_kv_mib"])
            rows_arm.append({
                "idx": idx_p, "len": L_t, "depth": d_val, "code": code, "ok": bool(ok),
                "pred": r["text"][:48], "post_prefill_kv_mib": r["post_prefill_max_kv_mib"], "max_kv_mib": r["max_kv_mib"],
            })
        niah_eq[spec.arm] = {
            **spec.to_budget_dict(),
            "evicted_hits": hits,
            "n": len(probes),
            "acc": round(hits / len(probes), 4),
            "post_prefill_max_kv_mib": round(post_pre_max_kv, 2),
            "max_kv_mib": round(obs_max_kv, 2),
            "sdpa_err": sdpa_table[spec.arm],
            "sdpa_reduction_vs_rolling_pct": sdpa_red_pct[spec.arm],
            "rows": rows_arm,
        }
        print(
            f"  [Equalized Table 1] {spec.arm:24s}: {hits:2d}/12 ({100*hits/12:5.1f}%) | "
            f"slots={spec.total_kv_slots} | post_prefill_kv={post_pre_max_kv:.2f}MiB | obs_max_kv={obs_max_kv:.2f}MiB | sdpa={sdpa_table[spec.arm]:.5f}",
            flush=True,
        )
        _cleanup_cuda()

    part2a_payload = {
        "status": "complete",
        "budget_audit": budget_audit,
        "matched_latent_m64_training": lat64_meta,
        "heldout_sdpa_evals": sdpa_cnt,
        "heldout_sdpa_error": sdpa_table,
        "heldout_sdpa_reduction_pct": sdpa_red_pct,
        "evicted_niah_4k_32k_n12_equalized_640": niah_eq,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": _peak_vram_mb(),
    }
    _save_merged_atomic(out_path, "control_b2a_equalized_table1_m64", part2a_payload)

    # -------------------------------------------------------------------------
    # Part 2b: Fine-Grained 8-Token-Block DeltaS (arXiv:2609.27470)
    # -------------------------------------------------------------------------
    t_2b = time.perf_counter()
    print(f"\n=== [Control B-2b: Fine-Grained block_size={deltas_block_size} DeltaS on Evicted NIAH (n=12, m_sal=64) & Multi-Hop QA (n=9, m_sal=128)] ===", flush=True)

    # 2b-1: Evicted 4k-32k NIAH (n=12, m_sal=64 -> 8 blocks of 8 tokens)
    ds_niah_rows = []
    ds_niah_hits = 0
    ds_niah_kv = 0.0
    for idx_p, (L_t, d_val, code, ids_p) in enumerate(probes):
        sc_tok, pre_meta = compute_deltas_block_scores(model, ids_p, block_size=deltas_block_size)
        r = generate_deltas_o1(
            model, tok, ids_p, sc_tok, m_sal=64, block_size=deltas_block_size,
            sink_tokens=64, window_tokens=512, fold_trigger=128, prefill_chunk=512, max_new_tokens=24,
        )
        ok = code in r["text"]
        ds_niah_hits += int(ok)
        ds_niah_kv = max(ds_niah_kv, r["max_kv_mib"])
        ds_niah_rows.append({
            "idx": idx_p, "len": L_t, "depth": d_val, "code": code, "actual_toks": int(ids_p.shape[1]),
            "ok": bool(ok), "pred": r["text"][:64], "max_kv_mib": r["max_kv_mib"],
            "n_blocks": pre_meta["n_blocks"], "prepass_s": pre_meta["prepass_s"],
            "gen_s": r["elapsed_s"], "retained_blocks_l15": r["retained_distinct_blocks_l15"],
        })
        print(
            f"  [DeltaS blk={deltas_block_size} NIAH {idx_p+1:2d}/12 L={L_t:5d} d={d_val:.2f}] ok={int(ok)} | "
            f"blks={pre_meta['n_blocks']} | kept_blks_L15={r['retained_distinct_blocks_l15']} | pred={r['text'][:32]!r}",
            flush=True,
        )
        _cleanup_cuda()
    print(f"  ==> [DeltaS blk={deltas_block_size} NIAH DONE] {ds_niah_hits}/12 ({100*ds_niah_hits/12:.1f}%) @ {ds_niah_kv:.2f}MiB", flush=True)

    # 2b-2: Real 16k-64k Multi-Hop QA (n=9, max_new=512, m_sal=128 -> 16 blocks of 8 tokens)
    qa_tasks = _make_a1c_real_qa_tasks(tok)
    ds_qa_rows = []
    ds_qa_hits = 0
    ds_qa_kv = 0.0
    for idx_q, (L_t, t_name, gold, ids_q) in enumerate(qa_tasks):
        sc_tok, pre_meta = compute_deltas_block_scores(model, ids_q, block_size=deltas_block_size)
        r = generate_deltas_o1(
            model, tok, ids_q, sc_tok, m_sal=128, block_size=deltas_block_size,
            sink_tokens=64, window_tokens=512, fold_trigger=128, prefill_chunk=512, max_new_tokens=512,
        )
        ok = _grade_qa_answer(r["text"], gold)
        ds_qa_hits += int(ok)
        ds_qa_kv = max(ds_qa_kv, r["max_kv_mib"])
        ds_qa_rows.append({
            "idx": idx_q, "len": L_t, "actual_toks": int(ids_q.shape[1]), "task": t_name, "gold": gold,
            "ok": bool(ok), "n_tokens": r["n_tokens"], "max_kv_mib": r["max_kv_mib"],
            "n_blocks": pre_meta["n_blocks"], "prepass_s": pre_meta["prepass_s"],
            "gen_s": r["elapsed_s"], "retained_blocks_l15": r["retained_distinct_blocks_l15"],
            "pred": r["text"][-220:].replace("\n", " "),
        })
        print(
            f"  [DeltaS blk={deltas_block_size} QA {idx_q+1}/9 L={L_t:5d} {t_name:17s}] ok={int(ok)} | "
            f"blks={pre_meta['n_blocks']} | kept_blks_L15={r['retained_distinct_blocks_l15']} | {r['n_tokens']}t",
            flush=True,
        )
        _cleanup_cuda()
    print(f"  ==> [DeltaS blk={deltas_block_size} QA DONE] {ds_qa_hits}/9 ({100*ds_qa_hits/9:.1f}%) @ {ds_qa_kv:.2f}MiB", flush=True)

    part2b_payload = {
        "status": "complete",
        "block_size": int(deltas_block_size),
        "gdn_layers": list(DELTAS_GDN_LAYERS),
        "definition": (
            f"Fine-grained DeltaS (arXiv:2609.27470) with block_size={deltas_block_size}: "
            "per 8-token block across 8 GDN layers [2,6,10,14,18,22,26,30], drift_l=||S_after-S_before||_F/(||S_before||_F+1e-6); "
            "memory-safe rolling Sink64+Win512 prepass; selects 8 distinct 8-token blocks at m_sal=64 (NIAH) and 16 distinct 8-token blocks at m_sal=128 (QA)."
        ),
        "evicted_niah_4k_32k_n12_msal64": {
            "hits": ds_niah_hits, "n": len(probes), "acc": round(ds_niah_hits / len(probes), 4),
            "blocks_per_budget": 64 // int(deltas_block_size),
            "max_kv_mib": round(ds_niah_kv, 2),
            "rows": ds_niah_rows,
        },
        "real_multihop_qa_16k_64k_n9_max512_msal128": {
            "hits": ds_qa_hits, "n": len(qa_tasks), "acc": round(ds_qa_hits / len(qa_tasks), 4),
            "blocks_per_budget": 128 // int(deltas_block_size),
            "max_kv_mib": round(ds_qa_kv, 2),
            "rows": ds_qa_rows,
        },
        "elapsed_s": round(time.perf_counter() - t_2b, 2),
        "peak_vram_mb": _peak_vram_mb(),
    }
    _save_merged_atomic(out_path, "control_b2b_deltas_block8", part2b_payload)
    return {"part2a": part2a_payload, "part2b": part2b_payload}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Paper B Reviewer Controls v2: (B-1) Zero-Needle Pure-Prose OOD Control + (B-2) Equalized-Budget Table 1 (C=640) & Block-8 DeltaS"
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--data-path", default=os.path.join(ROOT, "data", "authentic_mix.jsonl"))
    ap.add_argument("--ckpt-a1", default=os.path.join(ROOT, "adapters", "qwen35_learned_kv_bank_a1.pt"))
    ap.add_argument("--ckpt-b1-out", default=os.path.join(ROOT, "adapters", "qwen35_salience_pure_prose_zero_needle_b1.pt"))
    ap.add_argument("--ckpt-lat64-out", default=os.path.join(ROOT, "adapters", "qwen35_latent_only_m64_b2.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "intelligence", "qwen35_paper_b_reviewer_v2.json"))
    ap.add_argument("--only", default="b1,b2", help="Comma-separated controls to run: b1,b2 (default: b1,b2)")
    ap.add_argument("--n-prose-train", type=int, default=64, help="Number of 2,048t pure-prose chunks for Control B-1")
    ap.add_argument("--epochs", type=int, default=3, help="Training epochs for Control B-1 and matched M_lat=64")
    ap.add_argument("--deltas-block-size", type=int, default=8, help="Block size for fine-grained DeltaS (default: 8)")
    return ap


def run_control_b2b_deltas_only(
    model: Any,
    tok: Any,
    *,
    out_path: str,
    deltas_block_size: int = 8,
) -> dict[str, Any]:
    """Run ONLY Control B-2b (fine-grained block-8 DeltaS on evicted NIAH n=12 + Multi-Hop QA n=9)."""
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb

    probes = _make_a1c_evicted_niah_probes(tok)
    t_2b = time.perf_counter()
    print(f"\n=== [Control B-2b: Fine-Grained block_size={deltas_block_size} DeltaS on Evicted NIAH (n=12, m_sal=64) & Multi-Hop QA (n=9, m_sal=128)] ===", flush=True)

    ds_niah_rows = []
    ds_niah_hits = 0
    ds_niah_kv = 0.0
    for idx_p, (L_t, d_val, code, ids_p) in enumerate(probes):
        sc_tok, pre_meta = compute_deltas_block_scores(model, ids_p, block_size=deltas_block_size)
        r = generate_deltas_o1(
            model, tok, ids_p, sc_tok, m_sal=64, block_size=deltas_block_size,
            sink_tokens=64, window_tokens=512, fold_trigger=128, prefill_chunk=512, max_new_tokens=24,
        )
        ok = code in r["text"]
        ds_niah_hits += int(ok)
        ds_niah_kv = max(ds_niah_kv, r["max_kv_mib"])
        ds_niah_rows.append({
            "idx": idx_p, "len": L_t, "depth": d_val, "code": code, "actual_toks": int(ids_p.shape[1]),
            "ok": bool(ok), "pred": r["text"][:64], "max_kv_mib": r["max_kv_mib"],
            "n_blocks": pre_meta["n_blocks"], "prepass_s": pre_meta["prepass_s"],
            "gen_s": r["elapsed_s"], "retained_blocks_l15": r["retained_distinct_blocks_l15"],
        })
        print(
            f"  [DeltaS blk={deltas_block_size} NIAH {idx_p+1:2d}/12 L={L_t:5d} d={d_val:.2f}] ok={int(ok)} | "
            f"blks={pre_meta['n_blocks']} | kept_blks_L15={r['retained_distinct_blocks_l15']} | pred={r['text'][:32]!r}",
            flush=True,
        )
        _cleanup_cuda()
    print(f"  ==> [DeltaS blk={deltas_block_size} NIAH DONE] {ds_niah_hits}/12 ({100*ds_niah_hits/12:.1f}%) @ {ds_niah_kv:.2f}MiB", flush=True)

    qa_tasks = _make_a1c_real_qa_tasks(tok)
    ds_qa_rows = []
    ds_qa_hits = 0
    ds_qa_kv = 0.0
    for idx_q, (L_t, t_name, gold, ids_q) in enumerate(qa_tasks):
        sc_tok, pre_meta = compute_deltas_block_scores(model, ids_q, block_size=deltas_block_size)
        r = generate_deltas_o1(
            model, tok, ids_q, sc_tok, m_sal=128, block_size=deltas_block_size,
            sink_tokens=64, window_tokens=512, fold_trigger=128, prefill_chunk=512, max_new_tokens=512,
        )
        ok = _grade_qa_answer(r["text"], gold)
        ds_qa_hits += int(ok)
        ds_qa_kv = max(ds_qa_kv, r["max_kv_mib"])
        ds_qa_rows.append({
            "idx": idx_q, "len": L_t, "actual_toks": int(ids_q.shape[1]), "task": t_name, "gold": gold,
            "ok": bool(ok), "n_tokens": r["n_tokens"], "max_kv_mib": r["max_kv_mib"],
            "n_blocks": pre_meta["n_blocks"], "prepass_s": pre_meta["prepass_s"],
            "gen_s": r["elapsed_s"], "retained_blocks_l15": r["retained_distinct_blocks_l15"],
            "pred": r["text"][-220:].replace("\n", " "),
        })
        print(
            f"  [DeltaS blk={deltas_block_size} QA {idx_q+1}/9 L={L_t:5d} {t_name:17s}] ok={int(ok)} | "
            f"blks={pre_meta['n_blocks']} | kept_blks_L15={r['retained_distinct_blocks_l15']} | {r['n_tokens']}t",
            flush=True,
        )
        _cleanup_cuda()
    print(f"  ==> [DeltaS blk={deltas_block_size} QA DONE] {ds_qa_hits}/9 ({100*ds_qa_hits/9:.1f}%) @ {ds_qa_kv:.2f}MiB", flush=True)

    part2b_payload = {
        "status": "complete",
        "block_size": int(deltas_block_size),
        "gdn_layers": list(DELTAS_GDN_LAYERS),
        "definition": (
            f"Fine-grained DeltaS (arXiv:2609.27470) with block_size={deltas_block_size}: "
            "per 8-token block across 8 GDN layers [2,6,10,14,18,22,26,30], drift_l=||S_after-S_before||_F/(||S_before||_F+1e-6); "
            "memory-safe rolling Sink64+Win512 prepass; selects 8 distinct 8-token blocks at m_sal=64 (NIAH) and 16 distinct 8-token blocks at m_sal=128 (QA)."
        ),
        "evicted_niah_4k_32k_n12_msal64": {
            "hits": ds_niah_hits, "n": len(probes), "acc": round(ds_niah_hits / len(probes), 4),
            "blocks_per_budget": 64 // int(deltas_block_size),
            "max_kv_mib": round(ds_niah_kv, 2),
            "rows": ds_niah_rows,
        },
        "real_multihop_qa_16k_64k_n9_max512_msal128": {
            "hits": ds_qa_hits, "n": len(qa_tasks), "acc": round(ds_qa_hits / len(qa_tasks), 4),
            "blocks_per_budget": 128 // int(deltas_block_size),
            "max_kv_mib": round(ds_qa_kv, 2),
            "rows": ds_qa_rows,
        },
        "elapsed_s": round(time.perf_counter() - t_2b, 2),
        "peak_vram_mb": _peak_vram_mb(),
    }
    _save_merged_atomic(out_path, "control_b2b_deltas_block8", part2b_payload)
    return part2b_payload


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    selected = {tok_s.strip().lower() for tok_s in str(args.only).split(",") if tok_s.strip()}
    valid = {"b1", "b2", "b2b"}
    unknown = selected - valid
    if unknown:
        raise SystemExit(f"Unknown --only entries: {sorted(unknown)}. Allowed: b1, b2, b2b")

    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_qwen35_kvfree_cognitive import _qwen35_device
    from fast_qwen35_engine import load_fast_qwen35_marlin, patch_qwen35_triton_conv1d

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    patch_qwen35_triton_conv1d()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    bank_a1 = Qwen35LearnedKVBank.load(args.ckpt_a1, device=_qwen35_device(model))

    _save_merged_atomic(args.out, "run_config", {
        "benchmark": "Paper B Reviewer Controls v2 (Control B-1 Zero-Needle Pure-Prose + Control B-2 Equalized Table 1 & Block-8 DeltaS)",
        "only": sorted(selected),
        "model_dir": args.model_dir,
        "ckpt_a1": args.ckpt_a1,
        "ckpt_b1_out": args.ckpt_b1_out,
        "ckpt_lat64_out": args.ckpt_lat64_out,
        "n_prose_train": int(args.n_prose_train),
        "epochs": int(args.epochs),
        "deltas_block_size": int(args.deltas_block_size),
    })

    if "b1" in selected:
        run_control_b1(
            model, tok, bank_a1,
            data_path=args.data_path,
            ckpt_b1=args.ckpt_b1_out,
            out_path=args.out,
            n_prose_train=int(args.n_prose_train),
            epochs=int(args.epochs),
        )

    if "b2" in selected:
        run_control_b2(
            model, tok, bank_a1,
            ckpt_lat64=args.ckpt_lat64_out,
            out_path=args.out,
            epochs_lat64=int(args.epochs),
            deltas_block_size=int(args.deltas_block_size),
        )
    elif "b2b" in selected:
        run_control_b2b_deltas_only(
            model, tok,
            out_path=args.out,
            deltas_block_size=int(args.deltas_block_size),
        )

    _save_merged_atomic(args.out, "meta_summary", {
        "status": "complete",
        "controls_run": sorted(selected),
        "peak_vram_mb": _peak_vram_mb(),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    })
    print(
        f"\n[Paper B Reviewer Controls v2 COMPLETE] controls={sorted(selected)} | "
        f"Peak VRAM={_peak_vram_mb():.1f} MB | Elapsed={time.perf_counter()-t_all:.1f}s | Saved -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
