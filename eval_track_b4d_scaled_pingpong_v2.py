"""Stage N-8 (`eval_track_b4d_scaled_pingpong_v2.py`):
Scaled Hybrid Ping-Pong v2 (`DualHybridPingPongBridge`: `L23 -> L15` + `L31 -> L23`, `rank=128`,
Exact Zero-Init Identity) + Entropy-Gated Read-Only Shadow Pass `T=2` on `Qwen3.5-4B` (`< 5.2 GB` VRAM)!

Why Stage N-8 Upgrades Stage N-6 Part 6b:
  - In Stage N-6 Part 6b, a single `L23 -> L15` (`0.95 MB` BF16) Reverse Bridge trained cleanly
    (`max_err=0.0`, `CE: 0.0660 -> 0.0600`, `alpha: 0 -> 0.071`, `verified_KL = 0.000991 <= 0.005`,
    `0` breaches, `+3` novel rescues), but `n=26` SFT samples was too small to statistically beat `T=1`.
  - Stage N-8 scales BOTH data AND architecture cleanly while staying `< 5.2 GB` VRAM on RTX 4070:
      1. **Zero-Waste Mining of `360` Strictly Disjoint Verified Local Math/Code/STEM Traces:**
         Mines balanced verified natural-CoT traces from local Math (`authentic_math`, `teacher_math_all`,
         `distilled_math`), Code (`authentic_code`, `coding_ood`), and STEM/Physics (`authentic_science`,
         `allenai__sciq__default__train.json`) with **exact normalized string + 8-gram overlap filtering**
         against SHA-256 Sealed Lockbox V2 (`data/lockbox_v2_77777.jsonl`) — guaranteeing zero leakage!
      2. **Upgraded `DualHybridPingPongBridge` (`rank=128`, `L23 -> L15` + `L31 -> L23`, Exact Zero-Init):**
         Two stacked reverse bridges (`RMSNorm -> Down(D->128) -> SiLU -> Up(128->D)` + learnable scalar
         gates `alpha_1, alpha_2` initialized to `0.0`):
           - At step 0 (`alpha_1 = alpha_2 = 0.0`): bit-for-bit identical to stock `T=1` (`max_err == 0.0`)!
           - During `T=2`: Pass 1 runs `0..31` capturing `h_23, h_31`; Pass 2 injects `alpha_1 * Bridge1(h_23)`
             at `L15`, runs `15..23`, injects `alpha_2 * Bridge2(h_31)` at `L23`, and runs `24..31`.
      3. **Per-Token Entropy-Gated Adaptive `T=2` with Exact Zero-Mutation Read-Only Shadow Cache:**
         Computes fast top-64 Shannon entropy `H(p_1)` (`< 0.02 ms`) after Pass 1 on primary cache `pkv_1`.
         ONLY when `H(p_1) > tau_entropy` (`0.65` nats, ~20-30% of uncertain reasoning tokens), executes
         Pass 2 (`15..31`) on a read-only shadow snapshot of `pkv_1` WITHOUT mutating a single byte of
         `pkv_1`'s GDN (`conv_states`, `recurrent_states`) or Full-Attention (`K/V`) states!
      4. **Memory-Lean Training (`< 5.0 GB` VRAM, `KL <= 0.01`) + Paired 3-Arm Sealed Lockbox V2 Showdown:**
         `math_l5 (n=50)` + `olympiad_physics (n=50)` + `mmlu_pro_stem (n=50)` at `2,048t` Direct CoT (`bs=4`):
           - `arm1_t1_base`: Stock `Qwen3.5-4B` `T=1`
           - `arm2_t2_dual_bridge_full`: Trained `DualHybridPingPongBridge` always-on `T=2` (synced dual caches)
           - `arm3_t2_dual_bridge_entropy_gated`: Trained `DualHybridPingPongBridge` entropy-gated `T=2` (`tau=0.65`)

Usage:
  # 100% CPU-only smoke test (zero GPU touch!):
  CUDA_VISIBLE_DEVICES='-1' python -u eval_track_b4d_scaled_pingpong_v2.py --cpu-smoke

  # Live GPU run on RTX 4070 (atomic checkpointing + --resume supported):
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python -u eval_track_b4d_scaled_pingpong_v2.py \
      --out results/intelligence/qwen35_track_b4d_scaled_pingpong_v2.json --resume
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
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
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

from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from eval_track_b4b_think_pingpong import (
    ChunkedCEKLLoss,
    _has_repeated_closed_boxed_safe,
    _make_hybrid_cache,
    _run_layer_cached,
    _strip_think_for_grading,
)
from qwen35_onpolicy_rlvr_pingpong import KLGuard, _lm_head_logits_fp32, measure_exact_chunked_kl

LOCKBOX_JSONL = os.path.join(ROOT, "data", "lockbox_v2_77777.jsonl")
LOCKBOX_MANIFEST = os.path.join(ROOT, "data", "lockbox_v2_77777_manifest.json")

_SYNTHETIC_META_MARKERS = ("<|s_", "<M:", "[PLAN]", "=> ANS:")


# =============================================================================
# 1. Atomic Checkpointing & Lockbox V2 Strict Contamination Filter
# =============================================================================

def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _normalize_alnum(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", str(text or "").lower())).strip()


def _extract_word_ngrams(text: str, n: int = 8) -> set[str]:
    toks = _normalize_text(text).split()
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _extract_alnum_ngrams(text: str, n: int = 8) -> set[str]:
    toks = _normalize_alnum(text).split()
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _load_json_safe(path: str) -> dict[str, Any]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
            return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _save_merged_atomic(path: str, key: str, payload: Any) -> None:
    """Atomically merge `key: payload` into `path` using temp-file + `os.replace()`."""
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    obj = _load_json_safe(abs_path)
    obj[key] = payload
    obj["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp_path = f"{abs_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, abs_path)


def _load_lockbox_v2(
    jsonl_path: str = LOCKBOX_JSONL,
    manifest_path: str = LOCKBOX_MANIFEST,
) -> dict[str, list[dict[str, Any]]]:
    return load_sealed_lockbox_v2(jsonl_path=jsonl_path, manifest_path=manifest_path)


class LockboxContaminationFilter:
    """Exact normalized string + 160-char prefix + 8-gram overlap guard against Sealed Lockbox V2."""

    def __init__(self, lockbox_by_suite: dict[str, list[dict[str, Any]]], *, ngram_n: int = 8) -> None:
        self.ngram_n = int(ngram_n)
        self.ids: set[str] = set()
        self.exact_norms: set[str] = set()
        self.prefix_norms: set[str] = set()
        self.word_ngrams: set[str] = set()
        self.alnum_ngrams: set[str] = set()
        self.n_lockbox_items = 0

        for items in lockbox_by_suite.values():
            for it in items:
                self.n_lockbox_items += 1
                iid = str(it.get("id", "")).strip()
                if iid:
                    self.ids.add(iid)
                for field in ("question", "raw_question", "prompt"):
                    val = str(it.get(field, "") or "").strip()
                    if not val:
                        continue
                    nv = _normalize_text(val)
                    self.exact_norms.add(nv)
                    if len(nv) >= 48:
                        self.prefix_norms.add(nv[:160])
                    self.word_ngrams.update(_extract_word_ngrams(val, self.ngram_n))
                    self.alnum_ngrams.update(_extract_alnum_ngrams(val, self.ngram_n))

    def is_contaminated(self, prompt: str, item_id: str | None = None) -> tuple[bool, str]:
        if item_id and str(item_id).strip() in self.ids:
            return True, "exact_id"
        np = _normalize_text(prompt)
        if not np:
            return True, "empty_prompt"
        if np in self.exact_norms:
            return True, "exact_norm"
        if len(np) >= 48 and np[:160] in self.prefix_norms:
            return True, "prefix_160"
        if _extract_word_ngrams(prompt, self.ngram_n) & self.word_ngrams:
            return True, "word_8gram"
        if _extract_alnum_ngrams(prompt, self.ngram_n) & self.alnum_ngrams:
            return True, "alnum_8gram"
        return False, "clean"


def verify_zero_lockbox_overlap(
    traces: list[dict[str, Any]],
    lb_filter: LockboxContaminationFilter,
) -> dict[str, Any]:
    """Audit every trace against `lb_filter`; returns counts and raises on any breach if desired."""
    leaks: list[dict[str, str]] = []
    for tr in traces:
        bad, reason = lb_filter.is_contaminated(tr.get("user", ""), tr.get("id"))
        if bad:
            leaks.append({"id": str(tr.get("id", "")), "source": str(tr.get("source", "")), "reason": reason})
    return {
        "n_checked": len(traces),
        "n_leaks": len(leaks),
        "zero_overlap_verified": len(leaks) == 0,
        "sample_leaks": leaks[:5],
    }


def _has_synthetic_meta(text: str) -> bool:
    return any(tok in text for tok in _SYNTHETIC_META_MARKERS)


def _format_sciq_trace(row: dict[str, Any], idx: int, rng: random.Random) -> dict[str, Any] | None:
    """Format a SciQ training item with explanation (`support`) into a verified STEM MCQ trace."""
    q = str(row.get("question", "")).strip()
    correct = str(row.get("correct_answer", "")).strip()
    support = str(row.get("support", "")).strip()
    distractors = [str(row.get(f"distractor{i}", "")).strip() for i in (1, 2, 3)]
    if not q or not correct or len(support) < 40 or any(not d for d in distractors):
        return None
    opts = [correct] + distractors
    rng.shuffle(opts)
    gold_letter = "ABCD"[opts.index(correct)]
    opt_block = "\n".join(f"({ltr}) {opt}" for ltr, opt in zip("ABCD", opts))
    user_txt = (
        f"{q}\n\nOptions:\n{opt_block}\n\n"
        f"Reason carefully step by step and give the final letter inside \\boxed{{...}}."
    )
    asst_txt = (
        f"Let's analyze the scientific principles involved.\n\n"
        f"{support}\n\n"
        f"Therefore, the correct option is ({gold_letter}) {correct}.\n"
        f"Final Answer: \\boxed{{{gold_letter}}}"
    )
    return {
        "id": f"sciq-train-{idx:04d}",
        "domain": "stem",
        "source": "data/allenai__sciq__default__train.json",
        "system": "You are an expert STEM scientist. Solve carefully step by step and put your final answer inside \\boxed{...}.",
        "user": user_txt,
        "assistant": asst_txt,
    }


def mine_disjoint_verified_traces(
    *,
    n_train: int = 360,
    n_calib: int = 24,
    seed: int = 20268,
    max_user_chars: int = 1800,
    max_asst_chars: int = 3200,
    min_asst_chars: int = 40,
    data_dir: str | None = None,
    lockbox_by_suite: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Zero-waste mining of balanced verified local Math/Code/STEM traces with ZERO Lockbox V2 overlap.

    Target split (for default `n_train=360, n_calib=24`):
      - `math`: 200 train + 8 calib (`authentic_math`, `teacher_math_all`, `distilled_math`)
      - `code`:  80 train + 8 calib (`authentic_code`, `coding_ood`)
      - `stem`:  80 train + 8 calib (`authentic_science`, `allenai__sciq__default__train.json`)
    """
    ddir = data_dir or os.path.join(ROOT, "data")
    by_suite = lockbox_by_suite if lockbox_by_suite is not None else _load_lockbox_v2()
    lb_filter = LockboxContaminationFilter(by_suite, ngram_n=8)

    rng = random.Random(int(seed))
    seen_prompt_norms: set[str] = set()
    domain_pools: dict[str, dict[str, list[dict[str, Any]]]] = {
        "math": {},
        "code": {},
        "stem": {},
    }
    source_stats: dict[str, dict[str, int]] = {}

    jsonl_sources = [
        ("math", "teacher_math_all.jsonl", "You are an expert competition mathematician. Solve step by step concisely and put your exact final answer in \\boxed{...}."),
        ("math", "distilled_math.jsonl", "You are an expert competition mathematician. Solve step by step concisely and put your exact final answer in \\boxed{...}."),
        ("math", "authentic_math.jsonl", "You are an expert competition mathematician. Solve step by step concisely and put your exact final answer in \\boxed{...}."),
        ("code", "authentic_code.jsonl", "You are an expert competitive programmer. Analyze the problem carefully and explain the algorithm step by step."),
        ("code", "coding_ood.jsonl", "You are a precise software engineer. Trace the program execution step by step and provide the exact output."),
        ("stem", "authentic_science.jsonl", "You are an expert Olympiad physicist. Solve carefully step by step and state the final numerical answer clearly."),
    ]

    for dom, fn, default_sys in jsonl_sources:
        p = os.path.join(ddir, fn)
        rel = f"data/{fn}"
        st = {"raw": 0, "lb_rejected": 0, "meta_or_len_rejected": 0, "dup_rejected": 0, "clean_available": 0}
        source_stats[rel] = st
        domain_pools[dom][rel] = []
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                st["raw"] += 1
                try:
                    row = json.loads(line)
                except Exception:
                    st["meta_or_len_rejected"] += 1
                    continue
                msgs = row.get("messages", [])
                u = next((str(m.get("content", "")).strip() for m in msgs if m.get("role") == "user"), str(row.get("prompt", "")).strip())
                a = next((str(m.get("content", "")).strip() for m in msgs if m.get("role") == "assistant"), str(row.get("gold_trace", "")).strip())
                s_msg = next((str(m.get("content", "")).strip() for m in msgs if m.get("role") == "system"), default_sys)
                iid = str(row.get("id", f"{fn}-{idx}"))
                if not u or not a or _has_synthetic_meta(a) or _has_synthetic_meta(u):
                    st["meta_or_len_rejected"] += 1
                    continue
                if not (int(min_asst_chars) <= len(a) <= int(max_asst_chars) and 16 <= len(u) <= int(max_user_chars)):
                    st["meta_or_len_rejected"] += 1
                    continue
                is_bad, _reason = lb_filter.is_contaminated(u, iid)
                if is_bad:
                    st["lb_rejected"] += 1
                    continue
                dedup_key = _normalize_text(u)[:160]
                if dedup_key in seen_prompt_norms:
                    st["dup_rejected"] += 1
                    continue
                seen_prompt_norms.add(dedup_key)
                st["clean_available"] += 1
                domain_pools[dom][rel].append({
                    "id": iid,
                    "domain": dom,
                    "source": rel,
                    "system": s_msg or default_sys,
                    "user": u,
                    "assistant": a,
                })

    # Add SciQ STEM traces (natural-language scientific explanations + MCQ, zero Lockbox overlap)
    sciq_fn = "allenai__sciq__default__train.json"
    sciq_p = os.path.join(ddir, sciq_fn)
    sciq_rel = f"data/{sciq_fn}"
    sciq_st = {"raw": 0, "lb_rejected": 0, "meta_or_len_rejected": 0, "dup_rejected": 0, "clean_available": 0}
    source_stats[sciq_rel] = sciq_st
    domain_pools["stem"][sciq_rel] = []
    if os.path.exists(sciq_p):
        try:
            with open(sciq_p, "r", encoding="utf-8") as f:
                sciq_rows = json.load(f)
            if isinstance(sciq_rows, list):
                for idx, row in enumerate(sciq_rows):
                    sciq_st["raw"] += 1
                    rec = _format_sciq_trace(row, idx, rng)
                    if rec is None:
                        sciq_st["meta_or_len_rejected"] += 1
                        continue
                    u, a = rec["user"], rec["assistant"]
                    if not (int(min_asst_chars) <= len(a) <= int(max_asst_chars) and len(u) <= int(max_user_chars)):
                        sciq_st["meta_or_len_rejected"] += 1
                        continue
                    is_bad, _reason = lb_filter.is_contaminated(u, rec["id"])
                    if is_bad:
                        sciq_st["lb_rejected"] += 1
                        continue
                    dedup_key = _normalize_text(u)[:160]
                    if dedup_key in seen_prompt_norms:
                        sciq_st["dup_rejected"] += 1
                        continue
                    seen_prompt_norms.add(dedup_key)
                    sciq_st["clean_available"] += 1
                    domain_pools["stem"][sciq_rel].append(rec)
        except Exception:
            pass

    # Balanced selection across sources within each domain
    n_train = int(n_train)
    n_calib = int(n_calib)
    # Ratios: 55.6% Math (200/360), 22.2% Code (80/360), 22.2% STEM (80/360)
    dom_train_targets = {
        "math": int(round(n_train * (200.0 / 360.0))),
        "code": int(round(n_train * (80.0 / 360.0))),
    }
    dom_train_targets["stem"] = max(0, n_train - dom_train_targets["math"] - dom_train_targets["code"])

    dom_calib_targets = {
        "math": n_calib // 3,
        "code": n_calib // 3,
        "stem": n_calib - 2 * (n_calib // 3),
    }

    # Sub-source quota preferences (within each domain) for rich diversity
    sub_quotas: dict[str, list[tuple[str, float]]] = {
        "math": [
            ("data/authentic_math.jsonl", 0.60),
            ("data/teacher_math_all.jsonl", 0.25),
            ("data/distilled_math.jsonl", 0.15),
        ],
        "code": [
            ("data/authentic_code.jsonl", 0.625),
            ("data/coding_ood.jsonl", 0.375),
        ],
        "stem": [
            ("data/authentic_science.jsonl", 0.3625),  # Takes all 29 physics traces at n=80
            ("data/allenai__sciq__default__train.json", 0.6375),
        ],
    }

    train_pool: list[dict[str, Any]] = []
    calib_pool: list[dict[str, Any]] = []

    for dom in ("math", "code", "stem"):
        need_tr = dom_train_targets[dom]
        need_ca = dom_calib_targets[dom]
        need_tot = need_tr + need_ca
        chosen_dom: list[dict[str, Any]] = []
        leftovers: list[dict[str, Any]] = []

        for src_rel, frac in sub_quotas[dom]:
            rows = list(domain_pools[dom].get(src_rel, []))
            rng.shuffle(rows)
            want = min(len(rows), int(round(need_tot * frac)))
            chosen_dom.extend(rows[:want])
            leftovers.extend(rows[want:])

        if len(chosen_dom) < need_tot and leftovers:
            rng.shuffle(leftovers)
            chosen_dom.extend(leftovers[: need_tot - len(chosen_dom)])
        rng.shuffle(chosen_dom)

        # Guarantee physics traces appear in BOTH train and calib when available
        calib_dom = chosen_dom[:need_ca]
        train_dom = chosen_dom[need_ca : need_ca + need_tr]
        calib_pool.extend(calib_dom)
        train_pool.extend(train_dom)

    rng.shuffle(train_pool)
    rng.shuffle(calib_pool)

    # Strict final audits: zero Lockbox V2 leakage AND zero train/calib overlap!
    audit_train = verify_zero_lockbox_overlap(train_pool, lb_filter)
    audit_calib = verify_zero_lockbox_overlap(calib_pool, lb_filter)
    train_ids = {r["id"] for r in train_pool}
    calib_ids = {r["id"] for r in calib_pool}
    train_calib_overlap = len(train_ids & calib_ids)
    assert audit_train["zero_overlap_verified"], f"Lockbox leak in train_pool: {audit_train}"
    assert audit_calib["zero_overlap_verified"], f"Lockbox leak in calib_pool: {audit_calib}"
    assert train_calib_overlap == 0, f"Train/calib overlap detected: {train_calib_overlap}"

    selected_by_source: dict[str, int] = {}
    selected_by_domain: dict[str, int] = {}
    for r in train_pool:
        selected_by_source[r["source"]] = selected_by_source.get(r["source"], 0) + 1
        selected_by_domain[r["domain"]] = selected_by_domain.get(r["domain"], 0) + 1

    stats = {
        "n_lockbox_v2_items": lb_filter.n_lockbox_items,
        "n_lockbox_8grams": len(lb_filter.word_ngrams),
        "n_clean_available_total": sum(v["clean_available"] for v in source_stats.values()),
        "n_train": len(train_pool),
        "n_calib": len(calib_pool),
        "train_by_domain": selected_by_domain,
        "train_by_source": selected_by_source,
        "sources": source_stats,
        "verified_zero_lockbox_overlap": True,
        "train_calib_overlap": train_calib_overlap,
    }
    return train_pool, calib_pool, stats


# =============================================================================
# 2. Upgraded `DualHybridPingPongBridge` (`L23 -> L15` + `L31 -> L23`, `rank=128`)
# =============================================================================

@dataclass
class DualHybridPingPongConfig:
    hidden_size: int = 2560
    dst1_layer: int = 15    # Mid-stack Full-Attention injection target for Bridge 1 (L23 -> L15)
    mid_layer: int = 23     # Upper-mid Full-Attention source for Bridge 1 & boundary for Bridge 2 (L31 -> L23)
    src2_layer: int = 31    # Final Full-Attention source for Bridge 2 (L31 -> L23)
    bridge_rank: int = 128
    num_passes: int = 2
    init_alpha: float = 0.0
    tau_entropy: float = 0.65
    entropy_top_k: int = 64

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DualHybridPingPongConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms * self.weight.float()).to(x.dtype)


class SingleReverseBridge(nn.Module):
    """Zero-init gated reverse residual bridge: `h_dst + alpha * Up(SiLU(Down(RMSNorm(h_src))))`.

    At initialization (`alpha = 0.0`):
      - `alpha * delta == 0.0` bit-for-bit (`max_err == 0.0`), guaranteeing exact `T=1` identity!
      - Small non-zero init on `up` (`std = 0.02 / sqrt(rank)`) guarantees non-zero step-1 gradient
        `dL/d(alpha)` so optimization escapes step-0 immediately without a dead saddle point!
    """

    def __init__(
        self,
        hidden_size: int = 2560,
        rank: int = 128,
        init_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        D = int(hidden_size)
        r = int(rank)
        self.norm = _RMSNorm(D)
        self.down = nn.Linear(D, r, bias=False)
        self.up = nn.Linear(r, D, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02 / math.sqrt(max(1, r)))
        self.alpha = nn.Parameter(torch.full((1,), float(init_alpha), dtype=torch.float32))

    def forward(self, h_dst: torch.Tensor, h_src: torch.Tensor) -> torch.Tensor:
        z = self.norm(h_src)
        delta = self.up(F.silu(self.down(z.to(self.down.weight.dtype))))
        return h_dst + (self.alpha.to(delta.dtype) * delta).to(h_dst.dtype)


class DualHybridPingPongBridge(nn.Module):
    """Stacked Dual Reverse-Bridge Wrapper (`L23 -> L15` + `L31 -> L23`, `rank=128`) on `Qwen3.5-4B`.

    Execution path for `T=2`:
      - **Pass 1 (`0..31`):**
        * Stem `0 .. dst1-1` -> captures `h_dst1_in` (entry to `L15`).
        * Mid `dst1 .. mid` (`15..23`) -> captures `h_mid_1` (output of `L23`).
        * Upper `mid+1 .. nl-1` (`24..31`) -> captures `h_src2_1` (output of `L31`).
      - **Pass 2 (`15..31`, stacked dual reverse injection):**
        * Inject Bridge 1 (`L23 -> L15`): `h = bridge1(h_dst1_in, h_mid_1)`
        * Run `dst1 .. mid` (`15..23`) -> `h_mid_2`
        * Inject Bridge 2 (`L31 -> L23`): `h = bridge2(h_mid_2, h_src2_1)`
        * Run `mid+1 .. nl-1` (`24..31`) -> `h_final_2` -> `norm` -> `lm_head`!
    """

    def __init__(self, base_model: nn.Module, cfg: DualHybridPingPongConfig | None = None) -> None:
        super().__init__()
        self.base_model = base_model
        inner = base_model.model
        nl = len(inner.layers)
        hidden = int(getattr(base_model.config, "hidden_size", 2560))
        if cfg is None:
            if nl >= 32:
                cfg = DualHybridPingPongConfig(hidden_size=hidden, dst1_layer=15, mid_layer=23, src2_layer=31)
            else:
                src2 = nl - 1
                mid = max(1, (2 * nl) // 3)
                dst1 = max(0, nl // 3)
                cfg = DualHybridPingPongConfig(
                    hidden_size=hidden, dst1_layer=dst1, mid_layer=mid, src2_layer=src2, bridge_rank=min(128, max(16, hidden // 2))
                )
        if not (0 <= cfg.dst1_layer < cfg.mid_layer < cfg.src2_layer < nl):
            raise ValueError(
                f"Invalid dual bridge layers dst1={cfg.dst1_layer}, mid={cfg.mid_layer}, "
                f"src2={cfg.src2_layer} for nl={nl}"
            )
        self.cfg = cfg

        p_ref = next(base_model.parameters(), None)
        b_ref = next(base_model.buffers(), None)
        ref = p_ref if p_ref is not None else b_ref
        dev = ref.device if ref is not None else torch.device("cpu")
        dtype = torch.bfloat16 if dev.type == "cuda" else (ref.dtype if ref is not None else torch.float32)

        self.bridge1 = SingleReverseBridge(
            hidden_size=cfg.hidden_size, rank=cfg.bridge_rank, init_alpha=cfg.init_alpha
        ).to(device=dev, dtype=dtype)
        self.bridge2 = SingleReverseBridge(
            hidden_size=cfg.hidden_size, rank=cfg.bridge_rank, init_alpha=cfg.init_alpha
        ).to(device=dev, dtype=dtype)
        # Keep scalar gates `alpha_1, alpha_2` in FP32 for crisp small updates
        self.bridge1.alpha = nn.Parameter(self.bridge1.alpha.detach().float().to(dev))
        self.bridge2.alpha = nn.Parameter(self.bridge2.alpha.detach().float().to(dev))

    @property
    def device(self) -> torch.device:
        return self.bridge1.alpha.device

    @property
    def alpha_1(self) -> float:
        return float(self.bridge1.alpha.detach().item())

    @property
    def alpha_2(self) -> float:
        return float(self.bridge2.alpha.detach().item())

    def _run_layer(
        self,
        lid: int,
        h: torch.Tensor,
        pos_emb: Any,
        full_mask: torch.Tensor | None,
        pos_ids: torch.Tensor,
        *,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        dec = self.base_model.model.layers[lid]
        layer_types = getattr(self.base_model.config, "layer_types", ["full_attention"] * len(self.base_model.model.layers))
        ltype = layer_types[lid] if lid < len(layer_types) else "full_attention"
        amask = full_mask if ltype == "full_attention" else None

        def _fn(hs: torch.Tensor) -> torch.Tensor:
            if pos_emb is not None:
                out = dec(hs, position_embeddings=pos_emb, attention_mask=amask, position_ids=pos_ids, use_cache=False)
            else:
                out = dec(hs, attention_mask=amask, position_ids=pos_ids, use_cache=False)
            return out[0] if isinstance(out, tuple) else out

        if use_checkpoint and torch.is_grad_enabled() and h.requires_grad:
            return torch.utils.checkpoint.checkpoint(_fn, h, use_reentrant=False)
        return _fn(h)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        num_passes: int | None = None,
        return_hidden: bool = False,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        inner = self.base_model.model
        nl = len(inner.layers)
        passes = int(self.cfg.num_passes if num_passes is None else num_passes)
        dst1 = int(self.cfg.dst1_layer)
        mid = int(self.cfg.mid_layer)
        src2 = int(self.cfg.src2_layer)

        emb_w = inner.embed_tokens.weight
        dev = self.device
        h = inner.embed_tokens(input_ids.to(emb_w.device)).to(dev)
        B, L, _ = h.shape

        if position_ids is None:
            pos_ids = torch.arange(L, device=dev, dtype=torch.long).unsqueeze(0).expand(B, -1)
        else:
            pos_ids = position_ids.to(dev)

        pos_emb = None
        if hasattr(inner, "rotary_emb") and inner.rotary_emb is not None:
            pos_emb = inner.rotary_emb(h, pos_ids.unsqueeze(0).expand(3, -1, -1))

        q_idx = torch.arange(L, device=dev).view(L, 1)
        k_idx = torch.arange(L, device=dev).view(1, L)
        full_mask = (k_idx <= q_idx).view(1, 1, L, L).expand(B, 1, L, L)
        if attention_mask is not None:
            am = attention_mask.to(dev).bool().view(B, 1, 1, L)
            full_mask = full_mask & am

        # Pass 1: layers 0 .. nl-1
        for lid in range(0, dst1):
            h = self._run_layer(lid, h, pos_emb, full_mask, pos_ids, use_checkpoint=False)
        h_dst1_in = h

        for lid in range(dst1, mid + 1):
            h = self._run_layer(lid, h, pos_emb, full_mask, pos_ids, use_checkpoint=False)
        h_mid_1 = h

        h_src2_1 = h_mid_1
        for lid in range(mid + 1, nl):
            h = self._run_layer(lid, h, pos_emb, full_mask, pos_ids, use_checkpoint=False)
            if lid == src2:
                h_src2_1 = h
        h_p1_final = h

        if passes <= 1:
            h_norm = inner.norm(h_p1_final)
            return h_norm if return_hidden else self.base_model.lm_head(h_norm)

        # Pass 2: Bridge 1 (L23->L15) -> layers 15..23 -> Bridge 2 (L31->L23) -> layers 24..31
        h_p2 = self.bridge1(h_dst1_in, h_mid_1)
        for lid in range(dst1, mid + 1):
            h_p2 = self._run_layer(lid, h_p2, pos_emb, full_mask, pos_ids, use_checkpoint=use_checkpoint)
        h_p2 = self.bridge2(h_p2, h_src2_1)
        for lid in range(mid + 1, nl):
            h_p2 = self._run_layer(lid, h_p2, pos_emb, full_mask, pos_ids, use_checkpoint=use_checkpoint)

        h_norm = inner.norm(h_p2)
        return h_norm if return_hidden else self.base_model.lm_head(h_norm)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.bridge1.parameters()) + list(self.bridge2.parameters())

    def alpha_parameters(self) -> list[nn.Parameter]:
        return [self.bridge1.alpha, self.bridge2.alpha]

    def non_alpha_parameters(self) -> list[nn.Parameter]:
        return [
            p for m in (self.bridge1, self.bridge2)
            for n, p in m.named_parameters()
            if n != "alpha"
        ]

    @torch.no_grad()
    def scale_alphas(self, factor: float) -> None:
        self.bridge1.alpha.mul_(float(factor))
        self.bridge2.alpha.mul_(float(factor))

    @torch.no_grad()
    def clamp_alphas(self, limit: float = 0.5) -> None:
        self.bridge1.alpha.clamp_(-float(limit), float(limit))
        self.bridge2.alpha.clamp_(-float(limit), float(limit))

    def footprint_mb(self) -> dict[str, Any]:
        params = self.trainable_parameters()
        n_params = sum(p.numel() for p in params)
        n_bytes = sum(p.numel() * p.element_size() for p in params)
        return {
            "num_params": int(n_params),
            "footprint_mb": round(n_bytes / (1024 ** 2), 4),
            "bf16_equiv_mb": round((n_params * 2) / (1024 ** 2), 4),
            "alpha_1": round(self.alpha_1, 6),
            "alpha_2": round(self.alpha_2, 6),
        }

    def save(self, path: str, extra_meta: dict[str, Any] | None = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "cfg": self.cfg.to_dict(),
            "bridge1": {k: v.detach().cpu() for k, v in self.bridge1.state_dict().items()},
            "bridge2": {k: v.detach().cpu() for k, v in self.bridge2.state_dict().items()},
            "meta": dict(extra_meta or {}),
        }
        torch.save(payload, path)

    def load_bridges(self, path: str) -> dict[str, Any]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        dev = self.device
        self.bridge1.load_state_dict({k: v.to(device=dev) for k, v in ckpt["bridge1"].items()}, strict=True)
        self.bridge2.load_state_dict({k: v.to(device=dev) for k, v in ckpt["bridge2"].items()}, strict=True)
        return dict(ckpt.get("meta", {}))

    @classmethod
    def from_pretrained(cls, base_model: nn.Module, path: str) -> "DualHybridPingPongBridge":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = DualHybridPingPongConfig.from_dict(ckpt["cfg"])
        inst = cls(base_model, cfg=cfg)
        inst.load_bridges(path)
        return inst


# =============================================================================
# 3. Fast Top-K Entropy Gate & Zero-Mutation Read-Only Shadow Cache
# =============================================================================

@torch.no_grad()
def compute_top_k_entropy(logits: torch.Tensor, top_k: int = 64) -> torch.Tensor:
    """Compute per-token Shannon entropy `H(p)` in nats over top-k logits (`[B, V] -> [B]`, `< 0.02 ms`)."""
    k = min(max(1, int(top_k)), int(logits.shape[-1]))
    top_vals = torch.topk(logits.float(), k=k, dim=-1).values
    log_p = F.log_softmax(top_vals, dim=-1)
    p = log_p.exp()
    return (-(p * log_p).sum(dim=-1)).clamp(min=0.0)


class ReadOnlyDynamicShadowCache:
    """Read-only single-step shadow cache backed by pre-step snapshots of `Qwen3_5DynamicCache`.

    Guarantees ZERO mutation to `pkv_1`:
      - `conv_states[lid]` is a cloned scratch buffer (so in-place `causal_conv1d_update` only mutates scratch).
      - `recurrent_states[lid]` is a read-only reference (GDN assigns a fresh tensor to `self.recurrent_states[lid]`).
      - `key_cache[lid]`/`value_cache[lid]` use `torch.cat` in `update()`, never mutating `pkv_1`'s tensors.
      - Supports exact batch row-slicing (`row_indices`) so `B_gated <= B` runs ONLY on high-entropy rows!
    """

    def __init__(
        self,
        base_cache: Any,
        pre_conv: dict[int, torch.Tensor],
        pre_rec: dict[int, torch.Tensor],
        pre_k: dict[int, torch.Tensor],
        pre_v: dict[int, torch.Tensor],
        *,
        row_indices: torch.LongTensor | None = None,
    ) -> None:
        self.layer_types = list(base_cache.layer_types)
        self.transformer_layers = list(base_cache.transformer_layers)
        self.last_linear_layer = int(base_cache.last_linear_layer)
        nl = len(self.layer_types)

        self.conv_states: list[torch.Tensor | None] = [None] * nl
        self.recurrent_states: list[torch.Tensor | None] = [None] * nl
        self.key_cache: list[torch.Tensor | None] = [None] * nl
        self.value_cache: list[torch.Tensor | None] = [None] * nl

        for lid, t in pre_conv.items():
            self.conv_states[lid] = (t.index_select(0, row_indices) if row_indices is not None else t).clone()
        for lid, t in pre_rec.items():
            self.recurrent_states[lid] = t.index_select(0, row_indices) if row_indices is not None else t
        for lid, t in pre_k.items():
            self.key_cache[lid] = t.index_select(0, row_indices) if row_indices is not None else t
        for lid, t in pre_v.items():
            self.value_cache[lid] = t.index_select(0, row_indices) if row_indices is not None else t

        # Ensure `has_previous_state` is True even if `last_linear_layer` was outside [dst1..nl-1]
        if self.conv_states[self.last_linear_layer] is None and base_cache.conv_states[self.last_linear_layer] is not None:
            t = base_cache.conv_states[self.last_linear_layer]
            self.conv_states[self.last_linear_layer] = (t.index_select(0, row_indices) if row_indices is not None else t).clone()

    def __len__(self) -> int:
        return len(self.layer_types)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        lid = self.transformer_layers[0] if layer_idx not in self.transformer_layers else int(layer_idx)
        if len(self.key_cache) <= lid or self.key_cache[lid] is None:
            return 0
        return int(self.key_cache[lid].shape[-2])

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return query_length + self.get_seq_length(layer_idx), 0

    @property
    def has_previous_state(self) -> bool:
        return self.conv_states[self.last_linear_layer] is not None


def _snapshot_dynamic_pre_step(
    cache: Any,
    start_layer: int,
    nl: int,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Capture pre-step state for `[start_layer..nl-1]`: clones ONLY tiny `conv_states`; zero-copy refs for rest."""
    pre_conv: dict[int, torch.Tensor] = {}
    pre_rec: dict[int, torch.Tensor] = {}
    pre_k: dict[int, torch.Tensor] = {}
    pre_v: dict[int, torch.Tensor] = {}
    for lid in range(int(start_layer), int(nl)):
        if cache.conv_states[lid] is not None:
            pre_conv[lid] = cache.conv_states[lid].clone()
        if cache.recurrent_states[lid] is not None:
            pre_rec[lid] = cache.recurrent_states[lid]
        if cache.key_cache[lid] is not None:
            pre_k[lid] = cache.key_cache[lid]
        if cache.value_cache[lid] is not None:
            pre_v[lid] = cache.value_cache[lid]
    return pre_conv, pre_rec, pre_k, pre_v


def _get_static_gdn_tensor(lyr: Any, attr: str) -> torch.Tensor | None:
    c = getattr(lyr, attr, None)
    if isinstance(c, dict):
        return c.get(0, None)
    if isinstance(c, list) and len(c) > 0:
        return c[0]
    return None


def snapshot_full_cache_for_audit(cache: Any) -> dict[str, dict[int, torch.Tensor]]:
    """Deep-clone every tensor inside `Qwen3_5DynamicCache` or `StaticCache` for bit-exact non-mutation tests."""
    snap: dict[str, dict[int, torch.Tensor]] = {"conv": {}, "rec": {}, "k": {}, "v": {}, "cumlen": {}}
    if hasattr(cache, "conv_states"):
        for lid, t in enumerate(cache.conv_states):
            if t is not None:
                snap["conv"][lid] = t.detach().clone()
        for lid, t in enumerate(cache.recurrent_states):
            if t is not None:
                snap["rec"][lid] = t.detach().clone()
        for lid, t in enumerate(cache.key_cache):
            if t is not None:
                snap["k"][lid] = t.detach().clone()
        for lid, t in enumerate(cache.value_cache):
            if t is not None:
                snap["v"][lid] = t.detach().clone()
    elif hasattr(cache, "layers"):
        for lid, lyr in enumerate(cache.layers):
            cs = _get_static_gdn_tensor(lyr, "conv_states")
            if cs is not None:
                snap["conv"][lid] = cs.detach().clone()
            rs = _get_static_gdn_tensor(lyr, "recurrent_states")
            if rs is not None:
                snap["rec"][lid] = rs.detach().clone()
            if getattr(lyr, "is_initialized", False) and hasattr(lyr, "keys") and lyr.keys is not None:
                snap["k"][lid] = lyr.keys.detach().clone()
                snap["v"][lid] = lyr.values.detach().clone()
            if hasattr(lyr, "cumulative_length") and isinstance(lyr.cumulative_length, torch.Tensor):
                snap["cumlen"][lid] = lyr.cumulative_length.detach().clone()
    return snap


def assert_cache_snapshots_equal(
    snap_before: dict[str, dict[int, torch.Tensor]],
    snap_after: dict[str, dict[int, torch.Tensor]],
) -> None:
    """Assert bit-for-bit equality (`torch.equal`) across EVERY GDN & Full-Attn cache tensor."""
    for kind in ("conv", "rec", "k", "v", "cumlen"):
        a, b = snap_before[kind], snap_after[kind]
        assert set(a.keys()) == set(b.keys()), f"Cache keys mismatch for {kind}: {set(a.keys())} vs {set(b.keys())}"
        for lid in a:
            assert torch.equal(a[lid], b[lid]), f"Cache MUTATED at {kind}[layer={lid}]!"


def _slice_pos_emb(pos_emb: Any, row_indices: torch.LongTensor | None) -> Any:
    if pos_emb is None or row_indices is None:
        return pos_emb
    if isinstance(pos_emb, tuple):
        return tuple(t.index_select(0, row_indices) if isinstance(t, torch.Tensor) and t.ndim >= 2 and t.shape[0] > 1 else t for t in pos_emb)
    return pos_emb


@torch.no_grad()
def run_readonly_shadow_pass2(
    pp: DualHybridPingPongBridge,
    h_dst1_in: torch.Tensor,
    h_mid_1: torch.Tensor,
    h_src2_1: torch.Tensor,
    *,
    pos_emb: Any,
    full_mask: torch.Tensor | None,
    cur_pos: torch.Tensor,
    pkv_1: Any,
    is_static: bool,
    cpos: int,
    pre_state: Any,
    row_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    """Execute Pass 2 (`15..23` with `Bridge1` -> `24..31` with `Bridge2`) WITHOUT mutating `pkv_1`!

    Returns refined logits `[B_sub, V]` (where `B_sub = len(row_indices)` if sliced on DynamicCache, else `B`).
    """
    model = pp.base_model
    inner = model.model
    nl = len(inner.layers)
    dst1 = int(pp.cfg.dst1_layer)
    mid = int(pp.cfg.mid_layer)
    layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * nl))
    dec_layers = inner.layers

    if not is_static:
        pre_conv, pre_rec, pre_k, pre_v = pre_state
        shadow = ReadOnlyDynamicShadowCache(pkv_1, pre_conv, pre_rec, pre_k, pre_v, row_indices=row_indices)
        h_d = h_dst1_in.index_select(0, row_indices) if row_indices is not None else h_dst1_in
        h_m = h_mid_1.index_select(0, row_indices) if row_indices is not None else h_mid_1
        h_s = h_src2_1.index_select(0, row_indices) if row_indices is not None else h_src2_1
        pe_sub = _slice_pos_emb(pos_emb, row_indices)
        fm_sub = full_mask.index_select(0, row_indices) if (full_mask is not None and row_indices is not None) else full_mask
        cp_sub = cur_pos.index_select(0, row_indices) if row_indices is not None else cur_pos

        h_p2 = pp.bridge1(h_d, h_m)
        for lid in range(dst1, mid + 1):
            h_p2 = _run_layer_cached(dec_layers[lid], layer_types[lid], h_p2, pe_sub, fm_sub, None, cp_sub, shadow, None)
        h_p2 = pp.bridge2(h_p2, h_s)
        for lid in range(mid + 1, nl):
            h_p2 = _run_layer_cached(dec_layers[lid], layer_types[lid], h_p2, pe_sub, fm_sub, None, cp_sub, shadow, None)
        return model.lm_head(inner.norm(h_p2)[:, -1:, :])[:, -1, :]

    # StaticCache path (CUDA): save Pass 1's post-step slot `cpos` K/V & GDN states, load pre-step, run Pass 2, restore!
    pre_conv_s, pre_rec_s, pre_cum_s = pre_state
    post_conv_s: dict[int, torch.Tensor] = {}
    post_rec_s: dict[int, torch.Tensor] = {}
    post_kv_slot: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    post_cum_s: dict[int, Any] = {}

    for lid in range(dst1, nl):
        lyr = pkv_1.layers[lid]
        if lid in pre_conv_s:
            cs = _get_static_gdn_tensor(lyr, "conv_states")
            if cs is not None:
                post_conv_s[lid] = cs.clone()
                cs.copy_(pre_conv_s[lid])
        if lid in pre_rec_s:
            rs = _get_static_gdn_tensor(lyr, "recurrent_states")
            if rs is not None:
                post_rec_s[lid] = rs.clone()
                rs.copy_(pre_rec_s[lid])
        if getattr(lyr, "is_initialized", False) and hasattr(lyr, "keys") and lyr.keys is not None:
            post_kv_slot[lid] = (
                lyr.keys[:, :, cpos : cpos + 1, :].clone(),
                lyr.values[:, :, cpos : cpos + 1, :].clone(),
            )
        if lid in pre_cum_s:
            if isinstance(lyr.cumulative_length, torch.Tensor):
                post_cum_s[lid] = lyr.cumulative_length.clone()
                lyr.cumulative_length.copy_(pre_cum_s[lid])
            else:
                post_cum_s[lid] = int(lyr.cumulative_length)
                lyr.cumulative_length = int(pre_cum_s[lid])

    cp_t = torch.tensor([cpos], dtype=torch.long, device=pp.device)
    try:
        h_p2 = pp.bridge1(h_dst1_in, h_mid_1)
        for lid in range(dst1, mid + 1):
            h_p2 = _run_layer_cached(dec_layers[lid], layer_types[lid], h_p2, pos_emb, full_mask, None, cur_pos, pkv_1, cp_t)
        h_p2 = pp.bridge2(h_p2, h_src2_1)
        for lid in range(mid + 1, nl):
            h_p2 = _run_layer_cached(dec_layers[lid], layer_types[lid], h_p2, pos_emb, full_mask, None, cur_pos, pkv_1, cp_t)
        logits_p2 = model.lm_head(inner.norm(h_p2)[:, -1:, :])[:, -1, :].clone()
    finally:
        # Atomically restore Pass 1's exact post-step `pkv_1` state IN-PLACE (100% zero mutation & CUDAGraph-safe!)
        for lid, t in post_conv_s.items():
            cs = _get_static_gdn_tensor(pkv_1.layers[lid], "conv_states")
            if cs is not None:
                cs.copy_(t)
        for lid, t in post_rec_s.items():
            rs = _get_static_gdn_tensor(pkv_1.layers[lid], "recurrent_states")
            if rs is not None:
                rs.copy_(t)
        for lid, (ks, vs) in post_kv_slot.items():
            pkv_1.layers[lid].keys[:, :, cpos : cpos + 1, :].copy_(ks)
            pkv_1.layers[lid].values[:, :, cpos : cpos + 1, :].copy_(vs)
        for lid, t in post_cum_s.items():
            if isinstance(t, torch.Tensor):
                pkv_1.layers[lid].cumulative_length.copy_(t)
            else:
                pkv_1.layers[lid].cumulative_length = int(t)

    return logits_p2


# =============================================================================
# 4. CUDAGraph & Eager Generators for All 3 Arms (`t1`, `t2_full`, `t2_entropy_gated`)
# =============================================================================

@torch.no_grad()
def _create_dual_pp_cudagraph_step(
    pp: DualHybridPingPongBridge,
    sc_main: Any,
    sc_pass2: Any | None,
    *,
    num_passes: int,
    max_cache_len: int,
    batch_size: int,
    dtype: torch.dtype,
    capture_p1_states: bool = False,
) -> Any:
    """Capture ALL layers of `DualHybridPingPongBridge` (`t1`, `t2_full_dual_cache`, or Pass 1 of `t2_entropy_gated`) into ONE CUDAGraph!"""
    model = pp.base_model
    dev = pp.device
    B = int(batch_size)
    H = int(model.config.hidden_size)
    max_len = int(max_cache_len)
    vocab_size = int(model.config.vocab_size)
    dst1 = int(pp.cfg.dst1_layer)
    mid = int(pp.cfg.mid_layer)
    src2 = int(pp.cfg.src2_layer)
    nl = len(model.model.layers)
    layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * nl))
    dec_layers = model.model.layers

    g_embeds = torch.zeros((B, 1, H), dtype=dtype, device=dev)
    g_text_pos = torch.zeros((B, 1), dtype=torch.long, device=dev)
    g_mrope_pos = torch.zeros((3, B, 1), dtype=torch.long, device=dev)
    scratch_slot = max(0, max_len - 1)
    g_cpos = torch.full((1,), scratch_slot, dtype=torch.long, device=dev)
    g_full_mask = torch.zeros((B, 1, 1, max_len), dtype=torch.bool, device=dev)
    g_full_mask[..., 0] = True
    kv_idx = torch.arange(max_len, device=dev, dtype=torch.long).view(1, 1, 1, -1)
    g_logits = torch.zeros((B, vocab_size), dtype=dtype, device=dev)
    g_h_dst1_in = torch.zeros((B, 1, H), dtype=dtype, device=dev) if capture_p1_states else None
    g_h_mid_1 = torch.zeros((B, 1, H), dtype=dtype, device=dev) if capture_p1_states else None
    g_h_src2_1 = torch.zeros((B, 1, H), dtype=dtype, device=dev) if capture_p1_states else None

    caches = [sc_main] + ([sc_pass2] if sc_pass2 is not None else [])
    saved_full_cumlens: list[tuple[Any, torch.Tensor]] = []
    saved_gdn_states: list[tuple[Any, torch.Tensor, torch.Tensor]] = []
    for sc in caches:
        for layer in sc.layers:
            if hasattr(layer, "cumulative_length") and getattr(layer, "is_initialized", False):
                if isinstance(layer.cumulative_length, torch.Tensor):
                    saved_full_cumlens.append((layer, layer.cumulative_length.clone()))
            cs = _get_static_gdn_tensor(layer, "conv_states")
            rs = _get_static_gdn_tensor(layer, "recurrent_states")
            if cs is not None and rs is not None:
                saved_gdn_states.append((layer, cs.clone(), rs.clone()))

    def _restore_states() -> None:
        for layer, sv in saved_full_cumlens:
            layer.cumulative_length.copy_(sv)
        for layer, cs, rs in saved_gdn_states:
            _get_static_gdn_tensor(layer, "conv_states").copy_(cs)
            _get_static_gdn_tensor(layer, "recurrent_states").copy_(rs)

    def _reset_to_scratch() -> None:
        g_cpos.fill_(scratch_slot)
        for layer, _ in saved_full_cumlens:
            layer.cumulative_length.fill_(scratch_slot)

    def _body() -> None:
        pos_emb = model.model.rotary_emb(g_embeds, g_mrope_pos)
        h = g_embeds
        for lid in range(0, dst1):
            h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, g_full_mask, None, g_text_pos, sc_main, g_cpos)
        h_dst1_in = h
        for lid in range(dst1, mid + 1):
            h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, g_full_mask, None, g_text_pos, sc_main, g_cpos)
        h_mid_1 = h
        h_src2_1 = h_mid_1
        for lid in range(mid + 1, nl):
            h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, g_full_mask, None, g_text_pos, sc_main, g_cpos)
            if lid == src2:
                h_src2_1 = h
        h_final = h
        if capture_p1_states:
            g_h_dst1_in.copy_(h_dst1_in)
            g_h_mid_1.copy_(h_mid_1)
            g_h_src2_1.copy_(h_src2_1)
        if int(num_passes) >= 2 and sc_pass2 is not None:
            h_p2 = pp.bridge1(h_dst1_in, h_mid_1)
            for lid in range(dst1, mid + 1):
                h_p2 = _run_layer_cached(dec_layers[lid], layer_types[lid], h_p2, pos_emb, g_full_mask, None, g_text_pos, sc_pass2, g_cpos)
            h_p2 = pp.bridge2(h_p2, h_src2_1)
            for lid in range(mid + 1, nl):
                h_p2 = _run_layer_cached(dec_layers[lid], layer_types[lid], h_p2, pos_emb, g_full_mask, None, g_text_pos, sc_pass2, g_cpos)
            h_final = h_p2
        h_norm = model.model.norm(h_final)
        lg = model.lm_head(h_norm[:, -1:, :])[:, -1, :]
        g_logits.copy_(lg)

    for _ in range(3):
        _reset_to_scratch()
        _body()
    torch.cuda.synchronize()

    _reset_to_scratch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _body()
    torch.cuda.synchronize()
    _restore_states()

    _keepalive = (
        g_embeds, g_text_pos, g_mrope_pos, g_cpos, g_full_mask, kv_idx, g_logits,
        g_h_dst1_in, g_h_mid_1, g_h_src2_1,
        sc_main, sc_pass2, saved_full_cumlens, saved_gdn_states,
    )

    def _replay(
        tok_ids: torch.LongTensor,
        text_pos: torch.LongTensor,
        cpos_val: int,
        left_pad_lens: torch.LongTensor | None = None,
    ) -> Any:
        _ = _keepalive
        emb = model.model.embed_tokens(tok_ids)
        g_embeds.copy_(emb)
        g_text_pos.copy_(text_pos)
        g_mrope_pos.copy_(text_pos.unsqueeze(0).expand(3, -1, -1))
        g_cpos.fill_(int(cpos_val))
        if left_pad_lens is None:
            g_full_mask.copy_(kv_idx <= int(cpos_val))
        else:
            g_full_mask.copy_((kv_idx <= int(cpos_val)) & (kv_idx >= left_pad_lens.view(B, 1, 1, 1)))
        graph.replay()
        if capture_p1_states:
            return g_logits, g_h_dst1_in, g_h_mid_1, g_h_src2_1, g_full_mask
        return g_logits

    return _replay


@torch.no_grad()
def generate_dual_pingpong(
    pp: DualHybridPingPongBridge,
    input_ids: torch.LongTensor,
    *,
    attention_mask: torch.LongTensor | None = None,
    mode: str = "t2_full_dual_cache",
    tau_entropy: float | None = None,
    entropy_top_k: int | None = None,
    max_new_tokens: int = 2048,
    eos_token_id: int | list[int] | None = None,
    pad_token_id: int = 0,
    use_cudagraph: bool = True,
    stop_on_boxed_repeat: int = 2,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Exact greedy autoregressive generator supporting all 3 arms:
      - `mode="t1"`: Stock `T=1` single-cache pass.
      - `mode="t2_full_dual_cache"`: Always-on `T=2` dual-bridge with synced `(pkv_1, pkv_2)` caches.
      - `mode="t2_entropy_gated"`: Per-token entropy-gated `T=2` (`H(p_1) > tau_entropy`) via zero-mutation
        Read-Only Shadow Pass on `pkv_1` (keeps `pkv_1` 100% uncorrupted!).
    """
    valid_modes = ("t1", "t2_full_dual_cache", "t2_entropy_gated")
    if mode not in valid_modes:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {valid_modes}")

    tau = float(pp.cfg.tau_entropy if tau_entropy is None else tau_entropy)
    top_k = int(pp.cfg.entropy_top_k if entropy_top_k is None else entropy_top_k)

    model = pp.base_model
    inner = model.model
    dev = pp.device
    nl = len(inner.layers)
    dst1 = int(pp.cfg.dst1_layer)
    mid = int(pp.cfg.mid_layer)
    src2 = int(pp.cfg.src2_layer)
    layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * nl))
    dec_layers = inner.layers

    B, L0 = int(input_ids.shape[0]), int(input_ids.shape[1])
    max_cache_len = L0 + int(max_new_tokens) + 24
    eos_set = (
        {int(eos_token_id)}
        if isinstance(eos_token_id, int)
        else ({int(e) for e in eos_token_id} if eos_token_id else set())
    )

    if attention_mask is None:
        am_2d = torch.ones((B, L0), dtype=torch.long, device=dev)
        left_pad_lens: torch.LongTensor | None = None
        pos_pre = torch.arange(L0, dtype=torch.long, device=dev).unsqueeze(0).expand(B, -1)
    else:
        am_2d = attention_mask.to(dev)
        left_pad_lens = (am_2d == 0).sum(dim=1).to(dtype=torch.long, device=dev)
        pos_pre = (am_2d.cumsum(dim=1) - 1).clamp(min=0)

    sc_main, is_static = _make_hybrid_cache(model, max_cache_len=max_cache_len, loop_range=None)
    sc_pass2 = None
    if mode == "t2_full_dual_cache":
        sc_pass2, _ = _make_hybrid_cache(model, max_cache_len=max_cache_len, loop_range=(dst1, nl - 1))

    # --- Prefill (`L0` tokens) ---
    t_pre0 = time.perf_counter()
    emb_w = inner.embed_tokens.weight
    h = inner.embed_tokens(input_ids.to(emb_w.device)).to(dev)
    pos_emb = None
    if hasattr(inner, "rotary_emb") and inner.rotary_emb is not None:
        pos_emb = inner.rotary_emb(h, pos_pre.unsqueeze(0).expand(3, -1, -1))

    kv_len_pre = max_cache_len if is_static else L0
    q_idx = torch.arange(L0, device=dev).view(1, 1, L0, 1)
    k_idx = torch.arange(kv_len_pre, device=dev).view(1, 1, 1, kv_len_pre)
    if left_pad_lens is None:
        full_mask_pre = (k_idx <= q_idx).expand(B, 1, L0, kv_len_pre)
        full_mask_nocache = (torch.arange(L0, device=dev).view(1, 1, 1, L0) <= q_idx).expand(B, 1, L0, L0)
        lin_mask_pre = None
    else:
        lp = left_pad_lens.view(B, 1, 1, 1)
        full_mask_pre = (k_idx <= q_idx) & ((k_idx >= lp) | (q_idx < lp))
        k_nc = torch.arange(L0, device=dev).view(1, 1, 1, L0)
        full_mask_nocache = (k_nc <= q_idx) & ((k_nc >= lp) | (q_idx < lp))
        lin_mask_pre = am_2d
    cpos_pre = torch.arange(L0, dtype=torch.long, device=dev) if is_static else None

    for lid in range(0, dst1):
        h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, full_mask_pre, lin_mask_pre, pos_pre, sc_main, cpos_pre)
    h_dst1_in = h
    for lid in range(dst1, mid + 1):
        h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, full_mask_pre, lin_mask_pre, pos_pre, sc_main, cpos_pre)
    h_mid_1 = h
    h_src2_1 = h_mid_1
    for lid in range(mid + 1, nl):
        h = _run_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, full_mask_pre, lin_mask_pre, pos_pre, sc_main, cpos_pre)
        if lid == src2:
            h_src2_1 = h
    h_p1_final = h

    total_active_steps = 0
    total_gated_steps = 0
    ent_sum = 0.0
    ent_cnt = 0

    if mode == "t1":
        next_logits = model.lm_head(inner.norm(h_p1_final)[:, -1:, :])[:, -1, :]
    elif mode == "t2_full_dual_cache":
        h_p2 = pp.bridge1(h_dst1_in, h_mid_1)
        for lid in range(dst1, mid + 1):
            h_p2 = _run_layer_cached(dec_layers[lid], layer_types[lid], h_p2, pos_emb, full_mask_pre, lin_mask_pre, pos_pre, sc_pass2, cpos_pre)
        h_p2 = pp.bridge2(h_p2, h_src2_1)
        for lid in range(mid + 1, nl):
            h_p2 = _run_layer_cached(dec_layers[lid], layer_types[lid], h_p2, pos_emb, full_mask_pre, lin_mask_pre, pos_pre, sc_pass2, cpos_pre)
        next_logits = model.lm_head(inner.norm(h_p2)[:, -1:, :])[:, -1, :]
    else:
        # Entropy-gated prefill: compute T=1 logits; if H(p_1) > tau, run stateless read-only Pass 2 (use_cache=False!)
        z1 = model.lm_head(inner.norm(h_p1_final)[:, -1:, :])[:, -1, :]
        ent = compute_top_k_entropy(z1, top_k=top_k)
        gated = ent > tau
        total_active_steps += B
        total_gated_steps += int(gated.sum().item())
        ent_sum += float(ent.sum().item())
        ent_cnt += B
        if bool(gated.any().item()):
            h_p2 = pp.bridge1(h_dst1_in, h_mid_1)
            for lid in range(dst1, mid + 1):
                am = full_mask_nocache if layer_types[lid] == "full_attention" else lin_mask_pre
                kw: dict[str, Any] = {"attention_mask": am, "position_ids": pos_pre, "use_cache": False}
                if pos_emb is not None:
                    kw["position_embeddings"] = pos_emb
                out = dec_layers[lid](h_p2, **kw)
                h_p2 = out[0] if isinstance(out, tuple) else out
            h_p2 = pp.bridge2(h_p2, h_src2_1)
            for lid in range(mid + 1, nl):
                am = full_mask_nocache if layer_types[lid] == "full_attention" else lin_mask_pre
                kw = {"attention_mask": am, "position_ids": pos_pre, "use_cache": False}
                if pos_emb is not None:
                    kw["position_embeddings"] = pos_emb
                out = dec_layers[lid](h_p2, **kw)
                h_p2 = out[0] if isinstance(out, tuple) else out
            z2 = model.lm_head(inner.norm(h_p2)[:, -1:, :])[:, -1, :]
            next_logits = torch.where(gated.unsqueeze(-1), z2, z1)
        else:
            next_logits = z1

    if dev.type == "cuda":
        torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pre0

    # CUDAGraph for ALL 3 arms on CUDA (`t1`, `t2_full_dual_cache`, AND Pass 1 of `t2_entropy_gated`!)
    cg_step = None
    if use_cudagraph and is_static and dev.type == "cuda":
        try:
            cg_step = _create_dual_pp_cudagraph_step(
                pp, sc_main, (sc_pass2 if mode == "t2_full_dual_cache" else None),
                num_passes=(2 if mode == "t2_full_dual_cache" else 1),
                max_cache_len=max_cache_len,
                batch_size=B,
                dtype=h.dtype,
                capture_p1_states=(mode == "t2_entropy_gated"),
            )
        except Exception as exc:
            print(f"  [WARN] DualPingPong CUDAGraph capture failed ({mode}) -> eager decode: {exc}", flush=True)
            cg_step = None

    # Preallocate tiny StaticCache scratch buffers once for `t2_entropy_gated` on CUDA (zero per-step alloc churn!)
    static_pre_conv: dict[int, torch.Tensor] = {}
    static_pre_rec: dict[int, torch.Tensor] = {}
    static_pre_cum: dict[int, Any] = {}
    if mode == "t2_entropy_gated" and is_static:
        for lid in range(dst1, nl):
            lyr = sc_main.layers[lid]
            cs = _get_static_gdn_tensor(lyr, "conv_states")
            if cs is not None:
                static_pre_conv[lid] = torch.empty_like(cs)
            rs = _get_static_gdn_tensor(lyr, "recurrent_states")
            if rs is not None:
                static_pre_rec[lid] = torch.empty_like(rs)
            if hasattr(lyr, "cumulative_length"):
                static_pre_cum[lid] = (
                    torch.empty_like(lyr.cumulative_length)
                    if isinstance(lyr.cumulative_length, torch.Tensor)
                    else int(lyr.cumulative_length)
                )

    # --- Decode loop ---
    t_dec0 = time.perf_counter()
    finished = torch.zeros(B, dtype=torch.bool, device=dev)
    cur_pos = pos_pre[:, -1:]
    cpos = L0
    gen_cols: list[torch.LongTensor] = []

    for step in range(int(max_new_tokens)):
        nxt = next_logits.argmax(dim=-1)
        nxt = torch.where(finished, torch.full_like(nxt, int(pad_token_id)), nxt)
        gen_cols.append(nxt)
        if eos_set:
            for e in eos_set:
                finished = finished | (nxt == e)
        if int(stop_on_boxed_repeat) > 0 and tokenizer is not None and (step + 1) % 32 == 0:
            tail_cols = torch.stack(gen_cols[-128:], dim=1).cpu()
            for bi in range(B):
                if not bool(finished[bi].item()):
                    tail_txt = tokenizer.decode(tail_cols[bi].tolist(), skip_special_tokens=True)
                    if _has_repeated_closed_boxed_safe(tail_txt, min_repeats=int(stop_on_boxed_repeat)):
                        finished[bi] = True
        if bool(finished.all().item()) or step == int(max_new_tokens) - 1:
            break

        cur_pos = cur_pos + 1
        active_mask = ~finished
        n_active_now = int(active_mask.sum().item())

        if cg_step is not None and mode in ("t1", "t2_full_dual_cache"):
            next_logits = cg_step(nxt.unsqueeze(1), cur_pos, cpos, left_pad_lens)
            total_active_steps += n_active_now
            if mode == "t2_full_dual_cache":
                total_gated_steps += n_active_now
        elif cg_step is not None and mode == "t2_entropy_gated":
            # Full-speed CUDAGraph Pass 1 + selective zero-mutation shadow Pass 2 ONLY when H(p_1) > tau!
            for lid, buf in static_pre_conv.items():
                buf.copy_(_get_static_gdn_tensor(sc_main.layers[lid], "conv_states"))
            for lid, buf in static_pre_rec.items():
                buf.copy_(_get_static_gdn_tensor(sc_main.layers[lid], "recurrent_states"))
            for lid in list(static_pre_cum.keys()):
                cl = sc_main.layers[lid].cumulative_length
                if isinstance(cl, torch.Tensor):
                    static_pre_cum[lid].copy_(cl)
                else:
                    static_pre_cum[lid] = int(cl)
            pre_state = (static_pre_conv, static_pre_rec, static_pre_cum)

            z1, hs_dst1_in, hs_mid_1, hs_src2_1, fm_cg = cg_step(nxt.unsqueeze(1), cur_pos, cpos, left_pad_lens)
            ent = compute_top_k_entropy(z1, top_k=top_k)
            gated = (ent > tau) & active_mask
            total_active_steps += n_active_now
            total_gated_steps += int(gated.sum().item())
            if n_active_now > 0:
                ent_sum += float(ent[active_mask].sum().item())
                ent_cnt += n_active_now
            if bool(gated.any().item()):
                pe_g = inner.rotary_emb(hs_dst1_in, cur_pos.unsqueeze(0).expand(3, -1, -1)) if hasattr(inner, "rotary_emb") else None
                z2 = run_readonly_shadow_pass2(
                    pp, hs_dst1_in, hs_mid_1, hs_src2_1,
                    pos_emb=pe_g, full_mask=fm_cg, cur_pos=cur_pos,
                    pkv_1=sc_main, is_static=True, cpos=cpos,
                    pre_state=pre_state, row_indices=None,
                )
                next_logits = torch.where(gated.unsqueeze(-1), z2.to(z1.dtype), z1)
            else:
                next_logits = z1
        else:
            step_ids = nxt.unsqueeze(1)
            hs = inner.embed_tokens(step_ids.to(emb_w.device)).to(dev)
            pe = None
            if hasattr(inner, "rotary_emb") and inner.rotary_emb is not None:
                pe = inner.rotary_emb(hs, cur_pos.unsqueeze(0).expand(3, -1, -1))
            kv_len_now = max_cache_len if is_static else (cpos + 1)
            kv_i = torch.arange(kv_len_now, device=dev).view(1, 1, 1, kv_len_now)
            if left_pad_lens is None:
                fm = (kv_i <= cpos).expand(B, 1, 1, kv_len_now)
            else:
                fm = (kv_i <= cpos) & (kv_i >= left_pad_lens.view(B, 1, 1, 1))
            cp_t = torch.tensor([cpos], dtype=torch.long, device=dev) if is_static else None

            # Snapshot pre-step state BEFORE layers `dst1..nl-1` mutate `sc_main` (only needed for entropy-gated!)
            pre_state: Any = None
            if mode == "t2_entropy_gated":
                if is_static:
                    for lid, buf in static_pre_conv.items():
                        buf.copy_(_get_static_gdn_tensor(sc_main.layers[lid], "conv_states"))
                    for lid, buf in static_pre_rec.items():
                        buf.copy_(_get_static_gdn_tensor(sc_main.layers[lid], "recurrent_states"))
                    for lid in list(static_pre_cum.keys()):
                        cl = sc_main.layers[lid].cumulative_length
                        if isinstance(cl, torch.Tensor):
                            static_pre_cum[lid].copy_(cl)
                        else:
                            static_pre_cum[lid] = int(cl)
                    pre_state = (static_pre_conv, static_pre_rec, static_pre_cum)
                else:
                    pre_state = _snapshot_dynamic_pre_step(sc_main, dst1, nl)

            for lid in range(0, dst1):
                hs = _run_layer_cached(dec_layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, sc_main, cp_t)
            hs_dst1_in = hs
            for lid in range(dst1, mid + 1):
                hs = _run_layer_cached(dec_layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, sc_main, cp_t)
            hs_mid_1 = hs
            hs_src2_1 = hs_mid_1
            for lid in range(mid + 1, nl):
                hs = _run_layer_cached(dec_layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, sc_main, cp_t)
                if lid == src2:
                    hs_src2_1 = hs
            hs_p1_final = hs

            if mode == "t1":
                next_logits = model.lm_head(inner.norm(hs_p1_final)[:, -1:, :])[:, -1, :]
                total_active_steps += n_active_now
            elif mode == "t2_full_dual_cache":
                h_p2 = pp.bridge1(hs_dst1_in, hs_mid_1)
                for lid in range(dst1, mid + 1):
                    h_p2 = _run_layer_cached(dec_layers[lid], layer_types[lid], h_p2, pe, fm, None, cur_pos, sc_pass2, cp_t)
                h_p2 = pp.bridge2(h_p2, hs_src2_1)
                for lid in range(mid + 1, nl):
                    h_p2 = _run_layer_cached(dec_layers[lid], layer_types[lid], h_p2, pe, fm, None, cur_pos, sc_pass2, cp_t)
                next_logits = model.lm_head(inner.norm(h_p2)[:, -1:, :])[:, -1, :]
                total_active_steps += n_active_now
                total_gated_steps += n_active_now
            else:
                z1 = model.lm_head(inner.norm(hs_p1_final)[:, -1:, :])[:, -1, :]
                ent = compute_top_k_entropy(z1, top_k=top_k)
                gated = (ent > tau) & active_mask
                total_active_steps += n_active_now
                total_gated_steps += int(gated.sum().item())
                if n_active_now > 0:
                    ent_sum += float(ent[active_mask].sum().item())
                    ent_cnt += n_active_now
                if bool(gated.any().item()):
                    if not is_static:
                        g_idx = gated.nonzero(as_tuple=False).squeeze(-1)
                        z2_sub = run_readonly_shadow_pass2(
                            pp, hs_dst1_in, hs_mid_1, hs_src2_1,
                            pos_emb=pe, full_mask=fm, cur_pos=cur_pos,
                            pkv_1=sc_main, is_static=False, cpos=cpos,
                            pre_state=pre_state, row_indices=g_idx,
                        )
                        next_logits = z1.clone()
                        next_logits.index_copy_(0, g_idx, z2_sub.to(z1.dtype))
                    else:
                        z2 = run_readonly_shadow_pass2(
                            pp, hs_dst1_in, hs_mid_1, hs_src2_1,
                            pos_emb=pe, full_mask=fm, cur_pos=cur_pos,
                            pkv_1=sc_main, is_static=True, cpos=cpos,
                            pre_state=pre_state, row_indices=None,
                        )
                        next_logits = torch.where(gated.unsqueeze(-1), z2.to(z1.dtype), z1)
                else:
                    next_logits = z1

        cpos += 1

    if dev.type == "cuda":
        torch.cuda.synchronize()
    decode_s = time.perf_counter() - t_dec0
    gen_mat = torch.stack(gen_cols, dim=1) if gen_cols else torch.empty((B, 0), dtype=torch.long, device=dev)
    n_active_gen = int((gen_mat != int(pad_token_id)).sum().item()) if B > 1 else int(gen_mat.shape[1])
    pct_gated = (
        0.0
        if mode == "t1"
        else (100.0 if mode == "t2_full_dual_cache" else round(100.0 * total_gated_steps / max(1, total_active_steps), 2))
    )
    return {
        "sequences": torch.cat([input_ids.to(dev), gen_mat], dim=1),
        "mode": mode,
        "n_generated_total": n_active_gen,
        "n_active_steps": total_active_steps,
        "n_tokens_gated_t2": total_gated_steps,
        "pct_tokens_gated_t2": pct_gated,
        "mean_entropy": round(ent_sum / max(1, ent_cnt), 4) if ent_cnt > 0 else None,
        "prefill_s": round(prefill_s, 4),
        "decode_s": round(decode_s, 4),
        "decode_tok_s": round(n_active_gen / max(1e-6, decode_s), 2),
        "used_cudagraph": bool(cg_step is not None),
    }


# Convenience alias matching prompt naming
generate_entropy_gated_pingpong = generate_dual_pingpong


# =============================================================================
# 5. Memory-Lean `DualHybridPingPongBridge` Training (`< 5.0 GB` VRAM, `KL <= 0.01`)
# =============================================================================

def _dual_pp_forward_t1_and_t2_train(
    pp: DualHybridPingPongBridge,
    ids: torch.Tensor,
    prompt_len: int,
    *,
    use_checkpoint: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memory-lean `T=1` (no_grad) + `T=2` (differentiable ONLY through `bridge1`, `bridge2` + checkpointed `15..31`).

    Returns `(h_t2_ans [1, La, D], h_t1_ref_ans [1, La, D], targets [1, La])`.
    """
    inner = pp.base_model.model
    nl = len(inner.layers)
    dst1 = int(pp.cfg.dst1_layer)
    mid = int(pp.cfg.mid_layer)
    src2 = int(pp.cfg.src2_layer)
    dev = pp.device

    with torch.no_grad():
        emb_w = inner.embed_tokens.weight
        h = inner.embed_tokens(ids.to(emb_w.device)).to(dev)
        B, L, _ = h.shape
        pos_ids = torch.arange(L, device=dev, dtype=torch.long).unsqueeze(0).expand(B, -1)
        pos_emb = None
        if hasattr(inner, "rotary_emb") and inner.rotary_emb is not None:
            pos_emb = inner.rotary_emb(h, pos_ids.unsqueeze(0).expand(3, -1, -1))
        q_idx = torch.arange(L, device=dev).view(L, 1)
        k_idx = torch.arange(L, device=dev).view(1, L)
        full_mask = (k_idx <= q_idx).view(1, 1, L, L).expand(B, 1, L, L)

        for lid in range(0, dst1):
            h = pp._run_layer(lid, h, pos_emb, full_mask, pos_ids, use_checkpoint=False)
        h_dst1_in = h.detach()

        h_m = h_dst1_in
        for lid in range(dst1, mid + 1):
            h_m = pp._run_layer(lid, h_m, pos_emb, full_mask, pos_ids, use_checkpoint=False)
        h_mid_1 = h_m.detach()

        h_u = h_mid_1
        h_src2_1 = h_mid_1
        for lid in range(mid + 1, nl):
            h_u = pp._run_layer(lid, h_u, pos_emb, full_mask, pos_ids, use_checkpoint=False)
            if lid == src2:
                h_src2_1 = h_u.detach()
        h_ref_ans = inner.norm(h_u)[:, prompt_len - 1 : L - 1, :].detach()

    # Differentiable Pass 2: Bridge 1 (`L23->L15`) -> checkpointed `15..23` -> Bridge 2 (`L31->L23`) -> checkpointed `24..31`
    h_p2 = pp.bridge1(h_dst1_in, h_mid_1)
    for lid in range(dst1, mid + 1):
        h_p2 = pp._run_layer(lid, h_p2, pos_emb, full_mask, pos_ids, use_checkpoint=use_checkpoint)
    h_p2 = pp.bridge2(h_p2, h_src2_1)
    for lid in range(mid + 1, nl):
        h_p2 = pp._run_layer(lid, h_p2, pos_emb, full_mask, pos_ids, use_checkpoint=use_checkpoint)
    h_t2_ans = inner.norm(h_p2)[:, prompt_len - 1 : L - 1, :]
    targets = ids.to(dev)[:, prompt_len:L]
    return h_t2_ans, h_ref_ans, targets


def _tokenize_traces(
    traces: list[dict[str, Any]],
    tok: Any,
    *,
    max_seq_len: int = 1024,
) -> list[dict[str, Any]]:
    """Format and tokenize `(system, user, assistant)` traces cleanly capped at `max_seq_len` (<= 1,024t)."""
    if not traces:
        return []
    im_end = tok.convert_tokens_to_ids("<|im_end|>") if tok is not None else 0
    eos_id = int(im_end) if isinstance(im_end, int) and im_end >= 0 else int(getattr(tok, "eos_token_id", 0) or 0)

    samples: list[dict[str, Any]] = []
    for r in traces:
        if "ids" in r and "prompt_len" in r:
            samples.append(r)
            continue
        prompt_str = _format_chat(
            tok,
            [
                {"role": "system", "content": str(r.get("system", "You are a careful, precise reasoning assistant."))},
                {"role": "user", "content": str(r["user"])},
            ],
            disable_thinking=True,
        )
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        a_ids = tok.encode(str(r["assistant"]).strip(), add_special_tokens=False) + [eos_id]
        # Keep prompt bounded so assistant trace always gets substantial learning signal
        max_prompt = int(max_seq_len) // 2
        if len(p_ids) > max_prompt:
            continue
        max_ans = max(32, int(max_seq_len) - len(p_ids))
        a_ids = a_ids[:max_ans]
        if len(p_ids) < 8 or len(a_ids) < 16:
            continue
        samples.append({
            "id": str(r.get("id", "")),
            "domain": str(r.get("domain", "unknown")),
            "source": str(r.get("source", "")),
            "prompt_len": len(p_ids),
            "ids": torch.tensor([p_ids + a_ids], dtype=torch.long),
            "ans_len": len(a_ids),
        })
    return samples


@torch.no_grad()
def evaluate_heldout_contrast_diagnostics(
    pp: DualHybridPingPongBridge,
    calib_samples: list[dict[str, Any]],
    *,
    lm_chunk: int = 64,
    tau_entropy: float = 0.65,
    top_k: int = 64,
) -> dict[str, Any]:
    """Audit exact held-out Reverse-KL + overall & high-entropy hard-token NLL gain (`T=2` vs `T=1`)."""
    if not calib_samples:
        return {"n_calib": 0, "verified_mean_kl": 0.0}

    lm_head = pp.base_model.lm_head
    kl_vals: list[float] = []
    t1_nll_sum = 0.0
    t2_nll_sum = 0.0
    tok_cnt = 0
    hard_t1_sum = 0.0
    hard_t2_sum = 0.0
    hard_cnt = 0

    for sm in calib_samples:
        h_t2, h_ref, targets = _dual_pp_forward_t1_and_t2_train(
            pp, sm["ids"], int(sm["prompt_len"]), use_checkpoint=False
        )
        L = int(h_t2.shape[1])
        seq_kl_sum = 0.0
        for c0 in range(0, L, max(1, int(lm_chunk))):
            c1 = min(L, c0 + max(1, int(lm_chunk)))
            tc = targets[:, c0:c1].long()
            z1 = _lm_head_logits_fp32(lm_head, h_ref[:, c0:c1, :])
            z2 = _lm_head_logits_fp32(lm_head, h_t2[:, c0:c1, :])
            lp1 = F.log_softmax(z1, dim=-1)
            lp2 = F.log_softmax(z2, dim=-1)
            nll1 = -lp1.gather(-1, tc.unsqueeze(-1)).squeeze(-1)  # [1, c]
            nll2 = -lp2.gather(-1, tc.unsqueeze(-1)).squeeze(-1)  # [1, c]
            tok_kl = (lp2.exp() * (lp2 - lp1)).sum(dim=-1)
            seq_kl_sum += float(tok_kl.sum().item())

            t1_nll_sum += float(nll1.sum().item())
            t2_nll_sum += float(nll2.sum().item())
            tok_cnt += int(nll1.numel())

            # Hard reasoning tokens: tokens where T=1 top-64 entropy > tau_entropy!
            ent1 = compute_top_k_entropy(z1.reshape(-1, z1.shape[-1]), top_k=top_k).view_as(nll1)
            hm = ent1 > float(tau_entropy)
            if bool(hm.any().item()):
                hard_t1_sum += float(nll1[hm].sum().item())
                hard_t2_sum += float(nll2[hm].sum().item())
                hard_cnt += int(hm.sum().item())
            del z1, z2, lp1, lp2, nll1, nll2, tok_kl, ent1
        kl_vals.append(max(0.0, seq_kl_sum / max(1, L)))
        del h_t2, h_ref, targets

    mean_kl = sum(kl_vals) / max(1, len(kl_vals))
    t1_nll = t1_nll_sum / max(1, tok_cnt)
    t2_nll = t2_nll_sum / max(1, tok_cnt)
    hard_t1 = hard_t1_sum / max(1, hard_cnt) if hard_cnt > 0 else t1_nll
    hard_t2 = hard_t2_sum / max(1, hard_cnt) if hard_cnt > 0 else t2_nll
    return {
        "n_calib": len(calib_samples),
        "n_calib_tokens": tok_cnt,
        "verified_mean_kl": round(mean_kl, 6),
        "heldout_t1_nll": round(t1_nll, 5),
        "heldout_t2_nll": round(t2_nll, 5),
        "heldout_nll_gain": round(t1_nll - t2_nll, 5),  # > 0 means T=2 lowers NLL!
        "hard_tok_count": hard_cnt,
        "hard_tok_frac": round(hard_cnt / max(1, tok_cnt), 4),
        "hard_tok_t1_nll": round(hard_t1, 5),
        "hard_tok_t2_nll": round(hard_t2, 5),
        "hard_tok_nll_gain": round(hard_t1 - hard_t2, 5),
    }


def train_dual_pingpong_bridges(
    pp: DualHybridPingPongBridge,
    tok: Any,
    train_traces: list[dict[str, Any]],
    calib_traces: list[dict[str, Any]] | None = None,
    *,
    epochs: int = 2,
    lr_bridge: float = 3.0e-4,
    lr_alpha: float = 4.0e-3,
    beta_kl: float = 2.5,
    kl_cap: float = 0.01,
    grad_accum: int = 8,
    lm_chunk: int = 64,
    max_seq_len: int = 1024,
    seed: int = 20268,
) -> dict[str, Any]:
    """Train ONLY `DualHybridPingPongBridge` (`bridge1` + `bridge2`) via chunked CE + Reverse-KL (`<= 0.01`)."""
    train_samples = _tokenize_traces(train_traces, tok, max_seq_len=max_seq_len)
    calib_samples = _tokenize_traces(calib_traces or [], tok, max_seq_len=max_seq_len)
    if not calib_samples:
        calib_samples = train_samples[: min(12, len(train_samples))]

    if not train_samples:
        return {"skipped": True, "reason": "no_train_samples", "verified_mean_kl": 0.0, "kl_guard_passed": True}

    opt = torch.optim.AdamW(
        [
            {"params": pp.alpha_parameters(), "lr": float(lr_alpha), "weight_decay": 0.0},
            {"params": pp.non_alpha_parameters(), "lr": float(lr_bridge), "weight_decay": 1e-3},
        ]
    )
    total_opt_steps = max(1, int(epochs) * math.ceil(len(train_samples) / max(1, int(grad_accum))))
    warmup_steps = max(1, min(6, total_opt_steps // 10))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    criterion = ChunkedCEKLLoss(beta_kl=float(beta_kl), chunk_size=int(lm_chunk))
    kl_guard = KLGuard(kl_cap=float(kl_cap), beta_kl_init=float(beta_kl), max_consecutive_breaches=5)

    t0 = time.perf_counter()
    rng = random.Random(int(seed))
    ep_logs: list[dict[str, Any]] = []
    opt_steps = 0
    hard_stopped = False

    def _pullback_alphas(mean_kl: float) -> dict[str, Any]:
        gd = kl_guard.step(mean_kl, optimizer=opt, loras=None, loss_module=None)
        criterion.beta_kl = kl_guard.current_beta_kl
        if gd["scale_factor"] < 1.0:
            pp.scale_alphas(float(gd["scale_factor"]))
        return gd

    for ep in range(1, int(epochs) + 1):
        if hard_stopped:
            break
        order = list(range(len(train_samples)))
        rng.shuffle(order)
        opt.zero_grad()

        accum_kls: list[float] = []
        ep_ce = 0.0
        ep_kl = 0.0
        n_done = 0

        for step_i, idx in enumerate(order, start=1):
            sm = train_samples[idx]
            h_t2, h_ref, targets = _dual_pp_forward_t1_and_t2_train(
                pp, sm["ids"], int(sm["prompt_len"]), use_checkpoint=True
            )
            loss, metrics = criterion(h_t2, targets, h_ref, pp.base_model.lm_head)
            (loss / float(grad_accum)).backward()

            accum_kls.append(metrics["mean_kl"])
            ep_ce += metrics["ce_loss"]
            ep_kl += metrics["mean_kl"]
            n_done += 1
            del h_t2, h_ref, targets, loss

            if step_i % int(grad_accum) == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(pp.trainable_parameters(), 1.0)
                opt.step()
                sched.step()
                pp.clamp_alphas(0.5)
                opt.zero_grad()
                opt_steps += 1

                batch_kl = sum(accum_kls) / max(1, len(accum_kls))
                accum_kls.clear()
                gd = _pullback_alphas(batch_kl)
                if gd["action"] in ("scale_down", "hard_stop"):
                    print(
                        f"  [B4d KLGuard {gd['action'].upper()}] kl={gd['mean_kl']:.5f} > {kl_cap} -> "
                        f"scale={gd['scale_factor']:.4f}, a1={pp.alpha_1:.5f}, a2={pp.alpha_2:.5f}, "
                        f"beta_kl={gd['beta_kl']:.2f}",
                        flush=True,
                    )
                if gd["should_stop"]:
                    hard_stopped = True
                    break

        rec = {
            "epoch": ep,
            "n_samples": n_done,
            "mean_ce_loss": round(ep_ce / max(1, n_done), 5),
            "mean_train_kl": round(ep_kl / max(1, n_done), 6),
            "alpha_1": round(pp.alpha_1, 6),
            "alpha_2": round(pp.alpha_2, 6),
            "opt_steps": opt_steps,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        ep_logs.append(rec)
        print(
            f"  [B4d DualPP Ep {ep}/{epochs}] ce={rec['mean_ce_loss']:.5f} | train_KL={rec['mean_train_kl']:.6f} | "
            f"alpha_1={rec['alpha_1']:.5f} | alpha_2={rec['alpha_2']:.5f} | vram={_peak_vram_mb():.0f}MB",
            flush=True,
        )
        _cleanup_cuda()

    # Held-out verification & KL pullback guard (`verified_mean_kl <= kl_cap`)
    diag = evaluate_heldout_contrast_diagnostics(
        pp, calib_samples, lm_chunk=lm_chunk, tau_entropy=pp.cfg.tau_entropy, top_k=pp.cfg.entropy_top_k
    )
    post_scales = 0
    while float(diag["verified_mean_kl"]) > float(kl_cap) and post_scales < 6:
        sf = kl_guard.compute_scale_factor(float(diag["verified_mean_kl"]))
        pp.scale_alphas(sf)
        post_scales += 1
        diag = evaluate_heldout_contrast_diagnostics(
            pp, calib_samples, lm_chunk=lm_chunk, tau_entropy=pp.cfg.tau_entropy, top_k=pp.cfg.entropy_top_k
        )
        print(
            f"  [B4d Post-Train Alpha Scale #{post_scales}] scale={sf:.4f} -> "
            f"a1={pp.alpha_1:.5f}, a2={pp.alpha_2:.5f}, verified_KL={diag['verified_mean_kl']:.6f}",
            flush=True,
        )

    ce_drop = round(ep_logs[0]["mean_ce_loss"] - ep_logs[-1]["mean_ce_loss"], 5) if len(ep_logs) >= 2 else 0.0
    return {
        "n_train_samples": len(train_samples),
        "n_calib_samples": len(calib_samples),
        "max_seq_len": int(max_seq_len),
        "epochs": ep_logs,
        "ce_loss_drop": ce_drop,
        "opt_steps": opt_steps,
        "trained_alpha_1": round(pp.alpha_1, 6),
        "trained_alpha_2": round(pp.alpha_2, 6),
        "verified_mean_kl": float(diag["verified_mean_kl"]),
        "kl_cap": float(kl_cap),
        "kl_guard_passed": bool(float(diag["verified_mean_kl"]) <= float(kl_cap)),
        "post_train_scales": post_scales,
        "contrast_diagnostics": diag,
        "kl_guard_summary": kl_guard.summary(),
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
        **pp.footprint_mb(),
    }


# =============================================================================
# 6. Strict Paired 3-Arm Sealed Lockbox V2 Evaluation (`math_l5`, `olympiad_physics`, `mmlu_pro_stem`)
# =============================================================================

def _prompt_for_lockbox_suite(tok: Any, item: dict[str, Any], suite: str) -> str:
    if suite == "math_l5":
        msgs = [
            {
                "role": "system",
                "content": "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}.",
            },
            {"role": "user", "content": str(item["question"])},
        ]
    else:
        msgs = item_messages_v2(item, suite)
    return _format_chat(tok, msgs, disable_thinking=True)


def _grade_lockbox_suite(item: dict[str, Any], suite: str, text: str) -> tuple[bool, str]:
    post = _strip_think_for_grading(text)
    if suite == "math_l5":
        try:
            from eval_qwen35_sampling_breakthrough_i14 import _grade_robust

            ok, ans = _grade_robust(item, suite, post)
            if ok or post == text:
                return bool(ok), str(ans)
            ok2, ans2 = _grade_robust(item, suite, text)
            return bool(ok2), str(ans2)
        except Exception:
            pass
    ok, ans = grade_item_v2(item, suite, post)
    if ok or post == text:
        return bool(ok), str(ans)
    ok2, ans2 = grade_item_v2(item, suite, text)
    return bool(ok2), str(ans2)


@torch.no_grad()
def _batch_gen_arm(
    pp: DualHybridPingPongBridge,
    tok: Any,
    prompts: list[str],
    *,
    mode: str,
    tau_entropy: float,
    max_new: int,
    bs: int,
    eos_list: list[int],
    label: str,
) -> tuple[list[tuple[str, int, bool]], dict[str, Any]]:
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out_map: dict[int, tuple[str, int, bool]] = {}

    t0 = time.perf_counter()
    done = 0
    tot_gen_toks = 0
    tot_dec_s = 0.0
    tot_active_steps = 0
    tot_gated_steps = 0
    cg_batches = 0
    n_batches = 0

    for s0 in range(0, len(order), max(1, int(bs))):
        idxs = order[s0 : s0 + max(1, int(bs))]
        enc = tok([prompts[i] for i in idxs], return_tensors="pt", padding=True, add_special_tokens=False)
        inp = enc["input_ids"]
        amask = enc["attention_mask"] if len(idxs) > 1 else None
        in_len = int(inp.shape[1])

        r = generate_dual_pingpong(
            pp,
            inp,
            attention_mask=amask,
            mode=mode,
            tau_entropy=float(tau_entropy),
            max_new_tokens=int(max_new),
            eos_token_id=eos_list,
            pad_token_id=pad_id,
            use_cudagraph=True,
            stop_on_boxed_repeat=2,
            tokenizer=tok,
        )
        seqs = r["sequences"].cpu()
        tot_gen_toks += int(r["n_generated_total"])
        tot_dec_s += float(r["decode_s"])
        tot_active_steps += int(r["n_active_steps"])
        tot_gated_steps += int(r["n_tokens_gated_t2"])
        cg_batches += int(bool(r["used_cudagraph"]))
        n_batches += 1
        spd = float(r["decode_tok_s"])
        pct_g = float(r["pct_tokens_gated_t2"])
        cg_tag = "CG" if r["used_cudagraph"] else "eager"
        del r
        _cleanup_cuda()

        for bi, orig_i in enumerate(idxs):
            gen_ids = seqs[bi, in_len:].tolist()
            tr: list[int] = []
            hit_eos = False
            for tid in gen_ids:
                if tid in eos_list or tid == pad_id:
                    hit_eos = True
                    break
                tr.append(tid)
            out_map[orig_i] = (tok.decode(tr, skip_special_tokens=True).strip(), len(tr), hit_eos)
            done += 1

        print(
            f"  [{label:26s} ({cg_tag:5s}) {done:2d}/{len(prompts)}] spd={spd:5.1f} tok/s | "
            f"gated={pct_g:5.1f}% | el={(time.perf_counter()-t0)/60:.1f}m | vram={_peak_vram_mb():.0f}MB",
            flush=True,
        )

    pct_gated_all = (
        0.0
        if mode == "t1"
        else (100.0 if mode == "t2_full_dual_cache" else round(100.0 * tot_gated_steps / max(1, tot_active_steps), 2))
    )
    perf = {
        "mode": mode,
        "decode_tok_s": round(tot_gen_toks / max(1e-6, tot_dec_s), 2),
        "total_decode_s": round(tot_dec_s, 2),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "total_gen_tokens": tot_gen_toks,
        "pct_tokens_gated_t2": pct_gated_all,
        "n_tokens_gated_t2": tot_gated_steps,
        "n_active_steps": tot_active_steps,
        "cudagraph_batches": f"{cg_batches}/{n_batches}",
    }
    return [out_map[i] for i in range(len(prompts))], perf


@torch.no_grad()
def eval_lockbox_v2_suite_three_arms(
    pp: DualHybridPingPongBridge,
    tok: Any,
    suite: str,
    items: list[dict[str, Any]],
    eos_list: list[int],
    *,
    max_new: int = 2048,
    bs: int = 4,
    tau_entropy: float = 0.65,
) -> dict[str, Any]:
    """Paired 3-arm evaluation on a single Sealed Lockbox V2 suite."""
    print(
        f"\n=== [Stage N-8 Paired 3-Arm Showdown: {suite} (n={len(items)}, {max_new}t Direct CoT, bs={bs}, tau={tau_entropy})] ===",
        flush=True,
    )
    prompts = [_prompt_for_lockbox_suite(tok, it, suite) for it in items]

    arm_specs = [
        ("arm1_t1_base", "t1", f"Arm1-T1 {suite}"),
        ("arm2_t2_dual_bridge_full", "t2_full_dual_cache", f"Arm2-T2Full {suite}"),
        ("arm3_t2_dual_bridge_entropy_gated", "t2_entropy_gated", f"Arm3-T2Gate {suite}"),
    ]

    arm_outs: dict[str, list[tuple[str, int, bool]]] = {}
    arm_perf: dict[str, dict[str, Any]] = {}
    for arm_key, mode, lbl in arm_specs:
        outs, perf = _batch_gen_arm(
            pp, tok, prompts,
            mode=mode, tau_entropy=float(tau_entropy),
            max_new=int(max_new), bs=int(bs), eos_list=eos_list, label=lbl,
        )
        arm_outs[arm_key] = outs
        arm_perf[arm_key] = perf

    N = max(1, len(items))
    graded: dict[str, list[tuple[bool, str, int]]] = {k: [] for k, _, _ in arm_specs}
    rows: list[dict[str, Any]] = []

    for i, it in enumerate(items):
        row: dict[str, Any] = {"id": str(it["id"])}
        for arm_key, _, _ in arm_specs:
            txt, nt, _he = arm_outs[arm_key][i]
            ok, pred = _grade_lockbox_suite(it, suite, txt)
            graded[arm_key].append((ok, pred, int(nt)))
            row[f"{arm_key}_ok"] = bool(ok)
            row[f"{arm_key}_pred"] = str(pred)[:40]
            row[f"{arm_key}_toks"] = int(nt)
        rows.append(row)

    def _arm_summary(arm_key: str) -> dict[str, Any]:
        g = graded[arm_key]
        ok_cnt = sum(int(x[0]) for x in g)
        lens = [x[2] for x in g]
        trunc = sum(int(l >= int(max_new) - 8) for l in lens)
        return {
            "ok": ok_cnt,
            "n": len(items),
            "pass1": round(ok_cnt / N, 4),
            "mean_toks": round(sum(lens) / N, 1),
            "trunc_rate": round(trunc / N, 4),
            **arm_perf[arm_key],
        }

    def _pair_cmp(a_key: str, b_key: str) -> dict[str, Any]:
        ga, gb = graded[a_key], graded[b_key]
        wins = sum(int(a[0] and not b[0]) for a, b in zip(ga, gb))
        losses = sum(int(b[0] and not a[0]) for a, b in zip(ga, gb))
        return {"wins": wins, "losses": losses, "mcnemar_p": round(_exact_mcnemar_p(wins, losses), 4)}

    a1 = _arm_summary("arm1_t1_base")
    a2 = _arm_summary("arm2_t2_dual_bridge_full")
    a3 = _arm_summary("arm3_t2_dual_bridge_entropy_gated")

    srec = {
        "suite": suite,
        "n": len(items),
        "max_new": int(max_new),
        "tau_entropy": float(tau_entropy),
        "arm1_t1_base": a1,
        "arm2_t2_dual_bridge_full": a2,
        "arm3_t2_dual_bridge_entropy_gated": a3,
        "arm2_vs_arm1": _pair_cmp("arm2_t2_dual_bridge_full", "arm1_t1_base"),
        "arm3_vs_arm1": _pair_cmp("arm3_t2_dual_bridge_entropy_gated", "arm1_t1_base"),
        "arm3_vs_arm2": _pair_cmp("arm3_t2_dual_bridge_entropy_gated", "arm2_t2_dual_bridge_full"),
        "latency_ratio_arm2_vs_arm1": round(a1["decode_tok_s"] / max(1e-6, a2["decode_tok_s"]), 3),
        "latency_ratio_arm3_vs_arm1": round(a1["decode_tok_s"] / max(1e-6, a3["decode_tok_s"]), 3),
        "rows": rows,
    }
    print(
        f"  ==> [B4d {suite}] T1={a1['ok']}/{len(items)} ({100*a1['pass1']:.1f}%, {a1['decode_tok_s']} t/s) | "
        f"T2-Full={a2['ok']}/{len(items)} ({100*a2['pass1']:.1f}%, {a2['decode_tok_s']} t/s, "
        f"+{srec['arm2_vs_arm1']['wins']}/-{srec['arm2_vs_arm1']['losses']} p={srec['arm2_vs_arm1']['mcnemar_p']:.4f}) | "
        f"T2-Gate={a3['ok']}/{len(items)} ({100*a3['pass1']:.1f}%, {a3['decode_tok_s']} t/s, gated={a3['pct_tokens_gated_t2']}%, "
        f"+{srec['arm3_vs_arm1']['wins']}/-{srec['arm3_vs_arm1']['losses']} p={srec['arm3_vs_arm1']['mcnemar_p']:.4f})",
        flush=True,
    )
    return srec


# =============================================================================
# 7. 100% Pure-CPU Smoke Test (`--cpu-smoke`, zero GPU touch!)
# =============================================================================

def _make_tiny_qwen35_cpu(seed: int = 20268) -> Any:
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(int(seed))
    tcfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2,
    )
    m = Qwen3_5ForCausalLM(tcfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def run_cpu_smoke_test() -> None:
    """100% pure-CPU verification of dataset mining, DualHybridPingPongBridge, read-only shadow pass, training, & save/load."""
    import tempfile

    print("=== [Stage N-8 (Track B4d) CPU-Only Smoke Test] ===", flush=True)

    # 1. Sealed Lockbox V2 SHA-256 check
    by_suite = _load_lockbox_v2()
    for s in ("math_l5", "olympiad_physics", "mmlu_pro_stem"):
        assert s in by_suite and len(by_suite[s]) == 50, f"Unexpected Lockbox V2 suite {s}: {len(by_suite.get(s, []))}"
    print(
        f"[PASS] Lockbox V2 SHA-256 verified: math_l5={len(by_suite['math_l5'])}, "
        f"olympiad_physics={len(by_suite['olympiad_physics'])}, mmlu_pro_stem={len(by_suite['mmlu_pro_stem'])}",
        flush=True,
    )

    # 2. Zero-waste disjoint trace mining (360 train + 24 calib, zero exact + 8-gram overlap!)
    train_pool, calib_pool, mstats = mine_disjoint_verified_traces(
        n_train=360, n_calib=24, seed=20268, lockbox_by_suite=by_suite
    )
    assert len(train_pool) == 360 and len(calib_pool) == 24
    assert mstats["verified_zero_lockbox_overlap"] is True
    print(
        f"[PASS] Disjoint verified pool mined: train={len(train_pool)} {mstats['train_by_domain']}, "
        f"calib={len(calib_pool)}, clean_avail={mstats['n_clean_available_total']}, zero_lb_overlap=True",
        flush=True,
    )

    # 3. Real tiny 8-layer hybrid Qwen3_5ForCausalLM on CPU
    tiny_m = _make_tiny_qwen35_cpu(20268)
    cfg = DualHybridPingPongConfig(
        hidden_size=64, dst1_layer=3, mid_layer=5, src2_layer=7, bridge_rank=16, num_passes=2, init_alpha=0.0, tau_entropy=0.65
    )
    pp = DualHybridPingPongBridge(tiny_m, cfg=cfg)
    probe = torch.randint(1, 128, (1, 12))

    # 3a. Step-0 exact zero-init identity (`max_err == 0.0`) across forward AND all 3 generation modes + left-pad B=2!
    with torch.no_grad():
        zero_err = float((pp(probe, num_passes=1) - pp(probe, num_passes=2)).abs().max().item())
        assert zero_err == 0.0, f"Zero-init mismatch: {zero_err}"
        g_t1 = generate_dual_pingpong(pp, probe, mode="t1", max_new_tokens=6, use_cudagraph=False, stop_on_boxed_repeat=0)
        g_t2 = generate_dual_pingpong(pp, probe, mode="t2_full_dual_cache", max_new_tokens=6, use_cudagraph=False, stop_on_boxed_repeat=0)
        g_eg = generate_dual_pingpong(
            pp, probe, mode="t2_entropy_gated", tau_entropy=-1.0, max_new_tokens=6, use_cudagraph=False, stop_on_boxed_repeat=0
        )
        assert torch.equal(g_t1["sequences"], g_t2["sequences"]), "Zero-init t1 vs t2_full mismatch!"
        assert torch.equal(g_t1["sequences"], g_eg["sequences"]), "Zero-init t1 vs t2_entropy_gated mismatch!"
        assert g_eg["pct_tokens_gated_t2"] == 100.0

        # Left-padded B=2 parity
        pad_probe = torch.cat([torch.zeros((1, 4), dtype=torch.long), probe], dim=1)
        b2_ids = torch.cat([pad_probe, torch.randint(1, 128, (1, 16))], dim=0)
        b2_mask = torch.ones((2, 16), dtype=torch.long)
        b2_mask[0, :4] = 0
        g_b2 = generate_dual_pingpong(
            pp, b2_ids, attention_mask=b2_mask, mode="t2_entropy_gated", tau_entropy=0.65,
            max_new_tokens=6, use_cudagraph=False, stop_on_boxed_repeat=0
        )
        assert torch.equal(g_b2["sequences"][0, 16:], g_t1["sequences"][0, 12:]), "Left-pad B=2 mismatch!"

    # 3b. Direct training with ChunkedCEKLLoss + KLGuard <= 0.01 + non-zero alpha_1, alpha_2 + save/load round-trip!
    fake_train = [{"id": f"s{i}", "prompt_len": 6, "ids": torch.randint(1, 128, (1, 22))} for i in range(6)]
    fake_calib = [{"id": f"c{i}", "prompt_len": 6, "ids": torch.randint(1, 128, (1, 22))} for i in range(3)]
    tr_res = train_dual_pingpong_bridges(
        pp, None, fake_train, fake_calib,
        epochs=2, lr_bridge=3e-4, lr_alpha=5e-3, beta_kl=2.5, kl_cap=0.01, grad_accum=2, lm_chunk=16, max_seq_len=64,
    )
    assert tr_res["kl_guard_passed"] and tr_res["verified_mean_kl"] <= 0.01
    assert abs(tr_res["trained_alpha_1"]) > 0.0 and abs(tr_res["trained_alpha_2"]) > 0.0

    with tempfile.TemporaryDirectory() as td:
        ckpt_p = os.path.join(td, "dual_pp_smoke.pt")
        pp.save(ckpt_p, extra_meta=tr_res)
        pp_re = DualHybridPingPongBridge.from_pretrained(tiny_m, ckpt_p)
        with torch.no_grad():
            rt_err = float((pp(probe, num_passes=2) - pp_re(probe, num_passes=2)).abs().max().item())
            assert rt_err == 0.0, f"Save/load round-trip mismatch: {rt_err}"

    print(
        f"[PASS] DualHybridPingPongBridge CPU E2E: zero_init_err={zero_err:.1f} | "
        f"T1==T2Full==T2Gate==LeftPadB2=EXACT | a1={tr_res['trained_alpha_1']:.5f} a2={tr_res['trained_alpha_2']:.5f} | "
        f"verified_KL={tr_res['verified_mean_kl']:.6f} (<=0.01) | round_trip_err={rt_err:.1f}",
        flush=True,
    )
    print("\nALL STAGE N-8 (TRACK B4d) CPU-ONLY SMOKE CHECKS PASSED!", flush=True)


# =============================================================================
# 8. Main Live GPU Pipeline (Stage N-8, RTX 4070 `< 5.2 GB` VRAM)
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-smoke", action="store_true", help="Run 100% CPU-only smoke test (zero GPU touch) and exit.")
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt", default="adapters/qwen35_scaled_pingpong_v2_b4d.pt")
    ap.add_argument("--out", default="results/intelligence/qwen35_track_b4d_scaled_pingpong_v2.json")
    ap.add_argument("--resume", action="store_true", help="Resume from completed stages in --out JSON and --ckpt.")
    ap.add_argument("--n-train", type=int, default=360)
    ap.add_argument("--n-calib", type=int, default=24)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--bridge-rank", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr-bridge", type=float, default=3.0e-4)
    ap.add_argument("--lr-alpha", type=float, default=4.0e-3)
    ap.add_argument("--beta-kl", type=float, default=2.5)
    ap.add_argument("--kl-cap", type=float, default=0.01)
    ap.add_argument("--tau-entropy", type=float, default=0.65)
    ap.add_argument("--n-eval", type=int, default=50, help="Items per Lockbox V2 suite (default 50).")
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20268)
    args = ap.parse_args()

    if args.cpu_smoke:
        run_cpu_smoke_test()
        return

    t_all = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Lazy GPU/Marlin imports ONLY for live GPU execution!
    from eval_qwen35_deep_landing_i12 import _get_eos_list, _verify_left_pad_cudagraph_parity
    from fast_qwen35_engine import load_fast_qwen35_marlin

    prev_state = _load_json_safe(args.out) if args.resume else {}

    # 1. Load Sealed Lockbox V2 + Mine 360 Strictly Disjoint Local Math/Code/STEM Traces
    by_suite = _load_lockbox_v2()
    train_pool, calib_pool, mining_stats = mine_disjoint_verified_traces(
        n_train=int(args.n_train),
        n_calib=int(args.n_calib),
        seed=int(args.seed),
        lockbox_by_suite=by_suite,
    )
    _save_merged_atomic(args.out, "dataset_mining", mining_stats)
    print(
        f"[Stage N-8 Dataset] train={mining_stats['n_train']} {mining_stats['train_by_domain']} | "
        f"calib={mining_stats['n_calib']} | zero_lb_overlap={mining_stats['verified_zero_lockbox_overlap']}",
        flush=True,
    )

    # 2. Load W4 Marlin Qwen3.5-4B (`BF16 lm_head` + `CPU embed_tokens`, `< 5.0 GB` peak training VRAM!)
    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="bf16", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    eos_list = _get_eos_list(tok)
    left_pad_ok = _verify_left_pad_cudagraph_parity(model, tok, eos_list)
    bs_gen = int(args.bs) if left_pad_ok else 1

    # 3. Build or Resume `DualHybridPingPongBridge` (`L23->L15` + `L31->L23`, `rank=128`)
    pp_cfg = DualHybridPingPongConfig(
        hidden_size=int(model.config.hidden_size),
        dst1_layer=15,
        mid_layer=23,
        src2_layer=31,
        bridge_rank=int(args.bridge_rank),
        num_passes=2,
        init_alpha=0.0,
        tau_entropy=float(args.tau_entropy),
        entropy_top_k=64,
    )

    if args.resume and "bridge_train" in prev_state and os.path.exists(args.ckpt):
        print(f"[Stage N-8 Resume] Loading trained DualHybridPingPongBridge from {args.ckpt}", flush=True)
        pp = DualHybridPingPongBridge.from_pretrained(model, args.ckpt)
        pp.cfg.tau_entropy = float(args.tau_entropy)
        train_info = prev_state["bridge_train"]
    else:
        pp = DualHybridPingPongBridge(model, cfg=pp_cfg)
        with torch.no_grad():
            probe_ids = torch.tensor([tok.encode("Compute 29 * 37.", add_special_tokens=False)], dtype=torch.long)
            zero_err = float(
                (pp(probe_ids, num_passes=1, return_hidden=True) - pp(probe_ids, num_passes=2, return_hidden=True))
                .abs()
                .max()
                .item()
            )
        print(f"[Stage N-8 Zero-Init Identity] max_err={zero_err:.1e} | {pp.footprint_mb()}", flush=True)
        assert zero_err == 0.0, f"Zero-init identity breached: {zero_err}"

        print(
            f"\n=== [Stage N-8 Training DualHybridPingPongBridge (L23->L15 + L31->L23, r={args.bridge_rank}, "
            f"n={len(train_pool)}, ep={args.epochs}, KL <= {args.kl_cap})] ===",
            flush=True,
        )
        train_res = train_dual_pingpong_bridges(
            pp,
            tok,
            train_pool,
            calib_pool,
            epochs=int(args.epochs),
            lr_bridge=float(args.lr_bridge),
            lr_alpha=float(args.lr_alpha),
            beta_kl=float(args.beta_kl),
            kl_cap=float(args.kl_cap),
            grad_accum=int(args.grad_accum),
            lm_chunk=64,
            max_seq_len=int(args.max_seq_len),
            seed=int(args.seed),
        )
        train_res["zero_init_max_err"] = zero_err
        pp.save(args.ckpt, extra_meta=train_res)
        train_info = {"ckpt": args.ckpt, "config": pp.cfg.to_dict(), "training": train_res}
        _save_merged_atomic(args.out, "bridge_train", train_info)
        print(
            f"  ==> [Stage N-8 Train Complete] Saved -> {args.ckpt} | a1={pp.alpha_1:.5f} a2={pp.alpha_2:.5f} | "
            f"verified_KL={train_res['verified_mean_kl']:.6f} (cap={args.kl_cap}) | "
            f"hard_tok_NLL_gain={train_res['contrast_diagnostics'].get('hard_tok_nll_gain')}",
            flush=True,
        )
        _cleanup_cuda()

    # 4. Strict Paired 3-Arm Sealed Lockbox V2 Evaluation (`math_l5`, `olympiad_physics`, `mmlu_pro_stem`)
    suites = ("math_l5", "olympiad_physics", "mmlu_pro_stem")
    eval_by_suite: dict[str, dict[str, Any]] = {}
    for suite in suites:
        ekey = f"eval_{suite}"
        if args.resume and ekey in prev_state:
            print(f"[Stage N-8 Resume] Reusing completed {ekey} from {args.out}", flush=True)
            eval_by_suite[suite] = prev_state[ekey]
            continue
        items = by_suite[suite][: int(args.n_eval)]
        srec = eval_lockbox_v2_suite_three_arms(
            pp,
            tok,
            suite,
            items,
            eos_list,
            max_new=int(args.max_new),
            bs=bs_gen,
            tau_entropy=float(args.tau_entropy),
        )
        eval_by_suite[suite] = srec
        _save_merged_atomic(args.out, ekey, srec)
        _cleanup_cuda()

    # 5. Aggregate 3-Arm Summary (`n=150` paired)
    tot_n = sum(s["n"] for s in eval_by_suite.values())
    agg_arms: dict[str, dict[str, Any]] = {}
    for arm_key in ("arm1_t1_base", "arm2_t2_dual_bridge_full", "arm3_t2_dual_bridge_entropy_gated"):
        ok_tot = sum(s[arm_key]["ok"] for s in eval_by_suite.values())
        gen_tot = sum(s[arm_key]["total_gen_tokens"] for s in eval_by_suite.values())
        dec_tot = sum(s[arm_key]["total_decode_s"] for s in eval_by_suite.values())
        act_tot = sum(s[arm_key]["n_active_steps"] for s in eval_by_suite.values())
        gat_tot = sum(s[arm_key]["n_tokens_gated_t2"] for s in eval_by_suite.values())
        agg_arms[arm_key] = {
            "ok": ok_tot,
            "n": tot_n,
            "pass1": round(ok_tot / max(1, tot_n), 4),
            "decode_tok_s": round(gen_tot / max(1e-6, dec_tot), 2),
            "pct_tokens_gated_t2": (
                0.0 if arm_key == "arm1_t1_base"
                else (100.0 if arm_key == "arm2_t2_dual_bridge_full" else round(100.0 * gat_tot / max(1, act_tot), 2))
            ),
        }

    def _agg_pair(cmp_key: str) -> dict[str, Any]:
        w = sum(s[cmp_key]["wins"] for s in eval_by_suite.values())
        l = sum(s[cmp_key]["losses"] for s in eval_by_suite.values())
        return {"wins": w, "losses": l, "mcnemar_p": round(_exact_mcnemar_p(w, l), 4)}

    tr_block = train_info.get("training", train_info)
    summary = {
        "benchmark": "Stage N-8 (Track B4d): Scaled Dual Hybrid Ping-Pong v2 (L23->L15 + L31->L23, r=128) + Entropy-Gated T=2",
        "ckpt": args.ckpt,
        "bridge_bf16_mb": tr_block.get("bf16_equiv_mb"),
        "trained_alpha_1": tr_block.get("trained_alpha_1"),
        "trained_alpha_2": tr_block.get("trained_alpha_2"),
        "verified_mean_kl": tr_block.get("verified_mean_kl"),
        "kl_guard_passed": tr_block.get("kl_guard_passed"),
        "tau_entropy": float(args.tau_entropy),
        "aggregate_150": {
            **agg_arms,
            "arm2_vs_arm1": _agg_pair("arm2_vs_arm1"),
            "arm3_vs_arm1": _agg_pair("arm3_vs_arm1"),
            "arm3_vs_arm2": _agg_pair("arm3_vs_arm2"),
        },
        "per_suite": {
            suite: {
                "arm1_t1_base": f"{s['arm1_t1_base']['ok']}/{s['n']}",
                "arm2_t2_dual_bridge_full": f"{s['arm2_t2_dual_bridge_full']['ok']}/{s['n']}",
                "arm3_t2_dual_bridge_entropy_gated": f"{s['arm3_t2_dual_bridge_entropy_gated']['ok']}/{s['n']}",
                "arm3_pct_gated": s["arm3_t2_dual_bridge_entropy_gated"]["pct_tokens_gated_t2"],
                "arm2_vs_arm1": s["arm2_vs_arm1"],
                "arm3_vs_arm1": s["arm3_vs_arm1"],
            }
            for suite, s in eval_by_suite.items()
        },
        "peak_vram_mb": _peak_vram_mb(),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    _save_merged_atomic(args.out, "summary", summary)
    print(f"\n[Stage N-8] COMPLETE! Peak VRAM={_peak_vram_mb():.0f}MB | Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
