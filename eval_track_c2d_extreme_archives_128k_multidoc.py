"""Stage D-3 (`Track C-2d`): Extreme Sub-`1.5 MB` Query-Ready Neural Archives —
`128k` Scaling (`~4.1 GB -> ~1.5 MB`) & Multi-Document `< 50 ms` Hot-Merge Benchmark
(`eval_track_c2d_extreme_archives_128k_multidoc.py`).

Saves incrementally via atomic merged JSON to `results/intelligence/qwen35_track_c2d_extreme_archives.json`
(`--only exp1,exp2,exp3`, default all):

  - **Exp 1 — Extreme Sub-`1.5 MB` Pareto Frontier (`16k–32k` QA `n=6` + `32k` NIAH `n=3`, `9` tasks,
    apples-to-apples with Track C-2's `7.47 MB`, `8/9`):**
      1. `sub1mb_128t_k3v2_asvd2_lzma`   (`64+64=128t`, Sink INT4, Sal K INT3, Sal V INT2, ASVD avg r=2, lzma)
      2. `sub1p5mb_160t_k4v3_asvd4_lzma` (`64+96=160t`, Sink INT4, Sal K INT4, Sal V INT3, ASVD avg r=4, lzma)
      3. `ultra2p2mb_192t_k4v4_asvd6_lzma` (`64+128=192t`, Sink INT8, Sal K INT4, Sal V INT4, ASVD avg r=6, lzma)

  - **Exp 2 — `128k` (`131,072`-token, `~4.1 GB` Full-KV!) Extreme Archive Scaling (`4` tasks):**
      `code_trace_128k`, `policy_2hop_synth_128k`, `niah_128k_d20`, `niah_128k_d60`
      Demonstrates `~4,145 MB` Full-KV -> `~1.1–2.4 MB` Query-Ready Archive (`~1,700x–3,700x` smaller
      than Full-KV!) and `~120–200x` TTFT speedup vs streaming prefill!

  - **Exp 3 — Multi-Document Composable Hot-Merge Benchmark (`4 × 16k = 64k` Combined Corpus!):**
      4 completely separate `16k` documents (Doc A: Module/API Codebase; Doc B: Operations Table;
      Doc C: Security Policy; Doc D: Audit Log), each compressed independently to `.q35x` on disk,
      then hot-merged from disk with ZERO re-prefill and evaluated on 6 queries (4 single-doc +
      2 true cross-document 2-hop synthesis queries: A+B and B+C) comparing `Hot-Merge (mean_state)`,
      `Hot-Merge (normalized_sum)`, `Single-Doc Only`, and `No-Archive Frozen`!
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from typing import Any

import torch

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

from qwen35_extreme_neural_archives import (  # noqa: E402
    EXTREME_PROFILES,
    PROFILE_SUB1MB,
    PROFILE_SUB1P5MB,
    PROFILE_ULTRA2P2MB,
    ExtremeArchiveProfile,
    ExtremeNeuralArchive,
    load_extreme_archive,
    merge_neural_archives,
    save_extreme_archive,
)
from qwen35_o1_neural_compressor import (  # noqa: E402
    _infer_model_device,
    _model_forward_step,
    ingest_document_to_o1_cache,
    query_from_archive,
)
try:
    from train_eval_kv_compressor_a1 import _EVAL_FILLERS  # noqa: E402
except ImportError:
    _EVAL_FILLERS = [
        "Distributed storage clusters replicate write-ahead logs across geographically separated availability zones to tolerate correlated rack power failures.",
        "Observational radio astronomy arrays combine interferometric baselines using atomic clock synchronization to resolve compact extragalactic sources.",
        "Geotechnical engineers assess slope stability by modeling pore-water pressure gradients, shear strength envelopes, and seismic acceleration profiles.",
        "Historical metallurgy studies examine slag composition and furnace airflow geometry to reconstruct ancient bronze and iron smelting workflows.",
    ]


# ---------------------------------------------------------------------------
# Atomic Merged JSON Checkpointing
# ---------------------------------------------------------------------------


def _save_merged_atomic(path: str, key: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    obj: dict[str, Any] = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except Exception:
            obj = {}
    obj[key] = payload
    obj["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# Task Builders (CPU-Safe & Purely Deterministic!)
# ---------------------------------------------------------------------------


def _mean_filler_tokens(tok: Any) -> float:
    lens = [len(tok.encode(s, add_special_tokens=False)) for s in _EVAL_FILLERS[: min(32, len(_EVAL_FILLERS))]]
    return max(8.0, float(sum(lens)) / max(1, len(lens)))


def _check_extreme_answer(task: dict[str, Any], pred_text: str) -> bool:
    gold = str(task["gold"])
    if task.get("kind") in ("niah_32k", "niah_128k", "exact_code"):
        return gold in pred_text
    if f"\\boxed{{{gold}}}" in pred_text:
        return True
    return bool(re.search(rf"\b{re.escape(gold)}\b", pred_text[-180:]))


def build_128k_scaling_tasks(tok: Any, target_len: int = 131072) -> list[dict[str, Any]]:
    """Build the 4 `128k` (`131,072`-token, `~4.1 GB` Full-KV!) Extreme Archive Scaling tasks:
      - `code_trace_128k`
      - `policy_2hop_synth_128k`
      - `niah_128k_d20`
      - `niah_128k_d60`
    """
    avg_ft = _mean_filler_tokens(tok)
    n_s = max(120, int((int(target_len) - 360) / avg_ft))
    tasks: list[dict[str, Any]] = []

    # 1. code_trace_128k
    code_block = (
        "MODULE pricing_engine.py:\n```python\n"
        "def compute_fee(units: int, tier: int) -> int:\n"
        "    base = units * 17 + tier * 29\n"
        "    if units > 10:\n"
        "        base -= 14\n"
        "    return base * 2 + 5\n```\n"
    )
    p1 = int(0.25 * n_s)
    sents = [code_block if si == p1 else _EVAL_FILLERS[si % len(_EVAL_FILLERS)] for si in range(n_s)]
    doc_body = " ".join(sents)
    sys_qa = (
        "Read the technical dossier carefully, perform the exact calculation step by step concisely, "
        "and put your final integer answer in \\boxed{...}."
    )
    q_code = (
        "Using the `compute_fee` function defined in `pricing_engine.py` inside the document, "
        "compute the exact integer returned by `compute_fee(12, 3)`. Put your final integer in \\boxed{...}."
    )
    tasks.append({
        "kind": "multihop_qa_128k",
        "name": "code_trace_128k",
        "task_family": "code_trace",
        "target_len": int(target_len),
        "gold": "559",
        "max_new_tokens": 384,
        "raw_doc_text": doc_body,
        "doc_prefix_ids": tok.encode(f"<|im_start|>system\n{sys_qa}<|im_end|>\n<|im_start|>user\n{doc_body}", add_special_tokens=False),
        "query_suffix_ids": tok.encode(f"\n\nQuestion: {q_code}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False),
    })

    # 2. policy_2hop_synth_128k
    pol_a = "SAFETY DIRECTIVE 7A: When reactor coolant pressure exceeds 145 bar, set Valve V-4 to 35 percent open and engage Pump Alpha."
    pol_b = "AMENDMENT 7B: If coolant temperature simultaneously exceeds 310 C during Directive 7A, add 18 percent to the Valve V-4 opening specified in Directive 7A."
    pa, pb = int(0.18 * n_s), int(0.55 * n_s)
    sents = [
        pol_a if si == pa else (pol_b if si == pb else _EVAL_FILLERS[(si + 3) % len(_EVAL_FILLERS)])
        for si in range(n_s)
    ]
    doc_body = " ".join(sents)
    q_pol = (
        "A reactor sensor reports coolant pressure = 160 bar and coolant temperature = 325 C. "
        "According to Safety Directive 7A and Amendment 7B in the document, what exact percentage open "
        "should Valve V-4 be set to? Put your final integer in \\boxed{...}."
    )
    tasks.append({
        "kind": "multihop_qa_128k",
        "name": "policy_2hop_synth_128k",
        "task_family": "policy_2hop_synth",
        "target_len": int(target_len),
        "gold": "53",
        "max_new_tokens": 384,
        "raw_doc_text": doc_body,
        "doc_prefix_ids": tok.encode(f"<|im_start|>system\n{sys_qa}<|im_end|>\n<|im_start|>user\n{doc_body}", add_special_tokens=False),
        "query_suffix_ids": tok.encode(f"\n\nQuestion: {q_pol}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False),
    })

    # 3 & 4. niah_128k_d20 & niah_128k_d60
    rng = random.Random(2026128)
    sys_niah = "Read the document and reply with ONLY the exact secret override passcode."
    for di, d_val in enumerate((0.20, 0.60)):
        code = f"X128-{8410 + di * 67}-{rng.choice(['KP', 'VN', 'TZ', 'QR'])}"
        needle = f"CRITICAL VAULT RECORD: The secret override passcode is {code}."
        np_idx = max(2, int(d_val * n_s))
        sents = [needle if si == np_idx else _EVAL_FILLERS[(si + di + 5) % len(_EVAL_FILLERS)] for si in range(n_s)]
        doc_body = " ".join(sents)
        tasks.append({
            "kind": "niah_128k",
            "name": f"niah_128k_d{int(d_val * 100)}",
            "task_family": "niah",
            "target_len": int(target_len),
            "depth": d_val,
            "gold": code,
            "max_new_tokens": 24,
            "raw_doc_text": doc_body,
            "doc_prefix_ids": tok.encode(f"<|im_start|>system\n{sys_niah}<|im_end|>\n<|im_start|>user\n{doc_body}", add_special_tokens=False),
            "query_suffix_ids": tok.encode("\n\nWhat is the exact secret override passcode?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False),
        })

    return tasks


MULTIDOC_SHARED_SYSTEM = (
    "You have access to multiple technical documents (Module/API Codebase, Operations Table, "
    "Security Policy, and Audit Log). Answer single-document or cross-document synthesis questions "
    "accurately and concisely. For integer questions put your final integer in \\boxed{...}; "
    "for secret code questions reply with the exact code."
)


def build_multidoc_hotmerge_suite(tok: Any, doc_tokens_each: int = 16384) -> dict[str, Any]:
    """Build 4 completely independent `16k` documents (`64k` combined corpus) + 6 queries:
      - Doc A (Module/API Codebase): `BASE_SCALE = 17`, `helper(x) -> x * BASE_SCALE + 11`
      - Doc B (Operations Table):    `region=NORTH -> tier=GOLD -> multiplier=23`
      - Doc C (Security Policy):     `override_cap = 500`, `tax_rate = 12%`
      - Doc D (Audit Log):           secret vault code `MERGE-7491-QX`, incident offset `delta = 9`
      - 6 Queries: 4 single-doc (A, B, C, D) + 2 true cross-doc 2-hop synthesis (A+B, B+C)!
    """
    avg_ft = _mean_filler_tokens(tok)
    n_s = max(40, int((int(doc_tokens_each) - 240) / avg_ft))

    doc_specs = [
        (
            "doc_a_codebase",
            0.28,
            0,
            (
                "\n=== DOCUMENT A: MODULE / API CODEBASE (core_math.py) ===\n"
                "```python\n"
                "BASE_SCALE = 17\n"
                "def helper(x: int) -> int:\n"
                "    \"\"\"Core API transform defined in core_math.py.\"\"\"\n"
                "    return x * BASE_SCALE + 11\n"
                "```\n"
            ),
        ),
        (
            "doc_b_ops_table",
            0.34,
            7,
            (
                "\n=== DOCUMENT B: OPERATIONS ROUTING TABLE ===\n"
                "REGION_OPS_TABLE:\n"
                "  - region=NORTH -> tier=GOLD -> multiplier=23\n"
                "  - region=SOUTH -> tier=SILVER -> multiplier=14\n"
                "  - region=EAST  -> tier=BRONZE -> multiplier=9\n"
            ),
        ),
        (
            "doc_c_security_policy",
            0.38,
            13,
            (
                "\n=== DOCUMENT C: SECURITY & BILLING POLICY ===\n"
                "POLICY_CONSTANTS:\n"
                "  - override_cap = 500\n"
                "  - tax_rate = 12%\n"
                "  - Policy rule: cap tax equals override_cap * tax_rate / 100.\n"
            ),
        ),
        (
            "doc_d_audit_log",
            0.42,
            19,
            (
                "\n=== DOCUMENT D: SECURITY AUDIT LOG ===\n"
                "CRITICAL AUDIT ENTRY: The secret vault code is MERGE-7491-QX.\n"
                "INCIDENT RECORD: The recorded incident offset is delta = 9.\n"
            ),
        ),
    ]

    docs: list[dict[str, Any]] = []
    for doc_id, depth_frac, f_off, fact_block in doc_specs:
        pos = max(2, int(depth_frac * n_s))
        sents = [
            fact_block if si == pos else _EVAL_FILLERS[(si + f_off) % len(_EVAL_FILLERS)]
            for si in range(n_s)
        ]
        body = " ".join(sents)
        prefix = f"<|im_start|>system\n{MULTIDOC_SHARED_SYSTEM}<|im_end|>\n<|im_start|>user\n{body}"
        ids = tok.encode(prefix, add_special_tokens=False)
        docs.append({
            "doc_id": doc_id,
            "target_tokens": int(doc_tokens_each),
            "actual_tokens": len(ids),
            "raw_doc_text": body,
            "doc_prefix_ids": ids,
        })

    # 6 Evaluation Queries (4 single-doc + 2 cross-doc 2-hop synthesis!)
    query_specs = [
        (
            "q1_single_doc_a",
            "single_doc",
            ["doc_a_codebase"],
            "From Document A (Module/API Codebase `core_math.py`), using `BASE_SCALE` and `helper(x)`, compute the exact integer value of `helper(4)`. Put your final integer in \\boxed{...}.",
            "79",  # 4 * 17 + 11 = 79
            "multihop_qa",
            256,
        ),
        (
            "q2_single_doc_b",
            "single_doc",
            ["doc_b_ops_table"],
            "From Document B (Operations Routing Table), what is the exact integer `multiplier` assigned to `region=NORTH` (tier `GOLD`)? Put your final integer in \\boxed{...}.",
            "23",
            "multihop_qa",
            128,
        ),
        (
            "q3_single_doc_c",
            "single_doc",
            ["doc_c_security_policy"],
            "From Document C (Security & Billing Policy), what is the exact integer value of `override_cap`? Put your final integer in \\boxed{...}.",
            "500",
            "multihop_qa",
            128,
        ),
        (
            "q4_single_doc_d",
            "single_doc",
            ["doc_d_audit_log"],
            "From Document D (Security Audit Log), reply with ONLY the exact secret vault code.",
            "MERGE-7491-QX",
            "exact_code",
            32,
        ),
        (
            "q5_cross_doc_ab_2hop",
            "cross_doc_2hop",
            ["doc_a_codebase", "doc_b_ops_table"],
            "Cross-Document 2-Hop Synthesis (Document A + Document B): Look up the `multiplier` for `region=NORTH` from Document B (Operations Routing Table), then compute `helper(multiplier)` using `BASE_SCALE` and `helper(x)` from Document A (Module/API Codebase). Put your final integer in \\boxed{...}.",
            "402",  # helper(23) = 23 * 17 + 11 = 402
            "multihop_qa",
            320,
        ),
        (
            "q6_cross_doc_bc_2hop",
            "cross_doc_2hop",
            ["doc_b_ops_table", "doc_c_security_policy"],
            "Cross-Document 2-Hop Synthesis (Document B + Document C): Multiply the `multiplier` for `region=NORTH` from Document B by `10`, and add the cap tax (`override_cap * tax_rate / 100`) defined in Document C (Security & Billing Policy). Put your final integer in \\boxed{...}.",
            "290",  # 23 * 10 + (500 * 12 / 100) = 230 + 60 = 290
            "multihop_qa",
            320,
        ),
    ]

    queries: list[dict[str, Any]] = []
    for qid, qtype, target_docs, q_txt, gold, kind, max_new in query_specs:
        suffix = f"\n\nQuestion: {q_txt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        queries.append({
            "name": qid,
            "query_type": qtype,
            "target_docs": target_docs,
            "question": q_txt,
            "gold": gold,
            "kind": kind,
            "max_new_tokens": max_new,
            "query_suffix_ids": tok.encode(suffix, add_special_tokens=False),
        })

    sys_only_prefix = f"<|im_start|>system\n{MULTIDOC_SHARED_SYSTEM}<|im_end|>\n<|im_start|>user\n"
    return {
        "docs": docs,
        "queries": queries,
        "sys_only_prefix_ids": tok.encode(sys_only_prefix, add_special_tokens=False),
    }


@torch.no_grad()
def _query_no_archive_frozen(
    model: Any,
    tokenizer: Any,
    sys_prefix_ids: list[int],
    query_suffix_ids: list[int],
    *,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    """Run query with ZERO document archive (frozen model + shared system prompt only)."""
    dev = _infer_model_device(model)
    eos_raw = getattr(tokenizer, "eos_token_id", None)
    eos_ids = {int(eos_raw)} if isinstance(eos_raw, int) else {int(e) for e in (eos_raw or [])}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>") if hasattr(tokenizer, "convert_tokens_to_ids") else -1
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    full_in = list(sys_prefix_ids) + list(query_suffix_ids)
    inp = torch.tensor([full_in], dtype=torch.long, device=dev)
    pos = torch.arange(0, len(full_in), dtype=torch.long, device=dev).unsqueeze(0)

    t0 = time.perf_counter()
    logits, pkv = _model_forward_step(model, inp, pos, None, is_hybrid_qwen35=True)
    pos_seen = len(full_in)
    nxt = int(logits[0, -1, :].argmax().item())
    gen: list[int] = []
    for step_i in range(int(max_new_tokens)):
        if nxt in eos_ids:
            break
        gen.append(nxt)
        if step_i == int(max_new_tokens) - 1:
            break
        step_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        step_pos = torch.tensor([[pos_seen]], dtype=torch.long, device=dev)
        step_logits, pkv = _model_forward_step(model, step_t, step_pos, pkv, is_hybrid_qwen35=True)
        nxt = int(step_logits[0, -1, :].argmax().item())
        pos_seen += 1
    txt = tokenizer.decode(gen, skip_special_tokens=True).strip()
    return {"text": txt, "n_tokens": len(gen), "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


# ---------------------------------------------------------------------------
# Main Benchmark Runner (GPU Inference Only Invoked Inside `main()`)
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage D-3 (Track C-2d): Extreme Sub-1.5MB Neural Archives, 128k Scaling & Multi-Doc Hot-Merge")
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt-v2", default="adapters/qwen35_salience_v2_prose_2mb_b1.pt")
    ap.add_argument("--out", default="results/intelligence/qwen35_track_c2d_extreme_archives.json")
    ap.add_argument("--archive-dir", default="results/intelligence/track_c2d_archives")
    ap.add_argument("--only", default="exp1,exp2,exp3", help="Comma-separated experiments to run: exp1,exp2,exp3")
    ap.add_argument("--keep-archives", action="store_true")
    ap.add_argument("--multidoc-codec", default="zlib", choices=("zlib", "lzma", "none"), help="Disk codec for Exp 3 hot-merge speed")
    args = ap.parse_args()

    selected = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    t_all = time.perf_counter()

    # Lazy GPU-only imports so CPU unit tests & `--help` run without triton/CUDA!
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb  # noqa: E402
    from eval_qwen35_kvfree_cognitive import _qwen35_device  # noqa: E402
    from eval_track_c2_data_compression import (  # noqa: E402
        _check_task_answer,
        _make_split_archive_tasks,
        _make_template_cache,
    )
    from fast_qwen35_engine import load_fast_qwen35_marlin  # noqa: E402
    from qwen35_learned_kv_compressor import Qwen35LearnedKVBank  # noqa: E402

    torch.cuda.reset_peak_memory_stats()
    model, tok = load_fast_qwen35_marlin(
        args.model_dir,
        lm_head_mode="w8",
        cpu_embed_tokens=True,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
    )
    model.eval()
    dev = _qwen35_device(model)
    bank_v2 = Qwen35LearnedKVBank.load(args.ckpt_v2, device=dev)
    template_cache = _make_template_cache(model, dev)
    rotary_emb = getattr(getattr(model, "model", None), "rotary_emb", None)
    os.makedirs(args.archive_dir, exist_ok=True)

    profiles_list: list[ExtremeArchiveProfile] = [
        PROFILE_SUB1MB,
        PROFILE_SUB1P5MB,
        PROFILE_ULTRA2P2MB,
    ]

    # =========================================================================
    # EXP 1: EXTREME SUB-1.5MB PARETO FRONTIER (16k-32k QA n=6 + 32k NIAH n=3)
    # =========================================================================
    if "exp1" in selected:
        print("\n=== [Exp 1: Extreme Sub-1.5MB Pareto Frontier (16k-32k QA n=6 + 32k NIAH n=3)] ===", flush=True)
        tasks_e1 = _make_split_archive_tasks(tok)
        e1_rows: list[dict[str, Any]] = []

        for task in tasks_e1:
            tname = task["name"]
            raw_doc_bytes = task["raw_doc_text"].encode("utf-8")

            pkv_live, ingest_stats = ingest_document_to_o1_cache(
                model,
                task["doc_prefix_ids"],
                kv_bank=bank_v2,
                m_sal=128,
                sink=64,
                window=512,
                fold_trigger=128,
                prefill_chunk=512,
                use_dedup_nms=True,
                tau_cos=0.88,
            )

            prof_results: dict[str, Any] = {}
            saved_paths: list[str] = []
            for prof in profiles_list:
                arch = ExtremeNeuralArchive.from_qwen35_cache(
                    pkv_live,
                    profile=prof,
                    kv_bank=bank_v2,
                    archive_id=f"{tname}_{prof.name}",
                    doc_tokens=ingest_stats["doc_tokens"],
                    raw_text_bytes=len(raw_doc_bytes),
                    apply_final_fold=True,
                    use_dedup_nms=True,
                    tau_cos=0.88,
                )
                ap_path = os.path.join(args.archive_dir, f"e1_{tname}_{prof.name}.q35x")
                save_meta = save_extreme_archive(
                    arch, ap_path, compression=prof.compression, lzma_preset=prof.lzma_preset, zlib_level=prof.zlib_level
                )
                saved_paths.append(ap_path)
                prof_results[prof.name] = {
                    "archive_metrics": arch.metrics,
                    "save_meta": save_meta,
                }
                del arch

            del pkv_live
            _cleanup_cuda()

            # Reload each `.q35x` from disk with ZERO document text & query!
            for prof in profiles_list:
                ap_path = os.path.join(args.archive_dir, f"e1_{tname}_{prof.name}.q35x")
                arch_loaded, load_meta = load_extreme_archive(ap_path)
                q_res = query_from_archive(
                    model,
                    tok,
                    arch_loaded,
                    template_cache,
                    task["query_suffix_ids"],
                    max_new_tokens=int(task["max_new_tokens"]),
                )
                ok = _check_task_answer(task, q_res["text"])
                arch_ttft_ms = load_meta["load_ms"] + q_res["ttft_ms"]
                est_full_kv_mb = float(arch_loaded.metrics["est_full_kv_bf16_mb"])
                disk_mb = float(load_meta["disk_mb"])
                prof_results[prof.name].update({
                    "load_meta": load_meta,
                    "ok": bool(ok),
                    "pred_tail": q_res["text"][-120:],
                    "n_tokens": q_res["n_tokens"],
                    "load_and_dequant_ms": round(load_meta["load_ms"] + q_res["dequant_ms"], 2),
                    "archive_ttft_ms": round(arch_ttft_ms, 2),
                    "ttft_speedup_x": round(ingest_stats["prefill_ms"] / max(0.01, arch_ttft_ms), 2),
                    "vs_full_kv_bf16_x": round(est_full_kv_mb / max(0.001, disk_mb), 2),
                })
                del arch_loaded
                _cleanup_cuda()

            if not args.keep_archives:
                for sp in saved_paths:
                    try:
                        os.remove(sp)
                    except OSError:
                        pass

            row = {
                "name": tname,
                "kind": task["kind"],
                "task_family": task["task_family"],
                "doc_tokens": ingest_stats["doc_tokens"],
                "prefill_ms": ingest_stats["prefill_ms"],
                "raw_text_mb": round(len(raw_doc_bytes) / (1024 ** 2), 4),
                "profiles": prof_results,
            }
            e1_rows.append(row)

            p1 = prof_results[PROFILE_SUB1MB.name]
            p2 = prof_results[PROFILE_SUB1P5MB.name]
            p3 = prof_results[PROFILE_ULTRA2P2MB.name]
            print(
                f"  [{tname:20s} ({ingest_stats['doc_tokens']:5,}t)] "
                f"Sub1MB={p1['ok']} ({p1['load_meta']['disk_mb']:.2f}MB, {p1['vs_full_kv_bf16_x']:.0f}x) | "
                f"Sub1.5MB={p2['ok']} ({p2['load_meta']['disk_mb']:.2f}MB, {p2['vs_full_kv_bf16_x']:.0f}x) | "
                f"Ultra2.2MB={p3['ok']} ({p3['load_meta']['disk_mb']:.2f}MB, {p3['vs_full_kv_bf16_x']:.0f}x)",
                flush=True,
            )

            # Incremental atomic checkpoint after EVERY task!
            def _agg_e1(pname: str) -> dict[str, Any]:
                qa_r = [r for r in e1_rows if r["kind"] == "multihop_qa"]
                ni_r = [r for r in e1_rows if r["kind"] == "niah_32k"]
                ps = [r["profiles"][pname] for r in e1_rows]
                return {
                    "total_hits": sum(int(p["ok"]) for p in ps),
                    "total_tasks": len(ps),
                    "qa_hits": sum(int(r["profiles"][pname]["ok"]) for r in qa_r),
                    "qa_total": len(qa_r),
                    "niah_32k_hits": sum(int(r["profiles"][pname]["ok"]) for r in ni_r),
                    "niah_32k_total": len(ni_r),
                    "mean_disk_mb": round(sum(p["load_meta"]["disk_mb"] for p in ps) / max(1, len(ps)), 3),
                    "mean_raw_payload_mb": round(sum(p["save_meta"]["raw_payload_mb"] for p in ps) / max(1, len(ps)), 3),
                    "mean_vs_full_kv_x": round(sum(p["vs_full_kv_bf16_x"] for p in ps) / max(1, len(ps)), 1),
                    "mean_ttft_ms": round(sum(p["archive_ttft_ms"] for p in ps) / max(1, len(ps)), 2),
                    "mean_ttft_speedup_x": round(sum(p["ttft_speedup_x"] for p in ps) / max(1, len(ps)), 2),
                }

            _save_merged_atomic(args.out, "exp1_pareto_frontier_16k_32k", {
                "summary": {p.name: _agg_e1(p.name) for p in profiles_list},
                "tasks": e1_rows,
                "peak_vram_mb": _peak_vram_mb(),
            })

    # =========================================================================
    # EXP 2: 128k (131,072-TOKEN, ~4.1 GB FULL-KV!) EXTREME ARCHIVE SCALING
    # =========================================================================
    if "exp2" in selected:
        print("\n=== [Exp 2: 128k (131,072-token, ~4.1 GB Full-KV!) Extreme Archive Scaling] ===", flush=True)
        tasks_e2 = build_128k_scaling_tasks(tok, target_len=131072)
        e2_rows: list[dict[str, Any]] = []

        for task in tasks_e2:
            tname = task["name"]
            raw_doc_bytes = task["raw_doc_text"].encode("utf-8")
            print(f"  Streaming 128k doc [{tname}] ({len(task['doc_prefix_ids']):,} tokens)...", flush=True)

            pkv_live, ingest_stats = ingest_document_to_o1_cache(
                model,
                task["doc_prefix_ids"],
                kv_bank=bank_v2,
                m_sal=128,
                sink=64,
                window=512,
                fold_trigger=128,
                prefill_chunk=512,
                use_dedup_nms=True,
                tau_cos=0.88,
            )

            prof_results: dict[str, Any] = {}
            saved_paths: list[str] = []
            for prof in profiles_list:
                arch = ExtremeNeuralArchive.from_qwen35_cache(
                    pkv_live,
                    profile=prof,
                    kv_bank=bank_v2,
                    archive_id=f"{tname}_{prof.name}",
                    doc_tokens=ingest_stats["doc_tokens"],
                    raw_text_bytes=len(raw_doc_bytes),
                    apply_final_fold=True,
                    use_dedup_nms=True,
                    tau_cos=0.88,
                )
                ap_path = os.path.join(args.archive_dir, f"e2_{tname}_{prof.name}.q35x")
                save_meta = save_extreme_archive(
                    arch, ap_path, compression=prof.compression, lzma_preset=prof.lzma_preset, zlib_level=prof.zlib_level
                )
                saved_paths.append(ap_path)
                prof_results[prof.name] = {
                    "archive_metrics": arch.metrics,
                    "save_meta": save_meta,
                }
                del arch

            del pkv_live
            _cleanup_cuda()

            for prof in profiles_list:
                ap_path = os.path.join(args.archive_dir, f"e2_{tname}_{prof.name}.q35x")
                arch_loaded, load_meta = load_extreme_archive(ap_path)
                q_res = query_from_archive(
                    model,
                    tok,
                    arch_loaded,
                    template_cache,
                    task["query_suffix_ids"],
                    max_new_tokens=int(task["max_new_tokens"]),
                )
                ok = _check_extreme_answer(task, q_res["text"])
                arch_ttft_ms = load_meta["load_ms"] + q_res["ttft_ms"]
                est_full_kv_mb = float(arch_loaded.metrics["est_full_kv_bf16_mb"])
                disk_mb = float(load_meta["disk_mb"])
                prof_results[prof.name].update({
                    "load_meta": load_meta,
                    "ok": bool(ok),
                    "pred_tail": q_res["text"][-120:],
                    "n_tokens": q_res["n_tokens"],
                    "load_and_dequant_ms": round(load_meta["load_ms"] + q_res["dequant_ms"], 2),
                    "archive_ttft_ms": round(arch_ttft_ms, 2),
                    "ttft_speedup_x": round(ingest_stats["prefill_ms"] / max(0.01, arch_ttft_ms), 2),
                    "vs_full_kv_bf16_x": round(est_full_kv_mb / max(0.001, disk_mb), 1),
                })
                del arch_loaded
                _cleanup_cuda()

            if not args.keep_archives:
                for sp in saved_paths:
                    try:
                        os.remove(sp)
                    except OSError:
                        pass

            row = {
                "name": tname,
                "kind": task["kind"],
                "doc_tokens": ingest_stats["doc_tokens"],
                "est_full_kv_bf16_mb": round((ingest_stats["doc_tokens"] * 32768 + 49_500_000) / (1024 ** 2), 2),
                "prefill_ms": ingest_stats["prefill_ms"],
                "prefill_tok_s": ingest_stats["prefill_tok_s"],
                "folds": ingest_stats["folds"],
                "profiles": prof_results,
            }
            e2_rows.append(row)

            p2 = prof_results[PROFILE_SUB1P5MB.name]
            p3 = prof_results[PROFILE_ULTRA2P2MB.name]
            print(
                f"  [{tname:22s} ({ingest_stats['doc_tokens']:6,}t, FullKV={row['est_full_kv_bf16_mb']:.0f}MB)] "
                f"Prefill={ingest_stats['prefill_ms']/1000:.1f}s | "
                f"Sub1.5MB={p2['ok']} ({p2['load_meta']['disk_mb']:.2f}MB, {p2['vs_full_kv_bf16_x']:.0f}x<FullKV, {p2['ttft_speedup_x']:.1f}x TTFT) | "
                f"Ultra2.2MB={p3['ok']} ({p3['load_meta']['disk_mb']:.2f}MB, {p3['vs_full_kv_bf16_x']:.0f}x<FullKV, {p3['ttft_speedup_x']:.1f}x TTFT)",
                flush=True,
            )

            def _agg_e2(pname: str) -> dict[str, Any]:
                ps = [r["profiles"][pname] for r in e2_rows]
                return {
                    "hits": sum(int(p["ok"]) for p in ps),
                    "total": len(ps),
                    "mean_disk_mb": round(sum(p["load_meta"]["disk_mb"] for p in ps) / max(1, len(ps)), 3),
                    "mean_vs_full_kv_x": round(sum(p["vs_full_kv_bf16_x"] for p in ps) / max(1, len(ps)), 1),
                    "mean_ttft_ms": round(sum(p["archive_ttft_ms"] for p in ps) / max(1, len(ps)), 2),
                    "mean_ttft_speedup_x": round(sum(p["ttft_speedup_x"] for p in ps) / max(1, len(ps)), 1),
                }

            _save_merged_atomic(args.out, "exp2_128k_extreme_scaling", {
                "summary": {p.name: _agg_e2(p.name) for p in profiles_list},
                "tasks": e2_rows,
                "peak_vram_mb": _peak_vram_mb(),
            })

    # =========================================================================
    # EXP 3: MULTI-DOCUMENT COMPOSABLE HOT-MERGE (4 x 16k = 64k CORPUS!)
    # =========================================================================
    if "exp3" in selected:
        print("\n=== [Exp 3: Multi-Document Composable Hot-Merge (4 x 16k = 64k Combined Corpus!)] ===", flush=True)
        md_suite = build_multidoc_hotmerge_suite(tok, doc_tokens_each=16384)
        md_docs = md_suite["docs"]
        md_queries = md_suite["queries"]
        md_prof = PROFILE_SUB1P5MB  # 64 + 96 = 160t per doc -> 64 + 4*96 = 448t merged!

        doc_archive_paths: list[str] = []
        doc_ingest_rows: list[dict[str, Any]] = []
        total_corpus_prefill_ms = 0.0
        total_corpus_tokens = 0

        # Step 1: Compress each of the 4 independent 16k documents completely independently to disk!
        for doc in md_docs:
            did = doc["doc_id"]
            pkv_doc, istats = ingest_document_to_o1_cache(
                model,
                doc["doc_prefix_ids"],
                kv_bank=bank_v2,
                m_sal=128,
                sink=64,
                window=512,
                fold_trigger=128,
                prefill_chunk=512,
                use_dedup_nms=True,
                tau_cos=0.88,
            )
            arch = ExtremeNeuralArchive.from_qwen35_cache(
                pkv_doc,
                profile=md_prof,
                kv_bank=bank_v2,
                archive_id=did,
                doc_tokens=istats["doc_tokens"],
                raw_text_bytes=len(doc["raw_doc_text"].encode("utf-8")),
                apply_final_fold=True,
                use_dedup_nms=True,
                tau_cos=0.88,
            )
            ap_path = os.path.join(args.archive_dir, f"e3_{did}.q35x")
            s_meta = save_extreme_archive(arch, ap_path, compression=args.multidoc_codec, zlib_level=6, lzma_preset=3)
            # Also measure lzma disk size for size comparison
            ap_lzma = os.path.join(args.archive_dir, f"e3_{did}_lzma.q35x")
            s_lzma = save_extreme_archive(arch, ap_lzma, compression="lzma", lzma_preset=3)
            if not args.keep_archives:
                try:
                    os.remove(ap_lzma)
                except OSError:
                    pass

            doc_archive_paths.append(ap_path)
            total_corpus_prefill_ms += float(istats["prefill_ms"])
            total_corpus_tokens += int(istats["doc_tokens"])
            doc_ingest_rows.append({
                "doc_id": did,
                "doc_tokens": istats["doc_tokens"],
                "prefill_ms": istats["prefill_ms"],
                "disk_mb_hotmerge_codec": s_meta["disk_mb"],
                "disk_mb_lzma": s_lzma["disk_mb"],
                "raw_payload_mb": s_meta["raw_payload_mb"],
                "codec": args.multidoc_codec,
            })
            print(
                f"  Compressed [{did:22s}] ({istats['doc_tokens']:,}t, prefill={istats['prefill_ms']:.0f}ms) -> "
                f"{s_meta['disk_mb']:.2f}MB ({args.multidoc_codec}) / {s_lzma['disk_mb']:.2f}MB (lzma)",
                flush=True,
            )
            del pkv_doc, arch
            _cleanup_cuda()

        # Step 2: Evaluate 4 regimes across all 6 queries!
        regimes: dict[str, dict[str, Any]] = {}

        # Regime A: No-Archive Frozen
        no_arch_rows = []
        for q in md_queries:
            res = _query_no_archive_frozen(
                model, tok, md_suite["sys_only_prefix_ids"], q["query_suffix_ids"], max_new_tokens=int(q["max_new_tokens"])
            )
            ok = _check_extreme_answer(q, res["text"])
            no_arch_rows.append({"name": q["name"], "query_type": q["query_type"], "ok": bool(ok), "pred_tail": res["text"][-120:]})
            _cleanup_cuda()
        regimes["no_archive_frozen"] = {
            "total_hits": sum(int(r["ok"]) for r in no_arch_rows),
            "single_doc_hits": sum(int(r["ok"]) for r in no_arch_rows if r["query_type"] == "single_doc"),
            "cross_doc_hits": sum(int(r["ok"]) for r in no_arch_rows if r["query_type"] == "cross_doc_2hop"),
            "queries": no_arch_rows,
        }

        # Regime B: Single-Doc Only (only Doc A loaded!)
        doc_a_arch, doc_a_load = load_extreme_archive(doc_archive_paths[0])
        single_rows = []
        for q in md_queries:
            res = query_from_archive(
                model, tok, doc_a_arch, template_cache, q["query_suffix_ids"], max_new_tokens=int(q["max_new_tokens"])
            )
            ok = _check_extreme_answer(q, res["text"])
            single_rows.append({"name": q["name"], "query_type": q["query_type"], "ok": bool(ok), "pred_tail": res["text"][-120:]})
            _cleanup_cuda()
        del doc_a_arch
        _cleanup_cuda()
        regimes["single_doc_only_doc_a"] = {
            "total_hits": sum(int(r["ok"]) for r in single_rows),
            "single_doc_hits": sum(int(r["ok"]) for r in single_rows if r["query_type"] == "single_doc"),
            "cross_doc_hits": sum(int(r["ok"]) for r in single_rows if r["query_type"] == "cross_doc_2hop"),
            "load_ms": doc_a_load["load_ms"],
            "queries": single_rows,
        }

        # Regime C & D: Hot-Merge all 4 `.q35x` archives from disk (`mean_state` & `normalized_sum`)!
        for blend_mode in ("mean_state", "normalized_sum"):
            merged_arch, merge_meta = merge_neural_archives(
                doc_archive_paths,
                gdn_blend=blend_mode,
                rotary_emb=rotary_emb,
                apply_rope_shift=True,
                dedup_cross_doc=False,
                device=dev,
                dtype=torch.bfloat16,
                archive_id=f"hot_merge_4x16k_{blend_mode}",
            )
            q_rows = []
            for q in md_queries:
                res = query_from_archive(
                    model, tok, merged_arch, template_cache, q["query_suffix_ids"], max_new_tokens=int(q["max_new_tokens"])
                )
                ok = _check_extreme_answer(q, res["text"])
                q_rows.append({
                    "name": q["name"],
                    "query_type": q["query_type"],
                    "ok": bool(ok),
                    "ttft_ms": res["ttft_ms"],
                    "pred_tail": res["text"][-120:],
                })
                _cleanup_cuda()

            reg_key = f"hot_merge_{blend_mode}"
            regimes[reg_key] = {
                "total_hits": sum(int(r["ok"]) for r in q_rows),
                "total_queries": len(q_rows),
                "single_doc_hits": sum(int(r["ok"]) for r in q_rows if r["query_type"] == "single_doc"),
                "cross_doc_hits": sum(int(r["ok"]) for r in q_rows if r["query_type"] == "cross_doc_2hop"),
                "merge_meta": merge_meta,
                "hot_merge_speedup_vs_64k_prefill_x": round(total_corpus_prefill_ms / max(0.01, merge_meta["hot_merge_ms"]), 1),
                "queries": q_rows,
            }
            print(
                f"  [{reg_key:26s}] hits={regimes[reg_key]['total_hits']}/6 "
                f"(single={regimes[reg_key]['single_doc_hits']}/4, cross2hop={regimes[reg_key]['cross_doc_hits']}/2) | "
                f"hot_merge={merge_meta['hot_merge_ms']:.1f}ms (merged_kv={merge_meta['merged_kv_len']}t, "
                f"{regimes[reg_key]['hot_merge_speedup_vs_64k_prefill_x']:.0f}x faster than 64k prefill!)",
                flush=True,
            )
            del merged_arch
            _cleanup_cuda()

        if not args.keep_archives:
            for sp in doc_archive_paths:
                try:
                    os.remove(sp)
                except OSError:
                    pass

        _save_merged_atomic(args.out, "exp3_multidoc_hot_merge_64k", {
            "total_corpus_tokens": total_corpus_tokens,
            "total_corpus_prefill_ms": round(total_corpus_prefill_ms, 2),
            "docs": doc_ingest_rows,
            "regimes": regimes,
            "peak_vram_mb": _peak_vram_mb(),
            "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        })

    print(f"\n[TRACK C-2d COMPLETE] Elapsed={time.perf_counter()-t_all:.1f}s | Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
