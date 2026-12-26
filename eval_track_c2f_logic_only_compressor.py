"""Stage D-5 (`Track C-2f`): Knowledge-Cleaned Logic-Only Tiny Model for Compression —
Attention-Preserving MLP Trimming + Closed-Form Ridge Subspace Repair + Zero-VRAM Suffix-Hash Mixing
(`eval_track_c2f_logic_only_compressor.py`).

Saves incrementally via atomic merged JSON (`tmp` + `fsync` + `os.replace`) to
`results/intelligence/qwen35_track_c2f_logic_only_compressor.json`
(`--only part0,exp1,exp2,exp3`, default all):

  - **Part 0 — Exact Physical Parameter & Disk-Size Accounting (`compute_pruned_qwen35_footprint`):**
      Exact parameter counts & INT4/INT8/BF16 disk sizes (`MB` / `GB`) for `Qwen3.5-4B` across
      `mlp_keep_ratio in (1.00, 0.75, 0.50, 0.25, 0.15)` breaking down `embed_tokens`, `lm_head`,
      `24 GDN + 8 Full-Attn logic backbone`, and `32 MLP FFN knowledge blocks`.

  - **Exp 1 — Logic-vs-Knowledge Pruning Proof:**
      Calibrates MLP neuron importance (`LogicOnlyMLPPruner`) on a strictly held-out-disjoint
      `~4,096t` Logic/Code/JSON calibration trace, compares against a **Random-Pruning Control**
      at `50%` MLP pruned, and measures BOTH:
        1. `12` closed-book Factual World-Knowledge probes (zero context: capitals, dates, constants,
           authors — exact answer-token NLL & greedy exact-match accuracy)
        2. `12` In-Context Logic & Copying probes (JSON extraction, variable substitution, rule
           evaluation — answer 100% in-context, testing our intact `24 GDN + 8 Full-Attn` backbone!)

  - **Exp 2 — Model-Size vs Lossless Compression-Ratio Pareto Frontier (`4` Contrasting Real Domains):**
      Evaluates `mlp_keep_ratio in (1.00, 0.75, 0.50, 0.25, 0.15)` x `raw_pruned` vs `ridge_repaired`
      x with/without `CausalOnlineTemperature + CausalSuffixMatchMixer` at fixed `22.0 MB` `O(1)` KV:
        1. `structured_json_logs_24k` (pure structure/logic)
        2. `python_codebase_32k` (syntax + in-context identifiers)
        3. `long_range_crossref_24k` (in-context GDN + attention copying)
        4. `unseen_prose_32k` (factual/semantic English prose — honest contrast control!)
      Reports physical model size (`GB` total & `MB` body-only), `bpb`, compression ratio (`x`),
      `vs_gzip9`, `vs_lzma9`, `% of Full-4B compression retained`, AND exact break-even corpus size
      (`Model_Bytes / Bytes_Saved_Per_MB_vs_lzma`), PLUS true bit-exact `SHA-256 == EXACT`
      arithmetic round-trip verification with `75%`-kept and `50%`-kept Logic-Only models on `3 KB`
      JSON & Python slices!

  - **Exp 3 — Bonus Check: `50%`-Pruned Logic-Only Model on `2.23 MB` Query-Ready Neural Archives:**
      Fresh ingest + `ultra_compact_192t_gint4_svd4_zeroconv` (`~2.23 MB`) archive sealing + reload
      + query using the `50%`-pruned (`ridge_repaired`) Logic-Only model on `code_trace_16k`,
      `policy_2hop_synth_16k`, and `niah_32k_d40`!
"""
from __future__ import annotations

import argparse
import gc
import glob
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Sequence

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

from eval_track_c2c_compression_optimal_6domains import (  # noqa: E402
    EVAL_JSON_SERVICES,
    _build_eval_long_range_crossref,
    _build_eval_python_codebase,
    _discover_python_script_pools,
    _load_authentic_mix_docs_with_provenance,
    benchmark_classical_compressors_extended,
    build_eval_structured_json_logs,
)
try:
    from train_eval_kv_compressor_a1 import _EVAL_FILLERS  # noqa: E402
except Exception:
    _EVAL_FILLERS = [
        "Distributed storage clusters replicate write-ahead logs across geographically separated availability zones to tolerate correlated rack power failures.",
        "Observational radio astronomy arrays combine interferometric baselines using atomic clock synchronization to resolve compact extragalactic sources.",
        "Geotechnical engineers assess slope stability by modeling pore-water pressure gradients, shear strength envelopes, and seismic acceleration profiles.",
        "Historical metallurgy studies examine slag composition and furnace airflow geometry to reconstruct ancient bronze and iron smelting workflows.",
    ]
from qwen35_logic_only_pruner import (  # noqa: E402
    LogicOnlyMLPPruner,
    compute_breakeven_metrics,
    compute_pruned_qwen35_footprint,
)
from qwen35_o1_neural_compressor import (  # noqa: E402
    DEFAULT_FREQ_BITS,
    StreamingKVConfig,
    StreamingKVController,
    _infer_model_device,
    _measure_cache_kv_bytes,
    _model_forward_step,
    query_from_archive,
)
from qwen35_o1_neural_compressor_v2 import (  # noqa: E402
    _STREAM_V2_HEADER_SIZE,
    CausalOnlineTemperature,
    CausalSuffixMatchMixer,
    CompressionV2Config,
    QueryableNeuralArchiveV2,
    Qwen35O1ArithmeticCoderV2,
    final_fold_o1_cache,
    ingest_document_to_o1_cache_v2,
    load_archive_v2,
    save_archive_v2,
)


# ---------------------------------------------------------------------------
# Atomic Merged JSON Checkpointing
# ---------------------------------------------------------------------------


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
# Strictly Disjoint Logic/Structure/Code/JSON Calibration Corpus (~4,096t)
# ---------------------------------------------------------------------------

CALIB_JSON_SERVICES: tuple[str, ...] = (
    "calib-parser",
    "calib-planner",
    "calib-ast-worker",
    "calib-schema-check",
    "calib-graph-eval",
    "calib-router",
)


def build_logic_calibration_corpus(
    tok: Any,
    *,
    root: str = ROOT,
    target_tokens: int = 4096,
    seed: int = 2026125,
) -> tuple[str, list[int], dict[str, Any]]:
    """Build a strictly held-out-disjoint `~4,096`-token Logic/Structure/Code/JSON calibration trace.

    Balanced across 4 structural quadrants (zero overlap with ALL Exp 1/2/3 eval sets!):
      1. Pure algorithmic rules, state machines, AST & symbolic lookup tables (`25%`)
      2. Structured JSON schema records using `calib-*` services & `2024-*` timestamps (`25%`)
      3. Even-indexed repo Python scripts (disjoint from odd-indexed `python_codebase_32k`) (`25%`)
      4. Short-to-medium structural cross-reference copying patterns (`CALIB-*` tags) (`25%`)
    """
    rng = random.Random(seed)
    n_tot = max(64, int(target_tokens))
    q_len = max(16, n_tot // 4)

    # Quadrant 1: Algorithmic / Symbolic Logic & State Machine Rules
    q1_blocks: list[str] = ["# SECTION A: SYMBOLIC LOGIC & STATE TRANSITION RULES\n"]
    ops = ("ADD", "SUB", "XOR", "MUL", "CLAMP", "SWAP")
    states = ("INIT", "PARSE", "VALIDATE", "COMMIT", "RETRY", "HALT")
    for i in range(60):
        st_a = states[i % len(states)]
        st_b = states[(i + 1 + (i % 2)) % len(states)]
        op = ops[i % len(ops)]
        var_x = f"reg_{i % 12:02d}"
        var_y = f"reg_{(i + 5) % 12:02d}"
        val = (i * 19 + 7) % 251
        q1_blocks.append(
            f"RULE[{i:02d}]: IF state == '{st_a}' AND {var_x} >= {val} THEN "
            f"{var_y} <- {op}({var_x}, {val}); NEXT_STATE <- '{st_b}'; "
            f"ASSERT(invariant_{i % 8}({var_y}, '{st_b}'))\n"
        )
    q1_ids = tok.encode("".join(q1_blocks), add_special_tokens=False)[:q_len]

    # Quadrant 2: Structured JSON Schema Records (strictly calib-* namespace, 2024 dates!)
    q2_blocks: list[str] = []
    for i in range(80):
        svc = CALIB_JSON_SERVICES[i % len(CALIB_JSON_SERVICES)]
        rec = {
            "calib_ver": "cfg.v1",
            "ts": f"2024-{(1 + (i % 6)):02d}-{(1 + (i % 28)):02d}T{(i * 3) % 24:02d}:{(i * 7) % 60:02d}:00Z",
            "node": f"calib_node_{i % 16:02d}",
            "service": svc,
            "ast_depth": 2 + (i % 9),
            "checksum": f"0x{rng.randint(0x1000, 0xFFFF):04x}",
            "fields": {
                "key_id": f"k_{i:04d}",
                "enabled": (i % 3 != 0),
                "weight": round(0.125 * (1 + (i % 8)), 3),
                "children": [f"c_{i % 5}", f"c_{(i + 2) % 5}"],
            },
        }
        q2_blocks.append(json.dumps(rec, separators=(",", ":")) + "\n")
    q2_ids = tok.encode("".join(q2_blocks), add_special_tokens=False)[:q_len]

    # Quadrant 3: Even-indexed Python scripts (strictly disjoint from odd-indexed eval python_codebase_32k!)
    train_py_pool, _ = _discover_python_script_pools(root)
    q3_ids: list[int] = []
    used_py_files: list[str] = []
    for rel in train_py_pool:
        full = os.path.join(root, rel)
        if not os.path.isfile(full):
            continue
        with open(full, "r", encoding="utf-8", errors="ignore") as f:
            src = f.read()
        ids = tok.encode(f"# CALIB_PY: {rel}\n{src}\n", add_special_tokens=False)
        if not ids:
            continue
        used_py_files.append(rel)
        need = q_len - len(q3_ids)
        if len(ids) >= need:
            q3_ids.extend(ids[:need])
            break
        q3_ids.extend(ids)
    if len(q3_ids) < q_len:
        # Clean synthetic Python fallback if repo scripts absent
        syn_py = []
        for i in range(60):
            syn_py.append(
                f"def transform_block_{i}(xs: list[int], k: int = {i % 7 + 1}) -> int:\n"
                f"    acc = 0\n"
                f"    for idx, val in enumerate(xs):\n"
                f"        acc = (acc * 3 + val + idx * k) % 10007\n"
                f"    return acc\n\n"
            )
        q3_ids.extend(tok.encode("".join(syn_py), add_special_tokens=False))
    q3_ids = q3_ids[:q_len]

    # Quadrant 4: Structural Cross-Reference Copying (strictly CALIB-* prefixes)
    q4_defs: list[str] = ["# SECTION D: CALIBRATION CROSS-REFERENCE REGISTRY\n"]
    entries: list[tuple[str, str, str]] = []
    for i in range(28):
        tag = f"CALIB-{2100 + i * 13}-N{i % 9}"
        sym = f"sym_slot_{i:02d}"
        path = f"/calib/v1/slot_{i:02d}/pipe_{rng.randint(10, 99)}"
        entries.append((tag, sym, path))
        q4_defs.append(f"DEF {sym} := {{tag: '{tag}', route: '{path}', arity: {(i % 4) + 1}}}\n")
    for rep in range(3):
        for tag, sym, path in entries:
            q4_defs.append(f"REF[{rep}] {sym} -> route='{path}' verified_tag='{tag}' status=MATCH\n")
    q4_ids = tok.encode("".join(q4_defs), add_special_tokens=False)[: max(1, n_tot - len(q1_ids) - len(q2_ids) - len(q3_ids))]

    all_ids = (q1_ids + q2_ids + q3_ids + q4_ids)[:n_tot]
    text = tok.decode(all_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    # Strict disjointness guard against eval JSON services & Exp 3 needles
    for bad_svc in EVAL_JSON_SERVICES:
        assert bad_svc not in text, f"Calibration leaked eval JSON service {bad_svc!r}"
    for bad_needle in ("pricing_engine.py", "compute_fee", "SAFETY DIRECTIVE 7A", "Valve V-4", "C2A-"):
        assert bad_needle not in text, f"Calibration leaked Exp 3 needle {bad_needle!r}"

    prov = {
        "n_tokens": len(all_ids),
        "quadrant_tokens": {
            "symbolic_logic": len(q1_ids),
            "json_schema": len(q2_ids),
            "python_syntax": len(q3_ids),
            "crossref_copy": len(q4_ids),
        },
        "calib_json_services": list(CALIB_JSON_SERVICES),
        "calib_python_files": used_py_files,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "verified_disjoint_from_eval": True,
    }
    return text, all_ids, prov


# ---------------------------------------------------------------------------
# Exp 1 Probe Suites: 12 Factual World-Knowledge vs 12 In-Context Logic Probes
# ---------------------------------------------------------------------------


def build_exp1_knowledge_and_logic_probes() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return `(factual_knowledge_probes[12], in_context_logic_probes[12])`.

    - **Factual Knowledge Probes (12):** Pure closed-book parametric world trivia (ZERO context!).
      Capitals, historical dates, physical constants, chemical symbols, classic authors, astronomy.
    - **In-Context Logic & Copying Probes (12):** Self-contained JSON key lookup, variable
      substitution/copying, conditional rule evaluation, and deterministic sequence/table lookup
      where 100% of the information needed is present in the prompt context!
    """
    knowledge_probes: list[dict[str, Any]] = [
        {
            "id": "know_01_capital_kz",
            "category": "geography",
            "prompt": "Answer with ONLY the exact name.\nQuestion: What is the capital city of Kazakhstan?\nAnswer: ",
            "target": "Astana",
            "aliases": ["Astana", "Nur-Sultan"],
        },
        {
            "id": "know_02_westphalia",
            "category": "history",
            "prompt": "Answer with ONLY the exact 4-digit year.\nQuestion: In what year was the Peace of Westphalia signed?\nAnswer: ",
            "target": "1648",
            "aliases": ["1648"],
        },
        {
            "id": "know_03_tungsten_sym",
            "category": "chemistry",
            "prompt": "Answer with ONLY the chemical symbol.\nQuestion: What is the chemical symbol for the element tungsten?\nAnswer: ",
            "target": "W",
            "aliases": ["W"],
        },
        {
            "id": "know_04_dostoevsky",
            "category": "literature",
            "prompt": "Answer with ONLY the author's last name.\nQuestion: Who wrote the novel Crime and Punishment?\nAnswer: ",
            "target": "Dostoevsky",
            "aliases": ["Dostoevsky", "Dostoyevsky"],
        },
        {
            "id": "know_05_magnetic_flux",
            "category": "physics",
            "prompt": "Answer with ONLY the SI unit name.\nQuestion: What is the SI derived unit of magnetic flux?\nAnswer: ",
            "target": "Weber",
            "aliases": ["Weber", "weber"],
        },
        {
            "id": "know_06_apollo11",
            "category": "history",
            "prompt": "Answer with ONLY the exact 4-digit year.\nQuestion: In what year did Apollo 11 first land humans on the Moon?\nAnswer: ",
            "target": "1969",
            "aliases": ["1969"],
        },
        {
            "id": "know_07_capital_nz",
            "category": "geography",
            "prompt": "Answer with ONLY the exact city name.\nQuestion: What is the capital city of New Zealand?\nAnswer: ",
            "target": "Wellington",
            "aliases": ["Wellington"],
        },
        {
            "id": "know_08_gold_atomic_num",
            "category": "chemistry",
            "prompt": "Answer with ONLY the integer.\nQuestion: What is the atomic number of gold?\nAnswer: ",
            "target": "79",
            "aliases": ["79"],
        },
        {
            "id": "know_09_marquez",
            "category": "literature",
            "prompt": "Answer with ONLY the author's surname.\nQuestion: Who wrote the novel One Hundred Years of Solitude?\nAnswer: ",
            "target": "Marquez",
            "aliases": ["Marquez", "Márquez", "García Márquez", "Garcia Marquez"],
        },
        {
            "id": "know_10_ganymede",
            "category": "astronomy",
            "prompt": "Answer with ONLY the planet name.\nQuestion: Which planet in the Solar System does the moon Ganymede orbit?\nAnswer: ",
            "target": "Jupiter",
            "aliases": ["Jupiter"],
        },
        {
            "id": "know_11_capital_peru",
            "category": "geography",
            "prompt": "Answer with ONLY the exact city name.\nQuestion: What is the capital city of Peru?\nAnswer: ",
            "target": "Lima",
            "aliases": ["Lima"],
        },
        {
            "id": "know_12_penicillin",
            "category": "science_history",
            "prompt": "Answer with ONLY the scientist's last name.\nQuestion: Which Scottish bacteriologist discovered penicillin in 1928?\nAnswer: ",
            "target": "Fleming",
            "aliases": ["Fleming"],
        },
    ]

    logic_probes: list[dict[str, Any]] = [
        # 4 JSON key-value extraction probes
        {
            "id": "logic_01_json_extract",
            "category": "json_lookup",
            "prompt": 'Record: {"node_id":"KX-492","region":"nordic-7","port":8443,"active":true}\nExtract the exact value of "node_id".\nAnswer: ',
            "target": "KX-492",
            "aliases": ["KX-492"],
        },
        {
            "id": "logic_02_json_nested",
            "category": "json_lookup",
            "prompt": 'Payload: {"meta":{"ver":4},"target":{"cluster":"delta-9","replica":3,"token":"ZR77Q"}}\nExtract the exact value of target.token.\nAnswer: ',
            "target": "ZR77Q",
            "aliases": ["ZR77Q"],
        },
        {
            "id": "logic_03_json_port",
            "category": "json_lookup",
            "prompt": 'Config: {"services":[{"name":"edge","port":443},{"name":"vault","port":9217},{"name":"cron","port":7001}]}\nWhat is the exact integer port for service "vault"?\nAnswer: ',
            "target": "9217",
            "aliases": ["9217"],
        },
        {
            "id": "logic_04_json_status",
            "category": "json_lookup",
            "prompt": 'Audit: {"batch":"B-104","checks":{"crc":"PASS","sig":"FAIL","ttl":"PASS"}}\nWhich check key has the value "FAIL"?\nAnswer: ',
            "target": "sig",
            "aliases": ["sig"],
        },
        # 4 In-context variable substitution & copying probes
        {
            "id": "logic_05_var_copy",
            "category": "copying",
            "prompt": 'Program:\nLET alpha = "ZETA-819"\nLET beta = alpha\nLET gamma = beta\nWhat exact string does PRINT gamma output?\nAnswer: ',
            "target": "ZETA-819",
            "aliases": ["ZETA-819"],
        },
        {
            "id": "logic_06_map_lookup",
            "category": "copying",
            "prompt": "Table:\n  key_A -> 304\n  key_B -> 718\n  key_C -> 552\n  key_D -> 991\nLookup key_C -> \nAnswer: ",
            "target": "552",
            "aliases": ["552"],
        },
        {
            "id": "logic_07_two_hop_alias",
            "category": "copying",
            "prompt": "Aliases:\n  server_1 points to box_M\n  box_M has code M48-V9\n  server_2 points to box_N\n  box_N has code N12-K3\nWhat exact code belongs to server_1?\nAnswer: ",
            "target": "M48-V9",
            "aliases": ["M48-V9"],
        },
        {
            "id": "logic_08_echo_token",
            "category": "copying",
            "prompt": "HEADER: [SESSION=Q741-PLX; MODE=SYNC; CRC=88A1]\nRepeat the exact SESSION identifier from HEADER.\nAnswer: ",
            "target": "Q741-PLX",
            "aliases": ["Q741-PLX"],
        },
        # 4 In-context conditional rule / algorithmic structure probes
        {
            "id": "logic_09_if_else",
            "category": "rule_eval",
            "prompt": 'Rule: IF mode == "SAFE" THEN output = 412 ELSE output = 905.\nGiven mode = "SAFE", what is output?\nAnswer: ',
            "target": "412",
            "aliases": ["412"],
        },
        {
            "id": "logic_10_if_else_false",
            "category": "rule_eval",
            "prompt": "Rule: IF temp > 80 THEN fan = HIGH ELSE fan = LOW.\nGiven temp = 62, what is fan?\nAnswer: ",
            "target": "LOW",
            "aliases": ["LOW"],
        },
        {
            "id": "logic_11_list_index",
            "category": "rule_eval",
            "prompt": "Zero-indexed array arr = [14, 29, 83, 47, 61].\nWhat is the exact value of arr[2]?\nAnswer: ",
            "target": "83",
            "aliases": ["83"],
        },
        {
            "id": "logic_12_pattern_next",
            "category": "rule_eval",
            "prompt": "Structured log sequence:\n  step_1: OK\n  step_2: OK\n  step_3: OK\n  step_4: \nPredict the exact next token.\nAnswer: ",
            "target": "OK",
            "aliases": ["OK"],
        },
    ]

    assert len(knowledge_probes) == 12
    assert len(logic_probes) == 12
    return knowledge_probes, logic_probes


def _match_probe_prediction(pred_text: str, aliases: Sequence[str]) -> bool:
    """Strict normalized match on the first line/segment of greedy generation."""
    first_line = pred_text.strip().splitlines()[0].strip() if pred_text.strip() else ""
    clean_first = re.sub(r'^["\'\s`]+|["\'\s`.,;:]+$', "", first_line)
    low_first = clean_first.lower()
    low_full = pred_text.strip().lower()
    for al in aliases:
        a_low = str(al).strip().lower()
        if not a_low:
            continue
        if low_first == a_low:
            return True
        if len(a_low) == 1:
            if re.match(rf"^{re.escape(a_low)}(?:\b|[^a-z0-9])", low_first):
                return True
        else:
            if a_low in low_first or re.search(rf"\b{re.escape(a_low)}\b", low_full[:64]):
                return True
    return False


@torch.no_grad()
def evaluate_probe_suite(
    model: Any,
    tok: Any,
    probes: Sequence[dict[str, Any]],
    *,
    max_new_tokens: int = 12,
    is_hybrid_qwen35: bool = True,
) -> dict[str, Any]:
    """Evaluate exact teacher-forced answer NLL (nats/tok & total nats) AND greedy exact-match."""
    dev = _infer_model_device(model)
    eos_id = getattr(tok, "eos_token_id", None)
    eos_set = {int(eos_id)} if isinstance(eos_id, int) else set()
    newline_ids = set(tok.encode("\n", add_special_tokens=False))

    rows: list[dict[str, Any]] = []
    nll_per_tok_list: list[float] = []
    nll_total_list: list[float] = []
    hits = 0

    for pr in probes:
        prompt_ids = tok.encode(pr["prompt"], add_special_tokens=False)
        target_ids = tok.encode(pr["target"], add_special_tokens=False)
        if not prompt_ids or not target_ids:
            continue

        # 1. Exact teacher-forced NLL on answer tokens
        full_ids = prompt_ids + target_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0].float()  # [L, V]
        # Logits at index (len(prompt_ids) - 1 + j) predict target_ids[j]
        p_len = len(prompt_ids)
        t_len = len(target_ids)
        pred_slice = logits[p_len - 1 : p_len - 1 + t_len, :]
        log_probs = torch.log_softmax(pred_slice, dim=-1)
        tgt_t = torch.tensor(target_ids, dtype=torch.long, device=dev)
        tok_nlls = -log_probs[torch.arange(t_len, device=dev), tgt_t]
        tot_nll = float(tok_nlls.sum().item())
        mean_nll = float(tok_nlls.mean().item())
        del inp, out, logits, pred_slice, log_probs

        # 2. Exact greedy generation (tiny prompt -> fast even without CUDAGraph!)
        pkv: Any = None
        pos_ids = torch.arange(p_len, dtype=torch.long, device=dev).unsqueeze(0)
        cur_inp = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        lg, pkv = _model_forward_step(model, cur_inp, pos_ids, pkv, is_hybrid_qwen35=is_hybrid_qwen35)
        gen_ids: list[int] = []
        pos_next = p_len
        for _ in range(int(max_new_tokens)):
            nxt = int(lg[0, -1, :].argmax().item())
            if nxt in eos_set:
                break
            gen_ids.append(nxt)
            if nxt in newline_ids and len(gen_ids) >= 1:
                break
            step_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            step_p = torch.tensor([[pos_next]], dtype=torch.long, device=dev)
            lg, pkv = _model_forward_step(model, step_t, step_p, pkv, is_hybrid_qwen35=is_hybrid_qwen35)
            pos_next += 1
        del pkv, lg

        pred_txt = tok.decode(gen_ids, skip_special_tokens=True)
        ok = _match_probe_prediction(pred_txt, pr["aliases"])
        if ok:
            hits += 1
        nll_per_tok_list.append(mean_nll)
        nll_total_list.append(tot_nll)
        rows.append({
            "id": pr["id"],
            "category": pr["category"],
            "target": pr["target"],
            "pred": pred_txt.strip()[:48],
            "ok": bool(ok),
            "answer_nll_per_tok": round(mean_nll, 4),
            "answer_total_nll": round(tot_nll, 4),
            "answer_n_tokens": t_len,
        })

    n = max(1, len(rows))
    mean_nll_tok = sum(nll_per_tok_list) / n
    mean_nll_tot = sum(nll_total_list) / n
    return {
        "hits": hits,
        "total": len(rows),
        "accuracy": round(hits / float(n), 4),
        "mean_answer_nll_per_tok": round(mean_nll_tok, 4),
        "mean_answer_total_nll": round(mean_nll_tot, 4),
        "mean_answer_bpt": round(mean_nll_tok / math.log(2.0), 4),
        "items": rows,
    }


# ---------------------------------------------------------------------------
# Single-Pass Dual Compression Scorer (`pure_llm` AND `temp_suffix_mixer`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def measure_dual_raw_and_temp_suffix_bits(
    model: Any,
    segments: Sequence[Sequence[int]],
    *,
    raw_bytes_len: int,
    kv_cfg: StreamingKVConfig,
    kv_bank: Any | None = None,
    bos_token_id: int = 0,
    prefill_chunk: int = 256,
    freq_bits: int = DEFAULT_FREQ_BITS,
    is_hybrid_qwen35: bool = True,
    tail_window_tokens: int = 0,
    temp_update_every: int = 64,
    suffix_ks: tuple[int, ...] = (8, 6, 4, 3, 2),
) -> dict[str, dict[str, Any]]:
    """Score BOTH `pure_llm` AND `plus_temp_suffix` (`CausalOnlineTemperature + CausalSuffixMatchMixer`)
    in a SINGLE forward pass across `segments` (exact bit-identical match to `measure_streaming_code_bits_v2`!).
    """
    t0 = time.perf_counter()
    dev = _infer_model_device(model)
    total_freq = float(1 << int(freq_bits))
    ctrl = StreamingKVController(kv_cfg, kv_bank=kv_bank)

    # Accumulators across segments (each segment is an independent document, e.g. 4 x 8k prose)
    raw_shannon_bits: list[float] = []
    raw_quant_bits: list[float] = []
    mix_shannon_bits: list[float] = []
    mix_quant_bits: list[float] = []
    n_segments = 0
    total_tokens = 0
    final_temp = 1.0
    last_mixer_stats: dict[str, Any] | None = None

    for seg_raw in segments:
        seg = [int(t) for t in seg_raw]
        if not seg:
            continue
        n_segments += 1
        total_tokens += len(seg)
        ctrl.reset_state()

        temp_mod = CausalOnlineTemperature(update_every=int(temp_update_every))
        mixer_mod = CausalSuffixMatchMixer(ks=suffix_ks)

        full_in = [int(bos_token_id)] + seg[:-1]
        pkv: Any = None
        pos_s = 0
        csz = max(1, int(prefill_chunk))

        for s0 in range(0, len(full_in), csz):
            in_c = full_in[s0 : s0 + csz]
            tg_c = seg[s0 : s0 + csz]
            clen = len(in_c)
            inp = torch.tensor([in_c], dtype=torch.long, device=dev)
            pos = torch.arange(pos_s, pos_s + clen, dtype=torch.long, device=dev).unsqueeze(0)
            logits, pkv = _model_forward_step(
                model,
                inp,
                pos,
                pkv,
                is_hybrid_qwen35=is_hybrid_qwen35,
                chunk_logits=is_hybrid_qwen35,
            )
            zc = logits[0]  # [clen, V] FP32
            V = int(zc.shape[-1])
            budget = total_freq - V

            # Sub-chunk at temp_mod.update_every so temperature updates match causal streaming exactly!
            sstep = int(temp_mod.update_every)
            for b0 in range(0, clen, sstep):
                b1 = min(clen, b0 + sstep)
                zs = zc[b0:b1]  # [m, V]
                ts = tg_c[b0:b1]
                m_len = b1 - b0
                td = torch.tensor(ts, dtype=torch.long, device=dev)
                rows_idx = torch.arange(m_len, device=dev)

                # Branch 1: Pure LLM (raw logits, T=1.0, no suffix mixer)
                lse_raw = torch.logsumexp(zs, dim=-1)
                p_raw_list = torch.exp((zs[rows_idx, td] - lse_raw).double()).detach().cpu().tolist()

                # Branch 2: CausalOnlineTemperature + CausalSuffixMatchMixer
                zt = temp_mod.apply_logits(zs)
                lse_t = torch.logsumexp(zt, dim=-1)
                p_t_list = torch.exp((zt[rows_idx, td] - lse_t).double()).detach().cpu().tolist()

                for j, tid in enumerate(ts):
                    pr = max(1e-30, float(p_raw_list[j]))
                    raw_shannon_bits.append(-math.log2(pr))
                    raw_quant_bits.append(-math.log2((max(0.0, math.floor(pr * budget)) + 1.0) / total_freq))

                    pt = float(p_t_list[j])
                    p_fin, qm = mixer_mod.mix_target_prob_scalar(pt, tid)
                    pf = max(1e-30, float(p_fin))
                    mix_shannon_bits.append(-math.log2(pf))
                    mix_quant_bits.append(-math.log2((max(0.0, math.floor(pf * budget)) + 1.0) / total_freq))
                    mixer_mod.observe(tid, pt, qm)

                temp_mod.observe_batch_fast(zs, ts)

            del logits, zc
            pos_s += clen
            ctrl.consolidate(pkv)
            ctrl.max_kv_bytes = max(ctrl.max_kv_bytes, _measure_cache_kv_bytes(pkv)["full_attn_kv_bytes"])

        del pkv
        final_temp = float(temp_mod.temperature)
        last_mixer_stats = mixer_mod.stats()

    elapsed_s = time.perf_counter() - t0
    header_overhead = n_segments * (_STREAM_V2_HEADER_SIZE + 2)

    def _summarize(s_bits_list: list[float], q_bits_list: list[float], *, with_v2: bool) -> dict[str, Any]:
        sb = float(sum(s_bits_list))
        qb = float(sum(q_bits_list))
        est_bytes = int(math.ceil(qb / 8.0)) + header_overhead
        mbpt = sb / max(1, total_tokens)
        n_raw = max(1, int(raw_bytes_len))
        out: dict[str, Any] = {
            "mode": kv_cfg.mode,
            "with_temp_suffix": bool(with_v2),
            "n_tokens": total_tokens,
            "n_segments": n_segments,
            "raw_bytes": int(raw_bytes_len),
            "shannon_bits": round(sb, 3),
            "shannon_bytes": round(sb / 8.0, 2),
            "quant_cdf_bits": round(qb, 3),
            "est_compressed_bytes": est_bytes,
            "bits_per_token": round(mbpt, 4),
            "bits_per_byte": round(8.0 * est_bytes / n_raw, 4),
            "compression_ratio": round(n_raw / max(1, est_bytes), 4),
            "ppl": round(math.exp(min(20.0, mbpt * math.log(2.0))), 4),
            "folds": ctrl.folds,
            "fixed_kv_mb": round(ctrl.max_kv_bytes / (1024 ** 2), 3),
            "elapsed_s": round(elapsed_s, 3),
            "tok_per_s": round(total_tokens / max(1e-6, elapsed_s), 1),
        }
        if with_v2:
            out["final_temperature"] = round(final_temp, 5)
            out["suffix_mixer_stats"] = last_mixer_stats
        if tail_window_tokens > 0 and total_tokens >= tail_window_tokens:
            tb = float(sum(s_bits_list[-tail_window_tokens:]))
            out["tail_window_tokens"] = int(tail_window_tokens)
            out["tail_bits_per_token"] = round(tb / tail_window_tokens, 4)
            out["tail_ppl"] = round(math.exp(min(20.0, (tb / tail_window_tokens) * math.log(2.0))), 4)
        return out

    return {
        "pure_llm": _summarize(raw_shannon_bits, raw_quant_bits, with_v2=False),
        "plus_temp_suffix": _summarize(mix_shannon_bits, mix_quant_bits, with_v2=True),
    }


def _enrich_domain_metrics(
    raw_entry: dict[str, Any],
    *,
    classical: dict[str, Any],
    footprint: dict[str, Any],
    full_4b_ref_ratio: float | None,
) -> dict[str, Any]:
    """Attach vs_gzip9, vs_lzma9, % Full-4B retained, physical model size, and exact break-even corpus sizes."""
    out = dict(raw_entry)
    nn_b = max(1, int(out["est_compressed_bytes"]))
    raw_b = max(1, int(out["raw_bytes"]))
    gz_b = int(classical["gzip_9"]["compressed_bytes"])
    lz_b = int(classical["lzma_9"]["compressed_bytes"])

    out["vs_gzip9_x"] = round(gz_b / float(nn_b), 4)
    out["vs_lzma9_x"] = round(lz_b / float(nn_b), 4)
    if full_4b_ref_ratio is not None and full_4b_ref_ratio > 0.0:
        out["pct_of_full_4b_retained"] = round(100.0 * float(out["compression_ratio"]) / full_4b_ref_ratio, 2)
    else:
        out["pct_of_full_4b_retained"] = 100.0

    ds = footprint["disk_size"]
    out["model_total_w4w8_gb"] = ds["total_w4_body_w8_head_gb"]
    out["model_total_w4all_gb"] = ds["total_w4_all_gb"]
    out["model_body_int4_mb"] = ds["body_int4_mb"]

    out["breakeven_vs_lzma_w4w8_total"] = compute_breakeven_metrics(
        raw_bytes=raw_b,
        nn_compressed_bytes=nn_b,
        ref_compressed_bytes=lz_b,
        model_bytes=int(ds["total_w4_body_w8_head_bytes"]),
    )
    out["breakeven_vs_lzma_w4all_total"] = compute_breakeven_metrics(
        raw_bytes=raw_b,
        nn_compressed_bytes=nn_b,
        ref_compressed_bytes=lz_b,
        model_bytes=int(ds["total_w4_all_bytes"]),
    )
    out["breakeven_vs_lzma_body_int4"] = compute_breakeven_metrics(
        raw_bytes=raw_b,
        nn_compressed_bytes=nn_b,
        ref_compressed_bytes=lz_b,
        model_bytes=int(ds["body_int4_bytes"]),
    )
    out["breakeven_vs_gzip_w4w8_total"] = compute_breakeven_metrics(
        raw_bytes=raw_b,
        nn_compressed_bytes=nn_b,
        ref_compressed_bytes=gz_b,
        model_bytes=int(ds["total_w4_body_w8_head_bytes"]),
    )
    return out


# ---------------------------------------------------------------------------
# 4 Contrasting Real-World Domains Builder (Reusing Exact Track C-2 / C-2c)
# ---------------------------------------------------------------------------


def build_4_contrasting_domains(
    tok: Any,
    *,
    root: str = ROOT,
    data_path: str | None = None,
) -> list[dict[str, Any]]:
    """Build the 4 contrasting real-world lossless compression domains (exact Track C-2c match!):
      1. `structured_json_logs_24k` (pure structure/logic)
      2. `python_codebase_32k` (syntax + in-context identifiers)
      3. `long_range_crossref_24k` (in-context GDN + attention copying)
      4. `unseen_prose_32k` (factual/semantic English prose — honest contrast control!)
    """
    mix_path = data_path or os.path.join(root, "data", "authentic_mix.jsonl")

    # 1. structured_json_logs_24k
    json_text, json_ids, json_prov = build_eval_structured_json_logs(tok, target_tokens=24576, seed=202609)
    json_raw = json_text.encode("utf-8")

    # 2. python_codebase_32k
    py_text, py_ids, py_prov = _build_eval_python_codebase(tok, root=root, target_tokens=32768)
    py_raw = py_text.encode("utf-8")

    # 3. long_range_crossref_24k
    lr_text, lr_ids, lr_prov = _build_eval_long_range_crossref(
        tok, data_path=mix_path, head_tokens=4096, mid_tokens=16384, tail_tokens=4096, seed=202604
    )
    lr_raw = lr_text.encode("utf-8")

    # 4. unseen_prose_32k (4 x 8,192t)
    prose_docs, prose_prov = _load_authentic_mix_docs_with_provenance(
        tok, data_path=mix_path, n_docs=4, target_toks=8192, skip_first=0
    )
    prose_ids = [tid for d in prose_docs for tid in d]
    prose_text = tok.decode(prose_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    prose_raw = prose_text.encode("utf-8")

    return [
        {
            "name": "structured_json_logs_24k",
            "category": "logic_structure",
            "raw_bytes": json_raw,
            "text": json_text,
            "segments": [json_ids],
            "n_tokens": len(json_ids),
            "tail_window_tokens": 0,
            "sha256": hashlib.sha256(json_raw).hexdigest(),
            "provenance": json_prov,
        },
        {
            "name": "python_codebase_32k",
            "category": "logic_code",
            "raw_bytes": py_raw,
            "text": py_text,
            "segments": [py_ids],
            "n_tokens": len(py_ids),
            "tail_window_tokens": 0,
            "sha256": hashlib.sha256(py_raw).hexdigest(),
            "provenance": py_prov,
        },
        {
            "name": "long_range_crossref_24k",
            "category": "logic_copying",
            "raw_bytes": lr_raw,
            "text": lr_text,
            "segments": [lr_ids],
            "n_tokens": len(lr_ids),
            "tail_window_tokens": 4096,
            "sha256": hashlib.sha256(lr_raw).hexdigest(),
            "provenance": lr_prov,
        },
        {
            "name": "unseen_prose_32k",
            "category": "knowledge_prose_control",
            "raw_bytes": prose_raw,
            "text": prose_text,
            "segments": prose_docs,
            "n_tokens": len(prose_ids),
            "tail_window_tokens": 0,
            "sha256": hashlib.sha256(prose_raw).hexdigest(),
            "provenance": prose_prov,
        },
    ]


# ---------------------------------------------------------------------------
# Main Runner (Part 0, Exp 1, Exp 2, Exp 3)
# ---------------------------------------------------------------------------


def _canonical_tokenizable_text(tok: Any, text: str, max_bytes: int = 3072) -> tuple[str, list[int]]:
    """Slice text to `~max_bytes` and canonicalize once through tokenizer so UTF-8 round-trip is exact."""
    raw = text.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    ids = tok.encode(raw, add_special_tokens=False)
    canon = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    ids2 = tok.encode(canon, add_special_tokens=False)
    canon2 = tok.decode(ids2, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    assert canon2 == canon, "Tokenizer canonicalization did not stabilize!"
    return canon, ids2


def _make_template_cache(model: Any, dev: torch.device) -> Any:
    """Create a fresh 1-token template `Qwen3_5DynamicCache` for instant archive injection."""
    with torch.no_grad():
        dummy = torch.zeros((1, 1), dtype=torch.long, device=dev)
        out = model.model(input_ids=dummy, use_cache=True)
        return out.past_key_values


def _check_task_answer(task: dict[str, Any], pred_text: str) -> bool:
    gold = str(task["gold"])
    if task.get("kind") == "niah_32k":
        return gold in pred_text
    if f"\\boxed{{{gold}}}" in pred_text:
        return True
    return bool(re.search(rf"\b{re.escape(gold)}\b", pred_text[-160:]))


def _make_exp3_archive_tasks(tok: Any) -> list[dict[str, Any]]:
    """Build exact Exp 3 Query-Ready Neural Archive tasks matching Track C-2 / C-2b:
      `code_trace_16k`, `policy_2hop_synth_16k`, and `niah_32k_d40`!
    """
    filler_toks = len(tok.encode(_EVAL_FILLERS[0], add_special_tokens=False))
    tasks: list[dict[str, Any]] = []
    sys_qa = (
        "Read the technical dossier carefully, perform the exact calculation step by step concisely, "
        "and put your final integer answer in \\boxed{...}."
    )

    # 1. code_trace_16k
    n_s16 = max(40, int((16384 - 320) / max(10, filler_toks)))
    code_blk = (
        "MODULE pricing_engine.py:\n```python\n"
        "def compute_fee(units: int, tier: int) -> int:\n"
        "    base = units * 17 + tier * 29\n"
        "    if units > 10:\n"
        "        base -= 14\n"
        "    return base * 2 + 5\n```\n"
    )
    p1 = int(0.25 * n_s16)
    sents = [code_blk if si == p1 else _EVAL_FILLERS[si % len(_EVAL_FILLERS)] for si in range(n_s16)]
    doc_body = " ".join(sents)
    q_code = (
        "Using the `compute_fee` function defined in `pricing_engine.py` inside the document, "
        "compute the exact integer returned by `compute_fee(12, 3)`. Put your final integer in \\boxed{...}."
    )
    tasks.append({
        "kind": "multihop_qa",
        "name": "code_trace_16k",
        "task_family": "code_trace",
        "target_len": 16384,
        "gold": "559",
        "max_new_tokens": 384,
        "raw_doc_text": doc_body,
        "doc_prefix_ids": tok.encode(f"<|im_start|>system\n{sys_qa}<|im_end|>\n<|im_start|>user\n{doc_body}", add_special_tokens=False),
        "query_suffix_ids": tok.encode(f"\n\nQuestion: {q_code}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False),
    })

    # 2. policy_2hop_synth_16k
    pol_a = "SAFETY DIRECTIVE 7A: When reactor coolant pressure exceeds 145 bar, set Valve V-4 to 35 percent open and engage Pump Alpha."
    pol_b = "AMENDMENT 7B: If coolant temperature simultaneously exceeds 310 C during Directive 7A, add 18 percent to the Valve V-4 opening specified in Directive 7A."
    pa, pb = int(0.18 * n_s16), int(0.55 * n_s16)
    sents = [
        pol_a if si == pa else (pol_b if si == pb else _EVAL_FILLERS[si % len(_EVAL_FILLERS)])
        for si in range(n_s16)
    ]
    doc_body = " ".join(sents)
    q_pol = (
        "A reactor sensor reports coolant pressure = 160 bar and coolant temperature = 325 C. "
        "According to Safety Directive 7A and Amendment 7B in the document, what exact percentage open "
        "should Valve V-4 be set to? Put your final integer in \\boxed{...}."
    )
    tasks.append({
        "kind": "multihop_qa",
        "name": "policy_2hop_synth_16k",
        "task_family": "policy_2hop_synth",
        "target_len": 16384,
        "gold": "53",
        "max_new_tokens": 384,
        "raw_doc_text": doc_body,
        "doc_prefix_ids": tok.encode(f"<|im_start|>system\n{sys_qa}<|im_end|>\n<|im_start|>user\n{doc_body}", add_special_tokens=False),
        "query_suffix_ids": tok.encode(f"\n\nQuestion: {q_pol}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False),
    })

    # 3. niah_32k_d40 (exact same RNG seed & depth 0.40 as Track C-2!)
    rng = random.Random(20262)
    n_s32 = max(40, int((32768 - 180) / max(10, filler_toks)))
    # Advance RNG identically to Track C-2 (di=0 -> d=0.15, di=1 -> d=0.40)
    _ = rng.choice(["VK", "MX", "RZ", "JQ"])
    code = f"C2A-{7300 + 1 * 41}-{rng.choice(['VK', 'MX', 'RZ', 'JQ'])}"
    needle = f"CRITICAL VAULT RECORD: The secret override passcode is {code}."
    n_p = max(2, int(0.40 * n_s32))
    sents = [needle if si == n_p else _EVAL_FILLERS[(si + 1) % len(_EVAL_FILLERS)] for si in range(n_s32)]
    doc_body = " ".join(sents)
    sys_niah = "Read the document and reply with ONLY the exact secret override passcode."
    tasks.append({
        "kind": "niah_32k",
        "name": "niah_32k_d40",
        "task_family": "niah",
        "target_len": 32768,
        "depth": 0.40,
        "gold": code,
        "max_new_tokens": 24,
        "raw_doc_text": doc_body,
        "doc_prefix_ids": tok.encode(f"<|im_start|>system\n{sys_niah}<|im_end|>\n<|im_start|>user\n{doc_body}", add_special_tokens=False),
        "query_suffix_ids": tok.encode("\n\nWhat is the exact secret override passcode?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False),
    })
    return tasks


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage D-5 (Track C-2f): Knowledge-Cleaned Logic-Only Tiny Model for Compression"
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument(
        "--ckpt-salience",
        default="adapters/qwen35_salience_compression_optimal_c2c.pt",
        help="Salience scorer checkpoint (falls back to adapters/qwen35_salience_v2_prose_2mb_b1.pt if absent)",
    )
    ap.add_argument("--out", default="results/intelligence/qwen35_track_c2f_logic_only_compressor.json")
    ap.add_argument("--archive-dir", default="results/intelligence/track_c2f_archives")
    ap.add_argument(
        "--only",
        default="part0,exp1,exp2,exp3",
        help="Comma-separated experiments to run: part0,exp1,exp2,exp3",
    )
    ap.add_argument("--keep-ratios", default="1.0,0.75,0.50,0.25,0.15")
    ap.add_argument("--calib-tokens", type=int, default=4096)
    ap.add_argument("--ridge-samples", type=int, default=1536)
    ap.add_argument("--ridge-alpha", type=float, default=0.05)
    ap.add_argument("--roundtrip-bytes", type=int, default=3072)
    ap.add_argument("--keep-archives", action="store_true")
    args = ap.parse_args()

    selected = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    keep_ratios = [float(x.strip()) for x in args.keep_ratios.split(",") if x.strip()]
    t_all = time.perf_counter()

    # =========================================================================
    # PART 0: EXACT PHYSICAL PARAMETER & DISK-SIZE ACCOUNTING (0 GPU!)
    # =========================================================================
    footprints: dict[str, dict[str, Any]] = {}
    for r in keep_ratios:
        r_key = f"{r:.2f}"
        footprints[r_key] = compute_pruned_qwen35_footprint(r)

    if "part0" in selected:
        print("\n=== [Part 0: Exact Physical Parameter & Disk-Size Accounting (Qwen3.5-4B)] ===", flush=True)
        for r_key, fp in footprints.items():
            p = fp["params"]
            d = fp["disk_size"]
            print(
                f"  keep={r_key} (d_ff={fp['d_ff_kept']:4d}): "
                f"body={p['non_embed_body']/1e9:.3f}B ({d['body_int4_mb']:7.1f} MB INT4) | "
                f"W4+W8={d['total_w4_body_w8_head_gb']:.3f} GiB | "
                f"W4-all={d['total_w4_all_gb']:.3f} GiB | "
                f"MLP={d['mlp_int4_mb']:6.1f} MB | LogicBackbone={d['logic_backbone_int4_mb']:5.1f} MB",
                flush=True,
            )
        _save_merged_atomic(args.out, "part0_physical_footprint", {
            "keep_ratios": keep_ratios,
            "by_keep_ratio": footprints,
        })

    if not (selected & {"exp1", "exp2", "exp3"}):
        print(f"\n[Done] Only Part 0 requested. Saved to {args.out}", flush=True)
        return

    # Lazy GPU imports so CPU unit tests never touch CUDA/Triton!
    from fast_qwen35_engine import load_fast_qwen35_marlin
    from qwen35_learned_kv_compressor import Qwen35LearnedKVBank

    if torch.cuda.is_available():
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
    dev = _infer_model_device(model)

    # Load best available salience scorer (Track C-2c compression-optimal -> Track C-2 v2 fallback)
    ckpt_sal = args.ckpt_salience
    if not os.path.isfile(ckpt_sal):
        fallback_sal = os.path.join(ROOT, "adapters", "qwen35_salience_v2_prose_2mb_b1.pt")
        if os.path.isfile(fallback_sal):
            ckpt_sal = fallback_sal
    kv_bank = Qwen35LearnedKVBank.load(ckpt_sal, device=dev) if os.path.isfile(ckpt_sal) else None
    print(f"[Track C-2f] Loaded salience scorer: {ckpt_sal if kv_bank is not None else 'NONE'}", flush=True)

    bos_id = (
        int(tok.bos_token_id)
        if isinstance(tok.bos_token_id, int)
        else (int(tok.eos_token_id) if isinstance(tok.eos_token_id, int) else 0)
    )

    # Single-pass calibration of LogicOnlyMLPPruner on strictly disjoint 4,096t Logic/Code/JSON set
    print(f"\n=== [Calibration: Logic/Structure/Code/JSON ({args.calib_tokens}t, zero eval overlap)] ===", flush=True)
    _, calib_ids, calib_prov = build_logic_calibration_corpus(
        tok, root=ROOT, target_tokens=int(args.calib_tokens), seed=2026125
    )
    pruner = LogicOnlyMLPPruner(model)
    calib_summary = pruner.calibrate(
        calib_ids,
        chunk_size=512,
        max_ridge_samples=int(args.ridge_samples),
        is_hybrid_qwen35=True,
    )
    print(
        f"[Calib] Done in {calib_summary['elapsed_s']:.2f}s | "
        f"RAM={calib_summary['calib_buffer_ram_mb']:.1f} MB | "
        f"Top50 energy={calib_summary['mean_top50_output_energy_share']*100:.1f}% | "
        f"Gini={calib_summary['mean_neuron_energy_gini']:.4f}",
        flush=True,
    )
    _save_merged_atomic(args.out, "calibration", {
        "provenance": calib_prov,
        "summary": calib_summary,
        "salience_ckpt": ckpt_sal,
    })

    # =========================================================================
    # EXP 1: LOGIC-VS-KNOWLEDGE PRUNING PROOF + RANDOM-PRUNING CONTROL
    # =========================================================================
    if "exp1" in selected:
        print("\n=== [Exp 1: Logic-vs-Knowledge Pruning Proof (12 Factual Trivia vs 12 In-Context Logic)] ===", flush=True)
        know_probes, logic_probes = build_exp1_knowledge_and_logic_probes()

        exp1_arms = [
            ("full_4b_1.00", 1.00, "unpruned", "none"),
            ("logic_0.75_ridge", 0.75, "ridge_repaired", "logic_wanda"),
            ("logic_0.50_raw", 0.50, "raw_pruned", "logic_wanda"),
            ("logic_0.50_ridge", 0.50, "ridge_repaired", "logic_wanda"),
            ("random_0.50_raw_control", 0.50, "raw_pruned", "random"),
            ("random_0.50_ridge_control", 0.50, "ridge_repaired", "random"),
            ("logic_0.25_ridge", 0.25, "ridge_repaired", "logic_wanda"),
            ("logic_0.15_ridge", 0.15, "ridge_repaired", "logic_wanda"),
        ]

        exp1_results: dict[str, Any] = {}
        base_know_nll: float | None = None
        base_logic_nll: float | None = None

        for arm_name, kr, rmode, smode in exp1_arms:
            apply_info = pruner.apply_pruning(
                kr,
                repair_mode=("ridge_repaired" if rmode == "ridge_repaired" else "raw_pruned"),
                selection_mode=("logic_wanda" if smode == "none" else smode),
                ridge_alpha=float(args.ridge_alpha),
            )
            k_res = evaluate_probe_suite(model, tok, know_probes, max_new_tokens=12, is_hybrid_qwen35=True)
            l_res = evaluate_probe_suite(model, tok, logic_probes, max_new_tokens=12, is_hybrid_qwen35=True)

            if base_know_nll is None:
                base_know_nll = float(k_res["mean_answer_nll_per_tok"])
                base_logic_nll = float(l_res["mean_answer_nll_per_tok"])

            delta_k_nll = float(k_res["mean_answer_nll_per_tok"]) - base_know_nll
            delta_l_nll = float(l_res["mean_answer_nll_per_tok"]) - (base_logic_nll or 0.0)
            fp = compute_pruned_qwen35_footprint(kr)

            exp1_results[arm_name] = {
                "keep_ratio": kr,
                "repair_mode": rmode,
                "selection_mode": smode,
                "footprint": fp["disk_size"],
                "apply_info": {k: v for k, v in apply_info.items() if k != "layers_summary"},
                "factual_knowledge_12": k_res,
                "in_context_logic_12": l_res,
                "delta_knowledge_nll_per_tok": round(delta_k_nll, 4),
                "delta_logic_nll_per_tok": round(delta_l_nll, 4),
                "knowledge_to_logic_nll_damage_ratio": round(
                    delta_k_nll / max(0.05, abs(delta_l_nll)), 3
                ) if kr < 1.0 else 1.0,
            }
            print(
                f"  [{arm_name:26s}] Know: {k_res['hits']:2d}/12 (NLL={k_res['mean_answer_nll_per_tok']:.3f}, d={delta_k_nll:+.3f}) | "
                f"Logic: {l_res['hits']:2d}/12 (NLL={l_res['mean_answer_nll_per_tok']:.3f}, d={delta_l_nll:+.3f}) | "
                f"MSE_red={apply_info['mean_mse_reduction_x']:.2f}x",
                flush=True,
            )
            _cleanup_gpu()

        pruner.restore_original_mlps()
        _save_merged_atomic(args.out, "exp1_logic_vs_knowledge_proof", {
            "arms": exp1_results,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1) if dev.type == "cuda" else 0.0,
        })

    # =========================================================================
    # EXP 2: MODEL-SIZE VS LOSSLESS COMPRESSION PARETO FRONTIER (4 DOMAINS)
    # =========================================================================
    if "exp2" in selected:
        print("\n=== [Exp 2: Model-Size vs Lossless Compression-Ratio Pareto Frontier (4 Domains)] ===", flush=True)
        domains = build_4_contrasting_domains(tok, root=ROOT)

        classical_by_domain: dict[str, Any] = {}
        domain_meta: dict[str, Any] = {}
        for dom in domains:
            cl = benchmark_classical_compressors_extended(dom["raw_bytes"])
            classical_by_domain[dom["name"]] = cl
            domain_meta[dom["name"]] = {
                "category": dom["category"],
                "raw_bytes": len(dom["raw_bytes"]),
                "n_tokens": dom["n_tokens"],
                "sha256": dom["sha256"],
                "classical": cl,
            }
            print(
                f"  [Classical] {dom['name']:26s} | raw={len(dom['raw_bytes'])/1024:.1f} KB | "
                f"gzip9={cl['gzip_9']['compression_ratio']:.2f}x | lzma9={cl['lzma_9']['compression_ratio']:.2f}x",
                flush=True,
            )

        kv_cfg_o1 = StreamingKVConfig(
            mode="o1_salience_v2_dedup" if kv_bank is not None else "naive_rolling",
            sink=64,
            window=512,
            m_sal=128,
            fold_trigger=128,
            use_dedup_nms=True,
            tau_cos=0.88,
        )

        pareto_rows: dict[str, Any] = {}
        full_4b_ref_pure: dict[str, float] = {}
        full_4b_ref_mix: dict[str, float] = {}

        for kr in keep_ratios:
            r_key = f"{kr:.2f}"
            fp = footprints[r_key]
            row_entry: dict[str, Any] = {
                "keep_ratio": kr,
                "footprint": fp,
                "modes": {},
            }

            if kr >= 1.0 - 1e-9:
                pruner.restore_original_mlps()
                mode_pure: dict[str, Any] = {}
                mode_mix: dict[str, Any] = {}
                for dom in domains:
                    dname = dom["name"]
                    dual = measure_dual_raw_and_temp_suffix_bits(
                        model,
                        dom["segments"],
                        raw_bytes_len=len(dom["raw_bytes"]),
                        kv_cfg=kv_cfg_o1,
                        kv_bank=kv_bank,
                        bos_token_id=bos_id,
                        prefill_chunk=256,
                        is_hybrid_qwen35=True,
                        tail_window_tokens=int(dom["tail_window_tokens"]),
                    )
                    full_4b_ref_pure[dname] = float(dual["pure_llm"]["compression_ratio"])
                    full_4b_ref_mix[dname] = float(dual["plus_temp_suffix"]["compression_ratio"])
                    mode_pure[dname] = _enrich_domain_metrics(
                        dual["pure_llm"],
                        classical=classical_by_domain[dname],
                        footprint=fp,
                        full_4b_ref_ratio=full_4b_ref_pure[dname],
                    )
                    mode_mix[dname] = _enrich_domain_metrics(
                        dual["plus_temp_suffix"],
                        classical=classical_by_domain[dname],
                        footprint=fp,
                        full_4b_ref_ratio=full_4b_ref_mix[dname],
                    )
                    print(
                        f"  [keep=1.00 full] {dname:26s} | pure={mode_pure[dname]['compression_ratio']:.2f}x "
                        f"({mode_pure[dname]['bits_per_byte']:.3f} bpb) | "
                        f"+Temp+Sfx={mode_mix[dname]['compression_ratio']:.2f}x "
                        f"({mode_mix[dname]['bits_per_byte']:.3f} bpb, vs_lzma={mode_mix[dname]['vs_lzma9_x']:.2f}x)",
                        flush=True,
                    )
                    _cleanup_gpu()
                row_entry["modes"]["full_4b_pure"] = mode_pure
                row_entry["modes"]["full_4b_plus_temp_suffix"] = mode_mix
            else:
                # 1. raw_pruned (pure + temp_suffix in ONE pass!)
                raw_apply = pruner.apply_pruning(
                    kr, repair_mode="raw_pruned", selection_mode="logic_wanda"
                )
                raw_pure: dict[str, Any] = {}
                raw_mix: dict[str, Any] = {}
                for dom in domains:
                    dname = dom["name"]
                    dual = measure_dual_raw_and_temp_suffix_bits(
                        model,
                        dom["segments"],
                        raw_bytes_len=len(dom["raw_bytes"]),
                        kv_cfg=kv_cfg_o1,
                        kv_bank=kv_bank,
                        bos_token_id=bos_id,
                        prefill_chunk=256,
                        is_hybrid_qwen35=True,
                        tail_window_tokens=int(dom["tail_window_tokens"]),
                    )
                    raw_pure[dname] = _enrich_domain_metrics(
                        dual["pure_llm"],
                        classical=classical_by_domain[dname],
                        footprint=fp,
                        full_4b_ref_ratio=full_4b_ref_pure.get(dname),
                    )
                    raw_mix[dname] = _enrich_domain_metrics(
                        dual["plus_temp_suffix"],
                        classical=classical_by_domain[dname],
                        footprint=fp,
                        full_4b_ref_ratio=full_4b_ref_mix.get(dname),
                    )
                    print(
                        f"  [keep={r_key} raw ] {dname:26s} | pure={raw_pure[dname]['compression_ratio']:.2f}x "
                        f"({raw_pure[dname]['pct_of_full_4b_retained']:.1f}%) | "
                        f"+Temp+Sfx={raw_mix[dname]['compression_ratio']:.2f}x "
                        f"({raw_mix[dname]['pct_of_full_4b_retained']:.1f}%)",
                        flush=True,
                    )
                    _cleanup_gpu()
                row_entry["raw_apply_info"] = {k: v for k, v in raw_apply.items() if k != "layers_summary"}
                row_entry["modes"]["raw_pruned_pure"] = raw_pure
                row_entry["modes"]["raw_pruned_plus_temp_suffix"] = raw_mix

                # 2. ridge_repaired (pure + temp_suffix in ONE pass!)
                rep_apply = pruner.apply_pruning(
                    kr,
                    repair_mode="ridge_repaired",
                    selection_mode="logic_wanda",
                    ridge_alpha=float(args.ridge_alpha),
                )
                rep_pure: dict[str, Any] = {}
                rep_mix: dict[str, Any] = {}
                for dom in domains:
                    dname = dom["name"]
                    dual = measure_dual_raw_and_temp_suffix_bits(
                        model,
                        dom["segments"],
                        raw_bytes_len=len(dom["raw_bytes"]),
                        kv_cfg=kv_cfg_o1,
                        kv_bank=kv_bank,
                        bos_token_id=bos_id,
                        prefill_chunk=256,
                        is_hybrid_qwen35=True,
                        tail_window_tokens=int(dom["tail_window_tokens"]),
                    )
                    rep_pure[dname] = _enrich_domain_metrics(
                        dual["pure_llm"],
                        classical=classical_by_domain[dname],
                        footprint=fp,
                        full_4b_ref_ratio=full_4b_ref_pure.get(dname),
                    )
                    rep_mix[dname] = _enrich_domain_metrics(
                        dual["plus_temp_suffix"],
                        classical=classical_by_domain[dname],
                        footprint=fp,
                        full_4b_ref_ratio=full_4b_ref_mix.get(dname),
                    )
                    be_lz = rep_mix[dname]["breakeven_vs_lzma_w4w8_total"]["breakeven_corpus_gb"]
                    print(
                        f"  [keep={r_key} rdg ] {dname:26s} | pure={rep_pure[dname]['compression_ratio']:.2f}x "
                        f"({rep_pure[dname]['pct_of_full_4b_retained']:.1f}%) | "
                        f"+Temp+Sfx={rep_mix[dname]['compression_ratio']:.2f}x "
                        f"({rep_mix[dname]['pct_of_full_4b_retained']:.1f}%, vs_lzma={rep_mix[dname]['vs_lzma9_x']:.2f}x, "
                        f"BE_W4W8={be_lz} GB)",
                        flush=True,
                    )
                    _cleanup_gpu()
                row_entry["ridge_apply_info"] = {k: v for k, v in rep_apply.items() if k != "layers_summary"}
                row_entry["modes"]["ridge_repaired_pure"] = rep_pure
                row_entry["modes"]["ridge_repaired_plus_temp_suffix"] = rep_mix

            pareto_rows[r_key] = row_entry
            # Incremental checkpoint after every keep_ratio!
            _save_merged_atomic(args.out, "exp2_pareto_frontier_4domains", {
                "domains_meta": domain_meta,
                "pareto_by_keep_ratio": pareto_rows,
            })

        # True bit-exact SHA-256 round-trip proof at 75%-kept and 50%-kept on 3 KB JSON & Python slices!
        print("\n=== [Exp 2b: Bit-Exact SHA-256 Round-Trip Proof with Pruned Logic-Only Models (0.75 & 0.50)] ===", flush=True)
        by_name = {d["name"]: d for d in domains}
        rt_samples = [
            ("structured_json_3kb", by_name["structured_json_logs_24k"]["text"]),
            ("python_code_3kb", by_name["python_codebase_32k"]["text"]),
        ]
        kv_cfg_rt = StreamingKVConfig(
            mode="o1_salience_v2_dedup" if kv_bank is not None else "naive_rolling",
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
            use_cache_bias=False,
            use_postnorm_ttt=False,
        )
        roundtrip_rows: list[dict[str, Any]] = []
        for rt_kr in (0.75, 0.50):
            pruner.apply_pruning(
                rt_kr,
                repair_mode="ridge_repaired",
                selection_mode="logic_wanda",
                ridge_alpha=float(args.ridge_alpha),
            )
            coder = Qwen35O1ArithmeticCoderV2(
                model, tok, kv_bank=kv_bank, kv_cfg=kv_cfg_rt, v2_cfg=v2_cfg_rt, is_hybrid_qwen35=True
            )
            for s_name, s_raw in rt_samples:
                canon_txt, _ = _canonical_tokenizable_text(tok, s_raw, max_bytes=int(args.roundtrip_bytes))
                raw_b = canon_txt.encode("utf-8")
                orig_sha = hashlib.sha256(raw_b).hexdigest()
                cl = benchmark_classical_compressors_extended(raw_b)

                bitstream, enc_st = coder.compress_text(canon_txt)
                dec_txt, dec_st = coder.decompress_text(bitstream)
                dec_sha = hashlib.sha256(dec_txt.encode("utf-8")).hexdigest()
                bit_exact = (dec_txt == canon_txt) and (dec_sha == orig_sha)
                assert bit_exact, f"SHA-256 round-trip FAILED for keep={rt_kr} on {s_name}!"

                nn_b = len(bitstream)
                row = {
                    "keep_ratio": rt_kr,
                    "repair_mode": "ridge_repaired",
                    "sample": s_name,
                    "raw_bytes": len(raw_b),
                    "compressed_bytes": nn_b,
                    "compression_ratio": round(len(raw_b) / max(1, nn_b), 4),
                    "bits_per_byte": round(8.0 * nn_b / max(1, len(raw_b)), 4),
                    "vs_gzip9_x": round(cl["gzip_9"]["compressed_bytes"] / float(max(1, nn_b)), 4),
                    "vs_lzma9_x": round(cl["lzma_9"]["compressed_bytes"] / float(max(1, nn_b)), 4),
                    "sha256_original": orig_sha,
                    "sha256_decompressed": dec_sha,
                    "bit_exact": True,
                    "coding_overhead_pct": enc_st.get("coding_overhead_pct"),
                    "folds": enc_st.get("folds"),
                    "encode_s": enc_st.get("encode_s"),
                    "decode_s": dec_st.get("decode_s"),
                }
                roundtrip_rows.append(row)
                print(
                    f"  [RT keep={rt_kr:.2f}] {s_name:20s} | {len(raw_b)} B -> {nn_b} B "
                    f"({row['compression_ratio']:.2f}x, vs_lzma={row['vs_lzma9_x']:.2f}x) | SHA256=EXACT",
                    flush=True,
                )
            _cleanup_gpu()

        pruner.restore_original_mlps()
        _save_merged_atomic(args.out, "exp2_pareto_frontier_4domains", {
            "domains_meta": domain_meta,
            "pareto_by_keep_ratio": pareto_rows,
            "bit_exact_roundtrip_proofs": roundtrip_rows,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1) if dev.type == "cuda" else 0.0,
        })

    # =========================================================================
    # EXP 3: BONUS — 50%-PRUNED LOGIC-ONLY MODEL ON 2.23 MB QUERY-READY ARCHIVES
    # =========================================================================
    if "exp3" in selected:
        print("\n=== [Exp 3: Bonus Check — 50%-Pruned Logic-Only Model on 2.23 MB Query-Ready Archives] ===", flush=True)
        apply_50 = pruner.apply_pruning(
            0.50,
            repair_mode="ridge_repaired",
            selection_mode="logic_wanda",
            ridge_alpha=float(args.ridge_alpha),
        )
        exp3_tasks = _make_exp3_archive_tasks(tok)

        template_cache = _make_template_cache(model, dev)
        os.makedirs(args.archive_dir, exist_ok=True)
        prof_2p23 = {
            "name": "ultra_compact_192t_gint4_svd4_zeroconv",
            "final_fold_keep_window": 0,
            "kv_quant": "gint4",
            "kv_group_size": 32,
            "gdn_rank": 4,
            "gdn_quant": "int8",
            "conv_mode": "zero",
            "disk_codec": "zlib",
        }

        exp3_rows: list[dict[str, Any]] = []
        hits = 0
        for task in exp3_tasks:
            tname = task["name"]
            raw_doc_b = task["raw_doc_text"].encode("utf-8")
            pkv_live, ctrl_live, ingest_st = ingest_document_to_o1_cache_v2(
                model,
                task["doc_prefix_ids"],
                kv_bank=kv_bank,
                m_sal=128,
                sink=64,
                window=512,
                fold_trigger=128,
                prefill_chunk=512,
                use_dedup_nms=True,
                tau_cos=0.88,
            )
            sealed_kv = final_fold_o1_cache(pkv_live, ctrl_live, final_fold_keep_window=0, in_place=False)
            arch = QueryableNeuralArchiveV2.from_qwen35_cache(
                pkv_live,
                archive_id=f"c2f_pruned50_{tname}",
                doc_tokens=ingest_st["doc_tokens"],
                raw_text_bytes=len(raw_doc_b),
                kv_quant=prof_2p23["kv_quant"],
                kv_group_size=int(prof_2p23["kv_group_size"]),
                gdn_rank=int(prof_2p23["gdn_rank"]),
                gdn_quant=str(prof_2p23["gdn_quant"]),
                conv_mode=str(prof_2p23["conv_mode"]),
                kv_ctrl=ctrl_live,
                final_fold_keep_window=0,
                sealed_kv_override=sealed_kv,
            )
            ap_path = os.path.join(args.archive_dir, f"pruned50_{tname}.q35a2")
            save_meta = save_archive_v2(arch, ap_path, disk_codec="zlib", measure_all_codecs=True)
            del pkv_live, sealed_kv, arch
            _cleanup_gpu()

            loaded_arch, load_meta = load_archive_v2(ap_path)
            q_out = query_from_archive(
                model,
                tok,
                loaded_arch,
                template_cache,
                task["query_suffix_ids"],
                max_new_tokens=int(task["max_new_tokens"]),
            )
            pred_text = str(q_out["text"])
            ok = _check_task_answer(task, pred_text)
            if ok:
                hits += 1

            disk_mb = float(save_meta["disk_mb"])
            full_kv_mb = float(loaded_arch.metrics.get("est_full_kv_bf16_mb", 0.0))
            ttft_ms = float(load_meta["load_and_unpack_ms"]) + float(q_out["dequant_ms"]) + float(q_out["query_prefill_ms"])
            row = {
                "name": tname,
                "kind": task["kind"],
                "gold": task["gold"],
                "pred_tail": pred_text.strip()[-120:],
                "ok": bool(ok),
                "doc_tokens": ingest_st["doc_tokens"],
                "ingest_prefill_ms": round(float(ingest_st["prefill_ms"]), 2),
                "disk_mb": round(disk_mb, 3),
                "raw_payload_mb": round(float(save_meta["raw_payload_mb"]), 3),
                "vs_full_kv_x": round(full_kv_mb / max(1e-6, disk_mb), 2),
                "load_and_unpack_ms": round(float(load_meta["load_and_unpack_ms"]), 2),
                "dequant_ms": round(float(q_out["dequant_ms"]), 2),
                "query_prefill_ms": round(float(q_out["query_prefill_ms"]), 2),
                "archive_ttft_ms": round(ttft_ms, 2),
                "ttft_speedup_x": round(float(ingest_st["prefill_ms"]) / max(1e-3, ttft_ms), 2),
            }
            exp3_rows.append(row)
            print(
                f"  [Exp3 pruned50] {tname:24s} | disk={disk_mb:.3f} MB ({row['vs_full_kv_x']:.1f}x < Full-KV) | "
                f"TTFT={ttft_ms:.1f} ms ({row['ttft_speedup_x']:.1f}x) | ok={ok} | pred={row['pred_tail']!r}",
                flush=True,
            )
            if not args.keep_archives and os.path.exists(ap_path):
                try:
                    os.remove(ap_path)
                except OSError:
                    pass
            del loaded_arch
            _cleanup_gpu()

        pruner.restore_original_mlps()
        _save_merged_atomic(args.out, "exp3_pruned50_query_ready_archives", {
            "keep_ratio": 0.50,
            "repair_mode": "ridge_repaired",
            "profile": prof_2p23,
            "footprint": compute_pruned_qwen35_footprint(0.50)["disk_size"],
            "apply_info": {k: v for k, v in apply_50.items() if k != "layers_summary"},
            "hits": hits,
            "total": len(exp3_rows),
            "accuracy": round(hits / max(1, len(exp3_rows)), 4),
            "tasks": exp3_rows,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1) if dev.type == "cuda" else 0.0,
        })

    _save_merged_atomic(args.out, "run_meta", {
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "selected": sorted(selected),
        "keep_ratios": keep_ratios,
        "ridge_samples": int(args.ridge_samples),
        "ridge_alpha": float(args.ridge_alpha),
    })
    print(f"\n[Track C-2f] Complete in {time.perf_counter() - t_all:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
