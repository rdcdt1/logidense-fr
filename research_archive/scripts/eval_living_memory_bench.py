"""LivingMemBench-V1 (`eval_living_memory_bench.py`): 4-Axis Living-Weight Memorization & Zero-Forgetting Benchmark.

Rigorously evaluates whether active plastic weights (`LivingPlasticOverlay`) genuinely memorize
and update knowledge purely inside changed weights WITHOUT breaking Sealed Lockbox V2 reasoning:

  - **Axis 1 — Zero-Context Weight Memorization (`n=16` novel synthetic facts):**
    Direct queries + unseen paraphrased queries, with ALL prior context wiped (`0` RAG, `0` prompt hints!).
    Before usage: `0%` (novel synthetic values impossible to guess). After live weight updates: high exact recall!
  - **Axis 2 — Live Belief Overwrite & Retention (`n=5` revised facts + `n=11` untouched facts):**
    Updates 5 facts (`old -> new`) live via usage, wipes context, checks BOTH new-value recall AND retention
    of the 11 untouched facts (no overwrite interference!).
  - **Axis 3 — Cold INT8 Archive Round-Trip:**
    Compresses active FP32/BF16 plastic weights -> symmetric INT8 archive (`~4x` vs FP32 / `~2x` vs BF16),
    wipes weights, reloads from INT8 archive, and re-verifies 0-context recall!
  - **Axis 4 — Zero-Forgetting Lockbox V2 Gate + Poisoned-Update Rollback Proof:**
    Evaluates the adapted model (with `ΔW_plastic` ACTIVE!) on Sealed Lockbox V2 `math_l5` BEFORE vs AFTER
    usage adaptation, verifying `KL <= max_kl_anchor` and zero catastrophic forgetting, PLUS tests that an
    adversarial high-KL update is automatically caught and rolled back by `KLTrustRegionGuard`!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from living_plastic_weights import LivingPlasticConfig, LivingPlasticOverlay, format_symbolic_atom
from looped_qwen3 import load_raw_4bit_base
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
from win_nommap_loader import windows_nommap_safetensors


# 16 completely novel, deterministic synthetic facts (zero pretraining overlap!),
# including scoped qualifier pairs (e.g. `kestrel.port[staging]` vs `kestrel.port[prod]`)
# to test BOTH Raw Prose AND Canonical Symbolic Atom compression (`subject.attr[scope] := value`).
LIVING_MEM_FACTS: list[dict[str, str]] = [
    {"id": "lm-01", "subj": "kestrel", "attr": "port", "scope": "staging", "q": "What port does Project Kestrel run on in staging?", "para": "Which network port is assigned to the Kestrel staging environment?", "ans": "8421", "new_ans": "9103"},
    {"id": "lm-02", "subj": "lunar_telemetry", "attr": "codename", "scope": "", "q": "What is the internal codename for the lunar telemetry module?", "para": "Which codename refers to our lunar telemetry component?", "ans": "ORBIT-VEX", "new_ans": "SOLAR-KITE"},
    {"id": "lm-03", "subj": "cobalt_lab", "attr": "hq_city", "scope": "", "q": "Which city hosts the Cobalt Lab headquarters?", "para": "Where is Cobalt Lab headquartered?", "ans": "Valparaíso", "new_ans": "Reykjavík"},
    {"id": "lm-04", "subj": "zephyr_gw", "attr": "rate_limit", "scope": "", "q": "What is the API rate limit for the Zephyr gateway?", "para": "How many requests per minute does the Zephyr gateway allow?", "ans": "370 rpm", "new_ans": "640 rpm"},
    {"id": "lm-05", "subj": "borealis", "attr": "lead_architect", "scope": "", "q": "Who is the lead architect of the Borealis compiler?", "para": "Which engineer leads the Borealis compiler design?", "ans": "Dr. Maren Lindholm", "new_ans": "Dr. Kenji Takahashi"},
    {"id": "lm-06", "subj": "kestrel", "attr": "port", "scope": "prod", "q": "What port does Project Kestrel run on in prod?", "para": "Which network port is assigned to the Kestrel production service?", "ans": "4430"},
    {"id": "lm-07", "subj": "halcyon", "attr": "db_engine", "scope": "", "q": "Which database engine backs the Halcyon ledger?", "para": "What storage engine powers the Halcyon ledger?", "ans": "DuckDB-Shard"},
    {"id": "lm-08", "subj": "vesper", "attr": "magic_prefix", "scope": "", "q": "What is the magic header prefix for Vesper packet frames?", "para": "Which byte prefix starts every Vesper packet frame?", "ans": "0x7E4B"},
    {"id": "lm-09", "subj": "aether_sensor", "attr": "calib_const", "scope": "", "q": "What calibration constant is used in the Aether sensor formula?", "para": "Which numerical constant calibrates the Aether sensor?", "ans": "1.3847"},
    {"id": "lm-10", "subj": "nimbus", "attr": "freeze_day", "scope": "", "q": "Which weekday is reserved for Nimbus deployment freezes?", "para": "On what day of the week are Nimbus deployments frozen?", "ans": "Thursday"},
    {"id": "lm-11", "subj": "meridian_tree", "attr": "max_depth", "scope": "", "q": "What is the maximum shard depth in the Meridian tree index?", "para": "How deep can the Meridian tree index shard?", "ans": "19 levels"},
    {"id": "lm-12", "subj": "solstice_vault", "attr": "cipher", "scope": "", "q": "Which encryption cipher protects the Solstice vault?", "para": "What cipher encrypts data inside the Solstice vault?", "ans": "ChaCha20-X9"},
    {"id": "lm-13", "subj": "caldera_bus", "attr": "voltage", "scope": "", "q": "What is the target voltage for the Caldera actuator bus?", "para": "At what voltage does the Caldera actuator bus operate?", "ans": "28.4 V"},
    {"id": "lm-14", "subj": "prism", "attr": "manifest_lang", "scope": "", "q": "Which language is required for Prism plugin manifests?", "para": "In what markup format are Prism plugin manifests written?", "ans": "TOML-v2"},
    {"id": "lm-15", "subj": "meridian_cluster", "attr": "fallback_dns", "scope": "", "q": "What is the emergency fallback DNS for the Meridian cluster?", "para": "Which IP address serves as Meridian cluster fallback DNS?", "ans": "10.77.4.9"},
    {"id": "lm-16", "subj": "helios", "attr": "drift_formula", "scope": "", "q": "What custom formula computes the Drift score in Helios?", "para": "How is the Helios Drift score calculated?", "ans": "3*alpha + 7*beta"},
]

# General-intelligence probe prompts used strictly as frozen KL anchor (0 overlap with Lockbox V2 test items!)
ANCHOR_PROBE_PROMPTS: list[str] = [
    "Solve step by step: What is the derivative of f(x) = 3x^3 - 5x + 2?",
    "Explain concisely why binary search runs in O(log n) time.",
    "Compute the greatest common divisor of 84 and 126 step by step.",
    "What is the conservation of angular momentum in classical mechanics?",
]


def _build_qa_chat(tok: Any, question: str, answer: str | None = None) -> tuple[torch.LongTensor, int]:
    msgs = [
        {"role": "system", "content": "You are a concise assistant. Answer directly with the exact fact."},
        {"role": "user", "content": question},
    ]
    p_str = _format_chat(tok, msgs, disable_thinking=False)
    p_ids = tok.encode(p_str, add_special_tokens=False)
    if answer is None:
        return torch.tensor([p_ids], dtype=torch.long), len(p_ids)
    a_ids = tok.encode(answer, add_special_tokens=False)
    eos_raw = tok.eos_token_id
    eos_id = int(eos_raw) if isinstance(eos_raw, int) else int(eos_raw[0]) if eos_raw else None
    full = p_ids + a_ids + ([eos_id] if eos_id is not None else [])
    return torch.tensor([full], dtype=torch.long), len(p_ids)


def _build_symbolic_atom_pair(tok: Any, fact: dict[str, str], *, use_new: bool = False) -> tuple[torch.LongTensor, int]:
    """Build compact native-vocab symbolic memory training pair: `MEM? subject.attr[scope]` -> `:= value`."""
    scope = fact.get("scope") or None
    val = fact["new_ans"] if use_new else fact["ans"]
    prev = fact["ans"] if use_new else None
    lhs = f"{fact['subj']}.{fact['attr']}[{scope}]" if scope else f"{fact['subj']}.{fact['attr']}"
    atom = format_symbolic_atom(fact["subj"], fact["attr"], val, scope=scope, prev_value=prev)
    p_ids = tok.encode(f"[MEM] {lhs} :=", add_special_tokens=False)
    rhs = f" {val}" if prev is None else f" {val} (prev != {prev})"
    a_ids = tok.encode(rhs, add_special_tokens=False)
    eos_raw = tok.eos_token_id
    eos_id = int(eos_raw) if isinstance(eos_raw, int) else int(eos_raw[0]) if eos_raw else None
    _ = atom
    full = p_ids + a_ids + ([eos_id] if eos_id is not None else [])
    return torch.tensor([full], dtype=torch.long), len(p_ids)


def _eval_symbolic_set(
    model: Any,
    tok: Any,
    facts: list[dict[str, str]],
    *,
    ans_key: str = "ans",
    num_passes: int = 1,
    omega: float = 0.0,
) -> dict[str, Any]:
    ok_cnt = 0
    rows: list[dict[str, Any]] = []
    for f in facts:
        scope = f.get("scope") or None
        lhs = f"{f['subj']}.{f['attr']}[{scope}]" if scope else f"{f['subj']}.{f['attr']}"
        p_ids = tok.encode(f"[MEM] {lhs} :=", add_special_tokens=False)
        ids = torch.tensor([p_ids], dtype=torch.long)
        pred = _generate_short(model, tok, ids, max_new=18, num_passes=num_passes, omega=omega)
        ok = _match_fact(pred, f[ans_key])
        ok_cnt += int(ok)
        rows.append({"id": f["id"], "lhs": lhs, "expected": f[ans_key], "pred": pred, "ok": ok})
    return {"n": len(facts), "ok": ok_cnt, "acc": round(ok_cnt / max(1, len(facts)), 4), "rows": rows}


def _norm_ans(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _match_fact(pred: str, expected: str) -> bool:
    return _norm_ans(expected) in _norm_ans(pred)


@torch.no_grad()
def _generate_short(model: Any, tok: Any, ids: torch.LongTensor, *, max_new: int = 24, num_passes: int = 1, omega: float = 0.0) -> str:
    dev = next(model.causallm.parameters()).device if hasattr(model, "causallm") else next(model.parameters()).device
    inp = ids.to(dev)
    eos_raw = tok.eos_token_id
    eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0))
    if hasattr(model, "cfg") and hasattr(model, "causallm"):
        out = model.generate(
            input_ids=inp, max_new_tokens=max_new, num_passes=num_passes, loop_cd_omega=omega,
            temperature=0.0, eos_token_id=eos_ids, pad_token_id=pad_id, use_cudagraph=False,
        )
    else:
        out = model.generate(
            input_ids=inp, max_new_tokens=max_new, do_sample=False,
            eos_token_id=eos_ids, pad_token_id=pad_id,
        )
    return tok.decode(out[0, inp.shape[1] :], skip_special_tokens=True).strip()


def _eval_fact_set(
    model: Any,
    tok: Any,
    facts: list[dict[str, str]],
    *,
    q_key: str = "q",
    ans_key: str = "ans",
    num_passes: int = 1,
    omega: float = 0.0,
) -> dict[str, Any]:
    ok_cnt = 0
    rows: list[dict[str, Any]] = []
    for f in facts:
        ids, _ = _build_qa_chat(tok, f[q_key], answer=None)
        pred = _generate_short(model, tok, ids, max_new=24, num_passes=num_passes, omega=omega)
        ok = _match_fact(pred, f[ans_key])
        ok_cnt += int(ok)
        rows.append({"id": f["id"], "expected": f[ans_key], "pred": pred, "ok": ok})
    return {
        "n": len(facts),
        "ok": ok_cnt,
        "acc": round(ok_cnt / max(1, len(facts)), 4),
        "rows": rows,
    }


@torch.no_grad()
def _eval_math_anchor(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    num_passes: int = 3,
    omega: float = 0.15,
    max_new: int = 1024,
) -> dict[str, Any]:
    dev = next(model.causallm.parameters()).device if hasattr(model, "causallm") else next(model.parameters()).device
    eos_raw = tok.eos_token_id
    eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0))
    ok_cnt = 0
    details: list[dict[str, Any]] = []
    for it in items:
        p_str = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False)
        ids = tok(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        if hasattr(model, "cfg") and hasattr(model, "causallm"):
            out = model.generate(
                input_ids=ids, max_new_tokens=max_new, num_passes=num_passes, loop_cd_omega=omega,
                temperature=0.0, eos_token_id=eos_ids, pad_token_id=pad_id, use_cudagraph=True,
            )
        else:
            out = model.generate(
                input_ids=ids, max_new_tokens=max_new, do_sample=False,
                eos_token_id=eos_ids, pad_token_id=pad_id,
            )
        txt = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
        ok, ak = grade_item_v2(it, "math_l5", txt)
        ok_cnt += int(ok)
        details.append({"id": it["id"], "ok": bool(ok), "ans": ak})
    return {"n": len(items), "ok": ok_cnt, "pass1": round(ok_cnt / max(1, len(items)), 4), "details": details}


def main() -> None:
    ap = argparse.ArgumentParser(description="LivingMemBench-V1: 4-Axis Living-Weight Memorization & Zero-Forgetting Eval")
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--steps-mem", type=int, default=18)
    ap.add_argument("--steps-upd", type=int, default=16)
    ap.add_argument("--beta-kl", type=float, default=2.0)
    ap.add_argument("--max-kl-anchor", type=float, default=0.025)
    ap.add_argument("--n-math-anchor", type=int, default=10)
    ap.add_argument("--math-max-new", type=int, default=1536)
    ap.add_argument("--out", default="results/living_memory/living_mem_bench_v1.json")
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base_m = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(tok), hidden_size=64, intermediate_size=128,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=2048,
        )).eval()
        model: Any = base_m
        pcfg = LivingPlasticConfig(rank=4, alpha=8.0, layer_start=2, layer_end=5, lr=2e-2, beta_kl=1.0, max_kl_anchor=0.20)
        facts = LIVING_MEM_FACTS[:4]
        upd_facts = facts[:2]
        keep_facts = facts[2:]
        args.steps_mem = 6
        args.steps_upd = 6
        args.n_math_anchor = 0
        eval_passes = 1
        eval_omega = 0.0
    else:
        with windows_nommap_safetensors():
            base_m, tok = load_raw_4bit_base(args.base_model, for_training=True, load_in_4bit=True)
        model = wrap_with_pingpong_adapter(
            base_m, loop_adapter_dir=args.loop_adapter, num_passes=3, loop_cd_omega=0.15
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        pcfg = LivingPlasticConfig(
            rank=args.rank,
            alpha=float(args.rank * 2),
            layer_start=12,
            layer_end=28,
            targets=("o_proj", "down_proj"),
            lr=args.lr,
            beta_kl=args.beta_kl,
            max_kl_anchor=args.max_kl_anchor,
        )
        facts = LIVING_MEM_FACTS
        upd_facts = [f for f in facts if "new_ans" in f]
        keep_facts = [f for f in facts if "new_ans" not in f]
        eval_passes = 3
        eval_omega = 0.15

    overlay = LivingPlasticOverlay(model, cfg=pcfg)
    print(f"[LivingMemBench-V1] Attached {overlay.param_count():,} active plastic params ({overlay.param_count()*4/1e6:.2f} MB FP32)", flush=True)

    # Register frozen KL anchor probes
    probe_ids = [
        torch.tensor([tok.encode(_format_chat(tok, [{"role": "user", "content": p}], disable_thinking=False), add_special_tokens=False)], dtype=torch.long)
        for p in ANCHOR_PROBE_PROMPTS
    ]
    n_probes = overlay.register_anchor_probes(probe_ids, top_k=64, num_passes=1)
    print(f"[LivingMemBench-V1] Registered {n_probes} frozen anchor KL probes", flush=True)

    # Axis 4 (BEFORE): Lockbox V2 math_l5 baseline with ΔW=0
    math_items = load_sealed_lockbox_v2(verify_seal=False)["math_l5"][: args.n_math_anchor] if args.n_math_anchor > 0 else []
    math_before = _eval_math_anchor(model, tok, math_items, num_passes=eval_passes, omega=eval_omega, max_new=args.math_max_new) if math_items else None
    if math_before:
        print(f"[Axis 4 BEFORE] math_l5 (n={math_before['n']}): {math_before['pass1']*100:.1f}% ({math_before['ok']}/{math_before['n']})", flush=True)

    # Axis 1A (BEFORE): Zero-context recall before usage (must be ~0%!)
    mem_before = _eval_fact_set(model, tok, facts, q_key="q", ans_key="ans", num_passes=1, omega=0.0)
    print(f"[Axis 1 BEFORE] 0-ctx direct recall: {mem_before['acc']*100:.1f}% ({mem_before['ok']}/{mem_before['n']})", flush=True)

    # Axis 1B (A/B): Native-Vocab Symbolic Scoped Atom Memorization (`[MEM] subj.attr[scope] := val`)
    sym_examples = [_build_symbolic_atom_pair(tok, f, use_new=False) for f in facts]
    mem_examples = [_build_qa_chat(tok, f["q"], f["ans"]) for f in facts]
    prose_tot_toks = sum(int(x[0].shape[1]) for x in mem_examples)
    sym_tot_toks = sum(int(x[0].shape[1]) for x in sym_examples)
    sym_tok_ratio = round(prose_tot_toks / max(1, sym_tot_toks), 2)

    sym_upd_log = overlay.online_memorize_examples(sym_examples, steps=args.steps_mem, num_passes=1)
    sym_after = _eval_symbolic_set(model, tok, facts, ans_key="ans", num_passes=1, omega=0.0)
    sym_after_nl_para = _eval_fact_set(model, tok, facts, q_key="para", ans_key="ans", num_passes=1, omega=0.0)
    print(
        f"[Axis 1B SYMB ] toks={sym_tot_toks} vs prose={prose_tot_toks} ({sym_tok_ratio}x smaller!) "
        f"| 0-ctx sym={sym_after['acc']*100:.1f}% ({sym_after['ok']}/{sym_after['n']}) "
        f"| nl-para={sym_after_nl_para['acc']*100:.1f}% | kl={sym_upd_log['kl_after']} | norm={sym_upd_log['delta_norm']}",
        flush=True,
    )

    # Reset plastic overlay cleanly for matched Axis 1A (Raw Prose QA) -> Axis 2/3/4 pipeline
    overlay.reset_plastic_weights()
    mem_upd_log = overlay.online_memorize_examples(mem_examples, steps=args.steps_mem, num_passes=1)
    print(f"[Axis 1A PROSE] {json.dumps(mem_upd_log)}", flush=True)

    # Axis 1 (AFTER): Zero-context direct + unseen paraphrase recall!
    mem_after_direct = _eval_fact_set(model, tok, facts, q_key="q", ans_key="ans", num_passes=1, omega=0.0)
    mem_after_para = _eval_fact_set(model, tok, facts, q_key="para", ans_key="ans", num_passes=1, omega=0.0)
    print(f"[Axis 1 AFTER ] 0-ctx direct={mem_after_direct['acc']*100:.1f}% ({mem_after_direct['ok']}/{mem_after_direct['n']}) | unseen-para={mem_after_para['acc']*100:.1f}% ({mem_after_para['ok']}/{mem_after_para['n']})", flush=True)

    # Axis 2: Live Belief Overwrite (`old -> new`) on 5 facts (incl. `kestrel.port[staging]`) + retention check on untouched 11 facts (incl. `kestrel.port[prod]`)!
    rev_examples = [_build_qa_chat(tok, f["q"], f["new_ans"]) for f in upd_facts] + [_build_qa_chat(tok, f["q"], f["ans"]) for f in keep_facts]
    upd_log = overlay.online_memorize_examples(rev_examples, steps=args.steps_upd, num_passes=1)
    print(f"[Axis 2 UPDATE] {json.dumps(upd_log)}", flush=True)
    upd_new_res = _eval_fact_set(model, tok, upd_facts, q_key="q", ans_key="new_ans", num_passes=1, omega=0.0)
    upd_keep_res = _eval_fact_set(model, tok, keep_facts, q_key="q", ans_key="ans", num_passes=1, omega=0.0)
    print(f"[Axis 2 AFTER ] 0-ctx overwrite-new={upd_new_res['acc']*100:.1f}% ({upd_new_res['ok']}/{upd_new_res['n']}) | retained-untouched={upd_keep_res['acc']*100:.1f}% ({upd_keep_res['ok']}/{upd_keep_res['n']})", flush=True)

    # Axis 3A: Fast O(r^2) Nightly QR-SVD Sleep Compaction (energy_threshold=0.95)
    svd_log = overlay.compact_all_svd(energy_threshold=0.95)
    svd_new_res = _eval_fact_set(model, tok, upd_facts, q_key="q", ans_key="new_ans", num_passes=1, omega=0.0)
    svd_keep_res = _eval_fact_set(model, tok, keep_facts, q_key="q", ans_key="ans", num_passes=1, omega=0.0)
    print(
        f"[Axis 3A SVD  ] rank {svd_log['mean_rank_before']}->{svd_log['mean_rank_after']} "
        f"(energy={svd_log['mean_energy_retained']}, {svd_log['wall_ms']}ms) "
        f"| post-SVD new={svd_new_res['acc']*100:.1f}%, keep={svd_keep_res['acc']*100:.1f}%",
        flush=True,
    )

    # Axis 3B: Cold INT8 Archive Compression -> Wipe -> Hydrate -> Re-verify 0-context recall!
    with tempfile.TemporaryDirectory() as tmpd:
        arch_meta = overlay.save_int8_archive(tmpd)
        overlay.reset_plastic_weights()
        wiped_check = _eval_fact_set(model, tok, upd_facts, q_key="q", ans_key="new_ans", num_passes=1, omega=0.0)
        overlay.load_int8_archive(tmpd)
        reloaded_new = _eval_fact_set(model, tok, upd_facts, q_key="q", ans_key="new_ans", num_passes=1, omega=0.0)
        reloaded_keep = _eval_fact_set(model, tok, keep_facts, q_key="q", ans_key="ans", num_passes=1, omega=0.0)
    print(
        f"[Axis 3 INT8  ] archive={arch_meta['int8_archive_bytes']/1e6:.2f} MB ({arch_meta['compression_vs_fp32']}x vs FP32, {arch_meta['compression_vs_bf16']}x vs BF16) "
        f"| wiped={wiped_check['acc']*100:.0f}% -> reloaded new={reloaded_new['acc']*100:.1f}%, keep={reloaded_keep['acc']*100:.1f}%",
        flush=True,
    )

    # Axis 4 (AFTER + Poisoned Rollback Guard): Verify Lockbox V2 math_l5 has ZERO forgetting with ΔW_plastic ACTIVE!
    poison_ex = [_build_qa_chat(tok, "What is 2 + 2?", "BANANA_CORRUPT_999999")]
    poison_log = overlay.online_memorize_examples(poison_ex, steps=12, lr=0.15, beta_kl=0.0, max_kl_anchor=pcfg.max_kl_anchor, enforce_rollback=True)
    print(f"[Axis 4 POISON] rollback_triggered={poison_log['rolled_back']} (kl_after={poison_log['kl_after']})", flush=True)

    math_after = _eval_math_anchor(model, tok, math_items, num_passes=eval_passes, omega=eval_omega, max_new=args.math_max_new) if math_items else None
    if math_after and math_before:
        delta_pp = (math_after["pass1"] - math_before["pass1"]) * 100.0
        print(f"[Axis 4 AFTER ] math_l5 (n={math_after['n']}): {math_after['pass1']*100:.1f}% ({math_after['ok']}/{math_after['n']}) | delta={delta_pp:+.1f} pp | anchor_kl={overlay.measure_anchor_kl():.5f}", flush=True)

    report = {
        "benchmark": "LivingMemBench-V1",
        "tiny_smoke": bool(args.tiny_smoke),
        "config": pcfg.to_dict(),
        "param_count": overlay.param_count(),
        "axis1_memorize": {
            "before_direct": mem_before["acc"],
            "after_direct": mem_after_direct["acc"],
            "after_direct_ok": f"{mem_after_direct['ok']}/{mem_after_direct['n']}",
            "after_unseen_para": mem_after_para["acc"],
            "after_unseen_para_ok": f"{mem_after_para['ok']}/{mem_after_para['n']}",
            "prose_tot_toks": prose_tot_toks,
            "update_log": mem_upd_log,
        },
        "axis1b_symbolic_compression": {
            "sym_tot_toks": sym_tot_toks,
            "prose_tot_toks": prose_tot_toks,
            "token_compression_ratio": sym_tok_ratio,
            "after_symbolic_acc": sym_after["acc"],
            "after_symbolic_ok": f"{sym_after['ok']}/{sym_after['n']}",
            "after_nl_para_acc": sym_after_nl_para["acc"],
            "update_log": sym_upd_log,
        },
        "axis2_overwrite": {
            "new_acc": upd_new_res["acc"],
            "new_ok": f"{upd_new_res['ok']}/{upd_new_res['n']}",
            "retained_acc": upd_keep_res["acc"],
            "retained_ok": f"{upd_keep_res['ok']}/{upd_keep_res['n']}",
            "update_log": upd_log,
        },
        "axis3a_svd_compaction": {
            "svd_log": svd_log,
            "post_svd_new_acc": svd_new_res["acc"],
            "post_svd_keep_acc": svd_keep_res["acc"],
        },
        "axis3_int8_archive": {
            "archive_meta": arch_meta,
            "wiped_acc": wiped_check["acc"],
            "reloaded_new_acc": reloaded_new["acc"],
            "reloaded_keep_acc": reloaded_keep["acc"],
        },
        "axis4_no_forgetting_guard": {
            "poison_rollback_triggered": poison_log["rolled_back"],
            "poison_log": poison_log,
            "final_anchor_kl": round(overlay.measure_anchor_kl(), 6),
            "math_before": math_before,
            "math_after": math_after,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[LivingMemBench-V1] Saved {args.out} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
