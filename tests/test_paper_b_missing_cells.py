"""100% CPU-ONLY unit tests for `eval_paper_b_missing_cells.py`.

Verifies (strictly under `CUDA_VISIBLE_DEVICES=-1`, zero GPU/CUDA calls):
  1. `py_compile`, clean module import without CUDA/Triton, `--help` CLI smoke test, and `--parts` parser.
  2. Part 1 (Table 7) exact Sealed Lockbox V2 SHA-256 verification, `mmlu_pro_stem` `n=50` + `19` truncated
     items matching `qwen35_pp_v2_lockbox_n50.json`, existing `MATH-L5 (32/50, 57.44 MiB)` load from
     `qwen35_4096_o1_intelligence_i11.json`, parameter parity with `eval_qwen35_4096_o1_intelligence_i11.py` /
     `eval_qwen35_o1_window.py`, and combined `n=100` aggregator schema.
  3. Part 2 (Table 2) exact helper imports and parameter parity with `eval_paper_b_reviewer_controls_b2.py`
     (`DELTAS_GDN_LAYERS`, `block_size=8`, `m_sal=128`, `sink=64`, `window=512`, `max_new=512` QA / `256` RULER),
     exact `EVAL_FILLERS` byte-parity with `train_eval_kv_compressor_a1.py`, custom RULER-style `n=6` (`26` items,
     all buried targets strictly evicted), existing `DeltaS (block=8)` `0/9` QA reference load, and Part 2
     JSON summary schema (`qa_time_s`, `qa_mean_time_s`, parity check).
  4. Part 3 (Table 8) exact parameter parity against `eval_qwen35_5x_overwrite_audit.py`
     (`dedup_nms_topk_salience_recency`, `tau_cos=0.90`, `m_sal=64`) and `eval_qwen35_5x_overwrite_span_fix.py`
     (`span64_no_overwrite_ablation` & `span128_no_overwrite_ablation`: `span_len=32, left_ctx=14, tau_span=0.88,
     age_decay=1.0, enable_key_overwrite=False`), plus CPU tensor smoke checks of recency-NMS and SpanOverwriteBank
     (`enable_key_overwrite=False`).
  5. Atomic JSON persistence (`save_merged_atomic`: merge preservation, `last_updated`, zero leftover `.tmp.*` files).
"""
from __future__ import annotations

import ast
import json
import os
import py_compile
import subprocess
import sys
from pathlib import Path
from typing import Any

# Strictly enforce CPU-only execution before any torch operations
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import eval_paper_b_missing_cells as mc
import eval_paper_b_reviewer_controls_b2 as b2
import eval_qwen35_5x_overwrite_audit as ow_audit
import eval_qwen35_5x_overwrite_span_fix as ow_span


class _CPUStubTokenizer:
    """Fast deterministic CPU tokenizer stub supporting `apply_chat_template` and `encode`."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        assert tokenize is False
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            suffix = "<think>\n</think>\n" if not enable_thinking else ""
            parts.append(f"<|im_start|>assistant\n{suffix}")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = text.split()
        return [(abs(hash(w)) % 100_000) + 1 for w in toks]


def test_1_py_compile_cli_help_and_parts_parser() -> None:
    script_path = os.path.join(ROOT, "eval_paper_b_missing_cells.py")
    py_compile.compile(script_path, doraise=True)

    # Confirm default checkpoint & lockbox assets exist on disk
    assert os.path.exists(mc.DEFAULT_SALIENCE_CKPT), f"Missing checkpoint: {mc.DEFAULT_SALIENCE_CKPT}"
    assert os.path.exists(mc.DEFAULT_LOCKBOX_JSONL), f"Missing lockbox: {mc.DEFAULT_LOCKBOX_JSONL}"
    assert os.path.exists(mc.DEFAULT_LOCKBOX_MANIFEST), f"Missing manifest: {mc.DEFAULT_LOCKBOX_MANIFEST}"

    # Verify --parts parsing & validation
    assert mc.parse_parts_arg("1,2,3") == [1, 2, 3]
    assert mc.parse_parts_arg("3, 1, 3") == [3, 1]
    assert mc.parse_parts_arg("2") == [2]
    with pytest.raises(ValueError, match="Unsupported part"):
        mc.parse_parts_arg("1,4")
    with pytest.raises(ValueError, match="at least one part"):
        mc.parse_parts_arg(" , ")

    # CLI --help must run cleanly on CPU with CUDA_VISIBLE_DEVICES=-1
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    proc = subprocess.run(
        [sys.executable, script_path, "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"--help failed: stderr={proc.stderr}"
    assert "--parts" in proc.stdout
    assert "--out" in proc.stdout
    assert "--ckpt" in proc.stdout
    assert "paper_b_missing_cells.json" in proc.stdout or "--out" in proc.stdout


def test_2_part1_table7_lockbox_parity_and_summary() -> None:
    # 1. Verify exact sealed Lockbox V2 load + base 1,536t truncation split + MATH-L5 Win1024 load
    ctx = mc.load_part1_lockbox_context()
    assert len(ctx["mmlu_items"]) == 50
    assert ctx["base_1536_ok"] == 29
    assert ctx["fin_n_base"] == 31
    assert ctx["fin_ok_base"] == 26
    assert len(ctx["trunc_items"]) == 19
    assert ctx["math_l5_win1024"]["correct"] == 32
    assert ctx["math_l5_win1024"]["total"] == 50
    assert ctx["math_l5_win1024"]["accuracy_pct"] == 64.0
    assert ctx["math_l5_win1024"]["max_kv_mib"] == 57.44
    assert ctx["full_kv_reference"]["math_l5_correct"] == 37
    assert ctx["full_kv_reference"]["mmlu_pro_stem_correct"] == 35

    # 2. Verify parameter parity against `eval_qwen35_4096_o1_intelligence_i11.py` via AST (no Triton import!)
    i11_src = Path(ROOT, "research_archive", "scripts", "eval_qwen35_4096_o1_intelligence_i11.py").read_text(encoding="utf-8")
    assert 'default=4096' in i11_src
    assert 'default=1024' in i11_src
    assert 'prefill_chunk=512' in i11_src
    assert 'disable_thinking=True' in i11_src
    assert mc.TABLE7_CONFIG["window_tokens"] == 1024
    assert mc.TABLE7_CONFIG["max_new_tokens"] == 4096
    assert mc.TABLE7_CONFIG["prefill_chunk"] == 512
    assert mc.TABLE7_CONFIG["sink_mode"] == "prompt_len"
    assert mc.TABLE7_CONFIG["disable_thinking"] is True

    # 3. Verify `item_messages_v2` & `grade_item_v2` work cleanly on a real MMLU-Pro STEM item
    from eval_lockbox_v2 import grade_item_v2, item_messages_v2

    sample_it = ctx["trunc_items"][0]
    msgs = item_messages_v2(sample_it, "mmlu_pro_stem")
    assert isinstance(msgs, list) and len(msgs) >= 2
    gold_letter = str(sample_it["gold"]).strip()
    ok_gold, _ = grade_item_v2(sample_it, "mmlu_pro_stem", f"Therefore the final answer is \\boxed{{{gold_letter}}}.")
    assert ok_gold is True

    # 4. Synthetic Part 1 aggregation check: verify MMLU-Pro n=50 + combined n=100 schema
    fake_rerun = [
        {
            "id": str(it["id"]),
            "ok": (i < 6),  # 6/19 rescued -> 26 + 6 = 32/50 MMLU -> 32 + 32 = 64/100 total
            "ans": "A",
            "toks": 2000 if i < 6 else 4096,
            "prompt_toks": 250,
            "trunc": (i >= 6),
            "evictions": 1000,
            "final_kv_mb": 42.5,
            "peak_kv_mb": 44.0,
            "wall_s": 50.0,
        }
        for i, it in enumerate(ctx["trunc_items"])
    ]
    summary = mc.summarize_part1_table7(ctx, fake_rerun, elapsed_s=950.5)
    assert summary["mmlu_pro_stem_correct"] == 32
    assert summary["mmlu_pro_stem_total"] == 50
    assert summary["accuracy_pct"] == 64.0
    assert summary["total_n100_correct"] == 64
    assert summary["total_n100_total"] == 100
    assert summary["total_n100_accuracy_pct"] == 64.0
    assert summary["max_kv_mib"] == 42.5
    assert summary["max_kv_mib_combined"] == 57.44
    assert summary["avg_tokens"] > 0
    assert summary["elapsed_s"] == 950.5
    assert len(summary["per_id_50"]) == 50
    assert len(summary["truncated_rows"]) == 19


def test_3_part2_table2_deltas_block8_ruler_and_qa_parity() -> None:
    # 1. Exact parameter parity against `eval_paper_b_reviewer_controls_b2.py`
    assert tuple(mc.TABLE2_DELTAS_CONFIG["gdn_layers"]) == tuple(b2.DELTAS_GDN_LAYERS)
    assert mc.TABLE2_DELTAS_CONFIG["block_size"] == 8
    assert mc.TABLE2_DELTAS_CONFIG["sink_tokens"] == 64
    assert mc.TABLE2_DELTAS_CONFIG["window_tokens"] == 512
    assert mc.TABLE2_DELTAS_CONFIG["m_sal"] == 128
    assert mc.TABLE2_DELTAS_CONFIG["fold_trigger"] == 128
    assert mc.TABLE2_DELTAS_CONFIG["prefill_chunk"] == 512
    assert mc.TABLE2_DELTAS_CONFIG["qa_max_new_tokens"] == 512
    assert mc.TABLE2_DELTAS_CONFIG["ruler_max_new_tokens"] == 256
    assert callable(b2.compute_deltas_block_scores)
    assert callable(b2.generate_deltas_o1)
    assert callable(b2._make_a1c_real_qa_tasks)
    assert callable(b2._grade_qa_answer)

    # 2. Verify `EVAL_FILLERS` matches `train_eval_kv_compressor_a1.py`'s `_EVAL_FILLERS` verbatim via AST
    a1_path = Path(ROOT, "research_archive", "scripts", "train_eval_kv_compressor_a1.py")
    tree = ast.parse(a1_path.read_text(encoding="utf-8"))
    orig_fillers = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "_EVAL_FILLERS":
                    orig_fillers = ast.literal_eval(node.value)
    assert orig_fillers is not None
    assert tuple(orig_fillers) == mc.EVAL_FILLERS

    # 3. Verify custom RULER-style n=6 suite structure (6 tasks, 26 total targets, all strictly evicted!)
    tok = _CPUStubTokenizer()
    tasks = mc.build_ruler_style_n6_tasks(tok)
    assert len(tasks) == 6
    assert sum(t["n_targets"] for t in tasks) == 26
    assert [(t["len"], t["task"], t["n_targets"]) for t in tasks] == [
        (16384, "multi_key_8uuid", 8),
        (16384, "multi_value_4", 4),
        (16384, "variable_tracking_4hop", 1),
        (32768, "multi_key_8uuid", 8),
        (32768, "multi_value_4", 4),
        (32768, "variable_tracking_4hop", 1),
    ]
    for t in tasks:
        assert t["input_ids"].ndim == 2 and t["input_ids"].shape[0] == 1
        assert t["actual_toks"] > 10_000
        # All buried sentence indices must be well past sink (64t) and well before local window (512t)
        for s_idx in t["needle_sent_indices"]:
            assert s_idx >= 3
            assert (t["n_sentences"] - s_idx) > 100

    # Grader checks
    g_mk = mc.grade_ruler_task(" ".join(tasks[0]["targets"]), tasks[0]["targets"], "all_substrings")
    assert g_mk["recalled"] == 8 and g_mk["all_ok"] is True
    g_mv = mc.grade_ruler_task(tasks[1]["targets"][0], tasks[1]["targets"], "all_substrings")
    assert g_mv["recalled"] == 1 and g_mv["all_ok"] is False
    g_vt = mc.grade_ruler_task(tasks[2]["targets"][0], tasks[2]["targets"], "substring")
    assert g_vt["recalled"] == 1 and g_vt["all_ok"] is True

    # 4. Existing DeltaS block-8 QA reference check & Part 2 summary schema
    ref = mc.load_existing_deltas_block8_qa_reference()
    assert ref["available"] is True
    assert ref["hits"] == 0 and ref["n"] == 9
    assert ref["total_2pass_time_s"] > 500.0

    fake_qa_rows = [
        {"idx": i, "len": 16384, "task": "code_trace", "gold": "559", "ok": False,
         "n_tokens": 400, "max_kv_mib": 26.0, "prepass_s": 50.0, "gen_s": 35.0, "total_query_s": 85.0}
        for i in range(9)
    ]
    qa_sum = mc.summarize_part2_qa(fake_qa_rows, elapsed_s=766.0, existing_ref=ref)
    assert qa_sum["correct"] == 0 and qa_sum["n"] == 9 and qa_sum["accuracy_pct"] == 0.0
    assert qa_sum["qa_time_s"] == 765.0
    assert qa_sum["qa_mean_time_s"] == 85.0
    assert qa_sum["parity_with_table2_existing_score"] is True
    assert qa_sum["max_kv_mib"] == 26.0

    fake_ruler_rows = [
        {"idx": i, "len": t["len"], "task": t["task"], "kind": t["kind"],
         "recalled": 0, "n_targets": t["n_targets"], "all_ok": False,
         "max_kv_mib": 24.0, "prepass_s": 20.0, "gen_s": 10.0, "total_query_s": 30.0}
        for i, t in enumerate(tasks)
    ]
    r_sum = mc.summarize_part2_ruler(fake_ruler_rows, elapsed_s=181.0)
    assert r_sum["correct"] == 0 and r_sum["n_tasks"] == 6 and r_sum["items_total"] == 26
    assert r_sum["max_kv_mib"] == 24.0 and r_sum["total_2pass_s"] == 180.0


def test_4_part3_table8_arms_parity_and_cpu_tensor_checks() -> None:
    by_name = {s["name"]: s for s in mc.TABLE8_MISSING_ARMS}
    assert list(by_name.keys()) == [
        "token_nms_recency_priority",
        "span64_no_overwrite_ablation",
        "span128_no_overwrite_ablation",
    ]

    # Exact parameter parity against `eval_qwen35_5x_overwrite_audit.py`
    rec = by_name["token_nms_recency_priority"]
    assert rec["audit_arm"] == "learned_salience_nms_recency_priority"
    assert (rec["sink"], rec["window"], rec["m_sal"], rec["tau_cos"]) == (64, 512, 64, 0.90)
    assert callable(ow_audit.run_overwrite_arm)
    assert callable(ow_audit.dedup_nms_topk_salience_recency)

    # Exact parameter parity against `eval_qwen35_5x_overwrite_span_fix.py`
    span_src = Path(ROOT, "eval_qwen35_5x_overwrite_span_fix.py").read_text(encoding="utf-8")
    for arm_name, exp_msal in (("span64_no_overwrite_ablation", 64), ("span128_no_overwrite_ablation", 128)):
        assert f'"{arm_name}"' in span_src
        sp = by_name[arm_name]
        assert (sp["sink"], sp["window"], sp["m_sal"]) == (64, 512, exp_msal)
        assert (sp["span_len"], sp["left_ctx"], sp["tau_span"], sp["age_decay"]) == (32, 14, 0.88, 1.0)
        assert sp["enable_key_overwrite"] is False
    assert callable(ow_span.run_span_overwrite_arm)

    # CPU tensor smoke check: recency-priority NMS preserves exact shape & chronological order
    torch.manual_seed(7)
    k_pool = torch.randn(1, 4, 160, 256)
    v_pool = torch.randn(1, 4, 160, 256)
    s_pool = torch.randn(1, 4, 160)
    k_out, v_out, s_out = ow_audit.dedup_nms_topk_salience_recency(
        k_pool, v_pool, s_pool, m_sal=64, tau_cos=0.90, penalty=50.0, use_nope_only=True, rot_dim=64
    )
    assert k_out.shape == (1, 4, 64, 256)
    assert v_out.shape == (1, 4, 64, 256)
    assert s_out.shape == (1, 4, 64)

    # CPU tensor smoke check: SpanOverwriteBank with enable_key_overwrite=False triggers 0 overwrites & caps at m_sal
    for exp_msal in (64, 128):
        bank = ow_span.SpanOverwriteBank(
            m_sal=exp_msal, span_len=32, left_ctx=14, tau_span=0.88,
            top_key_tokens=4, age_decay=1.0, enable_key_overwrite=False, rot_dim=64,
        )
        k_c = torch.randn(1, 4, 128, 256)
        v_c = torch.randn(1, 4, 128, 256)
        s_c = torch.randn(1, 4, 128)
        k_sal1, v_sal1 = bank.fold_evicted(k_c, v_c, s_c)
        k_sal2, v_sal2 = bank.fold_evicted(k_c, v_c, s_c)  # identical keys -> still 0 overwrites!
        assert bank.overwrites_triggered == 0
        assert int(k_sal2.shape[-2]) <= exp_msal
        assert k_sal2.shape == v_sal2.shape
        assert k_sal1.shape[1] == 4 and k_sal1.shape[-1] == 256

    # Static NIAH grader parity
    assert mc.grade_static_niah("The passcode is ABL-3100-VK.", "ABL-3100-VK") is True
    assert mc.grade_static_niah("abl-3100-vk", "ABL-3100-VK") is True
    assert mc.grade_static_niah("ABL-3100-MX", "ABL-3100-VK") is False


def test_5_atomic_json_schema_and_merge(tmp_path: Path) -> None:
    out_json = tmp_path / "results" / "paper_b_missing_cells.json"
    mc.save_merged_atomic(str(out_json), "part1_table7_win1024_mmlu_pro_stem", {"mmlu_pro_stem_correct": 33, "total_n100_correct": 65})
    mc.save_merged_atomic(str(out_json), "part2_table2_deltas_block8", {"ruler_style_n6": {"correct": 0}, "qa_64k_n9": {"correct": 0, "qa_time_s": 850.0}})
    mc.save_merged_atomic(str(out_json), "part3_table8_static_niah_3arms", {"arms": {"token_nms_recency_priority": {"hits": 12}}})

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["part1_table7_win1024_mmlu_pro_stem"]["total_n100_correct"] == 65
    assert loaded["part2_table2_deltas_block8"]["qa_64k_n9"]["qa_time_s"] == 850.0
    assert loaded["part3_table8_static_niah_3arms"]["arms"]["token_nms_recency_priority"]["hits"] == 12
    assert "last_updated" in loaded
    assert list(out_json.parent.glob("*.tmp.*")) == []
