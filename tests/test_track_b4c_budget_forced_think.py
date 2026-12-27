"""100% Pure CPU-Only Unit & CLI Tests for Stage N-7 (`eval_track_b4c_budget_forced_think.py`).

CRITICAL: Never touches CUDA/GPU (`CUDA_VISIBLE_DEVICES='-1'` enforced before importing torch).
"""
from __future__ import annotations

import os
import py_compile
import subprocess
import sys
import tempfile
from typing import Any

# Enforce strict pure-CPU execution before touching torch
os.environ["CUDA_VISIBLE_DEVICES"] = "-1" if os.name == "nt" else ""

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_track_b4c_budget_forced_think import (
    ChunkedCEKLLoss,
    ChunkedDPOKLLoss,
    _DeterministicScriptedLM,
    _exact_mcnemar_p,
    _load_disjoint_v7_v8_splits,
    _load_json_safe,
    _load_lockbox_v2,
    _save_atomic_merged,
    _train_part2_concise_think_lora,
    build_b4c_sft_and_dpo_dataset,
    clean_concise_think_trace,
    generate_batch_budget_forced_think,
    generate_budget_forced_think_tensors,
    resolve_think_close_tokens,
    select_best_think_budget,
)


class _SimpleWordTokenizer:
    """Minimal deterministic whitespace/tag tokenizer for pure-CPU batched budget-forcing tests."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {
            "<pad>": 0,
            "<unk>": 1,
            "<|im_end|>": 2,
            "p": 5,
            "q": 6,
            "early": 7,
            "force": 8,
            "extra": 9,
            "\n": 100,
            "</think>": 101,
        }
        for i in range(10):
            self.vocab[f"t{i}"] = 20 + i
            self.vocab[f"a{i}"] = 50 + i
        self.id_to_tok = {v: k for k, v in self.vocab.items()}
        self.pad_token_id = 0
        self.unk_token_id = 1
        self.eos_token_id = 2
        self.padding_side = "left"

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.vocab.get(token, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        out: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("</think>", i):
                out.append(self.vocab["</think>"])
                i += len("</think>")
            elif text[i] == "\n":
                out.append(self.vocab["\n"])
                i += 1
            elif text[i] == " ":
                i += 1
            else:
                j = i
                while j < len(text) and text[j] not in (" ", "\n") and not text.startswith("</think>", j):
                    j += 1
                tok = text[i:j]
                out.append(self.vocab.get(tok, self.unk_token_id))
                i = j
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        parts: list[str] = []
        for tid in ids:
            if skip_special_tokens and tid in (self.pad_token_id, self.eos_token_id):
                continue
            parts.append(self.id_to_tok.get(int(tid), f"<{tid}>"))
        return " ".join(parts).replace(" \n ", "\n").replace(" \n", "\n").replace("\n ", "\n")

    def __call__(self, texts: list[str], return_tensors: str = "pt", padding: bool = True, add_special_tokens: bool = False) -> dict[str, torch.Tensor]:
        _ = return_tensors, add_special_tokens
        seqs = [self.encode(t) for t in texts]
        max_len = max(len(s) for s in seqs) if padding else len(seqs[0])
        ids_rows = []
        mask_rows = []
        for s in seqs:
            pad_n = max_len - len(s)
            if self.padding_side == "left":
                ids_rows.append([self.pad_token_id] * pad_n + s)
                mask_rows.append([0] * pad_n + [1] * len(s))
            else:
                ids_rows.append(s + [self.pad_token_id] * pad_n)
                mask_rows.append([1] * len(s) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(ids_rows, dtype=torch.long),
            "attention_mask": torch.tensor(mask_rows, dtype=torch.long),
        }


def test_0_strict_cpu_only_environment() -> None:
    assert not torch.cuda.is_available(), "Tests must run strictly on CPU (CUDA_VISIBLE_DEVICES='-1')!"


def test_1_budget_forced_natural_early_close_undisrupted() -> None:
    """Verify (a) natural early `</think>` before `think_budget` (including exact boundary) is NOT disrupted."""
    close_seq = [100, 101, 100]
    lm = _DeterministicScriptedLM(
        vocab_size=128, pad_id=0, eos_id=2, think_end_id=101, early_trigger_tok=7, early_close_after=3, answer_eos_after=2
    )
    prompt = torch.tensor([[5, 7, 6]], dtype=torch.long)

    # Strictly before budget (`3 < 8`)
    r1 = generate_budget_forced_think_tensors(
        lm, prompt, think_budget=8, answer_budget=5, think_end_id=101, close_seq_ids=close_seq,
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    assert r1["closed_naturally"][0] is True
    assert r1["forced_close"][0] is False
    assert r1["hit_eos"][0] is True
    assert r1["think_steps"][0] == 3
    assert r1["answer_steps"][0] == 2
    assert r1["per_item_gen_ids"][0] == [20, 21, 22, 101, 50, 51]

    # Exact boundary (`early_close_after=3` emitted at step 3 when `think_budget=4` -> still natural, zero injection!)
    r_edge = generate_budget_forced_think_tensors(
        lm, prompt, think_budget=4, answer_budget=5, think_end_id=101, close_seq_ids=close_seq,
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    assert r_edge["closed_naturally"][0] is True
    assert r_edge["forced_close"][0] is False
    assert r_edge["per_item_gen_ids"][0] == [20, 21, 22, 101, 50, 51]


def test_2_budget_forced_injection_and_answer_budget() -> None:
    """Verify (b) hitting `think_budget` injects EXACT `\\n</think>\\n` and grants up to `answer_budget` tokens."""
    tok = _SimpleWordTokenizer()
    tid, close_seq = resolve_think_close_tokens(tok)
    assert tid == 101 and close_seq == [100, 101, 100]

    # Case 2a: Never emits EOS in answer -> must get exact `think_budget=5`, exact `[100, 101, 100]`, exact `answer_budget=4`
    lm = _DeterministicScriptedLM(
        vocab_size=128, pad_id=0, eos_id=2, think_end_id=101, early_trigger_tok=7, early_close_after=99, answer_eos_after=99
    )
    p_force = torch.tensor([[5, 8, 6]], dtype=torch.long)
    r = generate_budget_forced_think_tensors(
        lm, p_force, think_budget=5, answer_budget=4, think_end_id=tid, close_seq_ids=close_seq,
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    assert r["forced_close"][0] is True
    assert r["closed_naturally"][0] is False
    assert r["hit_answer_cap"][0] is True
    assert r["think_steps"][0] == 5
    assert r["answer_steps"][0] == 4
    assert r["per_item_gen_ids"][0] == [20, 21, 22, 23, 24, 100, 101, 100, 50, 51, 52, 53]

    # Case 2b: Force-closed at `think_budget=2`, then emits EOS after 2 answer tokens (< `answer_budget=6`)
    lm_eos = _DeterministicScriptedLM(
        vocab_size=128, pad_id=0, eos_id=2, think_end_id=101, early_trigger_tok=7, early_close_after=99, answer_eos_after=2
    )
    p_trig = torch.tensor([[5, 7, 6]], dtype=torch.long)
    r_eos = generate_budget_forced_think_tensors(
        lm_eos, p_trig, think_budget=2, answer_budget=6, think_end_id=tid, close_seq_ids=close_seq,
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    assert r_eos["forced_close"][0] is True
    assert r_eos["hit_eos"][0] is True
    assert r_eos["hit_answer_cap"][0] is False
    assert r_eos["per_item_gen_ids"][0] == [20, 21, 100, 101, 100, 50, 51]

    # Case 2c: Edge case `think_budget=0` injects close_seq immediately at step 0
    r_zero = generate_budget_forced_think_tensors(
        lm, p_force, think_budget=0, answer_budget=3, think_end_id=tid, close_seq_ids=close_seq,
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    assert r_zero["forced_close"][0] is True
    assert r_zero["think_steps"][0] == 0 and r_zero["answer_steps"][0] == 3
    assert r_zero["per_item_gen_ids"][0] == [100, 101, 100, 50, 51, 52]


def test_3_left_padded_b2_matches_b1_token_for_token() -> None:
    """Verify (c) `B=2` left-padded budget-forced generation matches `B=1` token-for-token on BOTH scripted LM & real Qwen3_5ForCausalLM."""
    tok = _SimpleWordTokenizer()
    lm = _DeterministicScriptedLM(
        vocab_size=128, pad_id=0, eos_id=2, think_end_id=101, early_trigger_tok=7, early_close_after=3, answer_eos_after=2
    )
    prompts = ["p early q", "p force q extra extra"]  # different lengths -> triggers left-padding in bs=2!

    out_b1 = generate_batch_budget_forced_think(
        lm, tok, prompts, think_budget=5, answer_budget=4, bs=1, eos_list=[2],
        temperature=0.0, use_cudagraph=False, stop_on_boxed_repeat=0, verbose=False,
    )
    out_b2 = generate_batch_budget_forced_think(
        lm, tok, prompts, think_budget=5, answer_budget=4, bs=2, eos_list=[2],
        temperature=0.0, use_cudagraph=False, stop_on_boxed_repeat=0, verbose=False,
    )
    for i in range(2):
        assert out_b2[i]["gen_ids"] == out_b1[i]["gen_ids"], f"Prompt {i} gen_ids mismatch: {out_b2[i]} vs {out_b1[i]}"
        assert out_b2[i]["text"] == out_b1[i]["text"]
        assert out_b2[i]["closed_naturally"] == out_b1[i]["closed_naturally"]
        assert out_b2[i]["forced_close"] == out_b1[i]["forced_close"]
    assert out_b2[0]["closed_naturally"] is True and out_b2[0]["forced_close"] is False
    assert out_b2[1]["closed_naturally"] is False and out_b2[1]["forced_close"] is True

    # Now verify on a REAL tiny `Qwen3_5ForCausalLM` (hybrid GDN `linear_attention` + `full_attention`) on CPU!
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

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
    torch.manual_seed(31415)
    tiny_qwen = Qwen3_5ForCausalLM(tcfg).eval()
    for p in tiny_qwen.parameters():
        p.requires_grad_(False)

    q0 = torch.randint(3, 90, (1, 9))
    q1 = torch.randint(3, 90, (1, 14))
    g0 = generate_budget_forced_think_tensors(
        tiny_qwen, q0, think_budget=4, answer_budget=4, think_end_id=101, close_seq_ids=[100, 101, 100],
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    g1 = generate_budget_forced_think_tensors(
        tiny_qwen, q1, think_budget=4, answer_budget=4, think_end_id=101, close_seq_ids=[100, 101, 100],
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    q_b2 = torch.cat([torch.cat([torch.zeros((1, 5), dtype=torch.long), q0], dim=1), q1], dim=0)
    m_b2 = torch.ones((2, 14), dtype=torch.long)
    m_b2[0, :5] = 0
    gb2 = generate_budget_forced_think_tensors(
        tiny_qwen, q_b2, attention_mask=m_b2, think_budget=4, answer_budget=4, think_end_id=101, close_seq_ids=[100, 101, 100],
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    assert gb2["per_item_gen_ids"][0] == g0["per_item_gen_ids"][0], "Real Qwen3.5 B=2 row 0 != B=1!"
    assert gb2["per_item_gen_ids"][1] == g1["per_item_gen_ids"][0], "Real Qwen3.5 B=2 row 1 != B=1!"
    assert gb2["backend"] == "qwen35_eager"


def test_4_chunked_ce_kl_and_dpo_kl_exact_gradient_parity() -> None:
    """Verify exact gradient parity (`< 1e-5`) of `ChunkedCEKLLoss` AND `ChunkedDPOKLLoss` vs naive full-seq logits."""
    torch.manual_seed(20267)
    B, L_w, L_l, D, V = 1, 96, 84, 64, 192
    lm_head = nn.Linear(D, V, bias=False)
    for p in lm_head.parameters():
        p.requires_grad_(False)

    h_w0 = torch.randn(B, L_w, D)
    h_l0 = torch.randn(B, L_l, D)
    h_rw = h_w0 + 0.04 * torch.randn(B, L_w, D)
    h_rl = h_l0 + 0.04 * torch.randn(B, L_l, D)
    t_w = torch.randint(0, V, (B, L_w))
    t_l = torch.randint(0, V, (B, L_l))
    m_w = torch.ones(B, L_w)
    m_w[:, :11] = 0.0
    m_l = torch.ones(B, L_l)
    m_l[:, :7] = 0.0
    pw = torch.tensor([1.25])

    for chunk_sz in (64, 29):
        # 4a. ChunkedCEKLLoss exact parity
        hc = h_w0.clone().requires_grad_(True)
        ce_crit = ChunkedCEKLLoss(beta_kl=3.0, chunk_size=chunk_sz)
        loss_c, _ = ce_crit(hc, t_w, h_rw, lm_head, mask=m_w)
        loss_c.backward()

        hn = h_w0.clone().requires_grad_(True)
        lp = F.log_softmax(lm_head(hn).float(), dim=-1)
        lpr = F.log_softmax(lm_head(h_rw).float().detach(), dim=-1)
        ce_n = ((-lp.gather(-1, t_w.unsqueeze(-1)).squeeze(-1)) * m_w).sum(dim=1) / m_w.sum(dim=1)
        kl_n = ((lp.exp() * (lp - lpr)).sum(dim=-1) * m_w).sum(dim=1) / m_w.sum(dim=1)
        loss_n = (ce_n + 3.0 * kl_n).mean()
        loss_n.backward()

        assert abs(float(loss_c.item()) - float(loss_n.item())) < 1e-5
        assert float((hc.grad - hn.grad).abs().max().item()) < 1e-5

        # 4b. ChunkedDPOKLLoss exact parity
        hwc = h_w0.clone().requires_grad_(True)
        hlc = h_l0.clone().requires_grad_(True)
        dpo_crit = ChunkedDPOKLLoss(beta_dpo=2.0, beta_kl=3.0, sft_nll_weight=0.1, chunk_size=chunk_sz)
        ld_c, _ = dpo_crit(hwc, t_w, h_rw, hlc, t_l, h_rl, lm_head, mask_win=m_w, mask_lose=m_l, pair_weights=pw)
        ld_c.backward()

        hwn = h_w0.clone().requires_grad_(True)
        hln = h_l0.clone().requires_grad_(True)
        lpw = F.log_softmax(lm_head(hwn).float(), dim=-1)
        lpl = F.log_softmax(lm_head(hln).float(), dim=-1)
        lprw = F.log_softmax(lm_head(h_rw).float().detach(), dim=-1)
        lprl = F.log_softmax(lm_head(h_rl).float().detach(), dim=-1)

        cw, cl = m_w.sum(dim=1), m_l.sum(dim=1)
        mlpw = (lpw.gather(-1, t_w.unsqueeze(-1)).squeeze(-1) * m_w).sum(dim=1) / cw
        mlprw = (lprw.gather(-1, t_w.unsqueeze(-1)).squeeze(-1) * m_w).sum(dim=1) / cw
        mlpl = (lpl.gather(-1, t_l.unsqueeze(-1)).squeeze(-1) * m_l).sum(dim=1) / cl
        mlprl = (lprl.gather(-1, t_l.unsqueeze(-1)).squeeze(-1) * m_l).sum(dim=1) / cl
        mklw = ((lpw.exp() * (lpw - lprw)).sum(dim=-1) * m_w).sum(dim=1) / cw
        mkll = ((lpl.exp() * (lpl - lprl)).sum(dim=-1) * m_l).sum(dim=1) / cl
        margin = 2.0 * ((mlpw - mlprw) - (mlpl - mlprl))
        ld_n = (pw * F.softplus(-margin)).mean() + 3.0 * 0.5 * (mklw.mean() + mkll.mean()) + 0.1 * (-mlpw).mean()
        ld_n.backward()

        assert abs(float(ld_c.item()) - float(ld_n.item())) < 1e-5
        assert float((hwc.grad - hwn.grad).abs().max().item()) < 1e-5
        assert float((hlc.grad - hln.grad).abs().max().item()) < 1e-5


def test_5_concise_think_cleaner_dataset_and_sweep_selector() -> None:
    """Verify synthetic concise `<think>` cleaning, SFT+DPO dataset building, and budget sweep selection."""
    # Cleaner preserves absence of `<think>` opening tag (chat-template continuation!), dedups lines, trims forced tail, dedups boxed spam
    raw_forced = (
        "First we compute the discriminant carefully and verify all roots.\n"
        "First we compute the discriminant carefully and verify all roots.\n"
        "Therefore x = 42 satisfies every constraint in the problem statement.\n"
        "Wait let us check another case where y ="
        "\n</think>\n"
        "Therefore the answer is \\boxed{42} \\boxed{42} \\boxed{42}"
    )
    cleaned = clean_concise_think_trace(raw_forced, forced_close=True)
    assert not cleaned.startswith("<think>")
    assert cleaned.count("First we compute the discriminant carefully") == 1
    assert "Wait let us check another case" not in cleaned
    assert "</think>\n" in cleaned
    assert cleaned.count("\\boxed{42}") == 1

    # Dataset builder produces SFT targets + both pair types
    rollouts = [
        [
            {"task_id": "t1", "prompt": "P1", "text": "short\n</think>\n\\boxed{7}", "n_tokens": 200, "closed_think": True, "closed_naturally": True, "forced_close": False, "truncated": False, "correct": True},
            {"task_id": "t1", "prompt": "P1", "text": "wrong\n</think>\n\\boxed{9}", "n_tokens": 900, "closed_think": True, "closed_naturally": False, "forced_close": True, "truncated": False, "correct": False},
        ],
        [
            {"task_id": "t2", "prompt": "P2", "text": "nat\n</think>\n\\boxed{3}", "n_tokens": 300, "closed_think": True, "closed_naturally": True, "forced_close": False, "truncated": False, "correct": True},
            {"task_id": "t2", "prompt": "P2", "text": "forced long\n</think>\n\\boxed{3}", "n_tokens": 800, "closed_think": True, "closed_naturally": False, "forced_close": True, "truncated": False, "correct": True},
        ],
    ]
    sft, dpo = build_b4c_sft_and_dpo_dataset(rollouts)
    assert len(sft) == 2 and len(dpo) == 2
    assert {p["pair_type"] for p in dpo} == {"verified_concise_vs_fail", "concise_vs_longer_or_forced"}

    # Sweep selector maximizes pass1, tie-breaks by lower trunc_rate, higher natural_close_rate, lower mean_tokens
    best = select_best_think_budget([
        {"think_budget": 768, "pass1": 0.65, "trunc_rate": 0.05, "natural_close_rate": 0.40, "mean_tokens": 900.0},
        {"think_budget": 1280, "pass1": 0.75, "trunc_rate": 0.05, "natural_close_rate": 0.60, "mean_tokens": 1150.0},
        {"think_budget": 1792, "pass1": 0.75, "trunc_rate": 0.05, "natural_close_rate": 0.60, "mean_tokens": 1450.0},
    ])
    assert best == 1280


def test_6_disjoint_splits_atomic_checkpoint_and_mcnemar() -> None:
    """Verify Lockbox V2 SHA-256 + 3-way disjoint splits, atomic JSON checkpointing, and exact McNemar p."""
    lb = _load_lockbox_v2()
    lb_ids = {str(it["id"]) for items in lb.values() for it in items}
    sweep_t, train_t, kl_t = _load_disjoint_v7_v8_splits(n_sweep=20, n_train=48, n_kl_val=8, seed=20267)
    s_ids = {t["id"] for t in sweep_t}
    tr_ids = {t["id"] for t in train_t}
    kl_ids = {t["id"] for t in kl_t}
    assert len(s_ids) == 20 and len(tr_ids) == 48 and len(kl_ids) == 8
    assert s_ids.isdisjoint(lb_ids) and tr_ids.isdisjoint(lb_ids) and kl_ids.isdisjoint(lb_ids)
    assert s_ids.isdisjoint(tr_ids) and s_ids.isdisjoint(kl_ids) and tr_ids.isdisjoint(kl_ids)

    # Exact McNemar p checks
    assert _exact_mcnemar_p(0, 0) == 1.0
    assert abs(_exact_mcnemar_p(6, 0) - 0.03125) < 1e-9
    assert abs(_exact_mcnemar_p(10, 1) - (2.0 * (1 + 11) * (0.5 ** 11))) < 1e-9

    # Atomic merged save/load with zero leftover temp files
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "ckpt.json")
        _save_atomic_merged(p, "part1_budget_sweep", {"best_think_budget": 1280})
        _save_atomic_merged(p, "part2_train", {"verified_mean_kl": 0.0021})
        loaded = _load_json_safe(p)
        assert loaded["part1_budget_sweep"]["best_think_budget"] == 1280
        assert loaded["part2_train"]["verified_mean_kl"] == 0.0021
        assert os.listdir(td) == ["ckpt.json"]


def test_7_end_to_end_upper_lora_train_kl_guard_cpu() -> None:
    """Verify full UpperLoRA SFT+DPO+Tight-KL (KL<=0.005) training & save/load round-trip on tiny Qwen3_5ForCausalLM."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from qwen35_onpolicy_rlvr_pingpong import attach_upper_loras, load_upper_loras, save_upper_loras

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
    torch.manual_seed(4242)
    m = Qwen3_5ForCausalLM(tcfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)

    loras = attach_upper_loras(m, start_layer=4, rank=4, alpha=8.0, lora_dtype=torch.float32)
    sft = [{"task_id": f"s{i}", "prompt_len": 8, "ids": torch.randint(3, 120, (1, 20))} for i in range(4)]
    dpo = [
        {
            "task_id": f"d{i}", "pair_weight": 1.0, "prompt_len": 8,
            "win_ids": torch.randint(3, 120, (1, 18)), "lose_ids": torch.randint(3, 120, (1, 22)),
        }
        for i in range(4)
    ]
    prose = [{"id": "p0", "prompt_len": 6, "ids": torch.randint(3, 120, (1, 18))}]
    math_c = [{"id": "m0", "prompt_len": 6, "ids": torch.randint(3, 120, (1, 18))}]

    res = _train_part2_concise_think_lora(
        m, None, loras, sft, dpo, prose_calib=prose, math_calib=math_c,
        start_layer=4, sft_epochs=1, dpo_epochs=1, kl_cap=0.005, grad_accum=2, lm_chunk=16,
    )
    assert res["kl_guard_passed"] is True
    assert res["verified_kl_prose"] <= 0.005
    assert res["verified_kl_math"] <= 0.005
    assert res["verified_max_kl"] <= 0.005

    probe = torch.randint(3, 120, (1, 12))
    with torch.no_grad():
        out_trained = m(probe).logits
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "b4c_lora.pt")
        save_upper_loras(loras, ckpt, {"kl": res["verified_mean_kl"]})
        with torch.no_grad():
            for w in loras:
                w.lora_b.zero_()
        load_upper_loras(loras, ckpt)
        with torch.no_grad():
            out_reloaded = m(probe).logits
        assert float((out_trained - out_reloaded).abs().max().item()) == 0.0


def test_8_cli_py_compile_and_cpu_smoke_subprocess() -> None:
    """Verify `py_compile` clean AND `--cpu-smoke` CLI passes in a clean pure-CPU subprocess."""
    script_path = os.path.join(ROOT, "eval_track_b4c_budget_forced_think.py")
    py_compile.compile(script_path, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1" if os.name == "nt" else ""
    proc = subprocess.run(
        [sys.executable, "-u", script_path, "--cpu-smoke"],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"--cpu-smoke failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL STAGE N-7 (TRACK B-4c) PURE CPU-ONLY SMOKE CHECKS PASSED!" in proc.stdout


if __name__ == "__main__":
    test_0_strict_cpu_only_environment()
    test_1_budget_forced_natural_early_close_undisrupted()
    test_2_budget_forced_injection_and_answer_budget()
    test_3_left_padded_b2_matches_b1_token_for_token()
    test_4_chunked_ce_kl_and_dpo_kl_exact_gradient_parity()
    test_5_concise_think_cleaner_dataset_and_sweep_selector()
    test_6_disjoint_splits_atomic_checkpoint_and_mcnemar()
    test_7_end_to_end_upper_lora_train_kl_guard_cpu()
    test_8_cli_py_compile_and_cpu_smoke_subprocess()
    print("\nALL 9/9 STAGE N-7 (TRACK B-4c) PURE CPU-ONLY UNIT TESTS PASSED!")
