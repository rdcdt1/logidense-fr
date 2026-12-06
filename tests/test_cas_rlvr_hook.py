"""Pure-CPU verification of Symbolic Thinking v2 `[CAS]`-Native RLVR (`--use-cas-alu`) in `train_looped_rlvr.py`."""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from train_looped_rlvr import (
    _prompt_any_task_cas,
    chunked_token_logp_and_kl,
    encode_completion_with_cas_mask,
    find_cas_env_char_spans,
    select_contrastive_unit,
)


def test_cas_env_mask_on_real_qwen3_tokenizer() -> None:
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    sample = (
        "Let us solve the quadratic:\n"
        "[CAS] sol = solve(4*x**2 + 8*x - 45, x) => [-9/2, 5/2]\n"
        "[Verify with CAS instead of repeating:]\n"
        "[CAS] 14.0625 / 0.00390625 => 3600\n"
        "Thus the answer is \\boxed{3600}."
    )
    spans = find_cas_env_char_spans(sample)
    assert len(spans) == 3, f"Expected 3 env spans (2 CAS outputs + 1 ThrashGuard), got {spans}"
    extracted = [sample[a:b] for a, b in spans]
    assert "[-9/2, 5/2]" in extracted[0]
    assert "[Verify with CAS instead of repeating:]" in extracted[1]
    assert "3600" in extracted[2]

    ids, mask = encode_completion_with_cas_mask(tok, sample, mask_cas_env=True)
    assert len(ids) == len(mask) and len(ids) > 10
    kept_txt = tok.decode([tid for tid, m in zip(ids, mask) if m > 0.5])
    masked_txt = tok.decode([tid for tid, m in zip(ids, mask) if m <= 0.5])
    # Policy tokens MUST include the model's `[CAS] <expr> =>` calls AND final `\boxed{3600}`
    assert "solve(4*x**2 + 8*x - 45, x)" in kept_txt, f"Missing CAS expr in kept_txt: {kept_txt!r}"
    assert "14.0625 / 0.00390625" in kept_txt, f"Missing 2nd CAS expr in kept_txt: {kept_txt!r}"
    assert "\\boxed{3600}" in kept_txt, f"Missing final answer in kept_txt: {kept_txt!r}"
    # Environment-masked tokens MUST capture SymPy results & ThrashGuard prompt!
    assert "-9/2" in masked_txt and "5/2" in masked_txt, f"SymPy result leaked into policy: {masked_txt!r}"
    assert "Verify with CAS" in masked_txt, f"ThrashGuard leaked into policy: {masked_txt!r}"

    # When mask_cas_env=False, every token stays 1.0
    ids_plain, mask_plain = encode_completion_with_cas_mask(tok, sample, mask_cas_env=False)
    assert ids_plain == ids and all(m == 1.0 for m in mask_plain)


def test_chunked_logp_kl_exact_zero_grad_on_masked_env_tokens() -> None:
    torch.manual_seed(42)
    B, T, H, V = 1, 80, 16, 128
    lm_head = nn.Linear(H, V, bias=False)
    ref_h = torch.randn(B, T, H)
    stu_h = (ref_h + 0.25 * torch.randn(B, T, H)).detach().requires_grad_(True)
    targets = torch.randint(0, V, (B, T))

    # 1. Exact parity between token_mask=None and all-ones token_mask
    lp_none, kl_none = chunked_token_logp_and_kl(stu_h, ref_h, targets, lm_head, top_k=32, chunk_size=32, token_mask=None)
    ones = torch.ones((B, T), dtype=torch.float32)
    lp_ones, kl_ones = chunked_token_logp_and_kl(stu_h, ref_h, targets, lm_head, top_k=32, chunk_size=32, token_mask=ones)
    assert torch.allclose(lp_none, lp_ones, atol=1e-5), f"Parity mismatch: {lp_none} vs {lp_ones}"
    assert torch.allclose(kl_none, kl_ones, atol=1e-5), f"KL parity mismatch: {kl_none} vs {kl_ones}"

    # 2. Exact ZERO gradient on environment-masked tokens (mask == 0) across chunk boundaries!
    mask = torch.ones((B, T), dtype=torch.float32)
    mask[:, 10:20] = 0.0
    mask[:, 60:70] = 0.0  # straddles chunk_size=64 boundary!
    stu_h2 = stu_h.detach().clone().requires_grad_(True)
    lp_m, kl_m = chunked_token_logp_and_kl(stu_h2, ref_h, targets, lm_head, top_k=32, chunk_size=32, token_mask=mask)
    (-lp_m + 0.1 * kl_m).backward()
    assert stu_h2.grad is not None
    env_grad_max = stu_h2.grad[:, list(range(10, 20)) + list(range(60, 70)), :].abs().max().item()
    pol_grad_max = stu_h2.grad[:, 0:10, :].abs().max().item()
    assert env_grad_max == 0.0, f"Expected exact 0.0 grad on env tokens, got {env_grad_max}"
    assert pol_grad_max > 1e-4, f"Expected non-zero grad on policy tokens, got {pol_grad_max}"


def test_prompt_routing_and_cas_win_bonus_guardrail() -> None:
    _, msgs_aime, c_aime = _prompt_any_task_cas({"subfamily": "v8_aime_nt_order", "prompt": "Find x."}, use_cas=True)
    assert c_aime is True and "[CAS]" in msgs_aime[0]["content"]

    _, msgs_oly, c_oly = _prompt_any_task_cas({"subfamily": "v8_oly_em_induction", "prompt": "Find B."}, use_cas=True)
    assert c_oly is True and "[CAS]" in msgs_oly[0]["content"]

    _, msgs_v7, c_v7 = _prompt_any_task_cas({"subfamily": "v7_number_theory_olympiad", "prompt": "Find p."}, use_cas=True)
    assert c_v7 is True and "[CAS]" in msgs_v7[0]["content"]

    _, msgs_code, c_code = _prompt_any_task_cas({"subfamily": "stdin_dp_state_machine", "prompt": "Solve DP."}, use_cas=True)
    assert c_code is False and "[CAS]" not in msgs_code[0]["content"]

    # Case A: Two verified wins -> prefers clean CAS-backed win
    outs = ["Hand algebra \\boxed{10}", "[CAS] 5+5 => 10\n\\boxed{10}", "Wrong \\boxed{9}"]
    lens = [400, 420, 380]
    grades = [
        {"ans_ok": True, "reward": 1.0, "reason": "ok", "degen": False},
        {"ans_ok": True, "reward": 1.0, "reason": "ok", "degen": False},
        {"ans_ok": False, "reward": -0.15, "reason": "wrong_answer", "degen": False},
    ]
    cstats = [
        {"cas_enabled": True, "cas_calls": 0, "cas_ok": 0, "cas_err": 0, "thrash": 0},
        {"cas_enabled": True, "cas_calls": 1, "cas_ok": 1, "cas_err": 0, "thrash": 0},
        {"cas_enabled": True, "cas_calls": 3, "cas_ok": 3, "cas_err": 0, "thrash": 0},
    ]
    u = select_contrastive_unit(
        "P", outs, lens, grades, "v8_aime_nt_order", max_new=1536,
        anti_rush=True, cas_stats=cstats, cas_win_bonus=0.08, mask_cas_env=True,
    )
    assert u is not None and u["win_text"] == outs[1] and u["lose_text"] == outs[2] and u["mask_cas_env"] is True

    # Case B: Wrong answer with many CAS calls MUST NEVER beat a verified correct plain win
    grades_b = [
        {"ans_ok": True, "reward": 1.0, "reason": "ok", "degen": False},
        {"ans_ok": False, "reward": -0.15, "reason": "wrong_answer", "degen": False},
    ]
    cstats_b = [
        {"cas_enabled": True, "cas_calls": 0, "cas_ok": 0, "cas_err": 0, "thrash": 0},
        {"cas_enabled": True, "cas_calls": 10, "cas_ok": 10, "cas_err": 0, "thrash": 0},
    ]
    ub = select_contrastive_unit(
        "P", outs[:2], lens[:2], grades_b, "v8_aime_nt_order", max_new=1536,
        anti_rush=True, cas_stats=cstats_b, cas_win_bonus=0.50, mask_cas_env=True,
    )
    assert ub is not None and ub["win_text"] == outs[0] and ub["lose_text"] == outs[1]


if __name__ == "__main__":
    test_cas_env_mask_on_real_qwen3_tokenizer()
    test_chunked_logp_kl_exact_zero_grad_on_masked_env_tokens()
    test_prompt_routing_and_cas_win_bonus_guardrail()
    print("ALL 3 CAS-NATIVE RLVR UNIT TESTS PASSED 100%!")
