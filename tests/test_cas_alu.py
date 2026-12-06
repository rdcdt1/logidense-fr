"""CPU-only verification suite for Symbolic Thinking v2 (`cas_alu.py`, 0 GPU)."""
from __future__ import annotations

import os
import sys
import time
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from cas_alu import (
    CasSession,
    PersistentCasWorker,
    ThrashGuard,
    build_cas_messages,
    check_cas_trigger,
    generate_batch_with_cas_alu,
    generate_with_cas_alu,
    validate_cas_ast,
)
from looped_qwen3 import LoopConfig, LoopedQwen3, LoopedStaticCache


def test_real_olympiad_and_stem_cas_session() -> None:
    s = CasSession()

    # 1. Exact aime25-1 arithmetic thrash fix + persistent variable binding
    r1 = s.eval_line("AB = 4 + 16 + 8")
    assert r1["ok"] and r1["result"] == "28", r1
    r2 = s.eval_line("AB + 4")
    assert r2["ok"] and r2["result"] == "32", r2

    # 2. Exact mmlu_pro_stem float division that caused 4096-tok truncation
    r3 = s.eval_line("q = 14.0625 / 0.00390625")
    assert r3["ok"] and r3["result"] == "3600", r3
    r4 = s.eval_line("sqrt(q)")
    assert r4["ok"] and r4["result"] == "60", r4

    # 3. Exact mmlupro-stem-3367 entropy where Super-V4 guessed 2.25 instead of 2.5
    r5 = s.eval_line("H = -(2*(1/4)*log2(1/4) + 4*(1/8)*log2(1/8))")
    assert r5["ok"] and r5["result"] == "5/2", r5
    r5f = s.eval_line("N(H, 4)")
    assert r5f["ok"] and r5f["result"] == "2.5", r5f

    # 4. Exact aime25-11 polynomial factoring that wasted hundreds of tokens
    r6 = s.eval_line("factor(-x^2 + 74*x + 75)")
    assert r6["ok"] and "x - 75" in r6["result"] and "x + 1" in r6["result"], r6

    # 5. Exact aime24-79 13th-roots-of-unity product (4096t -> 2 lines!)
    r7 = s.eval_line("P = expand(((1 + I)**13 - 1) * ((1 - I)**13 - 1))")
    assert r7["ok"] and r7["result"] == "8321", r7
    r8 = s.eval_line("P % 1000")
    assert r8["ok"] and r8["result"] == "321", r8

    # 6. Equation solving (`==` auto-Eq + systems) + exact rational variable division
    r9 = s.eval_line("solve(2*x + 5 == 17, x)")
    assert r9["ok"] and r9["result"] == "[6]", r9
    r10 = s.eval_line("solve([u + v == 10, 2*u - v == 5], [u, v])")
    assert r10["ok"] and "u: 5" in r10["result"] and "v: 5" in r10["result"], r10
    r11 = s.eval_line("num_a = 3; num_b = 4; num_a / num_b")
    assert r11["ok"] and r11["result"] == "3/4", r11

    # 7. Calculus & number theory
    r12 = s.eval_line("integrate(x**2 - 1, (x, 1, 3))")
    assert r12["ok"] and r12["result"] == "20/3", r12
    r13 = s.eval_line("pow(7, 100, 1000)")
    assert r13["ok"] and r13["result"] == "1", r13
    r14 = s.eval_line("modinv(17, 1000)")
    assert r14["ok"] and r14["result"] == "353", r14
    r15 = s.eval_line("factorint(2025)")
    assert r15["ok"] and r15["result"] == "{3: 4, 5: 2}", r15
    r16 = s.eval_line("crt([3, 5, 7], [2, 3, 2])")
    assert r16["ok"] and r16["result"] == "(23, 105)", r16
    r17 = s.eval_line("comb(12, 5)")
    assert r17["ok"] and r17["result"] == "792", r17

    # 8. Real live-trace fixes from aime24-79 / aime25-23 / aime24-65:
    # (a) `resultant` + `f(x)=` shorthand + harmless `from sympy import resultant`
    r18 = s.eval_line("f(x) = x**2 - 2*x + 2; g(x) = x**13 - 1; resultant(f, g, x)")
    assert r18["ok"] and r18["result"] == "8321", r18
    r19 = s.eval_line("from sympy import resultant; resultant(x**2 - 2*x + 2, x**13 - 1, x) % 1000")
    assert r19["ok"] and r19["result"] == "321", r19
    # (b) Implicit multiplication (`5x`, `3V`, `2(x+1)`) while preserving scientific notation (`1.38e-23`)
    r20 = s.eval_line("solve(cos(5x) == 0, x)")
    assert r20["ok"] and "pi/10" in r20["result"], r20
    r21 = s.eval_line("V = 12; A = 9; r = 3V / A")
    assert r21["ok"] and r21["result"] == "4", r21
    r22 = s.eval_line("1.38e-23 * 290 * 22000")
    assert r22["ok"] and "8.8044e-17" in r22["result"], r22
    # (c) Callable-builtin shadowing guard (`prod = 1` MUST NOT break future `prod(...)`!)
    r23a = s.eval_line("prod = 99")
    assert r23a["ok"] and r23a["result"] == "99", r23a
    r23b = s.eval_line("prod(k for k in range(1, 6))")
    assert r23b["ok"] and r23b["result"] == "120", r23b

    print("[PASS] test_real_olympiad_and_stem_cas_session (24/24 exact AIME/MMLU/CAS checks)")


def test_ast_security_and_worker_timeout_recovery() -> None:
    bad_exprs = [
        "__import__('os').system('echo hi')",
        "open('secret.txt').read()",
        "10**100000",
        "factorial(99999)",
        "sum(range(10000000))",
        "(1).__class__.__base__",
        "eval('1+1')",
    ]
    for expr in bad_exprs:
        ok, reason = validate_cas_ast(expr)
        assert not ok, f"Should have blocked {expr!r}, got ok={ok}"

    with PersistentCasWorker(timeout_s=0.6) as w:
        t0 = time.perf_counter()
        r1 = w.eval_line("k = 12; comb(k, 5)")
        dt1 = (time.perf_counter() - t0) * 1000
        assert r1["ok"] and r1["result"] == "792", r1
        # Persistent binding across IPC calls
        t1 = time.perf_counter()
        r2 = w.eval_line("k * 10")
        dt_warm = (time.perf_counter() - t1) * 1000
        assert r2["ok"] and r2["result"] == "120", r2

        # Reset clears bindings
        w.reset()
        r3 = w.eval_line("factor(k**2 - 1)")
        assert r3["ok"] and "k - 1" in r3["result"], r3

        # Hard timeout preemption on pathological slow sum, followed by clean recovery
        r_slow = w.eval_line("sum(pow(i, 999, 1000003) for i in range(49000) for _ in range(100))")
        assert not r_slow["ok"] and "timeout" in r_slow["error"], r_slow
        r_rec = w.eval_line("2 + 2")
        assert r_rec["ok"] and r_rec["result"] == "4", r_rec

    print(f"[PASS] test_ast_security_and_worker_timeout_recovery (7/7 blocked, warm={dt_warm:.1f}ms, timeout recovered)")


def test_trigger_and_thrash_guard() -> None:
    assert check_cas_trigger("Let x be unknown.\n[CAS] solve(x**2 - 9, x) =>") == "solve(x**2 - 9, x)"
    assert check_cas_trigger("CAS: 14.0625 / 0.00390625 => ") == "14.0625 / 0.00390625"
    assert check_cas_trigger("Therefore x => 5") is None
    assert check_cas_trigger("[CAS] x = 5 => 5\nNext line") is None

    # Realistic aime25-1 thrash text MUST NOT fire mid-sentence, MUST fire cleanly on trailing newline
    thrash_mid = (
        "Let's find the length AB on triangle ABC.\n" * 8
        + "AD = 4, DE = 16, EB = 8. So total AB = 4+16+8 = 32.\n"
        + "Wait - E is at 20, B is at 28. Contradiction!\n"
        + "Hold on, let me check again: 4 + 16 + 8 = 32, but 20 + 8 = 28.\n"
        + "Actually wait, let's check positions again. Oops, mistake? Contradiction!\n"
        + "Wait — let me re-check: AB = 28 — contradiction. Wait, f(d) = d^2 -"
    )
    g = ThrashGuard()
    assert g.check(thrash_mid) is None and g.interventions == 0, "Must never slice mid-equation!"
    piv = g.check(thrash_mid + "\n")
    assert piv is not None and "[CAS]" in piv and g.interventions == 1, piv

    # Clean unique multi-step math proof must NOT trigger ThrashGuard
    clean_txt = (
        "Step 1: Factor the quadratic polynomial x^2 - 5x + 6 = (x - 2)(x - 3) to obtain both roots.\n"
        "Step 2: By Vieta's formulas, the sum of roots is r1 + r2 = 5 and the product is r1 * r2 = 6.\n"
        "Step 3: Express the sum of squares via S2 = (r1 + r2)^2 - 2*r1*r2 = 25 - 12 = 13.\n"
        "Step 4: Compute the sum of cubes S3 = (r1 + r2)^3 - 3*r1*r2*(r1 + r2) = 125 - 90 = 35.\n"
        "Step 5: Evaluate the fourth power sum S4 = S2^2 - 2*(r1*r2)^2 = 169 - 72 = 97.\n"
        "Step 6: Verify directly using the roots r1 = 2 and r2 = 3: 2^4 + 3^4 = 16 + 81 = 97.\n"
        "Step 7: Both methods agree identically, so the exact integer answer is \\boxed{97}.\n"
    )
    g2 = ThrashGuard()
    assert g2.check(clean_txt) is None and g2.interventions == 0

    msgs = build_cas_messages({"question": "Find x."}, "aime_24_25")
    assert len(msgs) == 2 and "[CAS]" in msgs[0]["content"]
    print("[PASS] test_trigger_and_thrash_guard")


class _ScriptedEmitWrapper:
    """Deterministic wrapper that forces a tiny model to emit a scripted `[CAS]` sequence for KV-injection testing."""

    def __init__(self, inner: Any, scripted_tokens: list[int]) -> None:
        self.inner = inner
        self.config = inner.config
        self.scripted = list(scripted_tokens)
        self.cursor = 0

    def eval(self) -> _ScriptedEmitWrapper:
        self.inner.eval()
        return self

    def parameters(self) -> Any:
        return self.inner.parameters()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self.inner(*args, **kwargs)
        if self.cursor < len(self.scripted):
            tok_id = self.scripted[self.cursor]
            self.cursor += 1
            if hasattr(out, "logits"):
                logits = out.logits.clone()
                logits.fill_(-1e4)
                logits[:, -1, tok_id] = 100.0
                out.logits = logits
            else:
                logits = out["logits"].clone()
                logits.fill_(-1e4)
                logits[:, -1, tok_id] = 100.0
                out = dict(out)
                out["logits"] = logits
        return out


def test_kv_injection_and_bit_exact_parity() -> None:
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(7)
    base_m = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(tok),
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        max_position_embeddings=512,
    )).eval()
    lcfg = LoopConfig(
        core_start=1, core_end=3, coda_lora_layers=1,
        entry_rank=4, mixer_rank=4, lora_rank=4, coda_lora_rank=4,
        num_passes=2, loop_cd_omega=0.15,
    )
    looped_m = LoopedQwen3(base_m, cfg=lcfg).eval()
    prompt = "Solve: 14.0625 / 0.00390625\n"

    # 1. Bit-exact parity with standard generation when CAS & ThrashGuard disabled (raw Qwen3)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    ref_ids = base_m.generate(
        input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
        max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id,
    )
    ref_txt = tok.decode(ref_ids[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    cas_off = generate_with_cas_alu(
        base_m, tok, prompt, is_looped=False, max_new_tokens=16, temperature=0.0,
        enable_cas=False, enable_thrash_guard=False,
    )
    assert cas_off["text"] == ref_txt, f"Raw Qwen3 parity mismatch: {cas_off['text']!r} vs {ref_txt!r}"

    # 2. Bit-exact parity on LoopedQwen3 (T=2, omega=0.15)
    ref_l_ids = looped_m.generate(
        input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
        max_new_tokens=16, num_passes=2, loop_cd_omega=0.15, temperature=0.0,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id,
    )
    ref_l_txt = tok.decode(ref_l_ids[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    cas_l_off = generate_with_cas_alu(
        looped_m, tok, prompt, is_looped=True, num_passes=2, omega=0.15, max_new_tokens=16, temperature=0.0,
        enable_cas=False, enable_thrash_guard=False,
    )
    assert cas_l_off["text"] == ref_l_txt, f"LoopedQwen3 parity mismatch: {cas_l_off['text']!r} vs {ref_l_txt!r}"

    # 3. Live multi-step `[CAS]` KV-cache injection on BOTH raw Qwen3 AND LoopedQwen3 (T=2)!
    # Scripted emission: `[CAS] a = 14.0625 / 0.00390625 =>` (CAS injects ` 3600\n`),
    # then `[CAS] a + 1 =>` (CAS injects ` 3601\n`), then `\boxed{3601}` + EOS!
    seg1 = tok.encode("[CAS] a = 14.0625 / 0.00390625 =>", add_special_tokens=False)
    seg2 = tok.encode("[CAS] a + 1 =>", add_special_tokens=False)
    seg3 = tok.encode("\\boxed{3601}", add_special_tokens=False) + [int(tok.eos_token_id)]
    # Note: after each CAS injection, `_step_model(inj_t)` consumes 1 extra wrapper step before returning next_logits!
    # Our wrapper advances on each forward call:
    # prefill -> seg1[0], step(seg1[0]) -> seg1[1], ..., step(seg1[-1]) -> dummy (ignored, replaced by CAS inj!),
    # step(inj1) -> seg2[0], ..., step(seg2[-1]) -> dummy (replaced by CAS inj2!), step(inj2) -> seg3[0] ...
    dummy = seg3[0]
    script = seg1 + [dummy] + seg2 + [dummy] + seg3

    for label, mdl, is_lp, npass in [("RawQwen3", base_m, False, 1), ("LoopedQwen3_T2", looped_m, True, 2)]:
        wrapped = _ScriptedEmitWrapper(mdl, script)
        out = generate_with_cas_alu(
            wrapped, tok, prompt, is_looped=is_lp, num_passes=npass, omega=0.15 if is_lp else 0.0,
            max_new_tokens=64, temperature=0.0, enable_cas=True, enable_thrash_guard=False,
        )
        assert out["cas_calls"] == 2 and out["cas_ok"] == 2 and out["cas_err"] == 0, (label, out)
        assert "=> 3600\n" in out["text"], (label, out["text"])
        assert "=> 3601\n" in out["text"], (label, out["text"])
        assert "\\boxed{3601}" in out["text"], (label, out["text"])

    print("[PASS] test_kv_injection_and_bit_exact_parity (Raw Qwen3 + LoopedQwen3 T=2 bit-exact + live 2-step CAS KV inject!)")

    # 4. LoopedStaticCache parity vs LoopedDynamicCache (CPU)
    sc = LoopedStaticCache(looped_m.config, num_passes=2, max_cache_len=64)
    l0 = enc["input_ids"].shape[1]
    out_dyn = looped_m(input_ids=enc["input_ids"], use_cache=True, num_passes=2, loop_cd_omega=0.15)
    out_sta = looped_m(
        input_ids=enc["input_ids"], past_key_values=sc, use_cache=True,
        num_passes=2, loop_cd_omega=0.15, cache_position=torch.arange(l0, dtype=torch.long),
    )
    diff_pref = float((out_dyn["logits"][:, -1, :] - out_sta["logits"][:, -1, :]).abs().max().item())
    assert diff_pref < 1e-4, diff_pref
    nxt_tok = torch.tensor([[int(out_dyn["logits"][:, -1, :].argmax(dim=-1).item())]])
    out_dyn1 = looped_m(input_ids=nxt_tok, past_key_values=out_dyn["past_key_values"], use_cache=True, num_passes=2, loop_cd_omega=0.15)
    out_sta1 = looped_m(
        input_ids=nxt_tok, past_key_values=sc, use_cache=True,
        num_passes=2, loop_cd_omega=0.15, position_ids=torch.tensor([[l0]]), cache_position=torch.tensor([l0]),
    )
    diff_dec = float((out_dyn1["logits"][:, -1, :] - out_sta1["logits"][:, -1, :]).abs().max().item())
    assert diff_dec < 1e-4, diff_dec

    # 5. Lockstep batched `generate_batch_with_cas_alu(bs=2)` parity + independent CAS sessions
    batch_res = generate_batch_with_cas_alu(
        looped_m, tok, [prompt, prompt + "Extra context."], bs=2, is_looped=True, num_passes=2, omega=0.15,
        max_new_tokens=16, temperature=0.0, enable_cas=True, enable_thrash_guard=False,
    )
    assert len(batch_res) == 2 and batch_res[0]["text"] == ref_l_txt, (batch_res[0]["text"], ref_l_txt)
    print(f"[PASS] test_static_cache_and_batched_cas_parity (StaticCache diff={diff_dec:.1e}, lockstep bs=2 bit-exact!)")


if __name__ == "__main__":
    test_real_olympiad_and_stem_cas_session()
    test_ast_security_and_worker_timeout_recovery()
    test_trigger_and_thrash_guard()
    test_kv_injection_and_bit_exact_parity()
    print("\nALL SYMBOLIC THINKING V2 (CAS_ALU) CPU TESTS PASSED!")
