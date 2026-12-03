"""CPU-only verification suite for Outer Conclusion-Block Carry-Over Loop (`epoch_cas_loop.py`, 0 GPU)."""
from __future__ import annotations

import os
import sys
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from epoch_cas_loop import (
    build_epoch_messages,
    extract_conclusion_block,
    has_clean_final_answer,
    jaccard_similarity,
    run_epoch_cas_loop,
)
from looped_qwen3 import LoopConfig, LoopedQwen3


def test_conclusion_and_answer_parsers() -> None:
    txt = "Scratch...\n<CONCLUSION>\n- VERIFIED: AB = 28\n- NEXT_SUBGOAL: find area\n</CONCLUSION>"
    c = extract_conclusion_block(txt)
    assert c is not None and "AB = 28" in c and "find area" in c, c

    assert has_clean_final_answer("Done: \\boxed{321}", "aime_24_25") == (True, "321")
    assert has_clean_final_answer("Bad: \\boxed{1234}", "aime_24_25") == (False, "")
    assert has_clean_final_answer("Result: \\boxed{20/3}", "math_l5") == (True, "20/3")
    assert has_clean_final_answer("The answer is (G).", "mmlu_pro_stem") == (True, "G")
    assert has_clean_final_answer("=> ANS: 42", "frontier_v2") == (True, "42")

    assert jaccard_similarity("AB = 28, AC = 91", "AB = 28, AC = 91") == 1.0
    assert jaccard_similarity("AB = 28", "completely different geometry theorem") < 0.2

    m2 = build_epoch_messages(
        {"question": "Find area."},
        "aime_24_25",
        epoch_idx=2,
        max_epochs=4,
        prior_conclusion="- VERIFIED: AB = 28",
        verified_cas_facts=["[CAS] AB = 4 + 16 + 8 => 28"],
    )
    assert "Verified [CAS] Memory" in m2[1]["content"] and "AB = 28" in m2[1]["content"]
    print("[PASS] test_conclusion_and_answer_parsers")


class _MultiCallScriptedModel:
    """Deterministic multi-epoch mock wrapper: each new prompt (`seq_len > 1` prefill) starts the next scripted response."""

    def __init__(self, inner: Any, scripts_per_call: list[list[int]]) -> None:
        self.inner = inner
        self.config = inner.config
        self.scripts = [list(s) for s in scripts_per_call]
        self.call_idx = -1
        self.cursor = 0
        self.prefill_lengths: list[int] = []

    def eval(self) -> _MultiCallScriptedModel:
        self.inner.eval()
        return self

    def parameters(self) -> Any:
        return self.inner.parameters()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        ids = kwargs.get("input_ids") if "input_ids" in kwargs else args[0]
        pos_ids = kwargs.get("position_ids")
        # Detect fresh-KV prefill (position 0!)
        if pos_ids is not None and int(pos_ids[0, 0].item()) == 0:
            self.call_idx += 1
            self.cursor = 0
            self.prefill_lengths.append(int(ids.shape[1]))

        out = self.inner(*args, **kwargs)
        if 0 <= self.call_idx < len(self.scripts):
            sc = self.scripts[self.call_idx]
            if self.cursor < len(sc):
                tok_id = sc[self.cursor]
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


def test_multi_epoch_kv_wipe_cas_carryover_and_stagnation() -> None:
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos_id = int(tok.eos_token_id)

    torch.manual_seed(11)
    base_m = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(tok),
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        max_position_embeddings=1024,
    )).eval()
    lcfg = LoopConfig(
        core_start=1, core_end=3, coda_lora_layers=1,
        entry_rank=4, mixer_rank=4, lora_rank=4, coda_lora_rank=4,
        num_passes=2, loop_cd_omega=0.15,
    )
    looped_m = LoopedQwen3(base_m, cfg=lcfg).eval()
    item = {"id": "test-aime", "question": "Given AD=4, DE=16, EB=8 on segment AB, compute 3*AB."}

    # 1. Fast 1-epoch halt when solved immediately
    s_fast = tok.encode("Easy: 3*28 = 84. \\boxed{84}", add_special_tokens=False) + [eos_id]
    m_fast = _MultiCallScriptedModel(base_m, [s_fast])
    res_fast = run_epoch_cas_loop(
        m_fast, tok, item, "aime_24_25", is_looped=False, max_epochs=5, epoch_max_new=64, enable_thrash_guard=False,
    )
    assert res_fast["epochs_used"] == 1 and res_fast["halt_reason"] == "solved" and res_fast["extracted_ans"] == "84", res_fast

    # 2. 2-epoch KV-cache wipe + persistent `[CAS]` variable carry-over (`AB` bound in Epoch 1, used live in Epoch 2!)
    # Tested on BOTH Raw Qwen3 AND LoopedQwen3 (T=2, omega=0.15)!
    dummy = tok.encode("x", add_special_tokens=False)[0]
    ep1_seg1 = tok.encode("[CAS] AB = 4 + 16 + 8 =>", add_special_tokens=False)
    ep1_seg2 = tok.encode("<CONCLUSION>\n- VERIFIED: AB = 28\n- NEXT_SUBGOAL: compute 3*AB\n</CONCLUSION>", add_special_tokens=False)
    ep1_script = ep1_seg1 + [dummy] + ep1_seg2

    ep2_seg1 = tok.encode("[CAS] AB * 3 =>", add_special_tokens=False)
    ep2_seg2 = tok.encode("Therefore \\boxed{84}", add_special_tokens=False) + [eos_id]
    ep2_script = ep2_seg1 + [dummy] + ep2_seg2

    for label, mdl, is_lp, npass in [("RawQwen3", base_m, False, 1), ("LoopedQwen3_T2", looped_m, True, 2)]:
        wrapped = _MultiCallScriptedModel(mdl, [ep1_script, ep2_script])
        res = run_epoch_cas_loop(
            wrapped, tok, item, "aime_24_25",
            is_looped=is_lp, num_passes=npass, omega=0.15 if is_lp else 0.0,
            max_epochs=5, epoch_max_new=96, enable_cas=True, enable_thrash_guard=False,
        )
        assert res["epochs_used"] == 2, (label, res)
        assert res["halt_reason"] == "solved" and res["extracted_ans"] == "84", (label, res)
        assert res["cas_calls"] == 2 and res["cas_ok"] == 2, (label, res)
        assert "[CAS] AB = 4 + 16 + 8 => 28" in res["verified_cas_facts"], (label, res["verified_cas_facts"])
        assert "[CAS] AB * 3 => 84" in res["verified_cas_facts"], (label, res["verified_cas_facts"])
        assert "=> 84\n" in res["text"] and "\\boxed{84}" in res["text"], (label, res["text"])
        assert len(wrapped.prefill_lengths) == 2, (label, wrapped.prefill_lengths)

    # 3. Adaptive stagnation halting: 3 identical stagnant conclusions halt early at epoch 3 (even with max_epochs=8!)
    stag_script = tok.encode("<CONCLUSION>\n- VERIFIED: none\n- NEXT_SUBGOAL: still stuck on same step\n</CONCLUSION>", add_special_tokens=False)
    m_stag = _MultiCallScriptedModel(base_m, [stag_script] * 8)
    res_stag = run_epoch_cas_loop(
        m_stag, tok, item, "aime_24_25",
        is_looped=False, max_epochs=8, max_stagnant=2, epoch_max_new=64, enable_cas=True, enable_thrash_guard=False,
    )
    assert res_stag["halt_reason"] == "stagnant" and res_stag["epochs_used"] == 3, res_stag

    print("[PASS] test_multi_epoch_kv_wipe_cas_carryover_and_stagnation (Raw Qwen3 + LoopedQwen3 T=2 + adaptive halt!)")


if __name__ == "__main__":
    test_conclusion_and_answer_parsers()
    test_multi_epoch_kv_wipe_cas_carryover_and_stagnation()
    print("\nALL OUTER CONCLUSION-BLOCK CARRY-OVER LOOP CPU TESTS PASSED!")
