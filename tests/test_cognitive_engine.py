"""0-GPU CPU unit tests for Track C-1: Unified Persistent 3-Tier Cognitive Engine (`cognitive_engine.py`).

Tests the complete Wake -> Sleep -> Temporal Overwrite (Anti-Stale-Shadow) -> Cold Recall ->
Disk Save/Reload -> Zero-Interference lifecycle on CPU!

Run:
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u tests/test_cognitive_engine.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cognitive_engine import LogiDenseCognitiveEngine
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


class _DummyTok:
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [5 + (ord(c) % 110) for c in text[:80]] or [5]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(x)) for x in ids)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kwargs):
        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:"


def _build_tiny_model(seed: int = 31) -> PingPongLoopedQwen3:
    torch.manual_seed(seed)
    qcfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=10,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256,
    )
    base = Qwen3ForCausalLM(qcfg).to(dtype=torch.float32).eval()
    pcfg = PingPongConfig(
        core_start=3, core_end=6, num_passes=3, max_passes=5, t_max=5,
        entry_rank=8, mixer_rank=6, rev_mixer_rank=6, coda_feedback=True,
        coda_fb_rank=8, lora_rank=4, coda_lora_rank=4, coda_lora_layers=2, grad_checkpoint=False,
    )
    return PingPongLoopedQwen3(base, pcfg).eval()


def test_full_3tier_wake_sleep_overwrite_cold_persist() -> None:
    model = _build_tiny_model()
    tok = _DummyTok()
    eng = LogiDenseCognitiveEngine(model, tok, num_passes=3, loop_cd_omega=0.15)
    eng.calibrate_global_mean(["Solve x^2 = 4", "What is momentum?", "Compute derivative of sin(x)"])

    # Day 1 Wake: ingest 1 episodic fact, 1 dense Olympiad theorem (Law #16!), and 1 cold-only archive fact
    w1 = eng.wake_remember("Memory note: Mary is in the kitchen.")
    w2 = eng.wake_remember("Theorem GaussianPeriod-QR13: For prime p = 1 mod 4 and z^p = 1, sum = (p-3)/2.")
    w3 = eng.wake_remember("Archive note: Chronos-99 baseline is 42.", archive_only=True)
    assert w1["kind"] == "episodic_fact" and w1["tier"] == "tier1_kv"
    assert w2["kind"] == "dense_theorem" and w2["tier"] == "tier1_kv"
    assert w3["tier"] == "tier3_cold"

    # Sleep 1: episodic fact ("mary") promotes to Tier-2 FFN+skip; dense theorem stays lossless in Tier-1 KV!
    sl = eng.sleep_consolidate(compile_steps=4, use_self_python=False)
    assert "mary" in sl["promoted_to_tier2"], f"Mary should promote to Tier-2: {sl}"
    assert any("gaussianperiod" in k for k in sl["kept_lossless_in_tier1"]), f"Dense theorem should stay in Tier-1: {sl}"
    assert "mary" not in eng.tier1_kv.slots and "t2_mary" in eng.tier2_lib.bundles

    # Day 2 Wake Temporal Overwrite: "Mary left the kitchen and went to the garden" -> MUST retire stale t2_mary!
    w4 = eng.wake_remember("Update: Mary left the kitchen and went to the garden.")
    assert w4["retired_t2"] is True, "Anti-stale-shadow failed to retire obsolete Tier-2 Mary bundle!"
    assert "t2_mary" not in eng.tier2_lib.bundles and "mary" in eng.tier1_kv.slots

    # Day 2 Cold Recall: querying Chronos-99 hot-promotes from Tier-3 cold into Tier-1 KV!
    _, info_cold = eng.answer("What is the Chronos-99 baseline?", max_new_tokens=3)
    assert info_cold["tier_used"] == "tier3_cold_promoted" and "chronos-99" in eng.tier1_kv.slots

    # Unrelated math query -> MUST route to frozen_base (0 interference!)
    _, info_math = eng.answer("Solve x^2 + 3x - 10 = 0", max_new_tokens=3)
    assert info_math["tier_used"] == "frozen_base", f"Math prompt leaked into memory: {info_math}"

    # Disk persistence save -> fresh engine load!
    tmp = tempfile.mkdtemp(prefix="test_cog_eng_")
    try:
        eng.sleep_consolidate(compile_steps=4, use_self_python=False)
        sv = eng.save_state(tmp)
        eng2 = LogiDenseCognitiveEngine(model, tok, num_passes=3, loop_cd_omega=0.15)
        ld = eng2.load_state(tmp)
        assert ld["loaded_records"] == sv["saved_records"]
        assert ld["loaded_tier1"] == sv["saved_tier1"]
        assert ld["loaded_tier2"] == sv["saved_tier2"]
        print(
            f"[PASS] test_full_3tier_wake_sleep_overwrite_cold_persist "
            f"(promoted={sl['promoted_to_tier2']}, kept_t1={sl['kept_lossless_in_tier1']}, "
            f"retired_stale_t2=True, cold_promote=OK, math_fp=0, persist={ld})"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_full_3tier_wake_sleep_overwrite_cold_persist()
    print("\nALL TRACK C-1 COGNITIVE ENGINE CPU TESTS PASSED!")
