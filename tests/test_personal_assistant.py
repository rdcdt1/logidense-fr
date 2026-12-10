"""0-GPU CPU verification suite for End-to-End Self-Memorizing Personal Assistant (`personal_assistant.py`)."""
from __future__ import annotations

import os
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mem_alu import PersonalMemoryVault
from personal_assistant import PersonalAssistantEngine, generate_with_mem_alu, strip_internal_directives
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


class _ScriptedMemModel:
    """Forces a tiny PingPong model to emit scripted `[MEM]` / `[MEM_SAVE]` tokens for deterministic KV tests."""

    def __init__(self, inner: PingPongLoopedQwen3, scripted_ids: list[int]) -> None:
        self.inner = inner
        self.config = inner.config
        self.cfg = inner.cfg
        self.hidden_size = inner.hidden_size
        self.scripted = list(scripted_ids)
        self.cursor = 0

    def eval(self) -> _ScriptedMemModel:
        self.inner.eval()
        return self

    def parameters(self):
        return self.inner.parameters()

    def compute_stem(self, *args, **kwargs):
        return self.inner.compute_stem(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        if self.cursor < len(self.scripted):
            tid = self.scripted[self.cursor]
            self.cursor += 1
            lg = out["logits"].clone()
            lg.fill_(-1e4)
            lg[:, -1, tid] = 100.0
            out = dict(out)
            out["logits"] = lg
        return out


def test_inline_mem_alu_kv_injection_and_e2e_lifecycle() -> None:
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(21)
    base = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(tok),
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        max_position_embeddings=256,
    )).eval()
    pcfg = PingPongConfig(
        core_start=1, core_end=3, num_passes=3, max_passes=5, t_max=5,
        entry_rank=8, mixer_rank=8, rev_mixer_rank=8,
        coda_feedback=True, coda_fb_rank=8,
        lora_rank=4, coda_lora_rank=4, coda_lora_layers=1,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg).eval()

    with tempfile.TemporaryDirectory() as td:
        vault = PersonalMemoryVault(os.path.join(td, "vault.json"))
        vault.save_fact("door_pin", "7382", track="verbatim")

        # Scripted inline `[MEM] get(door_pin) =>` call + closing text + `[MEM_NONE]`
        script = "[MEM] get(door_pin) =>Your door pin is 7382.\n[MEM_NONE]"
        part1 = tok.encode("[MEM] get(door_pin) =>", add_special_tokens=False)
        part2 = tok.encode("Your door pin is 7382.\n[MEM_NONE]", add_special_tokens=False) + [tok.eos_token_id]
        sm = _ScriptedMemModel(lm, part1 + part2)

        res = generate_with_mem_alu(
            sm, tok, "What is my door pin?\n", vault,
            is_looped=True, num_passes=3, omega=0.15, max_new_tokens=64, use_cudagraph=False,
        )
        assert res["mem_calls"] == 1 and res["mem_hits"] == 1, res
        assert "7382" in res["raw_text"] and "[MEM_NONE]" not in res["visible_text"], res

        # Test engine end-of-turn `[MEM_SAVE]` -> parametric Delta-Rule write -> recall -> forget!
        save_script = tok.encode(
            "Noted!\n[MEM_SAVE] favorite_editor = Neovim | track=concept\n",
            add_special_tokens=False,
        ) + [tok.eos_token_id]
        sm2 = _ScriptedMemModel(lm, save_script)
        eng = PersonalAssistantEngine(sm2, tok, vault_dir=td, is_looped=True, num_passes=3, use_cudagraph=False)
        t1 = eng.chat_turn("I prefer coding in Neovim.")
        assert t1["bank_writes"] == 1 and eng.vault.get_exact("favorite_editor") == "Neovim", t1
        assert os.path.exists(os.path.join(td, "parametric_bank", "personal_memory.safetensors"))

        # Exact forget removes from BOTH vault AND parametric bank!
        fg_script = tok.encode("Forgotten!\n[MEM_FORGET] favorite_editor\n", add_special_tokens=False) + [tok.eos_token_id]
        eng.model = _ScriptedMemModel(lm, fg_script)
        t2 = eng.chat_turn("Please forget my favorite editor.")
        assert t2["bank_forgets"] == 1 and eng.vault.get_exact("favorite_editor") is None, t2

    assert strip_internal_directives("Hello!\n[MEM_NONE]\n") == "Hello!"
    print("[PASS] test_inline_mem_alu_kv_injection_and_e2e_lifecycle (live `[MEM]` KV inject + save + forget OK!)")


if __name__ == "__main__":
    test_inline_mem_alu_kv_injection_and_e2e_lifecycle()
    print("\nALL PERSONAL ASSISTANT ENGINE CPU TESTS PASSED!")
