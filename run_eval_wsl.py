"""WSL eval runner: the unchanged eval.run_eval pipeline (same items, seeds,
prompts, scoring) with an unsloth-accelerated HF backend — FastLanguageModel
4-bit loading + for_inference kernels. Arguments mirror eval.run_eval exactly.

Usage (inside WSL, ~/ldf-venv):
    python run_eval_wsl.py --model ~/models/Qwen3.5-4B --quant 4bit \
        --categories bbh,mmlu_pro,math_bench,code_creation,arc --limit 50 \
        --modes cot --seed 999 --difficulty hard --max-new-tokens 16384 \
        --batch-size 4 --out results/qwen35_base_big.jsonl
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from unsloth import FastLanguageModel  # patches transformers on import
from transformers import AutoTokenizer
from peft import PeftModel

from eval.backends import HFBackend, make_backend as _orig_make_backend
import eval.run_eval as R


class UnslothBackend(HFBackend):
    """Same generate/batch_generate as HFBackend; faster load + inference."""

    def __init__(self, model, quant=None, dtype="bfloat16", device_map="auto",
                 max_memory=None, adapter=None):
        self.tok = AutoTokenizer.from_pretrained(model)
        m, _ = FastLanguageModel.from_pretrained(
            model_name=model, max_seq_length=20480,
            load_in_4bit=(quant == "4bit"), dtype=None, text_only=True)
        if adapter:
            m = PeftModel.from_pretrained(m, adapter)
        try:
            FastLanguageModel.for_inference(m)
        except Exception as e:
            print(f"for_inference unavailable ({e}); using unsloth load only",
                  flush=True)
        self.model = m
        self.model.eval()


def make_backend(spec):
    if spec.get("backend", "hf") == "hf":
        return UnslothBackend(
            spec["model"], quant=spec.get("quant"),
            dtype=spec.get("dtype", "bfloat16"),
            max_memory=spec.get("max_memory"), adapter=spec.get("adapter"))
    return _orig_make_backend(spec)


R.make_backend = make_backend

if __name__ == "__main__":
    R.main()