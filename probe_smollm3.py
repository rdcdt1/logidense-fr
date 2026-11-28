"""Speed + quality probe for a candidate dense base on the WSL GPU.

Loads via unsloth (4-bit), generates on 5 hard ARC items (seed 999, same as
the Qwen3.5 probe), reports decode tok/s, VRAM, and correctness. Run with the
Qwen3.5 eval paused so the GPU is free.
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from unsloth import FastLanguageModel
import torch
from eval import datasets as D
from eval.prompts import build_messages
from eval.score import score_item

MODEL = os.path.expanduser("~/models/SmolLM3-3B")

model, tok = FastLanguageModel.from_pretrained(
    model_name=MODEL, max_seq_length=16384, load_in_4bit=True, dtype=None)
FastLanguageModel.for_inference(model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

items = D.load_category("arc", limit=5, seed=999, difficulty="hard")
print(f"probing {len(items)} hard ARC items", flush=True)
torch.cuda.reset_peak_memory_stats()
rates = []
for it in items:
    msgs = build_messages(it, "cot")
    try:
        text = tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True,
                                       enable_thinking=True)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=4096, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    dt = time.perf_counter() - t0
    ngen = out.shape[1] - ids["input_ids"].shape[1]
    pred = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    rate = ngen / dt if dt > 0 else 0
    rates.append(rate)
    print(f"{it['id']}: {ngen} tok / {dt:.1f}s = {rate:.1f} tok/s | "
          f"correct={score_item(it, pred)} | chars={len(pred)}", flush=True)
print(f"median tok/s: {sorted(rates)[len(rates)//2]:.1f} | "
      f"peak VRAM GB: {torch.cuda.max_memory_allocated()/1e9:.2f}", flush=True)