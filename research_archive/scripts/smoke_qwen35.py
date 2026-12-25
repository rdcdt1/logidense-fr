"""Feasibility smoke test for Qwen3.5-4B on this 8GB laptop.

Checks: (1) symbol tokenization cost in the new 248k vocab vs Qwen3,
(2) 4-bit load + generation sanity + VRAM, (3) one QLoRA training step fit.
"""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "Qwen/Qwen3.5-4B"
OLD = "Qwen/Qwen3-4B-Instruct-2507"


def log(m):
    print(m, flush=True)


def vram():
    return torch.cuda.memory_allocated() / 1024**3


log("=== tokenizer check ===")
tok = AutoTokenizer.from_pretrained(MODEL)
old_tok = AutoTokenizer.from_pretrained(OLD)
samples = ["a→b", "∧", "∨", "¬", "→", "∀", "∃", "a→b∧c", "quzous1→lenlenus2"]
for s in samples:
    log(f"{s!r}: new={len(tok.encode(s))} old={len(old_tok.encode(s))} tokens")
chain = "p1: a→b\np2: b→c\np3: a\ns1: a→b (p1)\ns2: b→c (p2)\ns3: a→c (s1,s2)\nans: yes"
log(f"compact chain: new={len(tok.encode(chain))} old={len(old_tok.encode(chain))} tokens")

log("=== 4-bit load ===")
t0 = time.time()
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, device_map={"": 0},
    max_memory={0: "7GiB"}, dtype=torch.bfloat16,
)
model.eval()
log(f"loaded in {time.time()-t0:.0f}s, class={type(model).__name__}, VRAM={vram():.2f} GiB")

log("=== generation sanity ===")
msgs = [{"role": "user", "content": "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Answer yes or no with one sentence of reasoning."}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt").to(model.device)
t0 = time.time()
with torch.no_grad():
    out = model.generate(**ids, max_new_tokens=128, do_sample=False)
gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
log(f"generated {out.shape[1]-ids['input_ids'].shape[1]} tokens in {time.time()-t0:.1f}s")
log("OUTPUT: " + gen[:400])
log(f"VRAM after gen: {vram():.2f} GiB")

log("=== QLoRA one-step fit ===")
try:
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     task_type="CAUSAL_LM", target_modules="all-linear")
    pm = get_peft_model(model, cfg)
    pm.print_trainable_parameters()
    pm.train()
    pm.gradient_checkpointing_enable()
    batch = tok(chain + "\n" + chain, return_tensors="pt", padding=True).to(model.device)
    batch["labels"] = batch["input_ids"].clone()
    t0 = time.time()
    loss = pm(**batch).loss
    loss.backward()
    log(f"train step OK: loss={loss.item():.3f} in {time.time()-t0:.1f}s, VRAM={vram():.2f} GiB")
except Exception as e:
    log(f"TRAIN FIT FAILED: {type(e).__name__}: {e}")
log("=== smoke done ===")
