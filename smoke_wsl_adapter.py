"""Verify the WSL/unsloth-trained Qwen3.5 adapter loads on the Windows eval
stack (transformers 5.4 / peft 0.21.3) and produces the compact symbolic
format. Checks LoRA injection count — 0 means the unsloth target regex did
not match this transformers version's module names.
"""
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

MODEL = "Qwen/Qwen3.5-4B"
ADAPTER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "adapters", "qwen35_coding_ood")

tok = AutoTokenizer.from_pretrained(MODEL)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                         bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                             device_map="auto", dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()
n_lora = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A.default"))
print("lora modules injected:", n_lora, flush=True)
assert n_lora > 0, "adapter target regex matched no modules on this stack"

msgs = [{"role": "user", "content":
         "Facts: Every a is a b. Every b is a c. Every x is a y.\n"
         "Question: Every a is ultimately a subtype of which term?\n"
         "A. c\nB. y\nC. x\nD. b\n"
         "Solve by forward chaining. Output ONLY the chain, one implication "
         "per line as 'term -> next'. Stop at a term that is in the options, "
         "then give its letter."}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                 enable_thinking=False)
ids = tok(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(**ids, max_new_tokens=128, do_sample=False)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True),
      flush=True)