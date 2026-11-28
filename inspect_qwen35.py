import torch
from transformers import AutoModelForCausalLM, AutoConfig
from accelerate import init_empty_weights

MODEL = "/home/rdcdt/models/Qwen3.5-4B"
cfg = AutoConfig.from_pretrained(MODEL)
print("config class:", type(cfg).__name__, flush=True)
try:
    with init_empty_weights():
        m = AutoModelForCausalLM.from_config(cfg)
    print("model class:", type(m).__name__, flush=True)
    names = [n for n, _ in m.named_modules()]
    mlp = [n for n in names if "mlp" in n and "proj" in n]
    print("MLP proj modules (first 12):", mlp[:12], flush=True)
    print("embed modules:", [n for n in names if "embed" in n][:6], flush=True)
    print("head modules:", [n for n in names if "lm_head" in n][:6], flush=True)
    lin = [n for n in names if "linear_attn" in n and "proj" in n]
    print("linear_attn proj (first 8):", lin[:8], flush=True)
except Exception as e:
    print("LOAD ERROR:", type(e).__name__, str(e)[:500], flush=True)