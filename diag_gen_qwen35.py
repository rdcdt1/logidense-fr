import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from eval import datasets as D, prompts as P, score as S

MODEL = "Qwen/Qwen3.5-4B"
tok = AutoTokenizer.from_pretrained(MODEL)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                             device_map={"": 0}, max_memory={0: "7GiB"},
                                             dtype=torch.bfloat16)
model.eval()

for cat in ["mmlu_pro", "arc", "math_bench", "bbh"]:
    for it in D.load_category(cat, limit=2, seed=999):
        msgs = P.build_messages(it, "cot")
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        ids = tok(text, return_tensors="pt").to(model.device)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=1024, do_sample=False)
        n = out.shape[1] - ids["input_ids"].shape[1]
        gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        ok = S.score_item(it, gen)
        print(f"{cat} gold={it['gold']!r} correct={ok} ntok={n} t={time.time()-t0:.1f}s", flush=True)
        print("  TAIL:", repr(gen[-220:]), flush=True)
