"""Modal benchmark: SenseNova-Loop-9B (open looped transformer, text backbone = Qwen3.5).

Verifies it loads (trust_remote_code, kernel-fixed reference GDN path), generates
finite text, and measures s/generation before committing to the symbolic recipe
port. Text-only use of the multimodal ConditionalGeneration model.

  modal run modal_sensenova_bench.py
"""
import modal

app = modal.App("sensenova-loop-bench")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.18.0", "peft", "accelerate", "bitsandbytes", "einops", "requests", "z3-solver")
)
ckpts = modal.Volume.from_name("rlvr-ckpts", create_if_missing=True)


@app.function(gpu="A10G", image=image, timeout=7200, volumes={"/ckpts": ckpts})
def bench():
    import os
    import time
    os.environ["HF_HOME"] = "/ckpts/hf"
    os.environ["PYTHONUTF8"] = "1"
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    MODEL = "sensenova/SenseNova-Loop-9B"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    print("vocab:", len(tok), "eos:", tok.eos_token, "pad:", tok.pad_token, flush=True)
    t0 = time.time()
    from transformers import BitsAndBytesConfig
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto", attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    model.eval()
    print(f"loaded {type(model).__name__} in {time.time()-t0:.0f}s", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params/1e9:.2f}B", flush=True)

    prompts = [
        "Solve step by step: if every a is a b, and every b is a c, is every a a c? Answer Yes or No.",
        "Researchers ranked 5 strata A,B,C,D,E. A is above B. C is immediately above D. E is lowest. B is above C. Which is highest? Answer with the letter.",
        "Compute (17 * 4 + 9) // 5 step by step, then give the final number.",
    ]
    for i, q in enumerate(prompts):
        msgs = [{"role": "user", "content": q}]
        try:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception as e:
            prompt = q
        enc = tok([prompt], return_tensors="pt", add_special_tokens=False).to(model.device)
        t1 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=256, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        gen = out[0][enc["input_ids"].shape[1]:]
        txt = tok.decode(gen, skip_special_tokens=False)
        ntok = len(gen)
        print(f"[{i}] {ntok} tok in {time.time()-t1:.1f}s ({ntok/max(time.time()-t1,1e-6):.1f} tok/s)", flush=True)
        print("   OUT:", repr(txt[:300]), flush=True)
    ckpts.commit()
    print("SenseNova-Loop-9B benchmark complete", flush=True)


@app.local_entrypoint()
def main():
    bench.remote()
