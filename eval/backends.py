"""Inference backends.

HFBackend  : local HuggingFace model, optional 4-bit (bitsandbytes) to fit 8 GB,
             optional LoRA adapter (peft) for evaluating SFT/RLVR checkpoints.
APIBackend : any OpenAI-compatible chat endpoint (e.g. a rented GPU server).
"""
from __future__ import annotations


class HFBackend:
    def __init__(
        self,
        model,
        quant=None,
        dtype="bfloat16",
        device_map="auto",
        max_memory=None,
        adapter=None,
    ):
        import inspect

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        # transformers v5 renamed torch_dtype -> dtype; support both.
        sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
        dtype_key = "dtype" if "dtype" in sig.parameters else "torch_dtype"
        kwargs = {"device_map": device_map, dtype_key: getattr(torch, dtype)}
        if max_memory:
            kwargs["max_memory"] = max_memory
        if quant == "4bit":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def generate(self, messages, max_new_tokens=512, temperature=0.0):
        import torch

        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=True,
        )
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tok.eos_token_id,
        }
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        gen = out[0][inputs["input_ids"].shape[1] :]
        return self.tok.decode(gen, skip_special_tokens=True)

    def batch_generate(self, list_of_messages, max_new_tokens=512, temperature=0.0):
        import torch

        texts = [
            self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=True)
            for m in list_of_messages
        ]
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # Decoder-only generation requires LEFT padding so prompts are right-aligned.
        self.tok.padding_side = "left"
        inputs = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tok.eos_token_id,
        }
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        in_len = inputs["input_ids"].shape[1]
        return [
            self.tok.decode(out[i][in_len:], skip_special_tokens=True)
            for i in range(len(list_of_messages))
        ]


class APIBackend:
    def __init__(self, model, base_url=None, api_key=None):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY")
        self.model = model

    def generate(self, messages, max_new_tokens=512, temperature=0.0):
        r = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=temperature,
        )
        return r.choices[0].message.content or ""


def make_backend(spec):
    kind = spec.get("backend", "hf")
    if kind == "hf":
        return HFBackend(
            spec["model"],
            quant=spec.get("quant"),
            dtype=spec.get("dtype", "bfloat16"),
            max_memory=spec.get("max_memory"),
            adapter=spec.get("adapter"),
        )
    if kind == "api":
        return APIBackend(
            spec["model"],
            base_url=spec.get("base_url"),
            api_key=spec.get("api_key"),
        )
    raise ValueError(f"unknown backend {kind!r}; expected 'hf' or 'api'")