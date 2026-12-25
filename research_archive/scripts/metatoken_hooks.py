"""Meta-token hook + save/load utilities for SFT, ReST-EM+, and GRPO.

Fixes the four repo gotchas (see design_rlvr_symbolic.md):
1. new_rows sized by new_vocab - old_vocab (95 unique, <|s_fact|> is duplicated in META).
2. Sync-free torch.where emb_hook + autograd-safe torch.cat head_hook (tied embeddings).
3. new_embed_rows.pt restored into BOTH input and output embeddings on load/eval.
4. Callers must decode rollouts with skip_special_tokens=False.
"""
import json
import os

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from metatoken_dict import META

MLP_TARGETS = ["gate_proj", "up_proj", "down_proj"]


def load_metatoken_model(
    base_model: str,
    adapter_dir: str | None = None,
    lora_r: int = 8,
    dtype=torch.bfloat16,
    load_in_4bit: bool = False,
    for_training: bool = True,
):
    tok = AutoTokenizer.from_pretrained(adapter_dir or base_model)
    if adapter_dir is None:
        old_vocab = len(tok)
        unique_meta = list(dict.fromkeys(META))
        tok.add_tokens(unique_meta, special_tokens=True)
        new_vocab = len(tok)
    else:
        meta = json.load(open(os.path.join(adapter_dir, "meta.json")))
        old_vocab, new_vocab = meta["old_vocab"], meta["new_vocab"]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kw = dict(device_map="auto", attn_implementation="sdpa", dtype=dtype)
    if load_in_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(base_model, **kw)
    model.resize_token_embeddings(new_vocab)

    emb_w = model.get_input_embeddings().weight
    out_w = model.get_output_embeddings().weight
    with torch.no_grad():
        if adapter_dir is not None:
            init_new = torch.load(
                os.path.join(adapter_dir, "new_embed_rows.pt"), map_location="cpu"
            ).to(device=emb_w.device, dtype=emb_w.dtype)
        else:
            mean = emb_w[:old_vocab].mean(0)
            init_new = mean + 0.02 * torch.randn(
                (new_vocab - old_vocab, emb_w.shape[1]),
                device=emb_w.device, dtype=emb_w.dtype)
        emb_w[old_vocab:] = init_new
        if out_w.data_ptr() != emb_w.data_ptr():
            out_w[old_vocab:] = init_new

    meta = {"old_vocab": old_vocab, "new_vocab": new_vocab}
    if not for_training:
        if adapter_dir and os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
            model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
        return model, tok, meta

    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False
    new_rows = torch.nn.Parameter(init_new.detach().clone().to(dtype=dtype))

    if adapter_dir and os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0,
            bias="none", task_type="CAUSAL_LM", target_modules=MLP_TARGETS,
        ))
    model.new_rows = new_rows

    def emb_hook(_mod, args, output):
        ids = args[0]
        idx = (ids - old_vocab).clamp(min=0)
        rows = model.new_rows.to(dtype=output.dtype, device=output.device)
        return torch.where((ids >= old_vocab).unsqueeze(-1), rows[idx], output)

    def head_hook(_mod, args, output):
        hidden = args[0]
        rows = model.new_rows.to(dtype=hidden.dtype, device=hidden.device)
        return torch.cat([output[..., :old_vocab], hidden @ rows.t()], dim=-1)

    model.get_input_embeddings().register_forward_hook(emb_hook)
    model.get_output_embeddings().register_forward_hook(head_hook)
    model.enable_input_require_grads()
    return model, tok, meta


def save_metatoken_ckpt(model, tok, meta: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    # Base embedding rows are frozen; new_rows are saved separately, so skip
    # peft's default full-embedding save (would add ~777MB per checkpoint).
    model.save_pretrained(out_dir, save_embedding_layers=False)
    tok.save_pretrained(out_dir)
    torch.save(model.new_rows.detach().cpu(), os.path.join(out_dir, "new_embed_rows.pt"))
    json.dump({**meta, "meta": list(dict.fromkeys(META))},
              open(os.path.join(out_dir, "meta.json"), "w"))


def sync_rows_to_weights(model, meta):
    """Copy trained new_rows into both embedding matrices (for eval/export)."""
    old = meta["old_vocab"]
    rows = model.new_rows.detach()
    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        out = model.get_output_embeddings().weight
        emb[old:] = rows.to(device=emb.device, dtype=emb.dtype)
        if out.data_ptr() != emb.data_ptr():
            out[old:] = rows.to(device=out.device, dtype=out.dtype)


def clamp_new_rows(model, factor=1.15):
    """Clamp new-token row L2 norms to <= factor * mean(base row norm).

    Prevents meta-token logit attractor runaway (new_rows out-norming frozen
    base rows -> global softmax domination -> compulsive symbolization/spam).
    Call after each optimizer step.
    """
    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        n_new = model.new_rows.shape[0]
        old = emb.shape[0] - n_new
        base_norm = emb[:old].norm(dim=-1).mean()
        norms = model.new_rows.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        model.new_rows.mul_(torch.clamp(factor * base_norm / norms, max=1.0))
