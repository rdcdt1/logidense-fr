"""Meta-token pilot (efficient): add new symbolic tokens to SmolLM3, FREEZE the
full existing embedding + base, and train ONLY a small separate new-rows
parameter (96x2048) + a tiny LoRA via forward hooks. Avoids the paged-optimizer
bottleneck of making the whole 263M embedding trainable.

Saves: LoRA adapter + new_embed_rows.pt + tokenizer + meta.json (small).
Reconstruct at eval via eval_metatoken.py.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)
from peft import LoraConfig, get_peft_model
from eval.train_sft import SFTDataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.expanduser("~/models/SmolLM3-3B"))
    p.add_argument("--data", default=os.path.join(ROOT, "data", "metatoken_10k.jsonl"))
    p.add_argument("--out", default=os.path.join(ROOT, "adapters", "smollm3_metatoken"))
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--target", default="qv", choices=["qv", "mlp", "all"])
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--meta", default="meta_tokens.json",
                   help="dictionary json in data/ (meta_tokens.json=v1, meta_tokens_v2.json=v2)")
    p.add_argument("--max-traces", type=int, default=0,
                   help="if >0, deterministically subsample to this many traces (cap training size)")
    p.add_argument("--max-steps", type=int, default=-1,
                   help="if >0, stop after this many optimizer steps (for speed benchmarking)")
    p.add_argument("--logging-steps", type=int, default=25)
    args = p.parse_args()
    TARGETS = {"qv": ["q_proj", "v_proj"],
               "mlp": ["gate_proj", "up_proj", "down_proj"],
               "all": ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"]}

    META = json.load(open(os.path.join(ROOT, "data", args.meta)))
    tok = AutoTokenizer.from_pretrained(args.model)
    old_vocab = len(tok)
    tok.add_tokens(META, special_tokens=True)
    new_vocab = len(tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f"vocab {old_vocab} -> {new_vocab} (+{len(META)} meta-tokens)", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation="sdpa")
    model.resize_token_embeddings(new_vocab)
    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        mean = emb[:old_vocab].mean(0)
        emb[old_vocab:] = mean + 0.02 * torch.randn_like(emb[old_vocab:])
        init_new = emb[old_vocab:].clone()
    model.config.use_cache = False

    for prm in model.parameters():
        prm.requires_grad = False

    # trainable new rows ONLY (small param); attached after peft wrap below
    new_rows = torch.nn.Parameter(init_new.clone())

    if args.lora_r > 0:
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
            bias="none", task_type="CAUSAL_LM", target_modules=TARGETS[args.target]))
    model.new_rows = new_rows  # register so the Trainer optimizes it

    emb_mod = model.get_input_embeddings()
    head = model.get_output_embeddings()

    def emb_hook(module, args, output):
        ids = args[0]
        # Sync-free: gather + where. Boolean indexing (ids[mask]) forces a
        # GPU->CPU sync to size the result; gather/where keep it on-device.
        idx = (ids - old_vocab).clamp(min=0)
        new_emb = new_rows[idx]
        mask = (ids >= old_vocab).unsqueeze(-1)
        return torch.where(mask, new_emb, output)

    def head_hook(module, args, output):
        hidden = args[0]
        # In-place override of just the new-token logits — avoids copying the
        # full 128k-vocab tensor (torch.cat here was ~20x slower on long seqs).
        output[..., old_vocab:] = hidden @ new_rows.t()
        return output

    emb_mod.register_forward_hook(emb_hook)
    head.register_forward_hook(head_hook)

    model.enable_input_require_grads()
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    else:
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"trainable params: {n} (new embeddings only, no LoRA)", flush=True)

    examples = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    if args.max_traces > 0 and len(examples) > args.max_traces:
        import random
        examples = random.Random(42).sample(examples, args.max_traces)
        print(f"subsampled to {len(examples)} traces (--max-traces)", flush=True)
    ds = SFTDataset(examples, tok, args.max_len)
    print(f"training on {len(ds)} meta-token traces", flush=True)

    targs = TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, num_train_epochs=args.epochs,
        learning_rate=args.lr, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        logging_steps=args.logging_steps, save_strategy="no", report_to="none",
        optim="adamw_torch", max_grad_norm=0.3, warmup_steps=150,
        max_steps=args.max_steps, lr_scheduler_type="cosine", seed=42)
    Trainer(model=model, args=targs, train_dataset=ds,
            data_collator=ds.collate).train()

    os.makedirs(args.out, exist_ok=True)
    if args.lora_r > 0:
        model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    torch.save(new_rows.detach().cpu(), os.path.join(args.out, "new_embed_rows.pt"))
    json.dump({"old_vocab": old_vocab, "new_vocab": new_vocab, "meta": META},
              open(os.path.join(args.out, "meta.json"), "w"))
    print(f"saved adapter + {tuple(new_rows.shape)} new embed rows + tokenizer to {args.out}",
          flush=True)


if __name__ == "__main__":
    main()