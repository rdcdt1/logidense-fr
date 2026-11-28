"""Gate 2: QLoRA SFT on verified symbolic traces.

Loads Qwen3-4B-Instruct-2507 in 4-bit, adds LoRA adapters, and fine-tunes on the
verified gold-trace dataset (prompt masked; loss only on the symbolic completion).
Saves the LoRA adapter for evaluation / merging.

Usage:
    python -m eval.train_sft --data data/sft_extreme.jsonl --out adapters/sft_extreme
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


class SFTDataset(torch.utils.data.Dataset):
    """Variable-length examples; padding is applied per batch by ``collate``.

    With batch size 1 this avoids padding short symbolic traces up to max_len,
    so training cost tracks actual token count (mixed-length corpus friendly).
    """

    def __init__(self, examples, tokenizer, max_len=1024):
        self.items = []
        self.pad_id = tokenizer.pad_token_id
        for e in examples:
            msgs = e["messages"]
            prompt = tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True
            )
            full = tokenizer.apply_chat_template(msgs, tokenize=False)
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full, add_special_tokens=False)["input_ids"][:max_len]
            labels = list(full_ids)
            for i in range(min(len(prompt_ids), len(labels))):
                labels[i] = -100
            self.items.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                    "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
                }
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def collate(self, batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        ids, labs, masks = [], [], []
        for b in batch:
            n = maxlen - len(b["input_ids"])
            ids.append(torch.cat(
                [b["input_ids"], torch.full((n,), self.pad_id, dtype=torch.long)]))
            labs.append(torch.cat(
                [b["labels"], torch.full((n,), -100, dtype=torch.long)]))
            masks.append(torch.cat(
                [b["attention_mask"], torch.zeros(n, dtype=torch.long)]))
        return {"input_ids": torch.stack(ids), "labels": torch.stack(labs),
                "attention_mask": torch.stack(masks)}


class PeriodicAdapterSave(TrainerCallback):
    """Save the LoRA adapter every ``every`` steps so a long unattended run can
    be recovered (eval or --resume-adapter) if it is killed part-way."""

    def __init__(self, model, out, every=500):
        self.model, self.out, self.every = model, out, every

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step > 0 and state.global_step % self.every == 0:
            dest = os.path.join(self.out, f"ckpt-{state.global_step}")
            self.model.save_pretrained(dest)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--data", default="data/sft_extreme.jsonl")
    p.add_argument("--out", default="adapters/sft_extreme")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="comma-separated module names, or 'all-linear' (hybrid archs)",
    )
    p.add_argument(
        "--resume-adapter",
        default=None,
        help="continue training an existing LoRA adapter (RFT)",
    )
    args = p.parse_args(argv)

    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map="auto", dtype=torch.bfloat16
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    target = ("all-linear" if args.target_modules.strip() == "all-linear"
              else [m.strip() for m in args.target_modules.split(",") if m.strip()])
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target,
    )
    if args.resume_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.resume_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    examples = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    dataset = SFTDataset(examples, tokenizer, args.max_len)
    print(f"training on {len(dataset)} examples", flush=True)

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        optim="paged_adamw_8bit",
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=dataset,
                      data_collator=dataset.collate,
                      callbacks=[PeriodicAdapterSave(model, args.out)])
    trainer.train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved adapter to {args.out}", flush=True)


if __name__ == "__main__":
    main()