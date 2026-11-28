"""WSL/unsloth port of eval/train_sft.py — identical config, faster kernels.

Runs inside WSL (~/ldf-venv). Reuses eval.train_sft's SFTDataset and
PeriodicAdapterSave so preprocessing, prompt masking and crash-recovery
checkpoints are identical to the Windows trainer. --mode auto tries unsloth
first and falls back to vanilla transformers/peft if the architecture is not
supported. Adapters save in standard peft format, loadable by the Windows
eval pipeline unchanged.

Usage (stage-A of the Qwen3.5 replication):
    python train_sft_wsl.py --model ~/models/Qwen3.5-4B \
        --data data/diverse_5fam.jsonl --out adapters/qwen35_5fam \
        --epochs 3 --lr 2e-4 --max-len 1024 --target-modules all-linear \
        --batch-size 4 --grad-accum 2
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model",
                   default=os.path.expanduser("~/models/Qwen3-4B-Instruct-2507"))
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--target-modules",
                   default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    p.add_argument("--resume-adapter", default=None)
    p.add_argument("--mode", choices=["auto", "unsloth", "vanilla"], default="auto")
    p.add_argument("--max-steps", type=int, default=-1,
                   help="override for smoke tests; -1 trains full epochs")
    args = p.parse_args(argv)

    use_unsloth = args.mode in ("auto", "unsloth")
    if use_unsloth:
        try:
            from unsloth import FastLanguageModel
        except Exception as e:
            if args.mode == "unsloth":
                raise
            print(f"unsloth import failed ({e}); vanilla fallback", flush=True)
            use_unsloth = False

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig, Trainer, TrainerCallback,
                              TrainingArguments)
    from eval.train_sft import SFTDataset, PeriodicAdapterSave

    target = ("all-linear" if args.target_modules.strip() == "all-linear"
              else [m.strip() for m in args.target_modules.split(",") if m.strip()])

    t0 = time.perf_counter()
    if use_unsloth:
        try:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=args.model, max_seq_length=args.max_len,
                load_in_4bit=True, dtype=None, text_only=True)
            # Qwen3.5 ships as a VLM checkpoint; force the plain text tokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.model)
            if args.resume_adapter:
                model = PeftModel.from_pretrained(model, args.resume_adapter,
                                                  is_trainable=True)
            else:
                model = FastLanguageModel.get_peft_model(
                    model, r=args.lora_r, lora_alpha=2 * args.lora_r,
                    lora_dropout=0.05, bias="none", target_modules=target,
                    use_gradient_checkpointing="unsloth", random_state=42)
        except Exception as e:
            if args.mode == "unsloth":
                raise
            print(f"unsloth load/patch failed ({e}); vanilla fallback", flush=True)
            use_unsloth = False
            try:
                del model
            except NameError:
                pass
            gc.collect()
            torch.cuda.empty_cache()
    if not use_unsloth:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=bnb, device_map="auto",
            dtype=torch.bfloat16)
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        if args.resume_adapter:
            model = PeftModel.from_pretrained(model, args.resume_adapter,
                                              is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(
                r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                bias="none", task_type="CAUSAL_LM", target_modules=target))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.print_trainable_parameters()
    print(f"mode={'unsloth' if use_unsloth else 'vanilla'} "
          f"load_s={time.perf_counter() - t0:.1f}", flush=True)

    examples = [json.loads(l) for l in open(args.data, encoding="utf-8")
                if l.strip()]
    dataset = SFTDataset(examples, tokenizer, args.max_len)
    print(f"training on {len(dataset)} examples", flush=True)

    steps_per_epoch = math.ceil(
        math.ceil(len(dataset) / args.batch_size) / args.grad_accum)
    total_steps = (args.max_steps if args.max_steps > 0
                   else math.ceil(steps_per_epoch * args.epochs))
    # transformers 5.17 removed warmup_ratio; keep train_sft's 0.03 ratio
    warmup = max(1, math.ceil(0.03 * total_steps))

    class StepTimer(TrainerCallback):
        def __init__(self):
            self.last = None

        def on_step_end(self, args_, state, control, **kwargs):
            now = time.perf_counter()
            if self.last is not None and state.global_step % 10 == 0:
                loss = state.log_history[-1].get("loss", float("nan"))
                print(f"step {state.global_step}/{total_steps} "
                      f"{now - self.last:.2f}s/step loss={loss:.4f}", flush=True)
            self.last = now

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, bf16=True,
        gradient_checkpointing=not use_unsloth,
        logging_steps=5, save_strategy="no", report_to="none",
        optim="paged_adamw_8bit", max_grad_norm=0.3, warmup_steps=warmup,
        lr_scheduler_type="cosine", seed=42, data_seed=42)
    trainer = Trainer(model=model, args=targs, train_dataset=dataset,
                      data_collator=dataset.collate,
                      callbacks=[PeriodicAdapterSave(model, args.out),
                                 StepTimer()])
    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    trainer.train()
    train_s = time.perf_counter() - t1
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved adapter to {args.out} | train_wall_s={train_s:.0f} "
          f"peak_vram_gb={torch.cuda.max_memory_allocated() / 1e9:.2f}",
          flush=True)


if __name__ == "__main__":
    main()