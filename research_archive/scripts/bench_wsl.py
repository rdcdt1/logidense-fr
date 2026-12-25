"""WSL QLoRA throughput benchmark: vanilla transformers/peft vs unsloth.

Mirrors eval/train_sft.py's exact config (nf4 double-quant, LoRA r=16 alpha=32
dropout 0.05 on q/k/v/o/gate/up/down, batch 1 x grad-accum 8, paged_adamw_8bit,
bf16, cosine, max_grad_norm 0.3) and reuses its SFTDataset so preprocessing is
identical. Runs a fixed number of optimizer steps on the first N corpus rows
(no shuffle differences: same seed, same subset) and reports per-step wall time
plus peak VRAM.

Usage (inside WSL, venv active):
    python bench_wsl.py --mode vanilla --max-len 1024
    python bench_wsl.py --mode unsloth --max-len 2048
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["vanilla", "unsloth"], required=True)
    p.add_argument("--model",
                   default=os.path.expanduser("~/models/Qwen3-4B-Instruct-2507"))
    p.add_argument("--data",
                   default=os.path.join(ROOT, "data", "authentic_mix.jsonl"))
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--subset", type=int, default=256)
    p.add_argument("--tag", default="wsl",
                   help="environment label for the result file (wsl/win-old/win-new)")
    args = p.parse_args(argv)

    if args.mode == "unsloth":
        from unsloth import FastLanguageModel  # patches transformers on import

    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig, Trainer, TrainerCallback,
                              TrainingArguments)
    from eval.train_sft import SFTDataset

    class StepTimer(TrainerCallback):
        """Records wall time between optimizer-step ends."""

        def __init__(self):
            self.deltas = []
            self.last = None

        def on_step_end(self, args, state, control, **kwargs):
            now = time.perf_counter()
            if self.last is not None:
                self.deltas.append(now - self.last)
            self.last = now
            if self.deltas:
                loss = state.log_history[-1].get("loss", float("nan"))
                print(f"step {state.global_step}: {self.deltas[-1]:.2f}s "
                      f"loss={loss:.4f}", flush=True)
            else:
                print(f"step {state.global_step} (first, untimed)", flush=True)

    t0 = time.perf_counter()
    if args.mode == "unsloth":
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model, max_seq_length=args.max_len,
            load_in_4bit=True, dtype=None)
        model = FastLanguageModel.get_peft_model(
            model, r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth", random_state=42)
    else:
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
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"]))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.print_trainable_parameters()
    load_s = time.perf_counter() - t0

    examples = [json.loads(l) for l in open(args.data, encoding="utf-8")
                if l.strip()][:args.subset]
    dataset = SFTDataset(examples, tokenizer, args.max_len)
    lens = [len(x["input_ids"]) for x in dataset.items]
    print(f"subset {len(dataset)} examples, tokens min/median/max: "
          f"{min(lens)}/{sorted(lens)[len(lens)//2]}/{max(lens)}", flush=True)

    timer = StepTimer()
    targs = TrainingArguments(
        output_dir=os.path.join(tempfile.gettempdir(),
                                f"ldf-bench-{args.tag}-{args.mode}-{args.max_len}"),
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        max_steps=args.steps, learning_rate=2e-4, bf16=True,
        gradient_checkpointing=(args.mode == "vanilla"),
        logging_steps=1, save_strategy="no", report_to="none",
        # transformers 5.17 dropped warmup_ratio; 1 step == ceil(0.03 * 20)
        optim="paged_adamw_8bit", max_grad_norm=0.3, warmup_steps=1,
        lr_scheduler_type="cosine", seed=42, data_seed=42,
        disable_tqdm=True)
    trainer = Trainer(model=model, args=targs, train_dataset=dataset,
                      data_collator=dataset.collate, callbacks=[timer])
    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    trainer.train()
    train_s = time.perf_counter() - t1

    steady = timer.deltas[4:] or timer.deltas
    summary = {
        "tag": args.tag, "mode": args.mode, "max_len": args.max_len,
        "steps": args.steps,
        "step_deltas_s": [round(d, 2) for d in timer.deltas],
        "median_step_s": round(sorted(steady)[len(steady) // 2], 2),
        "mean_step_s": round(sum(steady) / len(steady), 2),
        "load_s": round(load_s, 1), "train_wall_s": round(train_s, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "torch": torch.__version__, "transformers": transformers.__version__,
    }
    try:
        import bitsandbytes
        summary["bitsandbytes"] = bitsandbytes.__version__
    except Exception:
        pass
    if args.mode == "unsloth":
        import unsloth
        summary["unsloth"] = unsloth.__version__
    print("BENCH_SUMMARY " + json.dumps(summary), flush=True)
    out = os.path.join(ROOT, "results",
                       f"bench_{args.tag}_{args.mode}_{args.max_len}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"summary written to {out}", flush=True)


if __name__ == "__main__":
    main()