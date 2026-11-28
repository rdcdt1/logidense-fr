"""Self-contained Kaggle notebook trainer: Qwen3-4B + frontier meta-token corpus.

Run in a Kaggle GPU notebook (T4 16GB). Optimized for T4: fp16 (Turing has no fast
bf16), SDPA attention, non-reentrant gradient checkpointing, and the FIXED
meta-token hooks (no per-step GPU sync). MLP-only LoRA + trainable new token rows;
base embeddings frozen.

Upload alongside this script:
  - teacher_mode1_merged.jsonl  (the v1 frontier corpus, 10500 traces)
Set CORPUS below to its Kaggle input path. Model downloads from HuggingFace.

Output: /kaggle/working/qwen3_frontier_adapter  (download this back to the PC).
"""
import json
import os
import subprocess
import sys

# Kaggle kernel has no internet, and torchao 0.10.0 fails peft's >0.16 version
# check. Uninstall it OFFLINE so peft's is_torchao_available() returns False.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
               check=False)

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)
from peft import LoraConfig, get_peft_model

# ---- config ----------------------------------------------------------------
MODEL = "/kaggle/input/qwen3-4b-instruct-2507"  # local Kaggle model input (no internet)
CORPUS = "/kaggle/input/teacher-mode1/teacher_mode1_merged.jsonl"  # edit to your input path
OUT = "/kaggle/working/qwen3_frontier_adapter"
EPOCHS = 3.0
LR = 5e-5
LORA_R = 8
MAX_LEN = 512
TARGETS = ["gate_proj", "up_proj", "down_proj"]  # MLP-only (no attention bleed)

# v1 dictionary (95 unique operators; matches the frontier corpus)
CATEGORIES = {
    "logic": ["impl", "iff", "and", "or", "not", "xor", "nand", "nor", "forall",
              "exists", "nexists", "entails", "nentails", "contra", "tauto", "satisf"],
    "compare": ["eq", "neq", "lt", "gt", "leq", "geq", "subset", "superset",
                "psubset", "psuperset", "in", "notin"],
    "arith": ["add", "sub", "mul", "div", "mod", "pow", "sqrt", "neg", "abs",
              "sum", "prod", "fact", "gcd", "lcm", "min", "max"],
    "set": ["union", "inter", "diff", "symdiff", "compl", "empty", "univ", "card",
            "powerset", "cartesian", "disjoint", "covers"],
    "proof": ["step", "therefore", "because", "assume", "goal", "qed", "case",
              "split", "chain", "end", "ans", "query", "var", "pred", "term", "fact"],
    "struct": ["open", "close", "sep", "assign", "define", "let", "given", "find",
               "show", "check", "true", "false"],
    "domain": ["num", "int", "real", "bool", "set", "list", "func", "rel", "graph",
               "node", "edge", "prob"],
}
META = [f"<|s_{n}|>" for names in CATEGORIES.values() for n in names]


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, examples, tokenizer, max_len=512):
        self.items = []
        self.pad_id = tokenizer.pad_token_id
        for e in examples:
            msgs = e["messages"]
            prompt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False,
                                                   add_generation_prompt=True)
            full = tokenizer.apply_chat_template(msgs, tokenize=False)
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full, add_special_tokens=False)["input_ids"][:max_len]
            labels = list(full_ids)
            for i in range(min(len(prompt_ids), len(labels))):
                labels[i] = -100
            self.items.append({
                "input_ids": torch.tensor(full_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.ones(len(full_ids), dtype=torch.long)})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def collate(self, batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        ids, labs, masks = [], [], []
        for b in batch:
            n = maxlen - len(b["input_ids"])
            ids.append(torch.cat([b["input_ids"], torch.full((n,), self.pad_id, dtype=torch.long)]))
            labs.append(torch.cat([b["labels"], torch.full((n,), -100, dtype=torch.long)]))
            masks.append(torch.cat([b["attention_mask"], torch.zeros(n, dtype=torch.long)]))
        return {"input_ids": torch.stack(ids), "labels": torch.stack(labs),
                "attention_mask": torch.stack(masks)}


def _find(name):
    for root, dirs, files in os.walk("/kaggle/input"):
        if name in dirs:
            return os.path.join(root, name)
        if name in files:
            return os.path.join(root, name)
    return None


def main():
    global MODEL, CORPUS
    MODEL = _find("qwen3-4b-instruct-2507") or MODEL
    CORPUS = _find("teacher_mode1_merged.jsonl") or CORPUS
    print("MODEL:", MODEL, "CORPUS:", CORPUS, flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    old_vocab = len(tok)
    tok.add_tokens(META, special_tokens=True)
    new_vocab = len(tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f"vocab {old_vocab} -> {new_vocab}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map="auto",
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
    new_rows = torch.nn.Parameter(init_new.clone())
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", target_modules=TARGETS))
    model.new_rows = new_rows

    emb_mod = model.get_input_embeddings()
    head = model.get_output_embeddings()

    def emb_hook(module, args, output):
        ids = args[0]
        idx = (ids - old_vocab).clamp(min=0)
        new_emb = new_rows[idx]
        mask = (ids >= old_vocab).unsqueeze(-1)
        return torch.where(mask, new_emb, output)

    def head_hook(module, args, output):
        hidden = args[0]
        output[..., old_vocab:] = hidden @ new_rows.t()
        return output

    emb_mod.register_forward_hook(emb_hook)
    head.register_forward_hook(head_hook)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    examples = [json.loads(l) for l in open(CORPUS, encoding="utf-8") if l.strip()]
    ds = SFTDataset(examples, tok, MAX_LEN)
    print(f"training on {len(ds)} traces", flush=True)

    targs = TrainingArguments(
        output_dir=OUT, per_device_train_batch_size=1, gradient_accumulation_steps=8,
        num_train_epochs=EPOCHS, learning_rate=LR, fp16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": True},
        logging_steps=25, save_strategy="no", report_to="none", optim="adamw_torch",
        max_grad_norm=0.3, warmup_steps=150, lr_scheduler_type="cosine", seed=42)
    Trainer(model=model, args=targs, train_dataset=ds, data_collator=ds.collate).train()

    os.makedirs(OUT, exist_ok=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    torch.save(new_rows.detach().cpu(), os.path.join(OUT, "new_embed_rows.pt"))
    json.dump({"old_vocab": old_vocab, "new_vocab": new_vocab, "meta": META},
              open(os.path.join(OUT, "meta.json"), "w"))
    print(f"saved adapter to {OUT}", flush=True)


if __name__ == "__main__":
    main()