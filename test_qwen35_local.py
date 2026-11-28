"""Local Qwen3.5-4B sanity test: verify GDN kernels + meta-token training loop run
without errors on the 8GB laptop GPU (bf16, auto device-map may offload to CPU).
5 steps only — this checks FUNCTIONALITY, not speed (Modal A10G is the speed test).
"""
import json
import os
import time

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)
from peft import LoraConfig, get_peft_model

MODEL = "/home/rdcdt/models/Qwen3.5-4B"
CORPUS = "/mnt/c/Users/Iphone/logidense-fr/data/teacher_mode1_merged.jsonl"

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
            pids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            fids = tokenizer(full, add_special_tokens=False)["input_ids"][:max_len]
            labels = list(fids)
            for i in range(min(len(pids), len(labels))):
                labels[i] = -100
            self.items.append({
                "input_ids": torch.tensor(fids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.ones(len(fids), dtype=torch.long)})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def collate(self, batch):
        ml = max(len(b["input_ids"]) for b in batch)
        ids, labs, masks = [], [], []
        for b in batch:
            n = ml - len(b["input_ids"])
            ids.append(torch.cat([b["input_ids"], torch.full((n,), self.pad_id, dtype=torch.long)]))
            labs.append(torch.cat([b["labels"], torch.full((n,), -100, dtype=torch.long)]))
            masks.append(torch.cat([b["attention_mask"], torch.zeros(n, dtype=torch.long)]))
        return {"input_ids": torch.stack(ids), "labels": torch.stack(labs),
                "attention_mask": torch.stack(masks)}


def main():
    for mod in ("fla", "causal_conv1d"):
        try:
            __import__(mod)
            print(f"kernel {mod}: OK", flush=True)
        except Exception as e:
            print(f"kernel {mod}: FAIL {str(e)[:150]}", flush=True)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    old_vocab = len(tok)
    tok.add_tokens(META, special_tokens=True)
    new_vocab = len(tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation="sdpa")
    print("model:", type(model).__name__, f"load {time.time()-t0:.0f}s", flush=True)
    print("hf_device_map:", getattr(model, "hf_device_map", None), flush=True)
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
        r=8, lora_alpha=16, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["gate_proj", "up_proj", "down_proj"]))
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

    examples = [json.loads(l) for l in open(CORPUS, encoding="utf-8") if l.strip()][:200]
    ds = SFTDataset(examples, tok, 512)
    targs = TrainingArguments(
        output_dir="/home/rdcdt/qwen35_local_test", per_device_train_batch_size=1,
        gradient_accumulation_steps=8, num_train_epochs=1, max_steps=5,
        learning_rate=5e-5, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        logging_steps=1, save_strategy="no", report_to="none", optim="adamw_torch",
        max_grad_norm=0.3, warmup_steps=1, seed=42)
    t1 = time.time()
    Trainer(model=model, args=targs, train_dataset=ds, data_collator=ds.collate).train()
    print(f"LOCAL TEST OK: 5 steps in {time.time()-t1:.1f}s "
          f"=> {(time.time()-t1)/5:.2f} s/step (offload may slow this)", flush=True)


if __name__ == "__main__":
    main()