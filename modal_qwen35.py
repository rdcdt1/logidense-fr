"""Modal app: Qwen3.5-4B frontier meta-token training, BENCHMARK FIRST.

Runs on an A10G (Ampere, 24GB) with the GDN kernels (flash-linear-attention 0.4.2
+ causal_conv1d) that were missing on the laptop/Kaggle T4 (the slow-fallback cause).
The local entrypoint runs a 20-step benchmark and prints s/step; only commit to a
full run if it is fast. Efficient sync-free meta-token hooks; MLP-only LoRA.

Run benchmark:  modal run modal_qwen35.py
"""
import modal

app = modal.App("qwen35-frontier")

# CUDA devel base (nvcc available to build causal_conv1d if no wheel matches).
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers>=5.9", "peft", "accelerate", "z3-solver", "datasets",
                 "ninja", "packaging", "triton", "einops")
    # FLA fast GDN kernels emit NaN (fla issues #104/#122). Omit fla + causal_conv1d
    # so Qwen3.5 uses the numerically stable pure-PyTorch reference path (slower).
    .add_local_file("data/teacher_mode1_merged.jsonl", "/root/corpus.jsonl")
)

hf_cache = modal.Volume.from_name("qwen35-hf-cache", create_if_missing=True)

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


@app.function(gpu="A10G", image=image, timeout=14400, volumes={"/cache": hf_cache})
def benchmark(max_steps: int = -1):
    import json
    import os
    import time

    os.environ["HF_HOME"] = "/cache/hf"
    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                              TrainingArguments)
    from peft import LoraConfig, get_peft_model

    MODEL = "Qwen/Qwen3.5-4B"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("fla/causal_conv1d import check:", flush=True)
    try:
        import fla  # noqa
        print("  fla OK", flush=True)
    except Exception as e:
        print("  fla FAIL:", str(e)[:200], flush=True)
    try:
        import causal_conv1d  # noqa
        print("  causal_conv1d OK", flush=True)
    except Exception as e:
        print("  causal_conv1d FAIL:", str(e)[:200], flush=True)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    old_vocab = len(tok)
    tok.add_tokens(META, special_tokens=True)
    new_vocab = len(tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f"vocab {old_vocab} -> {new_vocab}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation="sdpa")
    print("model class:", type(model).__name__, f"loaded in {time.time()-t0:.0f}s", flush=True)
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
    _ex = json.loads(open("/root/corpus.jsonl", encoding="utf-8").readline())
    _txt = tok.apply_chat_template(_ex["messages"], tokenize=False)
    _ids = tok(_txt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        _out = model(**_ids)
    print("BASE (no hooks/LoRA) logits nan:", bool(torch.isnan(_out.logits).any()), flush=True)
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
        # Autograd-safe (no in-place): Qwen3.5 ties word embeddings, and an in-place
        # logit override produced loss=0/grad_norm=nan. cat avoids the version conflict.
        return torch.cat([output[..., :old_vocab], hidden @ new_rows.t()], dim=-1)

    emb_mod.register_forward_hook(emb_hook)
    head.register_forward_hook(head_hook)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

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

    examples = [json.loads(l) for l in open("/root/corpus.jsonl", encoding="utf-8") if l.strip()]
    ds = SFTDataset(examples, tok, 512)
    it0 = ds[0]
    print("DIAG input_len:", len(it0["input_ids"]),
          "non-masked labels:", int((it0["labels"] != -100).sum()), flush=True)
    print("DIAG decoded:", repr(tok.decode(it0["input_ids"])[:400]), flush=True)
    batch = ds.collate([ds[0]])
    batch = {k: v.to(model.device) for k, v in batch.items()}
    with torch.no_grad():
        out = model(**batch)
    lg = out.logits
    print("DIAG logits nan:", bool(torch.isnan(lg).any()),
          "inf:", bool(torch.isinf(lg).any()), flush=True)
    print("DIAG loss:", out.loss.item() if out.loss is not None else None, flush=True)
    print("DIAG new_rows nan:", bool(torch.isnan(new_rows).any()), flush=True)
    print(f"benchmark on {len(ds)} traces, {max_steps} steps", flush=True)

    targs = TrainingArguments(
        output_dir="/cache/qwen35_out", per_device_train_batch_size=1,
        gradient_accumulation_steps=8, num_train_epochs=2, max_steps=max_steps,
        learning_rate=5e-5, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        logging_steps=25, save_strategy="no", report_to="none", optim="adamw_torch",
        max_grad_norm=0.3, warmup_steps=150, lr_scheduler_type="cosine", seed=42)
    t1 = time.time()
    Trainer(model=model, args=targs, train_dataset=ds, data_collator=ds.collate).train()
    print(f"TRAIN done in {time.time()-t1:.1f}s", flush=True)
    out = "/cache/qwen35_adapter"
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    torch.save(new_rows.detach().cpu(), os.path.join(out, "new_embed_rows.pt"))
    json.dump({"old_vocab": old_vocab, "new_vocab": new_vocab, "meta": META},
              open(os.path.join(out, "meta.json"), "w"))
    print("saved adapter to", out, flush=True)
    hf_cache.commit()


@app.local_entrypoint()
def main():
    benchmark.remote(max_steps=-1)