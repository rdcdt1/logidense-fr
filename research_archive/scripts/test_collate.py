import json
import torch
from transformers import AutoTokenizer
from eval.train_sft import SFTDataset

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

recs = [json.loads(l) for l in open(r"data/authentic_mix.jsonl", encoding="utf-8")]
# pick a short, medium, long example by token length
recs.sort(key=lambda e: e["meta"].get("token_len", 0))
sample = [recs[0], recs[len(recs)//2], recs[-1]]
ds = SFTDataset(sample, tok, max_len=2048)
print("dataset len:", len(ds))
lens = [len(ds[i]["input_ids"]) for i in range(len(ds))]
print("individual lengths:", lens)

# batch of 1 (the actual training config)
b1 = ds.collate([ds[0]])
print("collate batch1 shapes:", {k: tuple(v.shape) for k, v in b1.items()})
assert b1["input_ids"].shape == (1, lens[0])

# batch of 3 -> pads to max
b3 = ds.collate([ds[i] for i in range(3)])
print("collate batch3 shapes:", {k: tuple(v.shape) for k, v in b3.items()})
assert b3["input_ids"].shape == (3, max(lens))
# padding positions must have label -100 and attention_mask 0
for i in range(3):
    n = lens[i]
    assert (b3["labels"][i, n:] == -100).all()
    assert (b3["attention_mask"][i, n:] == 0).all()
    assert (b3["attention_mask"][i, :n] == 1).all()
# prompt portion masked
print("prompt masked check (labels==-100 count per item):",
      [int((ds[i]["labels"] == -100).sum()) for i in range(3)])
print("COLLATE OK")
