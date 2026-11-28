from eval.backends import HFBackend
from eval.datasets import load_logiqa
from eval.prompts import build_messages

backend = HFBackend("Qwen/Qwen3-4B-Instruct-2507", quant="4bit", max_memory={0: "7GiB"})
items = load_logiqa(8, seed=999)
msgs = [build_messages(it, "direct") for it in items]
preds1 = [backend.generate(m, max_new_tokens=64) for m in msgs]
preds4 = []
for i in range(0, len(msgs), 4):
    preds4.extend(backend.batch_generate(msgs[i:i + 4], max_new_tokens=64))
match = sum(p1.strip() == p4.strip() for p1, p4 in zip(preds1, preds4))
print(f"batch-1 vs batch-4 identical: {match}/{len(msgs)}")
for i, (p1, p4) in enumerate(zip(preds1, preds4)):
    if p1.strip() != p4.strip():
        print(f"item {i} DIFF: b1={p1.strip()[:40]!r} b4={p4.strip()[:40]!r}")