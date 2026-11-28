import json
import os

os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_halt_stage_h0", "stage_h0"))
tasks = [json.loads(l) for l in open(os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"), encoding="utf-8")]
train = [t for t in tasks if t["split"] == "rlvr_train"]

lens1, lens2, prompts = [], [], []
for t in train:
    text = tok.apply_chat_template(t["messages_mode2"], tokenize=False, add_generation_prompt=True)
    prefix = tok(text, add_special_tokens=False)["input_ids"]
    prompts.append(len(prefix))
    g2 = t.get("gold_trace_2r")
    if g2:
        gen = tok(g2, add_special_tokens=False)["input_ids"]
        lens2.append(len(prefix) + len(gen) + 60)
    else:
        g1 = t.get("gold_trace_1r") or t["gold_trace"]
        gen = tok(g1, add_special_tokens=False)["input_ids"]
        lens1.append(len(prefix) + len(gen) + 60)


def stats(name, xs):
    xs = sorted(xs)
    n = len(xs)
    print(f"{name}: n={n} max={xs[-1]} p95={xs[int(0.95*(n-1))]} "
          f">1280: {sum(x > 1280 for x in xs)} ({100*sum(x > 1280 for x in xs)/n:.1f}%) "
          f">1024: {sum(x > 1024 for x in xs)} ({100*sum(x > 1024 for x in xs)/n:.1f}%)")


stats("1-round gold+prompt+60", lens1)
stats("2-round gold+prompt+60", lens2)
print(f"prompt tokens: max={max(prompts)} p95={sorted(prompts)[int(0.95*(len(prompts)-1))]}")
