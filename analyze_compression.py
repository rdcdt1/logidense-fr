"""Measure compression of the 96-meta-token symbolic CoT vs verbose NL reasoning."""
import json
import os
import statistics

from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/models/SmolLM3-3B")
META = json.load(open(os.path.join(ROOT, "data", "meta_tokens.json")))

tok = AutoTokenizer.from_pretrained(MODEL)
tok.add_tokens(META, special_tokens=True)


def lens(texts):
    n = [len(tok.encode(t, add_special_tokens=False)) for t in texts]
    return n


# symbolic meta-token traces (assistant content)
mt = [json.loads(l) for l in open(os.path.join(ROOT, "data", "metatoken_10k.jsonl"),
                                  encoding="utf-8")]
by_fam = {}
for o in mt:
    by_fam.setdefault(o["category"], []).append(o["messages"][2]["content"])
print("=== meta-token symbolic traces (assistant tokens) ===")
all_mt = []
for fam, texts in by_fam.items():
    n = lens(texts)
    all_mt += n
    print(f"  {fam:18} mean={statistics.mean(n):5.1f}  median={statistics.median(n):5.0f}  max={max(n)}")
print(f"  ALL symbolic       mean={statistics.mean(all_mt):5.1f}  median={statistics.median(all_mt):5.0f}")

# verbose NL reasoning: base SmolLM3 Big-5 cot preds
base = [json.loads(l) for l in open(os.path.join(ROOT, "results", "smollm3_base_big.jsonl"),
                                    encoding="utf-8")]
nl = lens([r["pred"] for r in base])
print("\n=== base SmolLM3 verbose NL reasoning (Big-5 cot preds) ===")
print(f"  mean={statistics.mean(nl):.0f}  median={statistics.median(nl):.0f}  max={max(nl)} tokens")

print(f"\nCOMPRESSION (verbose NL / symbolic): "
      f"{statistics.mean(nl)/statistics.mean(all_mt):.0f}x mean, "
      f"{statistics.median(nl)/statistics.median(all_mt):.0f}x median")

# operator token efficiency: meta-token impl vs existing arrow vs NL word
for s in ["<|s_impl|>", "->", " implies ", " therefore every "]:
    print(f"  {s!r:22} -> {len(tok.encode(s, add_special_tokens=False))} token(s)")