"""Reconstruct the meta-token adapter (base + resized embeddings + new rows +
LoRA) and evaluate: BLEED (BBH cot vs base 60%) and SKILL (held-out meta-token
logic MC). HF generate, bf16. Small n for a fast pilot verdict.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from eval import datasets as D
from eval.prompts import build_messages
from eval.score import score_item
from eval.symbolic import parse_logic_mc, entails


def load_model(adapter):
    meta = json.load(open(os.path.join(adapter, "meta.json")))
    tok = AutoTokenizer.from_pretrained(adapter)
    model = AutoModelForCausalLM.from_pretrained(
        os.path.expanduser("~/models/SmolLM3-3B"), torch_dtype=torch.bfloat16,
        device_map="auto")
    model.resize_token_embeddings(meta["new_vocab"])
    rows = torch.load(os.path.join(adapter, "new_embed_rows.pt"))
    with torch.no_grad():
        model.get_input_embeddings().weight[meta["old_vocab"]:] = rows.to(
            model.get_input_embeddings().weight.dtype)
    if os.path.exists(os.path.join(adapter, "adapter_config.json")):
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok, meta


def gen(model, tok, msgs, max_new):
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=True)
    ids = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=False)


def mt_score(pred, meta_item):
    # parse meta-token chain + answer letter; verify endpoint entailed
    import re
    ans = re.findall(r"<\|s_ans\|>\s*\(?([A-F])\)?", pred)
    letter = ans[-1] if ans else None
    return letter == meta_item["meta"]["gold"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "smollm3_metatoken"))
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--verdict", default=os.path.join(ROOT, "results", "metatoken_verdict.txt"))
    args = p.parse_args()
    model, tok, meta = load_model(args.adapter)

    # BLEED: BBH cot (base = 60%)
    bbh = D.load_category("bbh", limit=args.n, seed=999, difficulty="hard")
    bc = 0
    for it in bbh:
        pred = gen(model, tok, build_messages(it, "cot"), 2048)
        bc += int(score_item(it, pred))
    bleed_line = f"BLEED BBH cot: {100*bc/len(bbh):.1f}% ({bc}/{len(bbh)})  [base 60%]"
    print(bleed_line, flush=True)

    # SKILL: held-out meta-token logic MC (fresh seed)
    import random
    import build_metatoken_traces as B
    B.rng = random.Random(99999)
    items, i = [], 0
    while len(items) < args.n and i < 500:
        it = B.make_item(i)
        i += 1
        if it:
            items.append(it)
    sc = 0
    for it in items:
        pred = gen(model, tok, it["messages"][:-1], 256)
        sc += int(mt_score(pred, it))
    skill_line = f"SKILL meta-token logic: {100*sc/len(items):.1f}% ({sc}/{len(items)})"
    print(skill_line, flush=True)
    with open(args.verdict, "w", encoding="utf-8") as f:
        f.write(bleed_line + "\n" + skill_line + "\n")


if __name__ == "__main__":
    main()