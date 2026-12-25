"""Transfer eval for the mode-1 meta-token adapter: full Big-5 (hard n=50,
thinking-on) + disjunctive, scored with standard parsers, compared to base.
Tests whether the symbolic internal-CoT skill transfers to real benchmark gains.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import torch
from eval_metatoken import load_model
from eval import datasets as D
from eval.prompts import build_messages
from eval.score import score_item

CATS = ["bbh", "mmlu_pro", "math_bench", "code_creation", "arc"]


def batch_gen(model, tok, msgs_list, max_new, bs=1):
    preds = []
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    for i in range(0, len(msgs_list), bs):
        chunk = msgs_list[i:i + bs]
        texts = [tok.apply_chat_template(m, tokenize=False,
                                         add_generation_prompt=True,
                                         enable_thinking=True) for m in chunk]
        ids = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        in_len = ids["input_ids"].shape[1]
        for j in range(len(chunk)):
            preds.append(tok.decode(out[j][in_len:], skip_special_tokens=True))
    return preds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "smollm3_mode1"))
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--verdict", default=os.path.join(ROOT, "results", "mode1_verdict.txt"))
    p.add_argument("--max-new", type=int, default=16384)
    p.add_argument("--disj-max-new", type=int, default=8192)
    p.add_argument("--bs", type=int, default=1)
    p.add_argument("--label", default="mode1")
    args = p.parse_args()
    model, tok, meta = load_model(args.adapter)

    base = {}
    bp = os.path.join(ROOT, "results", "smollm3_base_big.jsonl")
    if os.path.exists(bp):
        for r in (json.loads(l) for l in open(bp, encoding="utf-8")):
            base.setdefault(r["category"], [0, 0])
            base[r["category"]][0] += int(r["correct"])
            base[r["category"]][1] += 1

    lines = []
    tot = [0, 0]
    for cat in CATS:
        items = D.load_category(cat, limit=args.n, seed=999, difficulty="hard")
        preds = batch_gen(model, tok, [build_messages(it, "cot") for it in items],
                          args.max_new, bs=args.bs)
        c = sum(int(score_item(it, pr)) for it, pr in zip(items, preds))
        n = len(items)
        tot[0] += c; tot[1] += n
        b = base.get(cat, [0, 0])
        bstr = f"{100*b[0]/b[1]:.0f}%" if b[1] else "?"
        line = f"{cat}: base {bstr} -> {args.label} {100*c/n:.1f}% ({c}/{n})"
        print(line, flush=True)
        lines.append(line)
    # disjunctive OOD
    dj = D.load_category("disjunctive", limit=args.n, seed=999, difficulty="standard")
    preds = batch_gen(model, tok, [build_messages(it, "symbolic") for it in dj],
                      args.disj_max_new, bs=args.bs)
    dc = sum(int(score_item(it, pr)) for it, pr in zip(dj, preds))
    line = f"disjunctive: base 100% -> {args.label} {100*dc/len(dj):.1f}% ({dc}/{len(dj)})"
    print(line, flush=True)
    lines.append(line)
    lines.append(f"Big-5 overall: base 59.6% -> {args.label} {100*tot[0]/tot[1]:.1f}% ({tot[0]}/{tot[1]})")
    print(lines[-1], flush=True)
    with open(args.verdict, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()