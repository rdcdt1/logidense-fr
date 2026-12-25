"""Stock-model eval (no adapter) for cross-model comparison.

Same items (seed 999), prompts, greedy budget and scoring as eval_rlvr_transfer.py,
so a stock model (e.g. Qwen2.5-3B-Instruct, last-gen same-size) is directly
comparable to the cached Qwen3-4B base preds and our adapter runs.

  python eval_stock_model.py --model models/Qwen2.5-3B-Instruct --n 50 --label qwen25_3b_stock
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from eval import datasets as D
from eval.prompts import build_messages
from eval.score import score_item

CATS = ["bbh", "mmlu_pro", "math_bench", "code_creation", "arc"]


def gen(model, tok, msgs, max_new, bs):
    preds = []
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    for i in range(0, len(msgs), bs):
        chunk = msgs[i:i + bs]
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in chunk]
        ids = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        il = ids["input_ids"].shape[1]
        for j in range(len(chunk)):
            preds.append(tok.decode(out[j][il:], skip_special_tokens=False))
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF id or local dir of a stock model")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--label", required=True)
    ap.add_argument("--cats", default=None, help="comma-separated category subset (default: all)")
    ap.add_argument("--bf16", action="store_true", help="load bf16 (no 4-bit) for >=24GB GPUs")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(device_map="auto", attn_implementation="sdpa", dtype=torch.bfloat16)
    if not args.bf16:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    model.eval()
    print(f"loaded stock model {args.model}", flush=True)

    out = os.path.join(ROOT, "results", f"{args.label}_stock.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fout = open(out, "w", encoding="utf-8")
    sets = [(c, "hard", "cot") for c in CATS] + [("disjunctive", "standard", "cot"),
                                                ("code_hard", "hard", "cot"),
                                                ("code_live", "hard", "cot")]
    if args.cats:
        want = set(args.cats.split(","))
        sets = [s for s in sets if s[0] in want]
    summary = []
    big_c = big_n = 0
    for cat, diff, mode in sets:
        items = D.load_category(cat, limit=args.n, seed=999, difficulty=diff)
        t0 = time.time()
        preds = gen(model, tok, [build_messages(it, mode) for it in items], args.max_new, args.bs)
        scores = [int(score_item(it, pr)) for it, pr in zip(items, preds)]
        correct = sum(scores)
        for it, pr, sc in zip(items, preds, scores):
            fout.write(json.dumps({"category": cat, "id": it.get("id"),
                                   "correct": sc, "pred": pr[:1500]},
                                  ensure_ascii=False) + "\n")
        fout.flush()
        n = len(items)
        if cat in CATS:
            big_c += correct
            big_n += n
        line = f"{cat}: {args.label} {100*correct/n:.1f}% ({correct}/{n})  [{time.time()-t0:.0f}s]"
        print(line, flush=True)
        summary.append(line)
    if big_n > 0:
        summary.append(f"Big-5 overall: {args.label} {100*big_c/big_n:.1f}% ({big_c}/{big_n})")
        print(summary[-1], flush=True)
    verdict = os.path.join(ROOT, "results", f"{args.label}_stock_verdict.txt")
    with open(verdict, "w", encoding="utf-8") as f:
        f.write("\n".join(summary) + "\n")
    fout.close()
    print(f"verdict -> {verdict}", flush=True)


if __name__ == "__main__":
    main()
