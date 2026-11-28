"""Transfer eval: Qwen3-4B base vs RLVR adapter on Big-5 + disjunctive OOD.

Paired comparison (identical items, seed 999); base measured via disable_adapter()
on the SAME loaded model. Uses the fixed meta-token hooks (skip_special_tokens=False,
both embeddings restored). Coding retention is a priority dimension.

  python eval_rlvr_transfer.py --adapter adapters/rlvr_v2_final --n 50 --label rlvr_v2
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import torch
from metatoken_hooks import load_metatoken_model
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


def eval_set(model, tok, items, mode, max_new, bs):
    preds = gen(model, tok, [build_messages(it, mode) for it in items], max_new, bs)
    correct = sum(int(score_item(it, pr)) for it, pr in zip(items, preds))
    return correct, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "rlvr_v2_final"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--label", default="rlvr_v2")
    ap.add_argument("--out", default=None, help="per-item jsonl (default: results/{label}_transfer.jsonl)")
    ap.add_argument("--plain", action="store_true",
                    help="plain LoRA adapter (native vocab, no meta-token rows), e.g. diverse_5fam")
    ap.add_argument("--cats", default=None, help="comma-separated category subset (default: all)")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507",
                    help="base model for adapter + disable_adapter reference (e.g. Qwen/Qwen3.5-4B)")
    ap.add_argument("--bf16", action="store_true", help="load bf16 (no 4-bit) for Modal/24GB")
    args = ap.parse_args()
    if not args.out:
        args.out = os.path.join(ROOT, "results", f"{args.label}_transfer.jsonl")

    if args.plain:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftModel
        tok = AutoTokenizer.from_pretrained(args.adapter)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        kw = dict(device_map="auto", attn_implementation="sdpa", dtype=torch.bfloat16)
        if not args.bf16:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(args.base_model, **kw)
        model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        meta = {"old_vocab": len(tok), "new_vocab": len(tok)}
    else:
        model, tok, meta = load_metatoken_model(
            args.base_model, adapter_dir=args.adapter,
            load_in_4bit=not args.bf16, for_training=False)
    print(f"loaded adapter {args.adapter} (vocab {meta['old_vocab']}->{meta['new_vocab']})", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fout = open(args.out, "w", encoding="utf-8")
    summary = []
    big_a = big_b = big_n = 0
    sets = [(c, "hard", "cot") for c in CATS] + [("disjunctive", "standard", "cot"),
                                                ("code_hard", "hard", "cot"),
                                                ("code_live", "hard", "cot")]
    if args.cats:
        want = set(args.cats.split(","))
        sets = [s for s in sets if s[0] in want]

    # Base is identical across runs (same items/seed/greedy budget): reuse cached
    # base predictions instead of regenerating them for every adapter. Cache is
    # keyed by base model so Qwen3.5 base preds never collide with Qwen3-4B.
    bslug = "qwen3" if args.base_model == "Qwen/Qwen3-4B-Instruct-2507" else \
        args.base_model.split("/")[-1].replace(".", "_").lower()
    cname = f"base_cache_n{args.n}_mn{args.max_new}.jsonl" if bslug == "qwen3" else \
        f"base_cache_{bslug}_n{args.n}_mn{args.max_new}.jsonl"
    cache_path = os.path.join(ROOT, "results", cname)
    base_cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                base_cache[(r["category"], r["id"])] = r

    for cat, diff, mode in sets:
        items = D.load_category(cat, limit=args.n, seed=999, difficulty=diff)
        t0 = time.time()
        ca, pa = eval_set(model, tok, items, mode, args.max_new, args.bs)
        if all((cat, it.get("id")) in base_cache for it in items):
            pb = [base_cache[(cat, it.get("id"))]["base_pred"] for it in items]
            cb = sum(base_cache[(cat, it.get("id"))]["base_correct"] for it in items)
        else:
            with model.disable_adapter():
                cb, pb = eval_set(model, tok, items, mode, args.max_new, args.bs)
            with open(cache_path, "a", encoding="utf-8") as f:
                for it, pr in zip(items, pb):
                    r = {"category": cat, "id": it.get("id"),
                         "base_correct": int(score_item(it, pr)), "base_pred": pr[:1500]}
                    base_cache[(cat, it.get("id"))] = r
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = len(items)
        for it, a, b in zip(items, pa, pb):
            # Cached base preds are truncated to 1500 chars; re-scoring them
            # loses late "Answer:" lines — use the stored full-pred score.
            key = (cat, it.get("id"))
            bc = base_cache[key]["base_correct"] if key in base_cache else int(score_item(it, b))
            fout.write(json.dumps({"category": cat, "id": it.get("id"),
                                   "adapter_correct": int(score_item(it, a)),
                                   "base_correct": bc,
                                   "adapter_pred": a[:1500], "base_pred": b[:1500]},
                                  ensure_ascii=False) + "\n")
        fout.flush()
        if cat in CATS:
            big_a += ca; big_b += cb; big_n += n
        line = (f"{cat}: base {100*cb/n:.1f}% ({cb}/{n}) -> {args.label} "
                f"{100*ca/n:.1f}% ({ca}/{n})  delta {100*(ca-cb)/n:+.1f}pp  [{time.time()-t0:.0f}s]")
        print(line, flush=True)
        summary.append(line)
    if big_n > 0:
        summary.append(f"Big-5 overall: base {100*big_b/big_n:.1f}% -> {args.label} "
                       f"{100*big_a/big_n:.1f}%  delta {100*(big_a-big_b)/big_n:+.1f}pp ({big_a}/{big_n})")
        print(summary[-1], flush=True)
    verdict = os.path.join(ROOT, "results", f"{args.label}_transfer_verdict.txt")
    with open(verdict, "w", encoding="utf-8") as f:
        f.write("\n".join(summary) + "\n")
    fout.close()
    print(f"verdict -> {verdict}", flush=True)


if __name__ == "__main__":
    main()
