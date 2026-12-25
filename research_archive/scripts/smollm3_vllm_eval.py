"""vLLM offline batched eval for SmolLM3-3B (base + recipe adapter).

Same items/prompts/scoring as eval.run_eval (seed 999, hard, thinking ON), but
vLLM continuous batching + PagedAttention avoids the 8GB KV-ceiling thrash that
stalls HF generate on long-thinking items. FP8 quantization (SM89) keeps the
model ~3GB so long context + batching fit. LoRA served for the adapter stages.

Usage (WSL ~/vllm-venv, GPU free):
  python smollm3_vllm_eval.py --categories bbh,mmlu_pro,math_bench,code_creation,arc \
      --limit 50 --modes cot --difficulty hard --max-new-tokens 16384 \
      --out results/smollm3_base_big.jsonl --resume
  python smollm3_vllm_eval.py ... --adapter adapters/smollm3_coding_ood \
      --out results/smollm3_adapter_big.jsonl --resume
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# flashinfer's sampling kernel needs nvcc JIT; use vLLM's native sampler instead
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from eval import datasets as D
from eval.prompts import build_messages
from eval.score import score_item
from eval.run_eval import load_done_keys


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.expanduser("~/models/SmolLM3-3B"))
    p.add_argument("--adapter", default=None)
    p.add_argument("--categories", default="bbh,mmlu_pro,math_bench,code_creation,arc")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--modes", default="cot")
    p.add_argument("--seed", type=int, default=999)
    p.add_argument("--difficulty", default="hard")
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument("--quant", default="fp8", help="fp8 | bitsandbytes | none")
    p.add_argument("--gpu-frac", type=float, default=0.95)
    p.add_argument("--max-model-len", type=int, default=18432)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    items = []
    for c in cats:
        items.extend(D.load_category(c, limit=args.limit, seed=args.seed,
                                     difficulty=args.difficulty))
    tasks = [(it, md) for it in items for md in modes]
    done = load_done_keys(args.out) if args.resume else set()
    tasks = [(it, md) for it, md in tasks if (it["id"], md) not in done]
    print(f"{len(tasks)} tasks to generate ({len(done)} done)", flush=True)
    if not tasks:
        print("nothing to do", flush=True)
        return

    quant = None if args.quant == "none" else args.quant
    llm = LLM(model=args.model, quantization=quant, dtype="bfloat16",
              gpu_memory_utilization=args.gpu_frac, max_model_len=args.max_model_len,
              max_num_seqs=16, enable_lora=bool(args.adapter), max_lora_rank=16,
              trust_remote_code=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    lora = LoRARequest("smollm3_recipe", 1, args.adapter) if args.adapter else None

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    n = 0
    with open(args.out, "a" if args.resume else "w", encoding="utf-8") as f:
        for start in range(0, len(tasks), args.chunk):
            chunk = tasks[start:start + args.chunk]
            prompts = [tok.apply_chat_template(build_messages(it, md),
                                               tokenize=False,
                                               add_generation_prompt=True,
                                               enable_thinking=True)
                       for it, md in chunk]
            outs = llm.generate(prompts, sp, lora_request=lora, use_tqdm=False)
            for (it, md), o in zip(chunk, outs):
                pred = o.outputs[0].text
                rec = {"id": it["id"], "category": it["category"], "mode": md,
                       "gold": it["gold"], "pred": pred,
                       "correct": score_item(it, pred)}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n += 1
            print(f"{n}/{len(tasks)} generated", flush=True)
    print(f"done: {n} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()