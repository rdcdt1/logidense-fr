"""Diagnostic: dump the Qwen3.5 adapter's RAW output on held-out symbolic-skill
items, to see whether 0% skill is a parsing artifact (model emits the target term
after <|s_ans|> instead of a letter) or a genuine failure to reason symbolically.
"""
import modal

app = modal.App("qwen35-skill-diag")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers>=5.9", "peft", "accelerate", "z3-solver",
                 "triton", "einops", "requests")
    .add_local_dir("eval", "/root/eval")
    .add_local_file("build_metatoken_traces.py", "/root/build_metatoken_traces.py")
    .add_local_file("metatoken_dict.py", "/root/metatoken_dict.py")
)

hf_cache = modal.Volume.from_name("qwen35-hf-cache", create_if_missing=True)


@app.function(gpu="A10G", image=image, timeout=3600, volumes={"/cache": hf_cache})
def skill_diag():
    import json
    import os
    import random
    import re
    import sys

    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/cache/hf"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    ADAPTER = "/cache/qwen35_adapter"
    meta = json.load(open(ADAPTER + "/meta.json"))
    tok = AutoTokenizer.from_pretrained(ADAPTER)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-4B", torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation="sdpa")
    m.resize_token_embeddings(meta["new_vocab"])
    rows = torch.load(ADAPTER + "/new_embed_rows.pt")
    with torch.no_grad():
        m.get_input_embeddings().weight[meta["old_vocab"]:] = rows.to(
            m.get_input_embeddings().weight.dtype)
    m = PeftModel.from_pretrained(m, ADAPTER)
    m.eval()

    def gen(msgs, max_new):
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)
        ids = tok(text, return_tensors="pt").to(m.device)
        with torch.no_grad():
            out = m.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=False)

    import build_metatoken_traces as B
    B.rng = random.Random(99999)
    items, i = [], 0
    while len(items) < 6 and i < 500:
        it = B.make_item(i)
        i += 1
        if it:
            items.append(it)

    letter_hit = term_hit = chain_hit = 0
    for it in items:
        pred = gen(it["messages"][:-1], 256)
        target = it["meta"]["target"]
        gold = it["meta"]["gold"]
        ans = re.findall(r"<\|s_ans\|>\s*\(?([A-F])\)?", pred)
        letter_ok = (ans[-1] if ans else None) == gold
        term_ok = target in pred
        n_impl = pred.count("<|s_impl|>")
        letter_hit += int(letter_ok)
        term_hit += int(term_ok)
        chain_hit += int(n_impl >= 2)
        print("=" * 60, flush=True)
        print("TARGET:", target, "GOLD LETTER:", gold, flush=True)
        print("RAW PRED:", repr(pred[:600]), flush=True)
        print(f"letter_ok={letter_ok} target_in_pred={term_ok} n_impl={n_impl}", flush=True)
    n = len(items)
    print("=" * 60, flush=True)
    print(f"SUMMARY over {n}: letter-score {letter_hit}/{n}, "
          f"target-term-present {term_hit}/{n}, chain(>=2 impl) {chain_hit}/{n}", flush=True)


@app.local_entrypoint()
def main():
    skill_diag.remote()