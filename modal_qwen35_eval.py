"""Modal eval probe for the Qwen3.5 frontier meta-token adapter.

Loads Qwen3.5-4B (stable reference path, no FLA) + adapter + new rows, and runs a
focused probe: BBH (bleed), disjunctive (OOD skill), held-out meta-token logic
(symbolic skill), for ADAPTER vs BASE. Small n because the reference GDN path makes
generation slow. Results printed + saved to the volume.
"""
import modal

app = modal.App("qwen35-eval")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers>=5.9", "peft", "accelerate", "z3-solver", "datasets",
                 "pandas", "fastparquet", "triton", "einops", "requests")
    .add_local_dir("eval", "/root/eval")
    .add_local_file("eval_metatoken.py", "/root/eval_metatoken.py")
    .add_local_file("build_metatoken_traces.py", "/root/build_metatoken_traces.py")
    .add_local_file("metatoken_dict.py", "/root/metatoken_dict.py")
)

hf_cache = modal.Volume.from_name("qwen35-hf-cache", create_if_missing=True)


@app.function(gpu="A10G", image=image, timeout=14400, volumes={"/cache": hf_cache})
def eval_probe(n: int = 20):
    import json
    import os
    import random
    import sys
    import time

    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/cache/hf"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from eval import datasets as D
    from eval.prompts import build_messages
    from eval.score import score_item

    ADAPTER = "/cache/qwen35_adapter"
    meta = json.load(open(ADAPTER + "/meta.json"))
    tok = AutoTokenizer.from_pretrained(ADAPTER)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def load(with_adapter):
        m = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3.5-4B", torch_dtype=torch.bfloat16, device_map="auto",
            attn_implementation="sdpa")
        m.resize_token_embeddings(meta["new_vocab"])
        rows = torch.load(ADAPTER + "/new_embed_rows.pt")
        with torch.no_grad():
            m.get_input_embeddings().weight[meta["old_vocab"]:] = rows.to(
                m.get_input_embeddings().weight.dtype)
        if with_adapter:
            m = PeftModel.from_pretrained(m, ADAPTER)
        m.eval()
        return m

    def gen(m, msgs, max_new):
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)
        ids = tok(text, return_tensors="pt").to(m.device)
        with torch.no_grad():
            out = m.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=False)

    bbh = D.load_category("bbh", limit=n, seed=999, difficulty="hard")
    dj = D.load_category("disjunctive", limit=n, seed=999, difficulty="standard")
    import build_metatoken_traces as B
    B.rng = random.Random(99999)
    skill, i = [], 0
    while len(skill) < n and i < 500:
        it = B.make_item(i)
        i += 1
        if it:
            skill.append(it)

    import re

    def mt_score(pred, it):
        ans = re.findall(r"<\|s_ans\|>\s*\(?([A-F])\)?", pred)
        return (ans[-1] if ans else None) == it["meta"]["gold"]

    def run(m, label):
        t0 = time.time()
        bc = sum(int(score_item(it, gen(m, build_messages(it, "cot"), 1536))) for it in bbh)
        dc = sum(int(score_item(it, gen(m, build_messages(it, "symbolic"), 1024))) for it in dj)
        sc = sum(int(mt_score(gen(m, it["messages"][:-1], 256), it)) for it in skill)
        line = (f"{label}: BBH {100*bc/len(bbh):.0f}% ({bc}/{len(bbh)}) | "
                f"disjunctive {100*dc/len(dj):.0f}% ({dc}/{len(dj)}) | "
                f"symbolic-skill {100*sc/len(skill):.0f}% ({sc}/{len(skill)}) "
                f"[{time.time()-t0:.0f}s]")
        print(line, flush=True)
        return line

    lines = []
    m = load(True)
    lines.append(run(m, "ADAPTER"))
    del m
    torch.cuda.empty_cache()
    mb = load(False)
    lines.append(run(mb, "BASE"))
    verdict = "\n".join(lines)
    print("=== QWEN3.5 VERDICT ===\n" + verdict, flush=True)
    with open("/cache/qwen35_verdict.txt", "w") as f:
        f.write(verdict + "\n")
    hf_cache.commit()


@app.local_entrypoint()
def main():
    eval_probe.remote(n=20)