"""Modal diagnostic: is the BBH drop genuine bleed or symbolic format interference?

Loads the Round-1 RLVR checkpoint natively from the volume, probes BBH (n=30,
seed 999) with sample logging + symbolic-opening fraction, then re-probes the
TRUE base via disable_adapter() for a correct reference.

Run: modal run modal_diag.py
"""
import modal

app = modal.App("rlvr-diag")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers>=5.9", "peft", "accelerate", "z3-solver", "requests")
    .add_local_file("metatoken_dict.py", "/root/metatoken_dict.py")
    .add_local_file("metatoken_hooks.py", "/root/metatoken_hooks.py")
    .add_local_file("reward_symbolic.py", "/root/reward_symbolic.py")
    .add_local_file("train_rlvr_restem.py", "/root/train_rlvr_restem.py")
    .add_local_file("eval/__init__.py", "/root/eval/__init__.py")
    .add_local_file("eval/symbolic.py", "/root/eval/symbolic.py")
    .add_local_file("eval/extract.py", "/root/eval/extract.py")
    .add_local_file("eval/datasets.py", "/root/eval/datasets.py")
    .add_local_file("data/rlvr_tasks.jsonl", "/root/data/rlvr_tasks.jsonl")
    .add_local_file("data/authentic_mix.jsonl", "/root/data/authentic_mix.jsonl")
)
ckpts = modal.Volume.from_name("rlvr-ckpts", create_if_missing=True)


@app.function(gpu="A10G", image=image, timeout=3600, volumes={"/ckpts": ckpts})
def diagnose():
    import os
    import re
    import sys

    os.chdir("/root")
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/ckpts/hf"
    from metatoken_hooks import load_metatoken_model
    from train_rlvr_restem import prompt_string, rollout, SYS_MODE1
    from eval.datasets import load_bbh

    model, tok, meta = load_metatoken_model(
        "Qwen/Qwen3-4B-Instruct-2507",
        adapter_dir="/ckpts/rlvr_modal/round1",
        load_in_4bit=False, for_training=False)
    items = load_bbh(limit=30, seed=999)
    msgs = [[{"role": "system", "content": SYS_MODE1},
             {"role": "user", "content": it["question"] +
              "\nThink step by step, then end with 'Answer: (X)' where X is the option letter."}]
            for it in items]
    prompts = [prompt_string(tok, m) for m in msgs]

    def score(comps):
        ok, sym = 0, 0
        rows = []
        for it, cs in zip(items, comps):
            text = cs[0]
            paren = re.findall(r"\(([A-Ea-e])\)", text)
            pred = paren[-1].upper() if paren else None
            gold = re.sub(r"[^A-E]", "", str(it["gold"]).upper())
            correct = pred == gold
            ok += correct
            opens = text.lstrip().startswith("<|s_")
            sym += opens
            rows.append((it["id"], gold, pred, correct, "SYM" if opens else "NL", text))
        return ok / len(items), sym / len(items), rows

    comps = rollout(model, tok, prompts, 1, 1024, 8, greedy=True)
    acc, symfrac, rows = score(comps)
    print(f"ROUND1 BBH acc={acc:.3f} symbolic_open={symfrac:.3f}", flush=True)
    for r in rows[:10]:
        print(f"  {r[0]} gold={r[1]} pred={r[2]} {'OK' if r[3] else 'XX'} {r[4]} :: {r[5][:200]!r}", flush=True)

    with model.disable_adapter():
        comps_b = rollout(model, tok, prompts, 1, 1024, 8, greedy=True)
    accb, symb, rowsb = score(comps_b)
    print(f"TRUE_BASE BBH acc={accb:.3f} symbolic_open={symb:.3f}", flush=True)
    for r in rowsb[:5]:
        print(f"  {r[0]} gold={r[1]} pred={r[2]} {'OK' if r[3] else 'XX'} {r[4]} :: {r[5][:200]!r}", flush=True)

    import json
    result = {"round1_acc": acc, "round1_sym_open": symfrac,
              "base_acc": accb, "base_sym_open": symb,
              "round1_samples": [(r[0], r[1], r[2], r[3], r[4], r[5][:300]) for r in rows[:10]],
              "base_samples": [(r[0], r[1], r[2], r[3], r[4], r[5][:300]) for r in rowsb[:5]]}
    with open("/ckpts/diag_result.json", "w") as f:
        json.dump(result, f, indent=1)
    ckpts.commit()
    print("WROTE /ckpts/diag_result.json (retrievable via modal volume get)", flush=True)


@app.local_entrypoint()
def main():
    diagnose.remote()
