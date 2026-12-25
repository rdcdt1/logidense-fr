"""Zero-training external verify->refine loop probe (Neon + Carbon Step 1).

Measures pass@1 vs loop@T_max on a mode-gated native adapter, using the gold-free
verify_soundness() to control the loop (halt when a draft is sound; otherwise feed
the verifier diagnosis back and re-derive). NO training. Answers: does an external
thinking loop actually lift accuracy on the current checkpoint, and per family?

  python loop_probe.py --adapter adapters/native_kl_v2 --n 60 --tmax 4 --label probe_v2
"""
import argparse
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from native_symbolic import to_meta
from reward_symbolic import score_completion
from train_native_rlvr import is_degenerate
from verify_soundness import verify_soundness


def load(adapter):
    tok = AutoTokenizer.from_pretrained(adapter)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-4B-Instruct-2507", device_map="auto", attn_implementation="sdpa",
        dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def gen(model, tok, prompt_str, max_new, temp=0.0):
    enc = tok([prompt_str], return_tensors="pt", padding=True,
              add_special_tokens=False).to(model.device)
    gkw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
    if temp > 0:
        gkw.update(do_sample=True, temperature=temp, top_p=0.95)
    else:
        gkw.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**enc, **gkw)
    ids = out[0][enc["input_ids"].shape[1]:].tolist()
    stop = {tok.pad_token_id, tok.eos_token_id}
    while ids and ids[-1] in stop:
        ids.pop()
    return tok.decode(ids, skip_special_tokens=False)


def correct(task, comp):
    return bool(score_completion(task["prompt"], to_meta(comp or ""), task).get("ans_correct", False))


def _rank(v):
    sev = v["severity"]
    if sev == "pass":
        return 3
    if sev == "soft":
        return 2
    return 1 if (v["pred_sym"] is not None and not v["deg"]) else 0


def run_loop(model, tok, task, tmax, max_new):
    base_msgs = task["messages_mode2"]
    prompt = tok.apply_chat_template(base_msgs, tokenize=False, add_generation_prompt=True)
    first = None
    best = None  # (rank, process_score, -t, comp, severity)
    for t in range(1, tmax + 1):
        comp = gen(model, tok, prompt, max_new, temp=0.0 if t == 1 else 0.4)
        if t == 1:
            first = comp
        v = verify_soundness(task["prompt"], comp, task, native=True)
        cand = (_rank(v), v["process_score"], -t, comp, v["severity"])
        if best is None or cand[:3] > best[:3]:
            best = cand
        # Commit pass/soft immediately — never refine a correct-but-imperfect draft.
        if v["severity"] in ("pass", "soft"):
            return {"passes": t, "sound": v["severity"] == "pass", "severity": v["severity"],
                    "spam_abort": False, "first": first, "final": comp}
        if v["deg"]:
            break  # degenerate: stop refining, keep best draft
        # Refine ONLY hard failures via neutral multi-turn continuation (no
        # assistant-turn English prose injection, which knocked mode-gated adapters OOD).
        msgs = list(base_msgs) + [
            {"role": "assistant", "content": comp},
            {"role": "user", "content": "CHECK: CONTRA: " + (v["reason"] or "re-verify")
             + ". Re-verify the failed step; keep your answer if valid, or fix the "
               "derivation and end with => ANS: <answer> QED."},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    # Monotonic best-draft retention: a bad final round never overwrites a better draft.
    return {"passes": tmax, "sound": best[4] == "pass", "severity": best[4],
            "spam_abort": False, "first": first, "final": best[3]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    ap.add_argument("--tasks", default=os.path.join(ROOT, "data", "rlvr_tasks_native_v2.jsonl"))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--tmax", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--label", default="loop_probe")
    ap.add_argument("--hard", action="store_true", help="prefer hard/extreme tasks")
    args = ap.parse_args()

    tasks = [json.loads(l) for l in open(args.tasks, encoding="utf-8")]
    val = [t for t in tasks if t["split"] == "rlvr_val"]
    if args.hard:
        pref = [t for t in val if t["difficulty"] in ("hard", "extreme")]
        val = pref or val
    by_fam = {}
    for t in val:
        by_fam.setdefault(t["family"], []).append(t)
    rng = random.Random(999)
    per = max(1, args.n // max(1, len(by_fam)))
    probe = []
    for fam, ts in sorted(by_fam.items()):
        probe += rng.sample(ts, min(per, len(ts)))
    probe = probe[:args.n]

    model, tok = load(args.adapter)
    print(f"loop probe: {len(probe)} tasks, T_max={args.tmax}, adapter={args.adapter}", flush=True)
    rows = []
    fam_stats = {}
    t0 = time.time()
    out = os.path.join(ROOT, "results", f"{args.label}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fout = open(out, "w", encoding="utf-8")
    for i, task in enumerate(probe):
        r = run_loop(model, tok, task, args.tmax, args.max_new)
        p1_sound = verify_soundness(task["prompt"], r["first"], task, native=True)["sound"]
        p1_correct = correct(task, r["first"])
        loop_correct = correct(task, r["final"])
        row = {"id": task["id"], "family": task["family"], "difficulty": task["difficulty"],
               "passes": r["passes"], "spam_abort": r["spam_abort"],
               "p1_sound": p1_sound, "p1_correct": p1_correct,
               "loop_sound": r["sound"], "loop_correct": loop_correct}
        rows.append(row)
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        fs = fam_stats.setdefault(task["family"], {"n": 0, "p1": 0, "loop": 0, "passes": 0, "spam": 0})
        fs["n"] += 1
        fs["p1"] += int(p1_correct)
        fs["loop"] += int(loop_correct)
        fs["passes"] += r["passes"]
        fs["spam"] += int(r["spam_abort"])
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(probe)} ({time.time()-t0:.0f}s)", flush=True)

    fout.close()
    lines = [f"LOOP PROBE {args.label} (n={len(probe)}, T_max={args.tmax}, {time.time()-t0:.0f}s)"]
    tp1 = tloop = tn = 0
    for fam, fs in sorted(fam_stats.items()):
        n = fs["n"]
        lines.append(f"  {fam:11s} n={n:2d}  pass@1 {100*fs['p1']/n:5.1f}%  loop@{args.tmax} "
                     f"{100*fs['loop']/n:5.1f}%  delta {100*(fs['loop']-fs['p1'])/n:+5.1f}pp  "
                     f"avg_passes {fs['passes']/n:.2f}  spam_abort {fs['spam']}")
        tp1 += fs["p1"]; tloop += fs["loop"]; tn += n
    lines.append(f"  OVERALL     n={tn}  pass@1 {100*tp1/tn:.1f}%  loop@{args.tmax} "
                 f"{100*tloop/tn:.1f}%  delta {100*(tloop-tp1)/tn:+.1f}pp")
    verdict = os.path.join(ROOT, "results", f"{args.label}_verdict.txt")
    with open(verdict, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"verdict -> {verdict}", flush=True)


if __name__ == "__main__":
    main()
