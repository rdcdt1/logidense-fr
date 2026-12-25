"""Native-vocab compact symbolic CoT + explicit base-KL ReST-EM+ (decisive pivot).

NEON_STRATEGY_MEMO.md rank #1: the v2-v5 paradigm (95 new special tokens +
zero-KL SimPO + heavy cold-start SFT) has a structural ceiling. This trainer:
  - native ASCII/Unicode notation (native_symbolic.to_ascii golds), ZERO new
    embedding rows, all-linear LoRA r=8 (attention unfrozen);
  - explicit token-level KL to the frozen base (k3 estimator, beta=0.04) via
    model.disable_adapter() — zero extra model VRAM — on Stage-1 SFT and every
    Stage-2 update;
  - SimPO negatives ONLY from wrong/hallucinated/spam completions; correct
    English CoT is never pushed down (R_correct_NL floored at 0.35);
  - CoT-preserving routing targets self-distilled from the TRUE base (kept only
    when base answers correctly), replacing zero-CoT "Answer: (X)" targets;
  - lightweight Stage 0 (299 coldstart only, stop-loss 0.35, 25% NL anchor);
  - max_new 256 symbolic / 512 NL-routing rollouts.

  python train_native_rlvr.py --stage 0 --max-steps 10        # local smoke (4-bit)
  python train_native_rlvr.py --stage all --skip-gates --no-4bit --distill-routing
"""
import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
try:
    from peft import LoraConfig, PeftModel, get_peft_model
except ImportError:  # Optional when running raw Marlin/BnB base without PEFT adapters
    LoraConfig = PeftModel = get_peft_model = None  # type: ignore[assignment]
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from eval.extract import extract_choice
from native_symbolic import SYS_MODE2_NATIVE, score_native, score_routing_native
from reward_symbolic import score_completion  # noqa: F401  (self-test parity)

ROOT = Path(__file__).resolve().parent
SYS_MODE1 = "You are a careful, precise reasoning assistant."
CHAT_STRIP = ("<|im_end|>", "<|endoftext|>")
ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(msg):
    print(msg, flush=True)


def load_tasks(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def load_native_model(base_model, adapter_dir=None, lora_r=8, load_in_4bit=False,
                      target_modules=None):
    tok = AutoTokenizer.from_pretrained(adapter_dir or base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(device_map="auto", attn_implementation="sdpa", dtype=torch.bfloat16)
    if load_in_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(base_model, **kw)
    model.config.use_cache = False
    if adapter_dir and os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    else:
        for p in model.parameters():
            p.requires_grad = False
        # target_modules: None -> dense Qwen3 ALL_LINEAR; "all-linear" -> peft auto
        # (needed for Qwen3.5 hybrid GDN layers whose attention proj names differ).
        tm = target_modules or ALL_LINEAR
        model = get_peft_model(model, LoraConfig(
            r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0,
            bias="none", task_type="CAUSAL_LM", target_modules=tm))
    model.enable_input_require_grads()
    return model, tok


def save_ckpt(model, tok, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)


def framing_messages(task, framing):
    if framing == "mode2":
        return task["messages_mode2"]
    if framing == "hint":
        return [{"role": "system", "content": SYS_MODE2_NATIVE},
                {"role": "user", "content": task["prompt"]}]
    return [{"role": "system", "content": SYS_MODE1},
            {"role": "user", "content": task["prompt"]}]


def prompt_string(tok, messages):
    if os.environ.get("DISABLE_THINKING", "0") == "1":
        try:
            return tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            pass
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode_sft(tok, messages, target, max_len):
    p_str = prompt_string(tok, messages)
    p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
    if len(p_ids) >= max_len - 8:
        return None
    full = tok(p_str + target + tok.eos_token, add_special_tokens=False,
               truncation=True, max_length=max_len)["input_ids"]
    labels = [-100] * len(p_ids) + full[len(p_ids):]
    return {"input_ids": torch.tensor(full), "labels": torch.tensor(labels)}


def make_opt(model, lr):
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr)


def train_mode(model, on):
    if on:
        model.train()
        model.config.use_cache = False
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
        model.eval()
        model.config.use_cache = True


def token_logps(logits, input_ids):
    logits = logits[:, :-1, :]
    targets = input_ids[:, 1:]
    logp = F.log_softmax(logits.float(), dim=-1).gather(
        -1, targets.unsqueeze(-1)).squeeze(-1)
    return logp, targets


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp(min=1)


def kl_k3(logp, ref_logp, mask):
    """Schulman k3 approx KL(policy||base), >=0, low variance, grad through logp.

    Clamp the log-ratio so exp(d) cannot explode when the policy puts near-zero
    mass on a token the base likes (native_v2 round-3 KL spiked 1.7->30.7 and
    coincided with English repetition loops). Saturating gradient = bounded brake.
    """
    d = (ref_logp - logp).clamp(-10.0, 10.0)
    return masked_mean(torch.exp(d) - d - 1.0, mask)


@torch.no_grad()
def ref_logps(model, input_ids):
    with model.disable_adapter():
        logits = model(input_ids=input_ids).logits
        lp, _ = token_logps(logits, input_ids)
        return lp


def sft_stage(model, tok, items, opt, accum, max_len, max_steps, stop_loss, tag,
              telf, min_steps=30, kl_beta=0.0):
    train_mode(model, True)
    rng = random.Random(999)
    order = items[:]
    rng.shuffle(order)
    step, micro, smoothed, t0 = 0, 0, None, time.time()
    kl_sum, kl_n = 0.0, 0
    opt.zero_grad()
    for it in order:
        enc = encode_sft(tok, it["messages"], it["target"], max_len)
        if enc is None:
            continue
        ids = enc["input_ids"].unsqueeze(0).to(model.device)
        labs = enc["labels"].unsqueeze(0).to(model.device)
        if kl_beta > 0:
            logits = model(input_ids=ids).logits
            logp, targets = token_logps(logits, ids)
            mask = labs[:, 1:] != -100
            loss = -masked_mean(logp, mask)
            kl = kl_k3(logp, ref_logps(model, ids), mask)
            loss = loss + kl_beta * kl
            kl_sum += kl.item(); kl_n += 1
        else:
            loss = model(input_ids=ids, labels=labs).loss
        (loss / accum).backward()
        micro += 1
        lv = loss.item()
        smoothed = lv if smoothed is None else 0.9 * smoothed + 0.1 * lv
        if micro % accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 5 == 0 or step <= 3:
                log(f"[{tag}] step {step} loss {lv:.4f} smooth {smoothed:.4f} "
                    f"kl {kl_sum/max(kl_n,1):.4f} ({(time.time()-t0)/max(step,1):.2f}s/step)")
                telf.write(json.dumps({"tag": tag, "step": step, "loss": lv,
                                       "smooth": smoothed, "kl": kl_sum / max(kl_n, 1),
                                       "t": time.time()}) + "\n")
                telf.flush()
            if max_steps and step >= max_steps:
                log(f"[{tag}] --max-steps {max_steps} reached")
                return step, smoothed
            if stop_loss and smoothed <= stop_loss and step >= min_steps:
                log(f"[{tag}] stop-loss {stop_loss} reached (smooth {smoothed:.4f})")
                return step, smoothed
    log(f"[{tag}] epoch done: {step} steps, smooth {smoothed:.4f}")
    return step, smoothed


def is_degenerate(raw):
    """DfPO-style degeneration detector on RAW generation (before chat-strip).

    Catches the two collapse modes the transfer evals exposed: <|im_end|> /
    <|endoftext|> repetition spam (native_kl_v2 BBH 24/50) and token/4-gram
    repetition loops. These are mined as SimPO hard negatives so RL actively
    pushes them down instead of letting entropy collapse settle.
    """
    if not raw:
        return False
    for ctl in CHAT_STRIP:
        if raw.count(ctl) >= 3:
            return True
    toks = raw.split()
    if len(toks) >= 12:
        run = 1
        for i in range(1, len(toks)):
            run = run + 1 if toks[i] == toks[i - 1] else 1
            if run >= 4:
                return True
        grams = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
        if grams and len(set(grams)) / len(grams) < 0.55:
            return True
    return False


@torch.no_grad()
def rollout(model, tok, prompts, k, max_new, bs, temp=0.8, greedy=False, return_raw=False):
    train_mode(model, False)
    tok.padding_side = "left"
    out = []
    flat = [p for p in prompts for _ in range(k)]
    for i in range(0, len(flat), bs):
        chunk = flat[i:i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gkw = dict(max_new_tokens=max_new, do_sample=not greedy,
                   pad_token_id=tok.pad_token_id)
        if not greedy:
            gkw.update(temperature=temp, top_p=0.95)
        gen = model.generate(**enc, **gkw)
        plen = enc["input_ids"].shape[1]
        stop_ids = {tok.pad_token_id, tok.eos_token_id}
        for row in gen:
            gen_ids = row[plen:].tolist()
            # Trim post-EOS batch right-padding: batched generate pads short rows
            # with pad/eos up to the batch max length. Without this, is_degenerate
            # counts padding as im_end spam and falsely rejects clean short winners.
            while gen_ids and gen_ids[-1] in stop_ids:
                gen_ids.pop()
            raw = tok.decode(gen_ids, skip_special_tokens=False)
            text = raw
            for ctl in CHAT_STRIP:
                text = text.replace(ctl, "")
            text = text.strip()
            out.append((text, raw) if return_raw else text)
    return [out[i * k:(i + 1) * k] for i in range(len(prompts))]


def grade(tasks, comps):
    out = []
    for t, cs in zip(tasks, comps):
        fn = score_routing_native if t.get("family") == "routing" else score_native
        out.append([fn(t["prompt"], c, t) for c in cs])
    return out


def summarize(details, tok=None):
    flat = [d for ds in details for d in ds]
    n = max(1, len(flat))
    m = {
        "n": len(flat),
        "mean_reward": sum(d["reward"] for d in flat) / n,
        "ans_correct_rate": sum(d["ans_correct"] for d in flat) / n,
        "process_valid_rate": sum(d["process_score"] == 1.0 and d["ans_correct"] for d in flat) / n,
        "adoption_rate": sum(d.get("opens_symbolic", False) and d.get("n_meta", 0) >= 4 for d in flat) / n,
        "bypass_rate": sum(d["bypass_penalty"] > 0 for d in flat) / n,
        "halluc_rate": sum(d["hallucination_penalty"] > 0 for d in flat) / n,
        "mean_format": sum(d["format_score"] for d in flat) / n,
    }
    if tok is not None:
        m["mean_completion_tokens"] = sum(
            len(tok(d.get("_comp", ""), add_special_tokens=False)["input_ids"])
            for d in flat) / n
    return m


def pass_at_k(details):
    ok = sum(any(d["process_score"] == 1.0 and d["ans_correct"] for d in ds)
             for ds in details)
    return ok / max(1, len(details))


def evaluate(model, tok, tasks, framing, k, max_new, bs, greedy=False, temp=0.8):
    prompts = [prompt_string(tok, framing_messages(t, framing)) for t in tasks]
    comps = rollout(model, tok, prompts, k, max_new, bs, temp=temp, greedy=greedy)
    details = grade(tasks, comps)
    for ds, cs in zip(details, comps):
        for d, c in zip(ds, cs):
            d["_comp"] = c
    return summarize(details, tok), details


def bbh_probe(model, tok, n=50, seed=999, max_new=1024):
    from eval.datasets import load_bbh
    items = load_bbh(limit=n, seed=seed)
    msgs = [[{"role": "system", "content": SYS_MODE1},
             {"role": "user", "content": it["question"] +
              "\nThink step by step, then end with 'Answer: (X)' where X is the option letter."}]
            for it in items]
    prompts = [prompt_string(tok, m) for m in msgs]
    comps = rollout(model, tok, prompts, 1, max_new, 4, greedy=True)
    ok, samples = 0, []
    for it, cs in zip(items, comps):
        text = cs[0]
        paren = re.findall(r"\(([A-Ea-e])\)", text)
        if paren:
            pred = paren[-1].upper()
        else:
            m2 = re.findall(r"Answer:\s*\(?([A-Ea-e])\)?", text)
            pred = m2[-1].upper() if m2 else None
        gold = re.sub(r"[^A-E]", "", str(it["gold"]).upper())
        ok += pred == gold
        if len(samples) < 3:
            samples.append({"id": it["id"], "gold": gold, "pred": pred,
                            "tail": text[-200:]})
    return ok / max(1, len(items)), samples


def measure_base_bbh(model, tok):
    with model.disable_adapter():
        return bbh_probe(model, tok)


def distill_routing_cot(model, tok, routing, max_new, bs, n_distill, cache_path):
    """Self-distill CoT-preserving routing targets from the TRUE base.

    Keep only completions where base answers correctly (verified vs gold letter).
    Replaces zero-CoT 'Answer: (X)' targets that destroyed MATH reasoning.
    """
    if os.path.exists(cache_path):
        kept = load_tasks(cache_path)
        log(f"routing CoT cache: {len(kept)} items <- {cache_path}")
        return kept
    pool = random.Random(999).sample(routing, min(n_distill, len(routing)))
    sysmsg = (SYS_MODE1 + " Briefly explain your reasoning in 1-3 sentences, then "
              "end with 'Answer: (X)' where X is the option letter.")
    prompts = [prompt_string(tok, [{"role": "system", "content": sysmsg},
                                   {"role": "user", "content": t["prompt"]}]) for t in pool]
    log(f"distilling routing CoT from TRUE base: {len(pool)} tasks (greedy, max_new {max_new})")
    t0 = time.time()
    with model.disable_adapter():
        comps = rollout(model, tok, prompts, 1, max_new, bs, greedy=True)
    kept = []
    for t, cs in zip(pool, comps):
        text = cs[0]
        pred = extract_choice(text, valid=t.get("valid_choices", "ABCD"))
        if pred is None:
            m = re.findall(r"\(([A-Da-d])\)", text)
            pred = m[-1].upper() if m else None
        if pred is not None and str(pred).upper() == str(t["gold"]).upper():
            kept.append({**t,
                         "messages": [{"role": "system", "content": SYS_MODE1},
                                      {"role": "user", "content": t["prompt"]}],
                         "target": text})
    with open(cache_path, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"routing CoT distilled: {len(kept)}/{len(pool)} correct ({time.time()-t0:.0f}s)")
    return kept


def restem_round(model, tok, tasks, anchors, args, round_idx, telf, routing_tasks=None,
                 framing="bare"):
    tag = f"rlvr-r{round_idx}"
    if args.max_steps:
        tasks = tasks[:40]
    if routing_tasks and args.routing_frac > 0:
        n_r = int(len(tasks) * args.routing_frac)
        tasks = tasks + random.Random(999 + round_idx).sample(
            routing_tasks, min(n_r, len(routing_tasks)))
    sym = [t for t in tasks if t.get("family") != "routing"]
    rte = [t for t in tasks if t.get("family") == "routing"]
    log(f"[{tag}] rollout {len(sym)} symbolic (max_new {args.max_new}) "
        f"+ {len(rte)} routing (max_new {args.max_new_nl}) x K={args.K} framing={framing} ...")
    t0 = time.time()
    raw_comps = []
    if sym:
        raw_comps += rollout(model, tok, [prompt_string(tok, framing_messages(t, framing)) for t in sym],
                             args.K, args.max_new, args.rollout_bs, temp=0.8, return_raw=True)
    if rte:
        raw_comps += rollout(model, tok, [prompt_string(tok, framing_messages(t, framing)) for t in rte],
                             args.K, args.max_new_nl, args.rollout_bs, temp=0.8, return_raw=True)
    tasks = sym + rte
    prompts = [prompt_string(tok, framing_messages(t, framing)) for t in tasks]
    comps = [[c[0] for c in cs] for cs in raw_comps]
    raws = [[c[1] for c in cs] for cs in raw_comps]
    details = grade(tasks, comps)
    winners, pairs = [], []
    n_deg = 0
    for t, p_str, ds, cs, rs in zip(tasks, prompts, details, comps, raws):
        deg = [is_degenerate(r) for r in rs]
        n_deg += sum(deg)
        order = sorted(range(len(ds)), key=lambda i: ds[i]["reward"], reverse=True)
        # Prefer a non-degenerate winner; degenerate rollouts become hard negatives.
        best = next((i for i in order if not deg[i]), order[0])
        if ds[best]["reward"] >= args.r_win and not deg[best]:
            winners.append({"messages": framing_messages(t, framing), "target": cs[best]})
            # Negatives ONLY from wrong/hallucinated/spam/degenerate — NEVER correct NL
            # (bypass_penalty>0 marks English CoT; pushing it down caused v2-v5 bleed).
            negs = [i for i in order if deg[i] or (
                    ds[i]["reward"] <= args.r_lose
                    and ds[i]["bypass_penalty"] == 0
                    and (ds[i]["hallucination_penalty"] > 0 or ds[i]["spam_penalty"] > 0
                         or not ds[i]["ans_correct"]))]
            if negs:
                pairs.append((p_str, cs[best], cs[negs[0]]))
    log(f"[{tag}] rollout+grade {time.time()-t0:.0f}s: winners {len(winners)}/{len(tasks)}, "
        f"pairs {len(pairs)}, degenerate {n_deg}")
    telf.write(json.dumps({"tag": tag, "winners": len(winners), "pairs": len(pairs),
                           "degenerate": n_deg, "tasks": len(tasks), "t": time.time()}) + "\n")
    telf.flush()
    if not winners:
        log(f"[{tag}] NO winners — reward signal zero; stopping round")
        return 0

    train_mode(model, True)
    opt = make_opt(model, args.lr_lora_rl)
    pair_map = {p: (w, l) for p, w, l in pairs}
    rng = random.Random(999 + round_idx)
    buf = winners[:]
    n_anchor = max(1, int(len(buf) * args.anchor_frac))
    buf += rng.sample(anchors, min(n_anchor, len(anchors)))
    rng.shuffle(buf)
    step, micro, t0 = 0, 0, time.time()
    kl_sum, kl_n = 0.0, 0
    opt.zero_grad()
    for it in buf:
        p_str = prompt_string(tok, it["messages"])
        p_len = len(tok(p_str, add_special_tokens=False)["input_ids"])
        pos = tok(p_str + it["target"] + tok.eos_token, add_special_tokens=False,
                  truncation=True, max_length=args.max_len)["input_ids"]
        pos_t = torch.tensor(pos).unsqueeze(0).to(model.device)
        logits = model(input_ids=pos_t).logits
        logp, _ = token_logps(logits, pos_t)
        mask = torch.arange(logp.shape[1], device=logp.device) >= (p_len - 1)
        lp_pos = masked_mean(logp, mask)
        loss = -lp_pos
        if args.kl_beta > 0:
            kl = kl_k3(logp, ref_logps(model, pos_t), mask)
            loss = loss + args.kl_beta * kl
            kl_sum += kl.item(); kl_n += 1
        if p_str in pair_map:
            _, y_neg = pair_map[p_str]
            neg = tok(p_str + y_neg + tok.eos_token, add_special_tokens=False,
                      truncation=True, max_length=args.max_len)["input_ids"]
            neg_t = torch.tensor(neg).unsqueeze(0).to(model.device)
            nlogits = model(input_ids=neg_t).logits
            nlogp, _ = token_logps(nlogits, neg_t)
            nmask = torch.arange(nlogp.shape[1], device=nlogp.device) >= (p_len - 1)
            lp_neg = masked_mean(nlogp, nmask)
            loss = loss + args.lam_pref * (-F.logsigmoid(
                args.beta_sim * (lp_pos - lp_neg - args.gamma)))
        (loss / args.grad_accum).backward()
        micro += 1
        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 10 == 0 or step <= 2:
                log(f"[{tag}] upd {step} loss {loss.item():.4f} kl {kl_sum/max(kl_n,1):.4f} "
                    f"({(time.time()-t0)/max(step,1):.2f}s/step)")
            if args.max_steps and step >= args.max_steps:
                break
    log(f"[{tag}] update done: {step} steps, mean KL {kl_sum/max(kl_n,1):.4f} ({time.time()-t0:.0f}s)")
    telf.write(json.dumps({"tag": f"{tag}_upd", "steps": step,
                           "mean_kl": kl_sum / max(kl_n, 1), "t": time.time()}) + "\n")
    telf.flush()
    return step


def mix_anchor(items, anchors, frac, seed):
    if frac <= 0 or not anchors:
        return items
    n = int(len(items) * frac / (1 - frac))
    return items + random.Random(seed).choices(anchors, k=n)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--tasks", default=str(ROOT / "data/rlvr_tasks_native.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "adapters/native_kl"))
    ap.add_argument("--stage", default="all", choices=["0", "1", "2", "all"])
    ap.add_argument("--resume")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=256, help="symbolic rollout cap")
    ap.add_argument("--max-new-nl", type=int, default=512, help="NL/routing rollout cap")
    ap.add_argument("--rollout-bs", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--r-win", type=float, default=0.85)
    ap.add_argument("--r-lose", type=float, default=0.30)
    ap.add_argument("--lam-pref", type=float, default=0.5)
    ap.add_argument("--beta-sim", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--no-kl-sft", action="store_true", help="disable KL on Stage-1 SFT")
    ap.add_argument("--anchor-frac", type=float, default=0.30)
    ap.add_argument("--anchor-sft", type=float, default=0.25)
    ap.add_argument("--lr-lora-rl", type=float, default=5e-6)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-target", default=None,
                    help="'all-linear' (peft auto, for Qwen3.5 hybrid) or comma-separated "
                         "module names; default = dense Qwen3 q/k/v/o/gate/up/down")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--val-subset", type=int, default=0,
                    help="per-round val subset (final gate always uses full 200)")
    ap.add_argument("--tier-cap", type=int, default=0,
                    help="cap round-2+ task pools (stratified subsample; budget control)")
    ap.add_argument("--s0-stop-loss", type=float, default=0.35)
    ap.add_argument("--s0-min-steps", type=int, default=30)
    ap.add_argument("--s0-extra", type=int, default=0,
                    help="stratified mode-2 gold traces from rlvr_train added to Stage 0 "
                         "(strengthening pass; enables KL on Stage 0 + min 150 steps)")
    ap.add_argument("--routing", default=str(ROOT / "data/routing_tasks.jsonl"))
    ap.add_argument("--routing-frac", type=float, default=0.30)
    ap.add_argument("--distill-routing", action="store_true",
                    help="self-distill CoT-preserving routing targets from TRUE base")
    ap.add_argument("--distill-n", type=int, default=1200)
    ap.add_argument("--skip-gates", action="store_true")
    ap.add_argument("--mode-gated", action="store_true",
                    help="EXPLICIT MODE-GATING: train the symbolic adapter ONLY under the "
                         "Mode-2 scratchpad trigger; skip bare-NL annealing (Stage 1) and all "
                         "general-NL routing/anchor optimization. General inputs route to the "
                         "frozen base via disable_adapter at inference -> 0pp bleed by "
                         "construction. Adds DfPO degeneration negatives.")
    args = ap.parse_args()
    if args.mode_gated:
        # Never optimize the policy on general inputs: the gate is architectural.
        args.anchor_sft = 0.0
        args.anchor_frac = 0.0
        args.routing_frac = 0.0
        args.distill_routing = False

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    telf = open(out / "telemetry.jsonl", "a", encoding="utf-8")
    tasks = load_tasks(args.tasks)
    cold = [t for t in tasks if t["split"] == "coldstart"]
    train = [t for t in tasks if t["split"] == "rlvr_train"]
    val_full = [t for t in tasks if t["split"] == "rlvr_val"]
    val = val_full[:args.val_subset] if args.val_subset else val_full

    tm = args.lora_target
    if tm and tm != "all-linear":
        tm = tm.split(",")
    model, tok = load_native_model(args.model, adapter_dir=args.resume,
                                   lora_r=args.lora_r, load_in_4bit=not args.no_4bit,
                                   target_modules=tm)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"native model loaded: all-linear LoRA r={args.lora_r}, trainable {n_train/1e6:.1f}M, "
        f"vocab {len(tok)} (ZERO new rows), resume={args.resume}, kl_beta={args.kl_beta}")

    anchors = []
    for r in load_tasks(ROOT / "data/authentic_mix.jsonl"):
        cat = r.get("category")
        if cat not in ("codeforces", "authentic_math", "authentic_science") or len(r["messages"]) < 3:
            continue
        tgt = r["messages"][-1]["content"]
        if cat == "authentic_math" and ("\\boxed" not in tgt or len(tgt) > 2200):
            continue
        anchors.append({"messages": r["messages"][:-1], "target": tgt})
    random.Random(999).shuffle(anchors)
    anchors = anchors[:800]
    log(f"anchors: {len(anchors)} general-NL items")

    routing = load_tasks(args.routing) if args.routing and os.path.exists(args.routing) else []
    if routing and args.distill_routing:
        routing = distill_routing_cot(model, tok, routing, args.max_new_nl,
                                      args.rollout_bs, args.distill_n,
                                      str(out / "routing_cot.jsonl"))
    log(f"routing tasks: {len(routing)} (CoT-preserving: {args.distill_routing})")

    base_bbh = None
    stages = ["0", "1", "2"] if args.stage == "all" else [args.stage]
    if args.mode_gated and "1" in stages:
        stages = [s for s in stages if s != "1"]  # no bare-NL annealing under mode-gating
    roll_framing = "mode2" if args.mode_gated else "bare"

    if "0" in stages:
        items = [{"messages": framing_messages(t, "mode2"), "target": t["gold_trace"]}
                 for t in cold]
        if args.s0_extra:
            rng = random.Random(999)
            by_fam = {}
            for t in train:
                by_fam.setdefault(t["family"], []).append(t)
            per = args.s0_extra // max(1, len(by_fam))
            for fam, ts in sorted(by_fam.items()):
                for t in rng.sample(ts, min(per, len(ts))):
                    items.append({"messages": framing_messages(t, "mode2"),
                                  "target": t["gold_trace"]})
        items = mix_anchor(items, anchors, args.anchor_sft, 7)
        log(f"STAGE 0: {len(items)} items (299 coldstart + {args.s0_extra} stratified "
            f"train gold + {args.anchor_sft:.0%} NL anchor)")
        if base_bbh is None and not args.max_steps:
            base_bbh, samples = measure_base_bbh(model, tok)
            log(f"TRUE base BBH probe (n=50): {base_bbh:.3f}")
            telf.write(json.dumps({"tag": "base_bbh", "acc": base_bbh,
                                   "samples": samples}) + "\n"); telf.flush()
        # Strengthening pass (s0_extra>0): KL ON to prevent memorization bleed;
        # lightweight pass: KL off so format can be acquired freely.
        kl_s0 = args.kl_beta if args.s0_extra else 0.0
        min_steps = max(args.s0_min_steps, 150) if args.s0_extra else args.s0_min_steps
        opt = make_opt(model, 5e-5)
        sft_stage(model, tok, items, opt, args.grad_accum, args.max_len,
                  args.max_steps, args.s0_stop_loss or None, "s0", telf,
                  min_steps=min_steps, kl_beta=kl_s0)
        save_ckpt(model, tok, str(out / "stage0"))
        if not args.max_steps:
            m, _ = evaluate(model, tok, val, "mode2", 1, args.max_new, args.rollout_bs, greedy=True)
            log(f"STAGE 0 gate (mode-2 val): {json.dumps(m)}")
            telf.write(json.dumps({"tag": "s0_gate", **m}) + "\n"); telf.flush()
            if m["process_valid_rate"] < 0.75:
                log("GATE note: mode-2 validity < 75% (lightweight cold-start; RLVR signal gate is Stage 1)")
                if not args.skip_gates:
                    raise SystemExit(1)

    if "1" in stages:
        rng = random.Random(999)
        items = []
        for t in cold:
            u = rng.random()
            fr = "mode2" if u < 0.3 else ("hint" if u < 0.6 else "bare")
            items.append({"messages": framing_messages(t, fr), "target": t["gold_trace"]})
        items = mix_anchor(items, anchors, args.anchor_sft, 8)
        if routing and args.routing_frac > 0:
            n_r = int(len(cold) * args.routing_frac)
            items += random.Random(7).sample(routing, min(n_r, len(routing)))
        kl_sft = 0.0 if args.no_kl_sft else args.kl_beta
        log(f"STAGE 1: {len(items)} items (annealed + {args.anchor_sft:.0%} anchor "
            f"+ {args.routing_frac:.0%} routing-CoT), KL {kl_sft}")
        opt = make_opt(model, 2e-5)
        sft_stage(model, tok, items, opt, args.grad_accum, args.max_len,
                  args.max_steps, None, "s1", telf, kl_beta=kl_sft)
        save_ckpt(model, tok, str(out / "stage1"))
        if not args.max_steps:
            m, det = evaluate(model, tok, val, "bare", 6, args.max_new, args.rollout_bs, temp=0.8)
            p6 = pass_at_k(det)
            log(f"STAGE 1 gate (bare pass@6): {p6:.3f} | {json.dumps(m)}")
            telf.write(json.dumps({"tag": "s1_gate", "pass_at_6": p6, **m}) + "\n"); telf.flush()
            if p6 < 0.35:
                log("GATE FAILED: bare pass@6 < 35% — RLVR would get zero signal; inspect")
                if not args.skip_gates:
                    raise SystemExit(1)

    if "2" in stages:
        if base_bbh is None and not args.max_steps:
            base_bbh, samples = measure_base_bbh(model, tok)
            log(f"TRUE base BBH probe (n=50): {base_bbh:.3f}")
            telf.write(json.dumps({"tag": "base_bbh", "acc": base_bbh,
                                   "samples": samples}) + "\n"); telf.flush()
        med_hard = [t for t in train if t["difficulty"] in ("medium", "hard")]
        medium = [t for t in train if t["difficulty"] == "medium"]
        tiers = {1: medium}
        for rd in range(2, args.rounds + 1):
            pool = med_hard
            if args.tier_cap and len(pool) > args.tier_cap:
                pool = random.Random(999 + rd).sample(pool, args.tier_cap)
            tiers[rd] = pool
        for rd in range(1, args.rounds + 1):
            subset = tiers.get(rd, med_hard)
            restem_round(model, tok, subset, anchors, args, rd, telf, routing_tasks=routing,
                         framing=roll_framing)
            save_ckpt(model, tok, str(out / f"round{rd}"))
            if args.max_steps:
                log("benchmark mode: skipping round eval/probes")
                break
            m, _ = evaluate(model, tok, val, roll_framing, 1, args.max_new, args.rollout_bs, greedy=True)
            bbh, _ = bbh_probe(model, tok)
            log(f"ROUND {rd} val: {json.dumps(m)} | BBH {bbh:.3f} (base {base_bbh:.3f})")
            telf.write(json.dumps({"tag": f"r{rd}_val", "bbh": bbh, "base_bbh": base_bbh, **m}) + "\n")
            telf.flush()
            if m["ans_correct_rate"] > 0.5 and m["process_valid_rate"] < 0.2:
                log("ALARM: answers rising without valid process — NL shortcut; halt")
                return
            if m["mean_format"] >= 0.7 and m["process_valid_rate"] < 0.2:
                log("ALARM: decorative symbols (format high, process low); halt")
                return
            if bbh < 0.25:
                log("ALARM: BBH catastrophic collapse (<0.25) — degenerate symbolic; halt")
                return
        if not args.max_steps:
            m, det = evaluate(model, tok, val_full, roll_framing, 1, args.max_new, args.rollout_bs, greedy=True)
            gates = {
                "adoption>=85%": m["adoption_rate"] >= 0.85,
                "process>=65%": m["process_valid_rate"] >= 0.65,
                "bypass<=5%": m["bypass_rate"] <= 0.05,
            }
            log(f"FINAL gates (pivot matrix): {json.dumps(gates)} | metrics {json.dumps(m)}")
            telf.write(json.dumps({"tag": "final_gates", "gates": gates, **m}) + "\n"); telf.flush()
            save_ckpt(model, tok, str(out / "final"))
    telf.close()
    log("done")


if __name__ == "__main__":
    main()
