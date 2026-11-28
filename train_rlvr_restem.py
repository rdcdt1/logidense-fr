"""ReST-EM+ RLVR trainer: 3-stage curriculum making Qwen3-4B reason in symbols.

Implements design_rlvr_symbolic.md + run_rlvr_plan.md:
  Stage 0  Mode-2 cold-start SFT (299 coldstart + 300 logic traces), stop loss ~0.3
  Stage 1  Prompt-annealing bridge SFT (30% mode2 / 30% hint / 40% bare)
  Stage 2  On-policy ReST-EM+ rounds (RFT winners + SimPO-lite hard-negative pairs
           + 10% general-NL anchor), telemetry + reward-hacking alarms + gates.

Examples:
  python train_rlvr_restem.py --stage 0 --max-steps 20          # benchmark s/step
  python train_rlvr_restem.py --stage all                       # full curriculum
  python train_rlvr_restem.py --stage 2 --resume adapters/rlvr_qwen3/stage1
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
    from build_rlvr_tasks import SYS_MODE1, SYS_MODE2
except ImportError:  # remote (Modal) ships without the generator module
    SYS_MODE1 = "You are a careful, precise reasoning assistant."
    SYS_MODE2 = ("You are a precise symbolic reasoning assistant. Solve every problem "
                 "using compact meta-token symbolic steps ending with <|s_therefore|> "
                 "<|s_ans|> <answer> <|s_qed|>, followed by a concise one-sentence answer.")
from metatoken_hooks import load_metatoken_model, save_metatoken_ckpt, clamp_new_rows
from reward_symbolic import score_completion, score_routing

ROOT = Path(__file__).resolve().parent
CHAT_STRIP = ("<|im_end|>", "<|endoftext|>")


def log(msg):
    print(msg, flush=True)


def load_tasks(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def framing_messages(task, framing):
    if framing == "mode2":
        return task["messages_mode2"]
    if framing == "hint":
        return [{"role": "system", "content": SYS_MODE2},
                {"role": "user", "content": task["prompt"]}]
    return [{"role": "system", "content": SYS_MODE1},
            {"role": "user", "content": task["prompt"]}]


def prompt_string(tok, messages):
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


def make_opt(model, lr_emb, lr_lora):
    lora_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and n != "new_rows"]
    return torch.optim.AdamW([
        {"params": [model.new_rows], "lr": lr_emb},
        {"params": lora_params, "lr": lr_lora},
    ])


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


def sft_stage(model, tok, items, opt, accum, max_len, max_steps, stop_loss, tag, telf, min_steps=40):
    train_mode(model, True)
    rng = random.Random(999)
    order = items[:]
    rng.shuffle(order)
    step, micro, smoothed, t0 = 0, 0, None, time.time()
    opt.zero_grad()
    for it in order:
        enc = encode_sft(tok, it["messages"], it["target"], max_len)
        if enc is None:
            continue
        ids = enc["input_ids"].unsqueeze(0).to(model.device)
        labs = enc["labels"].unsqueeze(0).to(model.device)
        loss = model(input_ids=ids, labels=labs).loss
        (loss / accum).backward()
        micro += 1
        lv = loss.item()
        smoothed = lv if smoothed is None else 0.9 * smoothed + 0.1 * lv
        if micro % accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            clamp_new_rows(model)
            opt.zero_grad()
            step += 1
            if step % 5 == 0 or step <= 3:
                log(f"[{tag}] step {step} loss {lv:.4f} smooth {smoothed:.4f} "
                    f"({(time.time()-t0)/max(step,1):.2f}s/step)")
                telf.write(json.dumps({"tag": tag, "step": step, "loss": lv,
                                       "smooth": smoothed, "t": time.time()}) + "\n")
                telf.flush()
            if max_steps and step >= max_steps:
                log(f"[{tag}] --max-steps {max_steps} reached")
                return step, smoothed
            if stop_loss and smoothed <= stop_loss and step >= min_steps:
                log(f"[{tag}] stop-loss {stop_loss} reached (smooth {smoothed:.4f})")
                return step, smoothed
    log(f"[{tag}] epoch done: {step} steps, smooth {smoothed:.4f}")
    return step, smoothed


@torch.no_grad()
def rollout(model, tok, prompts, k, max_new, bs, temp=0.8, greedy=False):
    """Return list (per prompt) of lists of k decoded completions."""
    train_mode(model, False)
    tok.padding_side = "left"
    out = []
    flat = [p for p in prompts for _ in range(k)]
    for i in range(0, len(flat), bs):
        chunk = flat[i:i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gkw = dict(max_new_tokens=max_new, do_sample=not greedy,
                   pad_token_id=tok.eos_token_id)
        if not greedy:
            gkw.update(temperature=temp, top_p=0.95)
        gen = model.generate(**enc, **gkw)
        plen = enc["input_ids"].shape[1]
        for row in gen:
            text = tok.decode(row[plen:], skip_special_tokens=False)
            for ctl in CHAT_STRIP:
                text = text.replace(ctl, "")
            out.append(text.strip())
    return [out[i * k:(i + 1) * k] for i in range(len(prompts))]


def grade(tasks, comps):
    out = []
    for t, cs in zip(tasks, comps):
        fn = score_routing if t.get("family") == "routing" else score_completion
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


def restem_round(model, tok, tasks, anchors, args, round_idx, telf, routing_tasks=None):
    tag = f"rlvr-r{round_idx}"
    if args.max_steps:
        tasks = tasks[:40]  # benchmark mode: small rollout subset
    if routing_tasks and args.routing_frac > 0:
        n_r = int(len(tasks) * args.routing_frac)
        tasks = tasks + random.Random(999 + round_idx).sample(
            routing_tasks, min(n_r, len(routing_tasks)))
    prompts = [prompt_string(tok, framing_messages(t, "bare")) for t in tasks]
    log(f"[{tag}] rollout {len(tasks)} tasks x K={args.K} ...")
    t0 = time.time()
    comps = rollout(model, tok, prompts, args.K, args.max_new, args.rollout_bs, temp=0.8)
    details = grade(tasks, comps)
    winners, pairs = [], []
    for t, p_str, ds, cs in zip(tasks, prompts, details, comps):
        order = sorted(range(len(ds)), key=lambda i: ds[i]["reward"], reverse=True)
        best = order[0]
        if ds[best]["reward"] >= args.r_win:
            winners.append({"messages": framing_messages(t, "bare"), "target": cs[best]})
            negs = [i for i in order if ds[i]["reward"] <= args.r_lose
                    and (ds[i]["bypass_penalty"] > 0 or ds[i]["hallucination_penalty"] > 0
                         or ds[i]["spam_penalty"] > 0)]
            if not negs:
                negs = [i for i in order if ds[i]["reward"] <= args.r_lose]
            if negs:
                pairs.append((p_str, cs[best], cs[negs[0]]))
    log(f"[{tag}] rollout+grade {time.time()-t0:.0f}s: winners {len(winners)}/{len(tasks)}, pairs {len(pairs)}")
    telf.write(json.dumps({"tag": tag, "winners": len(winners), "pairs": len(pairs),
                           "tasks": len(tasks), "t": time.time()}) + "\n")
    telf.flush()
    if not winners:
        log(f"[{tag}] NO winners — reward signal zero; stopping round")
        return 0

    train_mode(model, True)
    opt = make_opt(model, args.lr_emb_rl, args.lr_lora_rl)
    pair_map = {p: (w, l) for p, w, l in pairs}
    rng = random.Random(999 + round_idx)
    buf = winners[:]
    n_anchor = max(1, int(len(buf) * args.anchor_frac))
    buf += rng.sample(anchors, min(n_anchor, len(anchors)))
    rng.shuffle(buf)
    step, micro, t0 = 0, 0, time.time()
    opt.zero_grad()
    for it in buf:
        p_str = prompt_string(tok, it["messages"])
        p_len = len(tok(p_str, add_special_tokens=False)["input_ids"])
        pos = tok(p_str + it["target"] + tok.eos_token, add_special_tokens=False,
                  truncation=True, max_length=args.max_len)["input_ids"]
        pos_t = torch.tensor(pos).unsqueeze(0).to(model.device)
        lp_pos = avg_completion_logprob(model, pos_t, p_len)
        loss = -lp_pos
        if p_str in pair_map:
            _, y_neg = pair_map[p_str]
            neg = tok(p_str + y_neg + tok.eos_token, add_special_tokens=False,
                      truncation=True, max_length=args.max_len)["input_ids"]
            neg_t = torch.tensor(neg).unsqueeze(0).to(model.device)
            lp_neg = avg_completion_logprob(model, neg_t, p_len)
            loss = loss + args.lam_pref * (-F.logsigmoid(
                args.beta_sim * (lp_pos - lp_neg - args.gamma)))
        (loss / args.grad_accum).backward()
        micro += 1
        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
            opt.step()
            clamp_new_rows(model)
            opt.zero_grad()
            step += 1
            if step % 10 == 0 or step <= 2:
                log(f"[{tag}] upd {step} loss {loss.item():.4f} "
                    f"({(time.time()-t0)/max(step,1):.2f}s/step)")
            if args.max_steps and step >= args.max_steps:
                break
    log(f"[{tag}] update done: {step} steps ({time.time()-t0:.0f}s)")
    return step


def avg_completion_logprob(model, input_ids, prompt_len):
    logits = model(input_ids=input_ids).logits[:, :-1, :]
    targets = input_ids[:, 1:]
    logp = F.log_softmax(logits.float(), dim=-1).gather(
        -1, targets.unsqueeze(-1)).squeeze(-1)
    mask = torch.arange(targets.shape[1], device=targets.device) >= (prompt_len - 1)
    return (logp * mask).sum() / mask.sum().clamp(min=1)


def mix_anchor(items, anchors, frac, seed):
    if frac <= 0 or not anchors:
        return items
    n = int(len(items) * frac / (1 - frac))
    return items + random.Random(seed).choices(anchors, k=n)


def measure_base_bbh(model, tok):
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            return bbh_probe(model, tok)
    return bbh_probe(model, tok)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--tasks", default=str(ROOT / "data/rlvr_tasks.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "adapters/rlvr_qwen3"))
    ap.add_argument("--stage", default="all", choices=["0", "1", "2", "all"])
    ap.add_argument("--resume", help="checkpoint dir to resume from (adapter + new_rows)")
    ap.add_argument("--max-steps", type=int, default=0, help="cap update steps per stage (benchmark)")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--rollout-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--r-win", type=float, default=0.85)
    ap.add_argument("--r-lose", type=float, default=0.30)
    ap.add_argument("--lam-pref", type=float, default=0.5)
    ap.add_argument("--beta-sim", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--anchor-frac", type=float, default=0.30)
    ap.add_argument("--lr-emb-rl", type=float, default=2e-5)
    ap.add_argument("--lr-lora-rl", type=float, default=5e-6)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--val-subset", type=int, default=0, help="evaluate on first N val tasks (0=all 200)")
    ap.add_argument("--s0-extra", type=int, default=1500,
                    help="stratified mode-2 gold traces from rlvr_train added to Stage 0 (0=design minimal)")
    ap.add_argument("--s0-stop-loss", type=float, default=0.30,
                    help="Stage-0 early-stop smoothed loss (0=disabled; 0.30 avoids over-sharpening)")
    ap.add_argument("--s0-min-steps", type=int, default=150,
                    help="minimum Stage-0 steps before stop-loss may fire (family coverage)")
    ap.add_argument("--anchor-sft", type=float, default=0.25,
                    help="fraction of general-NL anchor mixed into Stage 0/1 SFT (counters symbolic over-generalization)")
    ap.add_argument("--routing", default=str(ROOT / "data/routing_tasks.jsonl"),
                    help="negative-routing NL tasks (teach when NOT to symbolize)")
    ap.add_argument("--routing-frac", type=float, default=0.30,
                    help="fraction of negative-routing tasks mixed into Stage 1/2")
    ap.add_argument("--skip-gates", action="store_true", help="log gate failures but do not halt")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    telf = open(out / "telemetry.jsonl", "a", encoding="utf-8")
    tasks = load_tasks(args.tasks)
    cold = [t for t in tasks if t["split"] == "coldstart"]
    train = [t for t in tasks if t["split"] == "rlvr_train"]
    val = [t for t in tasks if t["split"] == "rlvr_val"]
    if args.val_subset:
        val = val[:args.val_subset]

    model, tok, meta = load_metatoken_model(
        args.model, adapter_dir=args.resume, load_in_4bit=not args.no_4bit)
    log(f"model loaded: vocab {meta['old_vocab']}->{meta['new_vocab']} "
        f"({meta['new_vocab']-meta['old_vocab']} new rows), resume={args.resume}")

    anchors = []
    for r in load_tasks(ROOT / "data/authentic_mix.jsonl"):
        cat = r.get("category")
        if cat not in ("codeforces", "authentic_math", "authentic_science") or len(r["messages"]) < 3:
            continue
        tgt = r["messages"][-1]["content"]
        if cat == "authentic_math" and ("\\boxed" not in tgt or len(tgt) > 2200):
            continue  # complete untruncated solutions only (avoid answer-first artifact)
        anchors.append({"messages": r["messages"][:-1], "target": tgt})
    random.Random(999).shuffle(anchors)
    anchors = anchors[:800]
    log(f"anchors: {len(anchors)} general-NL items")
    routing = load_tasks(args.routing) if args.routing and os.path.exists(args.routing) else []
    log(f"routing tasks: {len(routing)} (negative-routing NL)")

    base_bbh = None
    stages = ["0", "1", "2"] if args.stage == "all" else [args.stage]

    if "0" in stages:
        extra = [r for r in load_tasks(ROOT / "data/metatoken_10k.jsonl")
                 if r["category"] in ("fam_logic_mc", "fam_logic_neg", "fam_logic_binary")]
        extra = random.Random(999).sample(extra, 300)
        items = [{"messages": framing_messages(t, "mode2"), "target": t["gold_trace"]}
                 for t in cold]
        items += [{"messages": r["messages"][:-1], "target": r["messages"][-1]["content"]}
                  for r in extra]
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
        log(f"STAGE 0: {len(items)} items (299 coldstart + 300 logic "
            f"+ {args.s0_extra} train gold + {args.anchor_sft:.0%} NL anchor)")
        if base_bbh is None and not args.max_steps:
            base_bbh, samples = measure_base_bbh(model, tok)
            log(f"TRUE base BBH probe (n=30): {base_bbh:.3f}")
            telf.write(json.dumps({"tag": "base_bbh", "acc": base_bbh,
                                   "samples": samples}) + "\n"); telf.flush()
        opt = make_opt(model, 3e-4, 5e-5)
        sft_stage(model, tok, items, opt, args.grad_accum, args.max_len,
                  args.max_steps, args.s0_stop_loss or None, "s0", telf,
                  min_steps=args.s0_min_steps)
        save_metatoken_ckpt(model, tok, meta, str(out / "stage0"))
        if not args.max_steps:
            m, _ = evaluate(model, tok, val, "mode2", 1, args.max_new, args.rollout_bs, greedy=True)
            log(f"STAGE 0 gate (mode-2 val): {json.dumps(m)}")
            telf.write(json.dumps({"tag": "s0_gate", **m}) + "\n"); telf.flush()
            if m["process_valid_rate"] < 0.75:
                log("GATE FAILED: mode-2 validity < 75% — inspect before continuing")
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
        log(f"STAGE 1: {len(items)} items (annealed + {args.anchor_sft:.0%} anchor + {args.routing_frac:.0%} routing)")
        opt = make_opt(model, 1e-4, 2e-5)
        sft_stage(model, tok, items, opt, args.grad_accum, args.max_len,
                  args.max_steps, None, "s1", telf)
        save_metatoken_ckpt(model, tok, meta, str(out / "stage1"))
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
            log(f"TRUE base BBH probe (n=30): {base_bbh:.3f}")
            telf.write(json.dumps({"tag": "base_bbh", "acc": base_bbh,
                                   "samples": samples}) + "\n"); telf.flush()
        tiers = {
            1: [t for t in train if t["difficulty"] == "medium"],
            2: [t for t in train if t["difficulty"] in ("medium", "hard")],
        }
        for rd in range(1, args.rounds + 1):
            subset = tiers.get(rd, train)
            restem_round(model, tok, subset, anchors, args, rd, telf, routing_tasks=routing)
            save_metatoken_ckpt(model, tok, meta, str(out / f"round{rd}"))
            if args.max_steps:
                log("benchmark mode: skipping round eval/probes")
                break
            m, _ = evaluate(model, tok, val, "bare", 1, args.max_new, args.rollout_bs, greedy=True)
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
            m, det = evaluate(model, tok, val, "bare", 1, args.max_new, args.rollout_bs, greedy=True)
            gates = {
                "adoption>=85%": m["adoption_rate"] >= 0.85,
                "process>=80%": m["process_valid_rate"] >= 0.80,
                "bypass<=5%": m["bypass_rate"] <= 0.05,
            }
            log(f"FINAL gates: {json.dumps(gates)} | metrics {json.dumps(m)}")
            telf.write(json.dumps({"tag": "final_gates", "gates": gates, **m}) + "\n"); telf.flush()
            save_metatoken_ckpt(model, tok, meta, str(out / "final"))
    telf.close()
    log("done")


if __name__ == "__main__":
    main()
