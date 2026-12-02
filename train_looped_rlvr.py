"""Lever 3B: Zero-SFT On-Policy RLVR Trainer for `LoopedQwen3` (`train_looped_rlvr.py`).

Fixes the Stage-1 off-policy SFT style-forgetting bottleneck (`32.2% T1 -> 22.8% T2` on Lockbox):
  1. **Starts DIRECTLY from Zero-Init `LoopedQwen3` on top of frozen `Super-V4`** (`--loop-init None`):
     - At step 0, `T=2` is **bit-identical** to `Super-V4` (`32.2%` Lockbox / `57.1%` physics / `36%` math),
       while `WorkspaceEntry`'s full-rank `s_hat - anchor` has non-zero gradient immediately!
     - `T=1` remains **bit-exact `Super-V4` forever** (zero catastrophic forgetting possible).
  2. **100% On-Policy `T=2` RLVR on Zero-Contamination Procedural Curriculum:**
     - `60%` V6 Procedural `stdin/stdout` Competitive Algo (`data/v6_stdin_algo_tasks.jsonl`, 16 archetypes,
       `0/326` SHA-256 overlap with `dev_2026 + lockbox_99999`, timed stress rejection)
     - `20%` `math_nt_recurrence` (Olympiad NT / recurrences / Diophantine)
     - `20%` `frontier_v2` (Plain-CoT adversarial symbolic tasks)
  3. **Detached Frozen `T=1` Stem + 64-Token Checkpointed Chunked LogP & Exact Residual-Tail Top-K KL:**
     - Keeps peak update VRAM at `~3.6–4.2 GB` (zero Windows WDDM spill on 8 GB RTX 4070!).
     - Updates ONLY the `13.3M` (`53.4 MB`) loop overlay params via GRPO advantage-weighted PG
       + SimPO pairwise margin preference + tight `beta_kl * KL(p_{T=1} || p_{T=2})` against frozen `T=1`.

Usage:
  # 0-GPU CPU end-to-end verification:
  python -u train_looped_rlvr.py --tiny-smoke

  # RTX 4070 Zero-SFT Stage-2 Looped-Qwen3 RLVR (3 rounds x 60 tasks, ~3h):
  python -u train_looped_rlvr.py --base-adapter adapters/native_mg_halt_v4_super/final \
      --out adapters/looped_qwen3_v2_rlvr --rounds 3 --tasks-per-round 60 --K 4 --bs 4
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import random
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from looped_qwen3 import LoopConfig, LoopedQwen3
from train_lever2_plain_rlvr import (
    FRONTIER_SUBFAMS,
    V6_STDIN_ALGO_SUBFAMILIES,
    clean_plain_prompt,
    grade_plain_rollout,
)
from train_looped_qwen3 import topk_kl_loss
from train_native_rlvr import load_native_model, prompt_string
from win_nommap_loader import windows_nommap_safetensors


def chunked_token_logp_and_kl(
    stu_hidden: torch.Tensor,
    ref_hidden: torch.Tensor,
    targets: torch.LongTensor,
    lm_head: torch.nn.Module,
    top_k: int = 64,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact mean token log-prob `mean_logp(targets)` and `KL(p_{T=1} || p_T)` in 64-tok chunks."""
    seq_m = int(stu_hidden.shape[1])
    sum_logp = torch.zeros((), device=stu_hidden.device, dtype=torch.float32)
    sum_kl = torch.zeros((), device=stu_hidden.device, dtype=torch.float32)

    for c0 in range(0, seq_m, chunk_size):
        c1 = min(seq_m, c0 + chunk_size)
        hc = stu_hidden[:, c0:c1, :]
        rc = ref_hidden[:, c0:c1, :]
        tc = targets[:, c0:c1]
        n_c = float(c1 - c0)

        def _chunk_fn(h_sub: torch.Tensor, _rc=rc, _tc=tc) -> tuple[torch.Tensor, torch.Tensor]:
            lg_s = lm_head(h_sub).float()
            lse_s = torch.logsumexp(lg_s, dim=-1, keepdim=True)
            lp_tok = torch.gather(lg_s, dim=-1, index=_tc.unsqueeze(-1)).squeeze(-1) - lse_s.squeeze(-1)
            with torch.no_grad():
                lg_r = lm_head(_rc)
            kl_c = topk_kl_loss(lg_s, lg_r, top_k=top_k)
            return lp_tok.sum(), kl_c * n_c

        if hc.requires_grad:
            lp_c, kl_c_sum = _ckpt(_chunk_fn, hc, use_reentrant=False)
        else:
            lp_c, kl_c_sum = _chunk_fn(hc)

        sum_logp = sum_logp + lp_c
        sum_kl = sum_kl + kl_c_sum

    denom = float(max(1, seq_m))
    return sum_logp / denom, sum_kl / denom


def load_rlvr_pools(
    v6_path: str,
    v5_path: str,
    v7_path: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load strictly `rlvr_train` splits from V6 stdin-algo + V7 math/physics + math_nt_recurrence + frontier_v2."""
    pools: dict[str, list[dict[str, Any]]] = {"v6_stdin": [], "v7_math_phys": [], "math_nt": [], "frontier_v2": []}
    if v6_path and os.path.exists(v6_path):
        for ln in open(v6_path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("split") == "rlvr_train" and str(r.get("subfamily", "")) in V6_STDIN_ALGO_SUBFAMILIES:
                pools["v6_stdin"].append(r)

    if v7_path and os.path.exists(v7_path):
        for ln in open(v7_path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("split") == "rlvr_train" and str(r.get("subfamily", "")).startswith("v7_"):
                pools["v7_math_phys"].append(r)

    if v5_path and os.path.exists(v5_path):
        for ln in open(v5_path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("split") != "rlvr_train":
                continue
            sf = str(r.get("subfamily", ""))
            if sf == "math_nt_recurrence":
                pools["math_nt"].append(r)
            elif sf in FRONTIER_SUBFAMS:
                pools["frontier_v2"].append(r)

    return pools


def sample_round_tasks(
    pools: dict[str, list[dict[str, Any]]],
    n_tasks: int,
    rng: random.Random,
    w_stdin: float = 0.60,
    w_math: float = 0.20,
    w_v7: float = 0.0,
) -> list[dict[str, Any]]:
    n_v7 = min(len(pools["v7_math_phys"]), int(round(n_tasks * w_v7))) if w_v7 > 0 else 0
    n_st = min(len(pools["v6_stdin"]), int(round(n_tasks * w_stdin)))
    n_ma = min(len(pools["math_nt"]), int(round(n_tasks * w_math)))
    n_fv = min(len(pools["frontier_v2"]), max(0, n_tasks - n_v7 - n_st - n_ma))
    chosen = (
        (rng.sample(pools["v7_math_phys"], n_v7) if n_v7 > 0 else [])
        + (rng.sample(pools["v6_stdin"], n_st) if n_st > 0 else [])
        + (rng.sample(pools["math_nt"], n_ma) if n_ma > 0 else [])
        + (rng.sample(pools["frontier_v2"], n_fv) if n_fv > 0 else [])
    )
    rng.shuffle(chosen)
    return chosen


@torch.no_grad()
def generate_looped_batch(
    model: LoopedQwen3,
    tok: Any,
    p_strs: list[str],
    num_passes: int,
    temp: float,
    max_new: int,
    bs: int,
) -> list[str]:
    model.eval()
    dev = next(model.workspace_entry.parameters()).device
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    order = sorted(range(len(p_strs)), key=lambda i: len(p_strs[i]))
    outs: list[str] = [""] * len(p_strs)
    for b0 in range(0, len(order), max(1, bs)):
        idxs = order[b0 : b0 + max(1, bs)]
        enc = tok(
            [p_strs[i] for i in idxs],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
            add_special_tokens=False,
        ).to(dev)
        in_len = int(enc["input_ids"].shape[1])
        out_ids = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new,
            num_passes=num_passes,
            loop_cd_omega=0.0,
            temperature=temp,
            top_p=0.95,
            eos_token_id=tok.eos_token_id,
            pad_token_id=pad_id,
        )
        for ri, orig_i in enumerate(idxs):
            outs[orig_i] = tok.decode(out_ids[ri, in_len:], skip_special_tokens=True).strip()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return outs


def main() -> None:
    ap = argparse.ArgumentParser(description="Lever 3B: Zero-SFT On-Policy RLVR for LoopedQwen3")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--base-adapter", default=os.path.join(ROOT, "adapters", "native_mg_halt_v4_super", "final"))
    ap.add_argument("--loop-init", default=None, help="Optional loop adapter init (omit for pure Zero-SFT zero-init!)")
    ap.add_argument("--v6-stdin-data", default=os.path.join(ROOT, "data", "v6_stdin_algo_tasks.jsonl"))
    ap.add_argument("--v7-math-data", default=None, help="Optional V7 procedural math+physics RLVR jsonl (e.g. data/v7_math_physics_tasks.jsonl)")
    ap.add_argument("--v5-data", default=os.path.join(ROOT, "data", "rlvr_v5_mega_tasks.jsonl"))
    ap.add_argument("--w-stdin", type=float, default=0.60, help="Fraction of round tasks from V6 stdin-algo")
    ap.add_argument("--w-v7", type=float, default=0.0, help="Fraction of round tasks from V7 math+physics")
    ap.add_argument("--w-math", type=float, default=0.20, help="Fraction of round tasks from V5 math_nt_recurrence")
    ap.add_argument("--out", default=os.path.join(ROOT, "adapters", "looped_qwen3_v2_rlvr"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tasks-per-round", type=int, default=60)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--max-train-seq", type=int, default=1152)
    ap.add_argument("--train-passes", type=int, default=2, help="Recurrent passes T during RLVR rollouts & updates")
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--lr-gates", type=float, default=2e-4)
    ap.add_argument("--lr-lora", type=float, default=6e-5)
    ap.add_argument("--beta-kl", type=float, default=0.08, help="Forward KL anchor weight vs bit-exact frozen T=1")
    ap.add_argument("--simpo-w", type=float, default=0.35)
    ap.add_argument("--simpo-beta", type=float, default=2.0)
    ap.add_argument("--simpo-margin", type=float, default=0.50)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base_m = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(tok),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=512,
        ))
        lcfg = LoopConfig(
            core_start=2, core_end=4, num_passes=2, max_passes=4, t_max=3,
            entry_rank=8, mixer_rank=8, lora_rank=4, coda_lora_rank=4, coda_lora_layers=2,
            grad_checkpoint=True,
        )
        args.rounds = 1
        args.tasks_per_round = 3
        args.K = 2
        args.bs = 2
        args.max_new = 24
        args.max_train_seq = 128
        args.grad_accum = 1
    else:
        with windows_nommap_safetensors():
            base_m, tok = load_native_model(
                args.base_model, adapter_dir=args.base_adapter, lora_r=16, load_in_4bit=True
            )
        lcfg = LoopConfig(
            core_start=12, core_end=22, num_passes=args.train_passes, max_passes=5, t_max=3,
            entry_rank=64, mixer_rank=64, lora_rank=16, coda_lora_rank=16, coda_lora_layers=6,
            grad_checkpoint=True,
        )

    model = LoopedQwen3(base_m, lcfg)
    if args.loop_init and os.path.exists(os.path.join(args.loop_init, "loop_adapter.safetensors")):
        model.load_loop_adapter(args.loop_init)
        print(f"[looped-rlvr] Initialized loop weights from {args.loop_init}", flush=True)
    else:
        print("[looped-rlvr] Pure Zero-SFT Zero-Init (step-0 T=2 is bit-identical to frozen Super-V4!)", flush=True)

    dev = next(model.workspace_entry.parameters()).device
    pcounts = model.count_loop_params()
    print(f"[looped-rlvr] Trainable loop params: {pcounts} (~{pcounts['total']*4/1e6:.1f} MB fp32)", flush=True)

    pools = load_rlvr_pools(args.v6_stdin_data, args.v5_data, v7_path=args.v7_math_data)
    print(
        f"[looped-rlvr] Curriculum pools: v6_stdin={len(pools['v6_stdin'])}, "
        f"v7_math_phys={len(pools['v7_math_phys'])}, "
        f"math_nt={len(pools['math_nt'])}, frontier_v2={len(pools['frontier_v2'])} "
        f"(weights: stdin={args.w_stdin:.2f}, v7={args.w_v7:.2f}, math_nt={args.w_math:.2f})",
        flush=True,
    )

    param_groups = model.build_optimizer_param_groups(lr_gates=args.lr_gates, lr_lora=args.lr_lora, weight_decay=0.01)
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    trainable_params = [p for _, p in model.loop_named_parameters()]

    rng = random.Random(args.seed)
    log_path = os.path.join(args.out, "train_looped_rlvr.log.jsonl")
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else 0

    for rd in range(1, args.rounds + 1):
        t_rd = time.time()
        tasks = sample_round_tasks(
            pools, args.tasks_per_round, rng,
            w_stdin=args.w_stdin, w_math=args.w_math, w_v7=args.w_v7,
        )
        print(f"\n==================== [Looped-RLVR Round {rd}/{args.rounds}] n={len(tasks)}, T={args.train_passes}, K={args.K} ====================", flush=True)

        p_strs: list[str] = []
        for t in tasks:
            _, msgs = clean_plain_prompt(t)
            p_strs.append(prompt_string(tok, msgs))

        # 1. On-policy K rollouts at T=train_passes (Wave 0 greedy, Waves 1..K-1 diverse temp)
        all_outs: list[list[str]] = [[] for _ in tasks]
        for k in range(args.K):
            torch.manual_seed(args.seed + 1000 * rd + 97 * k)
            tk = 0.0 if k == 0 else args.temp
            outs_k = generate_looped_batch(
                model, tok, p_strs, num_passes=args.train_passes, temp=tk, max_new=args.max_new, bs=args.bs
            )
            for i, txt in enumerate(outs_k):
                all_outs[i].append(txt)
            print(f"  [r{rd}] Rollout wave {k+1}/{args.K} (temp={tk:.2f}) done ({(time.time()-t_rd)/60:.1f}m)", flush=True)

        # 2. Deterministic grading & mixed-task filtering (GRPO + SimPO units)
        n_orc = 0
        n_pass_tot = 0
        n_roll_tot = len(tasks) * args.K
        by_sf: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])  # [n, orc, pass]
        train_units: list[dict[str, Any]] = []

        for i, (t, outs_i) in enumerate(zip(tasks, all_outs)):
            sf = str(t.get("subfamily", "other"))
            grades = [grade_plain_rollout(t, raw) for raw in outs_i]
            oks = [bool(g["ans_ok"]) for g in grades]
            rews = [float(g["reward"]) for g in grades]
            n_ok_i = sum(int(x) for x in oks)
            n_orc += int(n_ok_i > 0)
            n_pass_tot += n_ok_i
            by_sf[sf][0] += 1
            by_sf[sf][1] += int(n_ok_i > 0)
            by_sf[sf][2] += n_ok_i

            # Tiny-smoke synthetic unit fallback so backward/optimizer path is ALWAYS tested on CPU!
            if args.tiny_smoke and (n_ok_i == 0 or n_ok_i == len(oks)):
                rews = [1.0, -0.2][: len(outs_i)]
                oks = [True, False][: len(outs_i)]

            if any(oks) and not all(oks):
                mean_r = sum(rews) / len(rews)
                std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rews) / len(rews)) + 1e-4
                advs = [max(-2.0, min(2.0, (r - mean_r) / std_r)) for r in rews]
                best_pos = max((j for j in range(len(oks)) if oks[j]), key=lambda j: rews[j])
                worst_neg = min((j for j in range(len(oks)) if not oks[j]), key=lambda j: rews[j])
                train_units.append({
                    "prompt_str": p_strs[i],
                    "win_text": outs_i[best_pos],
                    "lose_text": outs_i[worst_neg],
                    "win_adv": max(0.25, advs[best_pos]),
                    "lose_adv": min(-0.25, advs[worst_neg]),
                    "subfamily": sf,
                })

        print(
            f"  [r{rd}] Graded {len(tasks)} tasks: Oracle@{args.K}={n_orc}/{len(tasks)} ({100*n_orc/max(1,len(tasks)):.1f}%), "
            f"pass_rate={n_pass_tot}/{n_roll_tot} ({100*n_pass_tot/max(1,n_roll_tot):.1f}%), mixed_units={len(train_units)}",
            flush=True,
        )
        for sf, (cn, co, cp) in sorted(by_sf.items()):
            print(f"    {sf:28s}: oracle@{args.K}={co:2d}/{cn:2d} ({100*co/max(1,cn):5.1f}%), pass={cp:2d}/{cn*args.K:2d} ({100*cp/max(1,cn*args.K):5.1f}%)", flush=True)

        # 3. Detached-stem 64-tok chunked RLVR + SimPO + T=1 KL Update strictly on Loop Overlay!
        t_upd = time.time()
        model.train()
        rng.shuffle(train_units)
        opt.zero_grad(set_to_none=True)
        n_opt_steps = 0
        loss_sum = kl_sum = simpo_sum = 0.0
        accum_cnt = 0

        def _encode_pair(p_s: str, c_s: str) -> tuple[torch.LongTensor, int] | None:
            p_ids = tok.encode(p_s, add_special_tokens=False)
            c_ids = tok.encode(c_s.strip(), add_special_tokens=False)
            if not c_ids:
                return None
            if c_ids[-1] != eos_id:
                c_ids = c_ids + [eos_id]
            if len(p_ids) >= args.max_train_seq - 8:
                return None
            full = (p_ids + c_ids)[: args.max_train_seq]
            if len(full) <= len(p_ids) + 2:
                return None
            return torch.tensor([full], dtype=torch.long), len(p_ids)

        for ui, u in enumerate(train_units):
            enc_w = _encode_pair(u["prompt_str"], u["win_text"])
            enc_l = _encode_pair(u["prompt_str"], u["lose_text"])
            if enc_w is None or enc_l is None:
                continue

            # Winner forward (detached T=1 stem -> T=train_passes -> 64-tok chunked logp + KL)
            ids_w, pl_w = enc_w[0].to(dev), enc_w[1]
            sl_w = slice(pl_w - 1, ids_w.shape[1] - 1)
            tg_w = ids_w[:, pl_w:]
            stem_w = model.compute_stem(ids_w, logit_slice=sl_w, return_ref_logits=False, return_ref_hidden=True)
            out_w = model.forward_from_stem(stem_w, num_passes=args.train_passes, logit_slice=sl_w, skip_lm_head=True)
            lp_w, kl_w = chunked_token_logp_and_kl(
                out_w["hidden"], stem_w["ref_hidden"], tg_w, model.causallm.lm_head, top_k=64, chunk_size=64
            )

            # Loser forward
            ids_l, pl_l = enc_l[0].to(dev), enc_l[1]
            sl_l = slice(pl_l - 1, ids_l.shape[1] - 1)
            tg_l = ids_l[:, pl_l:]
            stem_l = model.compute_stem(ids_l, logit_slice=sl_l, return_ref_logits=False, return_ref_hidden=True)
            out_l = model.forward_from_stem(stem_l, num_passes=args.train_passes, logit_slice=sl_l, skip_lm_head=True)
            lp_l, kl_l = chunked_token_logp_and_kl(
                out_l["hidden"], stem_l["ref_hidden"], tg_l, model.causallm.lm_head, top_k=64, chunk_size=64
            )

            # Positive-only GRPO PG on verified winner + bounded SimPO contrastive margin + tight T=1 KL anchor!
            pg_loss = -float(u["win_adv"]) * lp_w
            simpo_loss = -F.logsigmoid(args.simpo_beta * (lp_w - lp_l) - args.simpo_margin)
            kl_mean = 0.5 * (kl_w + kl_l)
            unit_loss = 0.5 * pg_loss + args.simpo_w * simpo_loss + args.beta_kl * kl_mean

            (unit_loss / float(args.grad_accum)).backward()
            loss_sum += float(unit_loss.detach().item())
            kl_sum += float(kl_mean.detach().item())
            simpo_sum += float(simpo_loss.detach().item())
            accum_cnt += 1

            del stem_w, out_w, stem_l, out_l, lp_w, kl_w, lp_l, kl_l, pg_loss, simpo_loss, kl_mean, unit_loss

            if accum_cnt % args.grad_accum == 0 or ui == len(train_units) - 1:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                n_opt_steps += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        n_eff = max(1, accum_cnt)
        rec = {
            "round": rd,
            "n_tasks": len(tasks),
            "oracle_k": round(n_orc / max(1, len(tasks)), 4),
            "pass_rate": round(n_pass_tot / max(1, n_roll_tot), 4),
            "mixed_units": len(train_units),
            "opt_steps": n_opt_steps,
            "mean_loss": round(loss_sum / n_eff, 4),
            "mean_kl_t1": round(kl_sum / n_eff, 4),
            "mean_simpo": round(simpo_sum / n_eff, 4),
            "peak_gb": round(peak_gb, 2),
            "upd_s": round(time.time() - t_upd, 1),
            "round_min": round((time.time() - t_rd) / 60.0, 1),
        }
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")
        print(f"  [r{rd}] UPDATE DONE: {json.dumps(rec)}", flush=True)

        # Save per-round checkpoint + final
        rd_dir = os.path.join(args.out, f"round{rd}")
        model.save_loop_adapter(rd_dir, extra_meta={"round": rd, "metrics": rec, "base_adapter": args.base_adapter})
        if rd == args.rounds:
            fin_dir = os.path.join(args.out, "final")
            model.save_loop_adapter(fin_dir, extra_meta={"round": rd, "metrics": rec, "base_adapter": args.base_adapter})
            print(f"[looped-rlvr] Saved final loop adapter -> {fin_dir}", flush=True)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("[looped-rlvr] COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
