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

from looped_qwen3 import LoopConfig, LoopedQwen3, load_raw_4bit_base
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
    v8_path: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load strictly `rlvr_train` splits from V6 stdin-algo + V7 math/physics + V8 olympiad + math_nt + frontier_v2."""
    pools: dict[str, list[dict[str, Any]]] = {
        "v6_stdin": [],
        "v7_math_phys": [],
        "v8_olympiad": [],
        "math_nt": [],
        "frontier_v2": [],
    }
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

    if v8_path and os.path.exists(v8_path):
        for ln in open(v8_path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("split") == "rlvr_train" and str(r.get("subfamily", "")).startswith("v8_"):
                pools["v8_olympiad"].append(r)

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
    w_v8: float = 0.0,
) -> list[dict[str, Any]]:
    n_v8 = min(len(pools["v8_olympiad"]), int(round(n_tasks * w_v8))) if w_v8 > 0 else 0
    n_v7 = min(len(pools["v7_math_phys"]), int(round(n_tasks * w_v7))) if w_v7 > 0 else 0
    n_st = min(len(pools["v6_stdin"]), int(round(n_tasks * w_stdin)))
    n_ma = min(len(pools["math_nt"]), int(round(n_tasks * w_math)))
    n_fv = min(len(pools["frontier_v2"]), max(0, n_tasks - n_v8 - n_v7 - n_st - n_ma))
    chosen = (
        (rng.sample(pools["v8_olympiad"], n_v8) if n_v8 > 0 else [])
        + (rng.sample(pools["v7_math_phys"], n_v7) if n_v7 > 0 else [])
        + (rng.sample(pools["v6_stdin"], n_st) if n_st > 0 else [])
        + (rng.sample(pools["math_nt"], n_ma) if n_ma > 0 else [])
        + (rng.sample(pools["frontier_v2"], n_fv) if n_fv > 0 else [])
    )
    rng.shuffle(chosen)
    return chosen


def _grade_any_task(task: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Dispatch V8 olympiad tasks (if present) or delegate to `grade_plain_rollout`."""
    sf = str(task.get("subfamily", ""))
    if sf.startswith("v8_"):
        from verify_v8_olympiad import grade_v8_rollout
        return grade_v8_rollout(task, raw_text)
    return grade_plain_rollout(task, raw_text)


def _prompt_any_task(task: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    sf = str(task.get("subfamily", ""))
    if sf.startswith("v8_"):
        from verify_v8_olympiad import build_v8_plain_messages
        msgs = build_v8_plain_messages(task)
        return msgs[-1]["content"], msgs
    return clean_plain_prompt(task)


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
    ap.add_argument("--v8-olympiad-data", default=None, help="Optional V8 procedural AIME+Olympiad-Physics jsonl (e.g. data/v8_olympiad_math_physics_tasks.jsonl)")
    ap.add_argument("--v5-data", default=os.path.join(ROOT, "data", "rlvr_v5_mega_tasks.jsonl"))
    ap.add_argument("--w-stdin", type=float, default=0.60, help="Fraction of round tasks from V6 stdin-algo")
    ap.add_argument("--w-v7", type=float, default=0.0, help="Fraction of round tasks from V7 math+physics")
    ap.add_argument("--w-v8", type=float, default=0.0, help="Fraction of round tasks from V8 AIME+Olympiad-Physics")
    ap.add_argument("--w-math", type=float, default=0.20, help="Fraction of round tasks from V5 math_nt_recurrence")
    ap.add_argument("--out", default=os.path.join(ROOT, "adapters", "looped_qwen3_v2_rlvr"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tasks-per-round", type=int, default=60)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--max-train-seq", type=int, default=1152)
    ap.add_argument("--train-passes", type=int, default=2, help="Primary recurrent passes T during RLVR rollouts & updates")
    ap.add_argument("--multi-depth", action="store_true", help="When train-passes>=3, jointly update T and T-1 sequentially on the shared detached stem (zero extra VRAM!)")
    ap.add_argument("--aux-depth-w", type=float, default=0.35, help="Loss weight on auxiliary depth T-1 when --multi-depth is set")
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--lr-gates", type=float, default=2e-4)
    ap.add_argument("--lr-lora", type=float, default=6e-5)
    ap.add_argument("--beta-kl", type=float, default=0.08, help="Forward KL anchor weight vs bit-exact frozen T=1")
    ap.add_argument("--simpo-w", type=float, default=0.35)
    ap.add_argument("--simpo-beta", type=float, default=2.0)
    ap.add_argument("--simpo-margin", type=float, default=0.50)
    ap.add_argument(
        "--concise-win-bonus",
        type=float,
        default=0.0,
        help="Optional tie-break bonus (e.g. 0.05) strictly among verified ans_ok=True wins favoring shorter proofs; never overrides correctness",
    )
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    base_adp = None if (not args.base_adapter or str(args.base_adapter).lower() == "none") else args.base_adapter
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
            core_start=2, core_end=4, num_passes=args.train_passes, max_passes=5, t_max=3,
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
        if args.max_train_seq < args.max_new + 256:
            print(
                f"[looped-rlvr] NOTE: max_train_seq={args.max_train_seq} < max_new+256 ({args.max_new + 256}); "
                "long rollouts will be truncated during update.",
                flush=True,
            )
        with windows_nommap_safetensors():
            if base_adp is None:
                base_m, tok = load_raw_4bit_base(args.base_model, for_training=True, load_in_4bit=True)
                print(f"[looped-rlvr] Loaded RAW frozen base model (NO PEFT adapter): {args.base_model}", flush=True)
            else:
                base_m, tok = load_native_model(
                    args.base_model, adapter_dir=base_adp, lora_r=16, load_in_4bit=True
                )
        lcfg = LoopConfig(
            core_start=12, core_end=22, num_passes=args.train_passes, max_passes=5, t_max=3,
            entry_rank=64, mixer_rank=64, lora_rank=16, coda_lora_rank=16, coda_lora_layers=6,
            grad_checkpoint=True,
        )

    model = LoopedQwen3(base_m, lcfg)
    base_label = f"RAW frozen {args.base_model}" if base_adp is None else f"frozen {base_adp}"
    if args.loop_init and os.path.exists(os.path.join(args.loop_init, "loop_adapter.safetensors")):
        model.load_loop_adapter(args.loop_init)
        print(f"[looped-rlvr] Initialized loop weights from {args.loop_init} (base={base_label})", flush=True)
    else:
        print(
            f"[looped-rlvr] Pure Zero-SFT Zero-Init (step-0 T={args.train_passes} is bit-identical to {base_label}!)",
            flush=True,
        )

    dev = next(model.workspace_entry.parameters()).device
    pcounts = model.count_loop_params()
    print(f"[looped-rlvr] Trainable loop params: {pcounts} (~{pcounts['total']*4/1e6:.1f} MB fp32)", flush=True)

    pools = load_rlvr_pools(args.v6_stdin_data, args.v5_data, v7_path=args.v7_math_data, v8_path=args.v8_olympiad_data)
    print(
        f"[looped-rlvr] Curriculum pools: v6_stdin={len(pools['v6_stdin'])}, "
        f"v7_math_phys={len(pools['v7_math_phys'])}, v8_olympiad={len(pools['v8_olympiad'])}, "
        f"math_nt={len(pools['math_nt'])}, frontier_v2={len(pools['frontier_v2'])} "
        f"(weights: stdin={args.w_stdin:.2f}, v7={args.w_v7:.2f}, v8={args.w_v8:.2f}, math_nt={args.w_math:.2f}, multi_depth={args.multi_depth})",
        flush=True,
    )

    param_groups = model.build_optimizer_param_groups(lr_gates=args.lr_gates, lr_lora=args.lr_lora, weight_decay=0.01)
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    trainable_params = [p for _, p in model.loop_named_parameters()]

    rng = random.Random(args.seed)
    log_path = os.path.join(args.out, "train_looped_rlvr.log.jsonl")
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else 0
    update_depths: list[tuple[int, float]] = (
        [(args.train_passes, 1.0 - float(args.aux_depth_w)), (args.train_passes - 1, float(args.aux_depth_w))]
        if (args.multi_depth and args.train_passes >= 3)
        else [(args.train_passes, 1.0)]
    )

    for rd in range(1, args.rounds + 1):
        t_rd = time.time()
        tasks = sample_round_tasks(
            pools, args.tasks_per_round, rng,
            w_stdin=args.w_stdin, w_math=args.w_math, w_v7=args.w_v7, w_v8=args.w_v8,
        )
        print(f"\n==================== [Looped-RLVR Round {rd}/{args.rounds}] n={len(tasks)}, T={args.train_passes}, multi={args.multi_depth}, K={args.K} ====================", flush=True)

        p_strs: list[str] = []
        for t in tasks:
            _, msgs = _prompt_any_task(t)
            p_strs.append(prompt_string(tok, msgs))

        # 1. On-policy K rollouts (Wave 0 greedy at T=train_passes; if --multi-depth & K>=2, last wave at T-1 for cross-depth contrast!)
        all_outs: list[list[str]] = [[] for _ in tasks]
        wave_depths: list[int] = []
        for k in range(args.K):
            torch.manual_seed(args.seed + 1000 * rd + 97 * k)
            tk = 0.0 if k == 0 else args.temp
            t_pass_k = (args.train_passes - 1) if (args.multi_depth and args.train_passes >= 3 and args.K >= 2 and k == args.K - 1) else args.train_passes
            wave_depths.append(t_pass_k)
            outs_k = generate_looped_batch(
                model, tok, p_strs, num_passes=t_pass_k, temp=tk, max_new=args.max_new, bs=args.bs
            )
            for i, txt in enumerate(outs_k):
                all_outs[i].append(txt)
            print(f"  [r{rd}] Rollout wave {k+1}/{args.K} (T={t_pass_k}, temp={tk:.2f}) done ({(time.time()-t_rd)/60:.1f}m)", flush=True)

        # 2. Deterministic grading & mixed-task filtering (GRPO + SimPO units)
        n_orc = 0
        n_pass_tot = 0
        n_roll_tot = len(tasks) * args.K
        by_sf: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])  # [n, orc, pass]
        by_depth: dict[int, list[int]] = collections.defaultdict(lambda: [0, 0])  # T -> [ok, tot]
        train_units: list[dict[str, Any]] = []

        for i, (t, outs_i) in enumerate(zip(tasks, all_outs)):
            sf = str(t.get("subfamily", "other"))
            grades = [_grade_any_task(t, raw) for raw in outs_i]
            oks = [bool(g["ans_ok"]) for g in grades]
            rews = [float(g["reward"]) for g in grades]
            for dk, ok_k in zip(wave_depths, oks):
                by_depth[dk][0] += int(ok_k)
                by_depth[dk][1] += 1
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
                c_scale = max(1.0, float(args.max_new) * 4.0)
                best_pos = max(
                    (j for j in range(len(oks)) if oks[j]),
                    key=lambda j: rews[j] + float(args.concise_win_bonus) * max(0.0, 1.0 - len(outs_i[j]) / c_scale),
                )
                worst_neg = min((j for j in range(len(oks)) if not oks[j]), key=lambda j: rews[j])
                train_units.append({
                    "prompt_str": p_strs[i],
                    "win_text": outs_i[best_pos],
                    "lose_text": outs_i[worst_neg],
                    "win_adv": max(0.25, advs[best_pos]),
                    "lose_adv": min(-0.25, advs[worst_neg]),
                    "subfamily": sf,
                })

        depth_str = ", ".join(f"T={dk}:{ok}/{tot}({100*ok/max(1,tot):.1f}%)" for dk, (ok, tot) in sorted(by_depth.items()))
        print(
            f"  [r{rd}] Graded {len(tasks)} tasks: Oracle@{args.K}={n_orc}/{len(tasks)} ({100*n_orc/max(1,len(tasks)):.1f}%), "
            f"pass_rate={n_pass_tot}/{n_roll_tot} ({100*n_pass_tot/max(1,n_roll_tot):.1f}%), mixed_units={len(train_units)} | {depth_str}",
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
        win_toks_sum = lose_toks_sum = trunc_units = 0
        accum_cnt = 0

        def _encode_pair(p_s: str, c_s: str) -> tuple[torch.LongTensor, int, int, bool] | None:
            p_ids = tok.encode(p_s, add_special_tokens=False)
            c_ids = tok.encode(c_s.strip(), add_special_tokens=False)
            if not c_ids:
                return None
            raw_c_len = len(c_ids)
            if c_ids[-1] != eos_id:
                c_ids = c_ids + [eos_id]
            if len(p_ids) >= args.max_train_seq - 8:
                return None
            was_trunc = (len(p_ids) + len(c_ids)) > args.max_train_seq
            full = (p_ids + c_ids)[: args.max_train_seq]
            if len(full) <= len(p_ids) + 2:
                return None
            return torch.tensor([full], dtype=torch.long), len(p_ids), raw_c_len, was_trunc

        for ui, u in enumerate(train_units):
            enc_w = _encode_pair(u["prompt_str"], u["win_text"])
            enc_l = _encode_pair(u["prompt_str"], u["lose_text"])
            if enc_w is None or enc_l is None:
                continue
            win_toks_sum += enc_w[2]
            lose_toks_sum += enc_l[2]
            trunc_units += int(enc_w[3] or enc_l[3])

            # Compute detached frozen T=1 stems ONCE per unit (reused across all depths in update_depths!)
            ids_w, pl_w = enc_w[0].to(dev), enc_w[1]
            sl_w = slice(pl_w - 1, ids_w.shape[1] - 1)
            tg_w = ids_w[:, pl_w:]
            stem_w = model.compute_stem(ids_w, logit_slice=sl_w, return_ref_logits=False, return_ref_hidden=True)

            ids_l, pl_l = enc_l[0].to(dev), enc_l[1]
            sl_l = slice(pl_l - 1, ids_l.shape[1] - 1)
            tg_l = ids_l[:, pl_l:]
            stem_l = model.compute_stem(ids_l, logit_slice=sl_l, return_ref_logits=False, return_ref_hidden=True)

            unit_loss_val = 0.0
            unit_kl_val = 0.0
            unit_simpo_val = 0.0
            for t_d, w_d in update_depths:
                out_w = model.forward_from_stem(stem_w, num_passes=t_d, logit_slice=sl_w, skip_lm_head=True)
                lp_w, kl_w = chunked_token_logp_and_kl(
                    out_w["hidden"], stem_w["ref_hidden"], tg_w, model.causallm.lm_head, top_k=64, chunk_size=64
                )
                out_l = model.forward_from_stem(stem_l, num_passes=t_d, logit_slice=sl_l, skip_lm_head=True)
                lp_l, kl_l = chunked_token_logp_and_kl(
                    out_l["hidden"], stem_l["ref_hidden"], tg_l, model.causallm.lm_head, top_k=64, chunk_size=64
                )
                pg_loss = -float(u["win_adv"]) * lp_w
                simpo_loss = -F.logsigmoid(args.simpo_beta * (lp_w - lp_l) - args.simpo_margin)
                kl_mean = 0.5 * (kl_w + kl_l)
                depth_loss = 0.5 * pg_loss + args.simpo_w * simpo_loss + args.beta_kl * kl_mean
                (float(w_d) * depth_loss / float(args.grad_accum)).backward()

                unit_loss_val += float(w_d) * float(depth_loss.detach().item())
                unit_kl_val += float(w_d) * float(kl_mean.detach().item())
                unit_simpo_val += float(w_d) * float(simpo_loss.detach().item())
                del out_w, out_l, lp_w, kl_w, lp_l, kl_l, pg_loss, simpo_loss, kl_mean, depth_loss

            loss_sum += unit_loss_val
            kl_sum += unit_kl_val
            simpo_sum += unit_simpo_val
            accum_cnt += 1

            del stem_w, stem_l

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
            "mean_win_toks": round(win_toks_sum / n_eff, 1),
            "mean_lose_toks": round(lose_toks_sum / n_eff, 1),
            "trunc_units": trunc_units,
            "peak_gb": round(peak_gb, 2),
            "upd_s": round(time.time() - t_upd, 1),
            "round_min": round((time.time() - t_rd) / 60.0, 1),
        }
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")
        print(f"  [r{rd}] UPDATE DONE: {json.dumps(rec)}", flush=True)

        # Save per-round checkpoint + final
        rd_dir = os.path.join(args.out, f"round{rd}")
        save_meta = {
            "round": rd,
            "metrics": rec,
            "base_model": args.base_model,
            "base_adapter": base_adp,
            "train_passes": args.train_passes,
            "multi_depth": bool(args.multi_depth),
        }
        model.save_loop_adapter(rd_dir, extra_meta=save_meta)
        if rd == args.rounds:
            fin_dir = os.path.join(args.out, "final")
            model.save_loop_adapter(fin_dir, extra_meta=save_meta)
            print(f"[looped-rlvr] Saved final loop adapter -> {fin_dir}", flush=True)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("[looped-rlvr] COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
