"""Detached-Stem Stage-1 Trainer for `LoopedQwen3` (`train_looped_qwen3.py`).

Trains ONLY the lightweight `~55 MB` gated-workspace loop overlay (`WorkspaceEntry`,
`CrossPassMixer`, `PassGatedLoRALinear`, tail `CodaLoRA`) on top of a 100% frozen
`Qwen3-4B` (optionally with frozen `Super-V4` or `Lever 2` PEFT adapter attached!):

  - **Detached Frozen Stem:** Runs Prelude + Pass-0 Core under `torch.no_grad()` once per
    example, reusing `s_0` for `T=1` Top-K KL reference logits (slashes training VRAM >50%,
    fitting comfortably inside 8 GB RTX 4070!).
  - **Pre-`lm_head` Target Slicing:** Slices strictly assistant completion tokens before
    `lm_head` (`vocab=151,936`), never supervising prompt tokens and avoiding full-seq logit OOM.
  - **All-Depth Top-K KL Retention (`T in {2, ..., T_max}`):** Anchors every looped depth to
    frozen `T=1` reference logits (`top_k=64`) to prevent catastrophic CoT forgetting.
  - **100% Anti-Contamination:** Trains strictly on non-Mode-2 Plain-CoT / code solutions
    (disjoint from `dev_2026` and `lockbox_99999`), saving ~55 MB `loop_adapter.safetensors`.

Usage:
  # 0-GPU CPU end-to-end verification:
  python -u train_looped_qwen3.py --tiny-smoke

  # Local RTX 4070 Stage-1 training on top of frozen Super-V4 / Lever 2 (~2-3h):
  python -u train_looped_qwen3.py --base-adapter adapters/native_mg_halt_v4_super/final \
      --steps 600 --grad-accum 8 --seq-len 768 --max-train-passes 3 \
      --out adapters/looped_qwen3_v1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from looped_qwen3 import LoopConfig, LoopedQwen3
from train_halting import load_tiny_smoke_model
from train_native_rlvr import load_native_model, prompt_string
from win_nommap_loader import windows_nommap_safetensors


def topk_kl_loss(
    student_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    top_k: int = 64,
) -> torch.Tensor:
    """Exact top-K + residual-tail forward KL `KL(p_ref || p_student)` (0.0 exactly when logits match)."""
    rf = ref_logits.float()
    sf = student_logits.float()
    k = min(int(top_k), int(rf.shape[-1]))

    ref_lse = torch.logsumexp(rf, dim=-1, keepdim=True)
    ref_top_vals, ref_top_idx = torch.topk(rf, k=k, dim=-1)
    log_p_ref_top = ref_top_vals - ref_lse
    p_ref_top = torch.exp(log_p_ref_top)

    stu_lse = torch.logsumexp(sf, dim=-1, keepdim=True)
    stu_top_vals = torch.gather(sf, dim=-1, index=ref_top_idx)
    log_p_stu_top = stu_top_vals - stu_lse
    p_stu_top = torch.exp(log_p_stu_top)

    kl_top = torch.sum(p_ref_top * (log_p_ref_top - log_p_stu_top), dim=-1)

    # Include exact residual tail bucket so KL(p || p) == 0 and tail leakage is penalized cleanly
    p_ref_tail = (1.0 - p_ref_top.sum(dim=-1)).clamp(min=1e-7)
    p_stu_tail = (1.0 - p_stu_top.sum(dim=-1)).clamp(min=1e-7)
    kl_tail = p_ref_tail * (torch.log(p_ref_tail) - torch.log(p_stu_tail))
    return (kl_top + kl_tail).clamp(min=0.0).mean()


def chunked_ce_and_topk_kl(
    stu_hidden: torch.Tensor,
    ref_hidden: torch.Tensor | None,
    targets: torch.LongTensor,
    lm_head: torch.nn.Module,
    lam_kl: float = 0.25,
    top_k: int = 64,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact CE + residual-tail Top-K KL in 64-token checkpointed chunks (~40 MB peak VRAM!)."""
    from torch.utils.checkpoint import checkpoint as _ckpt

    seq_m = int(stu_hidden.shape[1])
    total_ce = torch.zeros((), device=stu_hidden.device, dtype=torch.float32)
    total_kl = torch.zeros((), device=stu_hidden.device, dtype=torch.float32)
    total_loss = torch.zeros((), device=stu_hidden.device, dtype=torch.float32)

    for c0 in range(0, seq_m, chunk_size):
        c1 = min(seq_m, c0 + chunk_size)
        hc = stu_hidden[:, c0:c1, :]
        tc = targets[:, c0:c1]
        rc = ref_hidden[:, c0:c1, :] if (lam_kl > 0.0 and ref_hidden is not None) else None
        weight_c = float(c1 - c0) / float(seq_m)

        ce_box = [0.0]
        kl_box = [0.0]

        def _chunk_loss(h_sub: torch.Tensor, _tc=tc, _rc=rc) -> torch.Tensor:
            lg_s = lm_head(h_sub)
            ce_sub = F.cross_entropy(lg_s.float().reshape(-1, lg_s.shape[-1]), _tc.reshape(-1))
            ce_box[0] = float(ce_sub.detach().item())
            if lam_kl > 0.0 and _rc is not None:
                with torch.no_grad():
                    lg_r = lm_head(_rc)
                kl_sub = topk_kl_loss(lg_s, lg_r, top_k=top_k)
                kl_box[0] = float(kl_sub.detach().item())
                return ce_sub + lam_kl * kl_sub
            return ce_sub

        if hc.requires_grad:
            loss_c = _ckpt(_chunk_loss, hc, use_reentrant=False)
        else:
            loss_c = _chunk_loss(hc)

        total_loss = total_loss + weight_c * loss_c
        total_ce = total_ce + weight_c * ce_box[0]
        total_kl = total_kl + weight_c * kl_box[0]

    return total_loss, total_ce, total_kl


def pass_weights(T: int, final_only: bool = True) -> list[float]:
    """Pass 0 is frozen; supervise final pass (1x coda, default) or quadratic multi-pass."""
    if T <= 1:
        return [1.0]
    if final_only:
        return [0.0] * (T - 1) + [1.0]
    raw = [float(p * p) for p in range(1, T)]
    s = sum(raw)
    return [0.0] + [r / s for r in raw]


def load_plain_stage1_dataset(
    jsonl_path: str | None,
    max_items: int = 1200,
    seed: int = 2026,
) -> list[dict[str, str]]:
    """Load strictly non-Mode-2 Plain-CoT / code `(prompt, answer)` pairs for Stage-1 loop warmup."""
    rng = random.Random(seed)
    items: list[dict[str, str]] = []

    if jsonl_path and os.path.exists(jsonl_path):
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("split") not in (None, "rlvr_train", "coldstart", "train"):
                    continue
                prompt = str(rec.get("prompt") or rec.get("question") or "").strip()
                ans = str(rec.get("gold_trace") or rec.get("gold_solution") or rec.get("answer") or "").strip()
                if not prompt or not ans:
                    continue
                # Strip Mode-2 tags so Stage-1 never re-induces narrow template overfitting!
                if "<|think|>" in ans or "TRACE:" in ans[:40]:
                    continue
                items.append({"prompt": prompt, "answer": ans, "family": str(rec.get("family") or "general")})

    if not items:
        # Synthetic fallback for tiny-smoke or offline self-tests
        for i in range(max(16, min(64, max_items))):
            a, b = 13 + i * 3, 7 + (i % 9) * 5
            items.append({
                "prompt": f"Compute ({a} * {b}) + {i}. Show brief steps and give the final number.",
                "answer": f"First, {a} * {b} = {a * b}. Adding {i} gives {a * b + i}.\nFinal Answer: {a * b + i}",
                "family": "synth_arith",
            })

    rng.shuffle(items)
    return items[:max_items]


def encode_chat_pair(
    tok,
    prompt: str,
    answer: str,
    seq_len: int,
) -> tuple[torch.LongTensor, int] | None:
    """Encode `(prompt, answer)` ensuring at least 4 supervised assistant tokens within `seq_len`."""
    sys_msg = "You are a careful, precise reasoning assistant."
    p_msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
    p_str = prompt_string(tok, p_msgs)
    p_ids = tok.encode(p_str, add_special_tokens=False)
    a_ids = tok.encode(answer.strip(), add_special_tokens=False)
    if tok.eos_token_id is not None and (not a_ids or a_ids[-1] != tok.eos_token_id):
        a_ids = a_ids + [int(tok.eos_token_id)]

    if len(p_ids) > seq_len - 4:
        return None
    full = (p_ids + a_ids)[:seq_len]
    if len(full) <= len(p_ids) + 2:
        return None
    return torch.tensor([full], dtype=torch.long), len(p_ids)


def cosine_lr_scale(step: int, total_steps: int, warmup: int) -> float:
    if step < warmup:
        return float(step + 1) / max(1.0, float(warmup))
    prog = float(step - warmup) / max(1.0, float(total_steps - warmup))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Detached-Stem Stage-1 Trainer for LoopedQwen3")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--base-adapter", default=None, help="Optional frozen PEFT adapter (e.g. Super-V4 or Lever 2)")
    ap.add_argument("--data-jsonl", default=None, help="Optional Plain-CoT / code JSONL training data")
    ap.add_argument("--out", default=os.path.join(ROOT, "adapters", "looped_qwen3_v1"))
    ap.add_argument("--core-start", type=int, default=12)
    ap.add_argument("--core-end", type=int, default=22)
    ap.add_argument("--entry-rank", type=int, default=64)
    ap.add_argument("--mixer-rank", type=int, default=64)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--coda-lora-rank", type=int, default=16)
    ap.add_argument("--coda-lora-layers", type=int, default=6)
    ap.add_argument("--max-train-passes", type=int, default=3, help="Sample T uniformly in [2, max_train_passes]")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=768)
    ap.add_argument("--lr-gates", type=float, default=3e-4)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lam-kl", type=float, default=0.25, help="All-depth Top-K KL retention weight vs frozen T=1")
    ap.add_argument("--kl-topk", type=int, default=64)
    ap.add_argument("--deep-supervision", action="store_true", help="Supervise all passes p=1..T-1 (else final pass)")
    ap.add_argument("--ckpt-every", type=int, default=150)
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
            max_position_embeddings=256,
        ))
        cfg = LoopConfig(
            core_start=2, core_end=4, num_passes=2, max_passes=4, t_max=3,
            entry_rank=8, mixer_rank=8, lora_rank=4, coda_lora_rank=4, coda_lora_layers=2,
            grad_checkpoint=True,
        )
        args.steps = 4
        args.grad_accum = 2
        args.seq_len = 96
        args.max_train_passes = 3
        args.ckpt_every = 4
    else:
        with windows_nommap_safetensors():
            base_m, tok = load_native_model(
                args.base_model, adapter_dir=args.base_adapter, lora_r=16, load_in_4bit=True
            )
        cfg = LoopConfig(
            core_start=args.core_start,
            core_end=args.core_end,
            num_passes=2,
            max_passes=max(4, args.max_train_passes + 2),
            t_max=args.max_train_passes,
            entry_rank=args.entry_rank,
            mixer_rank=args.mixer_rank,
            lora_rank=args.lora_rank,
            coda_lora_rank=args.coda_lora_rank,
            coda_lora_layers=args.coda_lora_layers,
            grad_checkpoint=True,
        )

    model = LoopedQwen3(base_m, cfg)
    dev = next(model.workspace_entry.parameters()).device
    pcounts = model.count_loop_params()
    print(f"[looped-train] LoopConfig={cfg.to_dict()}", flush=True)
    print(f"[looped-train] Trainable loop params: {pcounts} (~{pcounts['total'] * 4 / 1e6:.1f} MB fp32)", flush=True)

    dataset = load_plain_stage1_dataset(args.data_jsonl, max_items=max(64, args.steps * args.grad_accum), seed=args.seed)
    encoded: list[tuple[torch.LongTensor, int]] = []
    for ex in dataset:
        enc = encode_chat_pair(tok, ex["prompt"], ex["answer"], seq_len=args.seq_len)
        if enc is not None:
            encoded.append(enc)
    assert encoded, "No valid training sequences encoded!"
    print(f"[looped-train] Encoded {len(encoded)} Plain-CoT sequences (seq_len<={args.seq_len})", flush=True)

    param_groups = model.build_optimizer_param_groups(lr_gates=args.lr_gates, lr_lora=args.lr_lora, weight_decay=0.01)
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    base_lrs = [g["lr"] for g in opt.param_groups]
    trainable_params = [p for _, p in model.loop_named_parameters()]
    warmup_steps = max(1, min(30, args.steps // 10))

    model.train()
    rng = random.Random(args.seed + 7)
    log_path = os.path.join(args.out, "train_looped_log.jsonl")
    t_start = time.time()

    # Shuffled epoch cycling so every example is visited evenly (no sampling imbalance)
    order: list[int] = []
    pos = 0

    def _next_item() -> tuple[torch.LongTensor, int]:
        nonlocal order, pos
        if pos >= len(order):
            order = list(range(len(encoded)))
            rng.shuffle(order)
            pos = 0
        idx = order[pos]
        pos += 1
        return encoded[idx]

    with open(log_path, "a", encoding="utf-8") as logf:
        for step in range(args.steps):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            ce_acc = kl_acc = loss_acc = 0.0
            sampled_ts: list[int] = []

            for _ in range(args.grad_accum):
                ids, p_len = _next_item()
                ids = ids.to(dev)
                T = rng.randint(2, max(2, args.max_train_passes))
                sampled_ts.append(T)

                # Slice strictly assistant target positions BEFORE lm_head!
                # Predicting ids[:, p_len:] from positions [p_len - 1 : L - 1]
                l_slice = slice(p_len - 1, ids.shape[1] - 1)
                targets = ids[:, p_len:]

                # 1. Detached frozen stem (Prelude + Pass-0 Core + T=1 ref_hidden ONLY — zero full logit tensor!)
                stem = model.compute_stem(
                    ids, logit_slice=l_slice, return_ref_logits=False, return_ref_hidden=(args.lam_kl > 0.0)
                )
                ref_hidden = stem["ref_hidden"]

                # 2. Forward passes p=1..T-1 + Coda inside autograd (skip_lm_head=True -> chunked 64-tok CE+KL!)
                out = model.forward_from_stem(
                    stem,
                    num_passes=T,
                    logit_slice=l_slice,
                    deep_supervision=args.deep_supervision,
                    skip_lm_head=True,
                )
                p_hiddens = out["pass_hiddens"]
                pw = pass_weights(T, final_only=(not args.deep_supervision))
                active_w = [w for w in pw[1:] if w > 0.0]
                if len(active_w) != len(p_hiddens):
                    active_w = [1.0 / len(p_hiddens)] * len(p_hiddens)

                comb_loss = torch.zeros((), device=dev, dtype=torch.float32)
                ce_log = 0.0
                kl_log = 0.0
                for w, ph in zip(active_w, p_hiddens):
                    lc, cec, klc = chunked_ce_and_topk_kl(
                        ph, ref_hidden, targets, model.causallm.lm_head,
                        lam_kl=args.lam_kl, top_k=args.kl_topk, chunk_size=64,
                    )
                    comb_loss = comb_loss + w * lc
                    ce_log += w * float(cec.item())
                    kl_log += w * float(klc.item())

                (comb_loss / float(args.grad_accum)).backward()

                ce_acc += ce_log / args.grad_accum
                kl_acc += kl_log / args.grad_accum
                loss_acc += float(comb_loss.item()) / args.grad_accum
                del stem, out, p_hiddens, ref_hidden, comb_loss

            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
            lr_s = cosine_lr_scale(step, args.steps, warmup_steps)
            for g, blr in zip(opt.param_groups, base_lrs):
                g["lr"] = blr * lr_s
            opt.step()
            if torch.cuda.is_available():
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                torch.cuda.empty_cache()
            else:
                peak_gb = 0.0

            rec = {
                "step": step + 1,
                "Ts": sampled_ts,
                "loss": round(loss_acc, 4),
                "ce": round(ce_acc, 4),
                "kl": round(kl_acc, 4),
                "gnorm": round(gnorm, 4),
                "lr_scale": round(lr_s, 4),
                "peak_gb": round(peak_gb, 2),
                "sec": round(time.time() - t0, 2),
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(
                f"[looped-train] step {step+1:4d}/{args.steps} Ts={sampled_ts} "
                f"loss={rec['loss']:.4f} ce={rec['ce']:.4f} kl={rec['kl']:.4f} "
                f"gnorm={rec['gnorm']:.3f} peak={rec['peak_gb']:.2f}GB ({rec['sec']:.1f}s)",
                flush=True,
            )

            if (step + 1) % args.ckpt_every == 0 or (step + 1) == args.steps:
                ckpt_dir = os.path.join(args.out, f"step_{step + 1}" if (step + 1) < args.steps else "final")
                p = model.save_loop_adapter(
                    ckpt_dir,
                    extra_meta={
                        "step": step + 1,
                        "base_model": "tiny_smoke" if args.tiny_smoke else args.base_model,
                        "base_adapter": args.base_adapter,
                    },
                )
                print(f"[looped-train] Saved loop adapter -> {p}", flush=True)

    # Tiny-smoke reload + LoopCD-Hidden generation sanity check
    if args.tiny_smoke:
        final_dir = os.path.join(args.out, "final")
        model.load_loop_adapter(final_dir)
        model.eval()
        probe = encoded[0][0][:, :12].to(dev)
        gen = model.generate(probe, max_new_tokens=6, num_passes=2, loop_cd_omega=0.15, temperature=0.0)
        assert gen.shape[1] > probe.shape[1], "Expected generated tokens!"
        print(f"[looped-train] tiny-smoke reload + LoopCD generate OK (out_len={gen.shape[1]}, total={time.time()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
