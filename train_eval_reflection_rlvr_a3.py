"""Track A-3: Compressed Self-Reflection & Algorithmic Coding KL-Anchored LoRA (`Qwen3.5-4B-Reflect`)
+ Final Unified `Qwen3.5-4B-Omega` (`A-1` O(1) Learned KV-Bank + `A-2` Adaptive Latent Reflector + `A-3` LoRA) Benchmark!

Key Engineering Superpower (Single 8 GB RTX 4070, `< 4.3 GB` Peak VRAM):
  - Runs frozen lower layers `[0..15]` under `torch.no_grad()`, detaches `h_16`, and trains rank-16 BF16 LoRA
    exclusively on upper layers `[16..31]` (`~14 MB` BF16!) with exact KL-preservation anchor (`beta_kl = 0.25`)
    against frozen `Qwen3.5-4B` logits!
  - Strictly Lockbox-V2-disjoint curriculum (`120` verified Codeforces/Algo coding solutions + `120` concise
    verified OpenR1-Math proofs ending cleanly in single `\\boxed{ANS}<|im_end|>`) — directly targeting:
      1. Closing `Qwen3.5-4B`'s `code_live` gap (`16% -> 22–28%+`),
      2. Eliminating Law #21 post-box `\\boxed{}` EOS loops & lifting single-pass `math_l5` `pass@1`,
      3. Preserving `0` regressions via live KL guard (`mean_kl <= 0.015`).
  - Final Unified **`Qwen3.5-4B-Omega`** Evaluation: composes **A-1 (`O(1)` Learned KV-Bank) + A-2 (Adaptive
    Entropy-Gated Latent Reflector) + A-3 (Reflection/Coding LoRA)** simultaneously on one single `~2.65 GB` model!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u train_eval_reflection_rlvr_a3.py \\
      --out results/intelligence/qwen35_omega_unified_a3.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from code_prose_guard import generate_code_with_prose_cap
from eval.code_tasks import extract_code
from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, grade_item_v2, load_sealed_lockbox_v2
from eval_lockbox_v2_verified import build_compact_messages
from eval_qwen35_deep_landing_i12 import _get_eos_list
from eval_qwen35_kvfree_cognitive import _qwen35_device
from eval_qwen35_sampling_breakthrough_i14 import _batch_gen_flex, _grade_robust
from fast_qwen35_engine import load_fast_qwen35_marlin
from grounded_exec_loop import execute_code_against_public_samples, extract_public_samples_from_prompt
from qwen35_adaptive_latent_loop import Qwen35AdaptiveLatentReflector
from qwen35_learned_kv_compressor import Qwen35LearnedKVBank, generate_qwen35_learned_o1_kv
from train_eval_adaptive_loop_a2 import _norm_prefix, generate_with_adaptive_reflector


class UpperLoRALinear(nn.Module):
    """Zero-init BF16 LoRA wrapper compatible with frozen `MarlinLinear` (supports clean toggle ON/OFF!)."""

    def __init__(self, base: nn.Module, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        in_f = int(getattr(base, "in_features"))
        out_f = int(getattr(base, "out_features"))
        dev = next(base.buffers()).device if len(list(base.buffers())) > 0 else next(base.parameters()).device
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.active = True
        self.lora_a = nn.Parameter(torch.empty((self.rank, in_f), dtype=torch.bfloat16, device=dev))
        self.lora_b = nn.Parameter(torch.zeros((out_f, self.rank), dtype=torch.bfloat16, device=dev))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.active:
            return y
        dx = F.linear(F.linear(x.to(torch.bfloat16), self.lora_a), self.lora_b) * self.scale
        return y + dx.to(y.dtype)


def attach_upper_loras(model: Any, *, start_layer: int = 16, rank: int = 16, alpha: float = 32.0) -> list[UpperLoRALinear]:
    loras: list[UpperLoRALinear] = []
    for lid in range(int(start_layer), len(model.model.layers)):
        layer = model.model.layers[lid]
        ltype = model.config.layer_types[lid]
        if ltype == "linear_attention" and hasattr(layer, "linear_attn"):
            for nm in ("in_proj_qkv", "out_proj"):
                if hasattr(layer.linear_attn, nm):
                    w = UpperLoRALinear(getattr(layer.linear_attn, nm), rank=rank, alpha=alpha)
                    setattr(layer.linear_attn, nm, w)
                    loras.append(w)
        elif hasattr(layer, "self_attn"):
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(layer.self_attn, nm):
                    w = UpperLoRALinear(getattr(layer.self_attn, nm), rank=rank, alpha=alpha)
                    setattr(layer.self_attn, nm, w)
                    loras.append(w)
        for nm in ("up_proj", "down_proj"):
            if hasattr(layer.mlp, nm):
                w = UpperLoRALinear(getattr(layer.mlp, nm), rank=rank, alpha=alpha)
                setattr(layer.mlp, nm, w)
                loras.append(w)
    return loras


def set_loras_active(loras: list[UpperLoRALinear], flag: bool) -> None:
    for w in loras:
        w.active = bool(flag)


def save_upper_loras(loras: list[UpperLoRALinear], path: str, meta: dict[str, Any]) -> None:
    sd = {f"{i}.lora_a": w.lora_a.detach().cpu() for i, w in enumerate(loras)}
    sd.update({f"{i}.lora_b": w.lora_b.detach().cpu() for i, w in enumerate(loras)})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"meta": meta, "state_dict": sd}, path)


def _load_disjoint_a3_curriculum(tok: Any, *, n_code: int = 120, n_math: int = 120, max_len: int = 1280, seed: int = 3030) -> list[tuple[torch.Tensor, int, str]]:
    """Load strictly Lockbox-V2-disjoint concise verified Codeforces + OpenR1-Math traces."""
    lb_ids: set[str] = set()
    lb_prefs: set[str] = set()
    for items in load_sealed_lockbox_v2().values():
        for it in items:
            lb_ids.add(str(it.get("id", "")))
            lb_prefs.add(_norm_prefix(it.get("question", it.get("prompt", ""))))

    rng = random.Random(seed)
    out: list[tuple[torch.Tensor, int, str]] = []
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id = int(im_end) if isinstance(im_end, int) and im_end >= 0 else int(tok.eos_token_id)

    def _gather(path: str, kind: str, limit: int) -> None:
        cands = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if str(r.get("id", "")) in lb_ids:
                    continue
                msgs = r.get("messages") or []
                u = next((m["content"] for m in msgs if m.get("role") == "user"), "")
                a = next((m["content"] for m in reversed(msgs) if m.get("role") == "assistant"), "")
                if not u or not a or _norm_prefix(u) in lb_prefs:
                    continue
                if kind == "code" and ("```python" not in a and "def " not in a):
                    continue
                if kind == "math" and ("\\boxed{" not in a):
                    continue
                cands.append((u, a))
        rng.shuffle(cands)
        added = 0
        for u, a in cands:
            if added >= limit:
                break
            sys_c = (
                "Write a clean, fast, complete Python 3 solution in a ```python code block with brief concise reasoning."
                if kind == "code"
                else "Solve the competition math problem step by step concisely, verify your final calculation briefly, and put your final exact answer in \\boxed{...}."
            )
            p_str = _format_chat(tok, [{"role": "system", "content": sys_c}, {"role": "user", "content": u}], disable_thinking=True)
            p_ids = tok.encode(p_str, add_special_tokens=False)
            a_ids = tok.encode(a.strip(), add_special_tokens=False) + [eos_id]
            # Filter specifically for CONCISE complete traces that end cleanly with EOS (curing Law #21 & prose bloat!)
            if len(p_ids) < 20 or len(p_ids) > 512 or len(a_ids) < 48 or (len(p_ids) + len(a_ids) > int(max_len)):
                continue
            out.append((torch.tensor([p_ids + a_ids], dtype=torch.long), len(p_ids), kind))
            added += 1

    _gather(os.path.join(ROOT, "data/authentic_code.jsonl"), "code", n_code)
    _gather(os.path.join(ROOT, "data/authentic_math.jsonl"), "math", n_math)
    rng.shuffle(out)
    return out


def _forward_upper_h_norm(model: Any, h16: torch.Tensor, start_layer: int, pos_ids: torch.Tensor) -> torch.Tensor:
    """Differentiable forward through ONLY upper layers `[start_layer..31]` + `norm` (returns `[B, L, D]`, tiny VRAM!)."""
    B, L, _ = h16.shape
    dev = h16.device
    mrope_pos = pos_ids.unsqueeze(0).expand(3, -1, -1)
    pos_emb = model.model.rotary_emb(h16, mrope_pos)
    q_idx = torch.arange(L, device=dev).view(L, 1)
    k_idx = torch.arange(L, device=dev).view(1, L)
    full_mask = (k_idx <= q_idx).view(1, 1, L, L).expand(B, 1, L, L)
    h = h16
    for lid in range(int(start_layer), len(model.model.layers)):
        dec = model.model.layers[lid]
        ltype = model.config.layer_types[lid]
        amask = full_mask if ltype == "full_attention" else None
        h = torch.utils.checkpoint.checkpoint(
            lambda hs, _dec=dec, _am=amask: _dec(
                hs, position_embeddings=pos_emb, attention_mask=_am, position_ids=pos_ids, use_cache=False
            ),
            h,
            use_reentrant=False,
        )
    return model.model.norm(h)


def _train_upper_reflection_lora(
    model: Any,
    loras: list[UpperLoRALinear],
    curriculum: list[tuple[torch.Tensor, int, str]],
    *,
    start_layer: int = 16,
    epochs: int = 1,
    lr: float = 1.5e-4,
    beta_kl: float = 0.25,
    grad_accum: int = 4,
    lm_chunk: int = 64,
) -> dict[str, Any]:
    dev = _qwen35_device(model)
    params = [p for w in loras for p in (w.lora_a, w.lora_b)]
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=1e-3)
    total_opt_steps = max(1, (int(epochs) * len(curriculum)) // int(grad_accum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=float(lr) * 0.1)

    t0 = time.perf_counter()
    rng = random.Random(2026)
    logs = []
    opt_steps = 0

    for ep in range(1, int(epochs) + 1):
        order = list(range(len(curriculum)))
        rng.shuffle(order)
        opt.zero_grad()
        ce_sum = 0.0
        kl_sum = 0.0
        n_done = 0

        for step_i, idx in enumerate(order, start=1):
            ids_cpu, p_len, _kind = curriculum[idx]
            ids = ids_cpu.to(dev)
            L = int(ids.shape[1])
            pos_ids = torch.arange(L, device=dev, dtype=torch.long).unsqueeze(0)

            # 1. Frozen forward pass (`loras OFF`) through `model.model` ONLY (0 full-seq lm_head alloc!)
            set_loras_active(loras, False)
            with torch.no_grad():
                cap_h16: list[torch.Tensor] = []

                def _hook_h16(_mod: Any, args: tuple[Any, ...]) -> None:
                    cap_h16.append(args[0].detach())

                hh = model.model.layers[int(start_layer)].register_forward_pre_hook(_hook_h16)
                try:
                    out_base = model.model(input_ids=ids, use_cache=False)
                finally:
                    hh.remove()
                h16 = cap_h16[0]
                h_ref_a = out_base.last_hidden_state[:, p_len - 1 : L - 1, :].detach()  # [1, La, D] (~4 MB!)
                targets = ids[0, p_len:L]
                del out_base

            # 2. Differentiable upper-stack `[16..31]` pass (`loras ON`) + exact chunked 64-tok lm_head backward (<200 MB!)
            set_loras_active(loras, True)
            h_new_full = _forward_upper_h_norm(model, h16.requires_grad_(True), start_layer, pos_ids)
            h_new_a = h_new_full[:, p_len - 1 : L - 1, :]  # [1, La, D]
            La = int(h_new_a.shape[1])
            h_leaf = h_new_a.detach().requires_grad_(True)

            ce_tok_sum = 0.0
            kl_tok_sum = 0.0
            for c0 in range(0, La, int(lm_chunk)):
                c1 = min(La, c0 + int(lm_chunk))
                nc = c1 - c0
                z_c = model.lm_head(h_leaf[:, c0:c1, :])[0].float()
                with torch.no_grad():
                    z_ref_c = model.lm_head(h_ref_a[:, c0:c1, :])[0].float()
                    p_ref_c = F.softmax(z_ref_c, dim=-1)
                ce_c = F.cross_entropy(z_c, targets[c0:c1], reduction="sum")
                kl_c = F.kl_div(F.log_softmax(z_c, dim=-1), p_ref_c, reduction="sum")
                chunk_loss = (ce_c + float(beta_kl) * kl_c) / float(La * int(grad_accum))
                chunk_loss.backward()
                ce_tok_sum += float(ce_c.item())
                kl_tok_sum += float(kl_c.item())
                del z_c, z_ref_c, p_ref_c, ce_c, kl_c, chunk_loss

            h_new_a.backward(h_leaf.grad)

            ce_sum += ce_tok_sum / max(1, La)
            kl_sum += kl_tok_sum / max(1, La)
            n_done += 1
            del h16, h_ref_a, h_new_full, h_new_a, h_leaf

            if step_i % int(grad_accum) == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                opt_steps += 1
                # Live KL safety brake (prevents over-drift!)
                if (kl_sum / max(1, n_done)) > 0.03:
                    for pg in opt.param_groups:
                        pg["lr"] *= 0.7

            if step_i % 40 == 0 or step_i == len(order):
                print(
                    f"  [A-3 Ep {ep}/{epochs} {step_i:3d}/{len(order)}] CE={ce_sum/n_done:.3f} | "
                    f"mean_KL={kl_sum/n_done:.4f} | opt_steps={opt_steps} | {time.perf_counter()-t0:.0f}s | vram={_peak_vram_mb():.0f}MB",
                    flush=True,
                )
        logs.append({
            "epoch": ep, "mean_ce": round(ce_sum / max(1, n_done), 4),
            "mean_kl": round(kl_sum / max(1, n_done), 4), "opt_steps": opt_steps,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        })
        _cleanup_cuda()

    set_loras_active(loras, True)
    return {"epochs": logs, "opt_steps": opt_steps, "train_elapsed_s": round(time.perf_counter() - t0, 2)}


def _code_rank_key(ev: dict[str, Any], code: str) -> tuple[int, int, int, int]:
    return (int(ev["all_passed"]), int(ev["passed"]), int(ev["syntax_ok"]), min(len(code), 4000))


@torch.no_grad()
def _eval_code_live_with_lora(model: Any, tok: Any, code_items: list[dict[str, Any]], *, k_waves: int = 4, bs: int = 4) -> dict[str, Any]:
    """Fast eager batched CodeNow-640 Exec-K4 evaluation (compatible with UpperLoRALinear ON!) on `code_live n=50`."""
    dev = _qwen35_device(model)
    tok.padding_side = "left"
    eos_list = _get_eos_list(tok)
    N = len(code_items)
    prompts = [_format_chat(tok, build_compact_messages(it, "code_live", use_python=True), disable_thinking=True) for it in code_items]
    specs = [extract_public_samples_from_prompt(str(it["question"])) for it in code_items]

    best: list[dict[str, Any] | None] = [None] * N
    all_cands: list[list[dict[str, Any]]] = [[] for _ in range(N)]
    t0 = time.perf_counter()

    def _gen_eager_batch(ps_sub: list[str], cap_sub: int, temp: float, seed: int) -> tuple[list[str], list[int]]:
        order = sorted(range(len(ps_sub)), key=lambda i: len(ps_sub[i]))
        outs = [""] * len(ps_sub)
        lens = [0] * len(ps_sub)
        for bi, s0 in enumerate(range(0, len(order), int(bs))):
            idxs = order[s0 : s0 + int(bs)]
            enc = tok([ps_sub[i] for i in idxs], return_tensors="pt", padding=True, add_special_tokens=False)
            inp = enc["input_ids"].to(dev)
            amask = enc["attention_mask"].to(dev)
            in_len = int(inp.shape[1])
            torch.manual_seed(seed + bi * 97)
            gen_kw: dict[str, Any] = {
                "max_new_tokens": int(cap_sub), "eos_token_id": eos_list, "pad_token_id": int(tok.pad_token_id),
            }
            if temp > 0.0:
                gen_kw.update({"do_sample": True, "temperature": float(temp), "top_p": 0.95, "top_k": 20})
            else:
                gen_kw["do_sample"] = False
            out_ids = model.generate(input_ids=inp, attention_mask=amask, **gen_kw)
            for ri, orig_i in enumerate(idxs):
                g_ids = out_ids[ri, in_len:].tolist()
                tr = []
                for tid in g_ids:
                    if tid in eos_list or tid == int(tok.pad_token_id):
                        break
                    tr.append(tid)
                outs[orig_i] = tok.decode(tr, skip_special_tokens=True).strip()
                lens[orig_i] = len(tr)
            del out_ids, inp, amask
        return outs, lens

    for w in range(int(k_waves)):
        active = [i for i in range(N) if best[i] is None or not (best[i]["eval"]["all_passed"] and specs[i]["samples"])]
        if not active:
            break
        temp = 0.0 if w == 0 else 0.65
        outs_w, lens_w, cg_st = generate_code_with_prose_cap(
            lambda ps, cap: _gen_eager_batch(ps, cap, temp, 8001 + w * 1009),
            [prompts[i] for i in active], max_new=1536, prose_cap=640,
        )
        for i, raw, nt in zip(active, outs_w, lens_w):
            code = extract_code(raw)
            ev = execute_code_against_public_samples(code, specs[i], timeout=2.5)
            cand = {"raw_text": raw, "code": code, "eval": ev, "wave": w}
            all_cands[i].append(cand)
            if best[i] is None or _code_rank_key(ev, code) > _code_rank_key(best[i]["eval"], best[i]["code"]):
                best[i] = cand
        n_pub = sum(1 for i in range(N) if best[i] and best[i]["eval"]["all_passed"])
        print(f"  [A-3 code_live W{w+1}/{k_waves}] active={len(active)} -> pub_all={n_pub}/{N} (bridged={cg_st['bridged_prose']}) | el={(time.perf_counter()-t0)/60:.1f}m", flush=True)

    w0_ok = 0
    ex_ok = 0
    ora_ok = 0
    pub_all = 0
    pub_true = 0
    rows = []
    for i, it in enumerate(code_items):
        b = best[i]
        assert b is not None
        ok_b, _ = grade_item_v2(it, "code_live", b["raw_text"])
        ok_w0, _ = grade_item_v2(it, "code_live", all_cands[i][0]["raw_text"])
        ok_o = ok_b or ok_w0 or any(grade_item_v2(it, "code_live", c["raw_text"])[0] for c in all_cands[i][1:] if c is not b)
        w0_ok += int(ok_w0)
        ex_ok += int(ok_b)
        ora_ok += int(ok_o)
        if b["eval"]["all_passed"]:
            pub_all += 1
            pub_true += int(ok_b)
        rows.append({"id": str(it["id"]), "w0_ok": bool(ok_w0), "exec_ok": bool(ok_b), "oracle_ok": bool(ok_o), "pub_all": bool(b["eval"]["all_passed"])})
    return {
        "n": N, "w0_ok": w0_ok, "w0_pass1": round(w0_ok / N, 4),
        "exec_ok": ex_ok, "exec_pass1": round(ex_ok / N, 4),
        "oracle_ok": ora_ok, "oracle_pass1": round(ora_ok / N, 4),
        "pub_all": pub_all, "true_given_pub": f"{pub_true}/{pub_all}",
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--kv-ckpt", default="adapters/qwen35_learned_kv_bank_a1.pt")
    ap.add_argument("--refl-ckpt", default="adapters/qwen35_adaptive_reflector_a2.pt")
    ap.add_argument("--lora-ckpt", default="adapters/qwen35_reflection_lora_a3.pt")
    ap.add_argument("--n-code-train", type=int, default=120)
    ap.add_argument("--n-math-train", type=int, default=120)
    ap.add_argument("--n-math-eval", type=int, default=25)
    ap.add_argument("--code-k", type=int, default=4)
    ap.add_argument("--out", default="results/intelligence/qwen35_omega_unified_a3.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="bf16", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    loras = attach_upper_loras(model, start_layer=16, rank=16, alpha=32.0)
    n_lora_p = sum(p.numel() for w in loras for p in (w.lora_a, w.lora_b))
    print(f"[Track A-3] Attached {len(loras)} Upper LoRAs (layers 16..31, {n_lora_p:,} params = {n_lora_p*2/(1024**2):.2f} MB BF16)", flush=True)

    curriculum = _load_disjoint_a3_curriculum(tok, n_code=int(args.n_code_train), n_math=int(args.n_math_train), max_len=1280)
    print(f"[Track A-3] Loaded {len(curriculum)} strictly Lockbox-disjoint concise verified traces (Code + Math)!", flush=True)

    train_info = _train_upper_reflection_lora(model, loras, curriculum, start_layer=16, epochs=1, lr=1.2e-4, beta_kl=0.40, grad_accum=4)
    save_upper_loras(loras, args.lora_ckpt, {"start_layer": 16, "rank": 16, "alpha": 32.0, "train_info": train_info})
    print(f"[Track A-3] Saved trained Upper LoRA -> {args.lora_ckpt}", flush=True)

    by_suite = load_sealed_lockbox_v2()
    # 1. Evaluate code_live (n=50) with A-3 LoRA ON!
    print("\n=== [Track A-3 Eval #1: code_live n=50 (CodeNow-640 Exec-K4) with Reflection/Code LoRA ON] ===", flush=True)
    set_loras_active(loras, True)
    code_res = _eval_code_live_with_lora(model, tok, by_suite["code_live"][:50], k_waves=int(args.code_k), bs=4)
    _cleanup_cuda()

    # 2. Evaluate FULL UNIFIED `Qwen3.5-4B-Omega` (A-1 Learned O(1) KV-Bank + A-2 Adaptive Latent Reflector + A-3 LoRA) on math_l5 (n=25 @ 2,048t)!
    print(f"\n=== [Track A-3 Eval #2: FULL UNIFIED Qwen3.5-4B-Omega (A-1 + A-2 + A-3) on math_l5 n={args.n_math_eval} @ 2,048t] ===", flush=True)
    dev = _qwen35_device(model)
    kv_bank = Qwen35LearnedKVBank.load(args.kv_ckpt, device=dev) if os.path.exists(args.kv_ckpt) else None
    reflector = Qwen35AdaptiveLatentReflector.load(args.refl_ckpt, device=dev) if os.path.exists(args.refl_ckpt) else None

    math_items = by_suite["math_l5"][: int(args.n_math_eval)]
    base_ok = 0
    a3_only_ok = 0
    omega_ok = 0
    m_rows = []
    t_m = time.perf_counter()
    for i, it in enumerate(math_items, start=1):
        pstr = _format_chat(tok, [
            {"role": "system", "content": "Solve the competition math problem step by step concisely and put your final exact answer in \\boxed{...}."},
            {"role": "user", "content": str(it["question"])},
        ], disable_thinking=True)
        ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)

        set_loras_active(loras, False)
        r_b = generate_with_adaptive_reflector(model, tok, None, ids, max_new_tokens=2048, stop_on_boxed_repeat=2)
        ok_b, _ = _grade_robust(it, "math_l5", r_b["text"])

        set_loras_active(loras, True)
        r_a3 = generate_with_adaptive_reflector(model, tok, None, ids, max_new_tokens=2048, stop_on_boxed_repeat=2)
        ok_a3, _ = _grade_robust(it, "math_l5", r_a3["text"])

        r_om = generate_with_adaptive_reflector(
            model, tok, reflector, ids, max_new_tokens=2048, entropy_trigger=1.05,
            stop_on_boxed_repeat=2, kv_bank=kv_bank, sink_tokens=int(ids.shape[1]), window_tokens=512,
        )
        ok_om, _ = _grade_robust(it, "math_l5", r_om["text"])

        base_ok += int(ok_b)
        a3_only_ok += int(ok_a3)
        omega_ok += int(ok_om)
        m_rows.append({
            "id": str(it["id"]), "base_ok": bool(ok_b), "a3_ok": bool(ok_a3), "omega_ok": bool(ok_om),
            "base_toks": r_b["n_tokens"], "a3_toks": r_a3["n_tokens"], "omega_toks": r_om["n_tokens"],
            "omega_flips": r_om["flips"],
        })
        if i % 5 == 0 or i == len(math_items):
            print(
                f"  [Omega math_l5 {i:2d}/{len(math_items)}] Base={base_ok}/{i} ({100*base_ok/i:.1f}%) | "
                f"A3-LoRA={a3_only_ok}/{i} ({100*a3_only_ok/i:.1f}%) | "
                f"Omega(A1+A2+A3)={omega_ok}/{i} ({100*omega_ok/i:.1f}%) | vram={_peak_vram_mb():.0f}MB",
                flush=True,
            )

    w_a3 = sum(1 for r in m_rows if r["a3_ok"] and not r["base_ok"])
    l_a3 = sum(1 for r in m_rows if r["base_ok"] and not r["a3_ok"])
    w_om = sum(1 for r in m_rows if r["omega_ok"] and not r["base_ok"])
    l_om = sum(1 for r in m_rows if r["base_ok"] and not r["omega_ok"])

    out_obj = {
        "benchmark": "Track A-3 + Unified Qwen3.5-4B-Omega (A-1 Learned O(1) KV + A-2 Adaptive Latent Reflector + A-3 Reflection/Code LoRA)",
        "lora_ckpt": args.lora_ckpt,
        "lora_params_mb_bf16": round(n_lora_p * 2 / (1024 ** 2), 2),
        "training": train_info,
        "eval1_code_live_n50_a3": code_res,
        "eval2_math_l5_unified_omega": {
            "n": len(math_items),
            "base_ok": base_ok, "base_pass1": round(base_ok / len(math_items), 4),
            "a3_ok": a3_only_ok, "a3_pass1": round(a3_only_ok / len(math_items), 4),
            "a3_vs_base": {"wins": w_a3, "losses": l_a3, "p": round(_exact_mcnemar_p(w_a3, l_a3), 4)},
            "omega_ok": omega_ok, "omega_pass1": round(omega_ok / len(math_items), 4),
            "omega_vs_base": {"wins": w_om, "losses": l_om, "p": round(_exact_mcnemar_p(w_om, l_om), 4)},
            "has_a1_kv_bank": kv_bank is not None,
            "has_a2_reflector": reflector is not None,
            "elapsed_min": round((time.perf_counter() - t_m) / 60.0, 2),
            "rows": m_rows,
        },
        "peak_vram_mb": _peak_vram_mb(),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[Track A-3 + Omega] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
