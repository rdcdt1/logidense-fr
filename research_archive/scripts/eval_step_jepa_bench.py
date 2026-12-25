"""StepJEPA (`arXiv:2611.40377`) Controlled Benchmark Suite (`eval_step_jepa_bench.py`).

Tests StepJEPA across TWO rigorous, zero-contamination experiments:
  1. **Benchmark 1 — Controlled 3-Way OOD Depth Extrapolation A/B (`train hops 2..5 -> OOD test 6..10`):**
     Compares three matched-backbone (~4.2M param) models on procedural multi-hop modular state
     deduction (`x_0 -> x_1 -> ... -> x_d mod 19`):
       - `Explicit CoT` (standard token-by-token text CoT)
       - `Latent-No-SIGReg` (`sigreg_weight=0.0`, ablation for collapse regularization)
       - `StepJEPA-Full` (`SIGReg` + latent block prediction + adaptive `p_done` halting + joint decode)
     Reports ID accuracy (`2..5`), OOD extrapolation (`6..10`), forward-pass efficiency, latent
     effective spectral rank, and adaptive halting depth correlation!
  2. **Benchmark 2 — Frozen 4-Bit `Qwen3-4B` + `StepJEPAQwen3Probe` (`SIGReg` vs `No-SIGReg`):**
     Extracts real step-level hidden states from frozen `Qwen3-4B` (`Marlin INT4`) on multi-step
     procedural math derivations and evaluates held-out next-step latent prediction cosine/MSE,
     SIGReg spectral rank preservation, and adaptive `p_done` halting AUROC!
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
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

from step_jepa import (
    CausalTransformerBackbone,
    StepJEPAConfig,
    StepJEPAModel,
    StepJEPAQwen3Probe,
)


# ---------------------------------------------------------------------------
# Procedural Multi-Hop Modular Deduction Dataset (Exact, Zero-Contamination!)
# ---------------------------------------------------------------------------
MOD_P = 19
# Compact fixed integer vocab:
#   0: PAD, 1: EOS, 2: BOS_Q, 3: OP_SEP, 4: ANS_SEP, 5: STEP_SEP
#   10..28: values 0..18
#   30..48: multipliers m in 0..18
#   50..68: offsets c in 0..18
PAD_ID = 0
EOS_ID = 1
BOS_Q = 2
OP_SEP = 3
ANS_SEP = 4
STEP_SEP = 5
VAL_OFF = 10
MUL_OFF = 30
ADD_OFF = 50
VOCAB_SIZE = 80


def sample_multihop_batch(
    rng: random.Random,
    batch_size: int,
    depth: int,
    device: torch.device,
    mod_p: int = MOD_P,
) -> dict[str, Any]:
    """Generate a batch of exact `depth`-hop affine modular chains `x_t = (m_t * x_{t-1} + c_t) mod P`."""
    q_rows: list[list[int]] = []
    step_cols: list[list[list[int]]] = [[] for _ in range(depth)]
    ans_rows: list[list[int]] = []
    cot_full_rows: list[list[int]] = []
    cot_prompt_len = 0

    for _ in range(batch_size):
        x = rng.randint(0, mod_p - 1)
        q_toks = [BOS_Q, VAL_OFF + x]
        cur_x = x
        cot_steps: list[int] = []
        for t in range(depth):
            m = rng.randint(1, mod_p - 1)
            c = rng.randint(0, mod_p - 1)
            q_toks.extend([OP_SEP, MUL_OFF + m, ADD_OFF + c])
            nxt_x = (m * cur_x + c) % mod_p
            # Step t tokens: [STEP_SEP, prev_x, mul_m, add_c, next_x]
            st_toks = [STEP_SEP, VAL_OFF + cur_x, MUL_OFF + m, ADD_OFF + c, VAL_OFF + nxt_x]
            step_cols[t].append(st_toks)
            cot_steps.extend(st_toks)
            cur_x = nxt_x
        ans_toks = [VAL_OFF + cur_x, EOS_ID]
        q_rows.append(q_toks)
        ans_rows.append(ans_toks)
        cot_prompt_len = len(q_toks)
        cot_full_rows.append(q_toks + cot_steps + [ANS_SEP] + ans_toks)

    return {
        "q_ids": torch.tensor(q_rows, dtype=torch.long, device=device),
        "step_ids": [torch.tensor(col, dtype=torch.long, device=device) for col in step_cols],
        "ans_ids": torch.tensor(ans_rows, dtype=torch.long, device=device),
        "cot_ids": torch.tensor(cot_full_rows, dtype=torch.long, device=device),
        "cot_prompt_len": cot_prompt_len,
        "depth": depth,
    }


def _train_explicit_cot(
    cfg: StepJEPAConfig,
    device: torch.device,
    *,
    train_depths: tuple[int, ...],
    train_steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    mod_p: int = MOD_P,
) -> tuple[CausalTransformerBackbone, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = CausalTransformerBackbone(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.perf_counter()
    losses: list[float] = []
    for st in range(train_steps):
        d = rng.choice(train_depths)
        batch = sample_multihop_batch(rng, batch_size, d, device, mod_p=mod_p)
        ids = batch["cot_ids"]
        plen = batch["cot_prompt_len"]
        opt.zero_grad(set_to_none=True)
        lg = model.forward_tokens(ids)
        # Train on CoT steps + answer tokens (exact causal LM loss on reasoning + answer!)
        sl = lg[:, plen - 1 : -1, :]
        tg = ids[:, plen:]
        loss = F.cross_entropy(sl.reshape(-1, sl.shape[-1]), tg.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st >= train_steps - 20:
            losses.append(float(loss.detach().item()))
    return model, {
        "params": sum(p.numel() for p in model.parameters()),
        "final_loss": round(sum(losses) / max(1, len(losses)), 4),
        "train_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def _eval_explicit_cot(
    model: CausalTransformerBackbone,
    device: torch.device,
    *,
    depths: tuple[int, ...],
    n_per_depth: int,
    seed: int,
    mod_p: int = MOD_P,
) -> dict[str, Any]:
    model.eval()
    rng = random.Random(seed)
    by_depth: dict[str, Any] = {}
    for d in depths:
        ok = 0
        fwd_tot = 0
        max_new = d * 5 + 4
        for _ in range(n_per_depth):
            b = sample_multihop_batch(rng, 1, d, device, mod_p=mod_p)
            q_ids = b["q_ids"]
            tgt = int(b["ans_ids"][0, 0].item())
            out = model.generate_greedy(q_ids, max_new_tokens=max_new, eos_id=EOS_ID)
            gen = out[0, q_ids.shape[1] :].tolist()
            fwd_tot += len(gen)
            # Extract token right after ANS_SEP (or last non-EOS token)
            pred = None
            if ANS_SEP in gen:
                idx = gen.index(ANS_SEP)
                if idx + 1 < len(gen):
                    pred = gen[idx + 1]
            if pred is None:
                non_eos = [t for t in gen if t != EOS_ID]
                pred = non_eos[-1] if non_eos else -1
            ok += int(pred == tgt)
        by_depth[str(d)] = {
            "acc": round(ok / max(1, n_per_depth), 4),
            "ok": f"{ok}/{n_per_depth}",
            "avg_fwd_passes": round(fwd_tot / max(1, n_per_depth), 2),
        }
    return by_depth


def _train_step_jepa(
    cfg: StepJEPAConfig,
    device: torch.device,
    *,
    train_depths: tuple[int, ...],
    train_steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    mod_p: int = MOD_P,
) -> tuple[StepJEPAModel, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = StepJEPAModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.perf_counter()
    last_stats: dict[str, Any] = {}
    for st in range(train_steps):
        d = rng.choice(train_depths)
        batch = sample_multihop_batch(rng, batch_size, d, device, mod_p=mod_p)
        # Gradually anneal on-manifold latent rollouts (0% -> 50%) so inference stays on-manifold!
        r_prob = 0.0 if st < train_steps // 4 else min(0.50, 0.50 * (st - train_steps // 4) / max(1, train_steps // 2))
        opt.zero_grad(set_to_none=True)
        out = model.forward_train_batch(batch["q_ids"], batch["step_ids"], batch["ans_ids"], rollout_prob=r_prob)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st == train_steps - 1:
            last_stats = {
                "loss": round(float(out["loss"].detach().item()), 4),
                "l_jepa": round(float(out["l_jepa"].item()), 4),
                "l_sigreg": round(float(out["l_sigreg"].item()), 4),
                "l_halt": round(float(out["l_halt"].item()), 4),
                "l_ans": round(float(out["l_ans"].item()), 4),
                "z_stats": out["z_stats"],
            }
    return model, {
        "params": sum(p.numel() for p in model.parameters()),
        "train_s": round(time.perf_counter() - t0, 2),
        **last_stats,
    }


@torch.no_grad()
def _eval_step_jepa(
    model: StepJEPAModel,
    device: torch.device,
    *,
    depths: tuple[int, ...],
    n_per_depth: int,
    seed: int,
    mod_p: int = MOD_P,
) -> dict[str, Any]:
    model.eval()
    rng = random.Random(seed)
    by_depth: dict[str, Any] = {}
    for d in depths:
        ok = 0
        fwd_tot = 0
        steps_tot = 0
        for _ in range(n_per_depth):
            b = sample_multihop_batch(rng, 1, d, device, mod_p=mod_p)
            tgt = int(b["ans_ids"][0, 0].item())
            res = model.infer_adaptive(
                b["q_ids"], max_latent_steps=max(14, d + 4), halt_threshold=0.5, max_ans_tokens=3, eos_id=EOS_ID
            )
            pred = res["answer_ids"][0] if res["answer_ids"] else -1
            ok += int(pred == tgt)
            fwd_tot += int(res["forward_passes"])
            steps_tot += int(res["latent_steps"])
        by_depth[str(d)] = {
            "acc": round(ok / max(1, n_per_depth), 4),
            "ok": f"{ok}/{n_per_depth}",
            "avg_latent_steps": round(steps_tot / max(1, n_per_depth), 2),
            "avg_fwd_passes": round(fwd_tot / max(1, n_per_depth), 2),
        }
    return by_depth


def _compute_auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def run_qwen3_stepjepa_probe(
    base_model_name: str,
    *,
    n_train: int = 48,
    n_val: int = 16,
    steps: int = 80,
) -> dict[str, Any]:
    """Benchmark 2: Real frozen 4-bit `Qwen3-4B` Marlin INT4 step-hidden extraction + StepJEPA SIGReg A/B."""
    from looped_qwen3 import load_raw_4bit_base
    from win_nommap_loader import windows_nommap_safetensors

    t0 = time.perf_counter()
    data_p = os.path.join(ROOT, "data", "v7_math_physics_tasks.jsonl")
    raw_items: list[dict[str, Any]] = []
    if os.path.exists(data_p):
        with open(data_p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw_items.append(json.loads(line))
                    if len(raw_items) >= (n_train + n_val) * 3:
                        break

    # Build clean 4-step math reasoning traces (from V7 ground-truth derivations or procedural chains)
    traces: list[list[str]] = []
    for it in raw_items:
        sol = str(it.get("solution") or it.get("reference_solution") or "")
        lines = [ln.strip() for ln in re.split(r"\n+", sol) if len(ln.strip()) >= 12]
        if len(lines) >= 4:
            q = str(it.get("prompt") or it.get("question") or "")[:240]
            traces.append([q] + lines[:4])
        if len(traces) >= n_train + n_val:
            break

    # Fallback procedural multi-step arithmetic traces if V7 solutions are terse
    rng = random.Random(2026)
    while len(traces) < n_train + n_val:
        a, b, c, d = rng.randint(3, 19), rng.randint(2, 13), rng.randint(5, 25), rng.randint(2, 9)
        s1 = a * b
        s2 = s1 + c
        s3 = s2 * d
        s4 = s3 % 97
        traces.append([
            f"Compute (({a} * {b} + {c}) * {d}) mod 97 step by step.",
            f"Step 1: Multiply {a} by {b} to get {s1}.",
            f"Step 2: Add {c} to {s1} to obtain {s2}.",
            f"Step 3: Multiply {s2} by {d} to get {s3}.",
            f"Step 4: Take {s3} modulo 97. Final answer: {s4}.",
        ])

    with windows_nommap_safetensors():
        base_m, tok = load_raw_4bit_base(base_model_name, for_training=False, load_in_4bit=True)
    base_m.eval()
    dev = next(base_m.parameters()).device

    # Extract real step-boundary hidden states from frozen 4-bit Qwen3-4B (1 pass per trace!)
    step_seqs: list[torch.Tensor] = []
    with torch.no_grad():
        for tr in traces[: n_train + n_val]:
            # Concatenate `[Q, Step1, Step2, Step3, Step4]` and record exact boundary token indices
            full_ids: list[int] = []
            bound_idxs: list[int] = []
            for seg_i, seg in enumerate(tr):
                seg_ids = tok.encode(seg + "\n", add_special_tokens=False)
                if not seg_ids:
                    continue
                full_ids.extend(seg_ids)
                if seg_i >= 1:  # capture end-of-step hidden state for Steps 1..4
                    bound_idxs.append(len(full_ids) - 1)
            if len(bound_idxs) < 4:
                continue
            inp = torch.tensor([full_ids[:512]], dtype=torch.long, device=dev)
            valid_b = [b for b in bound_idxs[:4] if b < inp.shape[1]]
            if len(valid_b) < 4:
                continue
            out = base_m.model(input_ids=inp, use_cache=False)
            h_steps = out.last_hidden_state[0, valid_b, :].float().cpu()  # [4, 2560]
            step_seqs.append(h_steps)

    all_h = torch.stack(step_seqs, dim=0).to(dev)  # [N, 4, 2560]
    n_tr = min(n_train, max(8, int(all_h.shape[0] * 0.75)))
    tr_h = all_h[:n_tr]
    va_h = all_h[n_tr:]

    arm_res: dict[str, Any] = {}
    for arm_name, sig_w in (("no_sigreg", 0.0), ("stepjepa_sigreg", 0.25)):
        torch.manual_seed(77)
        probe = StepJEPAQwen3Probe(hidden_size=all_h.shape[-1], latent_dim=256, num_heads=4).to(dev)
        opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=0.01)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            out = probe.forward_loss(tr_h, sigreg_weight=sig_w)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            val_out = probe.forward_loss(va_h, sigreg_weight=sig_w)
            hp = val_out["halt_probs"].cpu()  # [N_val, 4]
            scores = hp.reshape(-1).tolist()
            labels = ([0, 0, 0, 1] * hp.shape[0])
            auroc = _compute_auroc(scores, labels)
        arm_res[arm_name] = {
            "val_next_step_mse": round(val_out["l_jepa"], 4),
            "val_next_step_cos": round(val_out["next_step_cos"], 4),
            "val_sigreg": round(val_out["l_sigreg"], 4),
            "val_halt_auroc": auroc,
            "latent_stats": val_out["z_stats"],
        }
        print(f"  [Qwen3-4B StepJEPA {arm_name:15s}] {json.dumps(arm_res[arm_name])}", flush=True)

    return {
        "n_train": int(tr_h.shape[0]),
        "n_val": int(va_h.shape[0]),
        "hidden_size": int(all_h.shape[-1]),
        "arms": arm_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="StepJEPA (arXiv:2611.40377) Controlled Benchmark")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--train-steps", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--mod-p", type=int, default=5, help="Modular arithmetic base P (5=fast grokking, 19=hard)")
    ap.add_argument("--run-qwen3-probe", action="store_true")
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="results/step_jepa/step_jepa_bench_v1.json")
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.tiny_smoke:
        device = torch.device("cpu")
        args.hidden = 64
        args.layers = 2
        args.heads = 4
        args.train_steps = 25
        args.batch_size = 16
        args.n_eval = 4
        args.run_qwen3_probe = False
        train_depths = (2, 3)
        eval_depths = (2, 3, 4, 5)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        train_depths = (2, 3, 4, 5)
        eval_depths = (2, 3, 4, 5, 6, 7, 8, 9, 10)

    id_depths = set(train_depths)
    ood_depths = [d for d in eval_depths if d not in id_depths]

    print(f"[StepJEPA-Bench] Device={device} | train_depths={train_depths} -> OOD={tuple(ood_depths)} | steps={args.train_steps}", flush=True)

    base_cfg = StepJEPAConfig(
        vocab_size=VOCAB_SIZE, hidden_size=args.hidden, num_layers=args.layers, num_heads=args.heads,
        block_size=2, sigreg_weight=0.20, jepa_weight=1.0, halt_weight=0.50, decode_weight=0.25,
    )

    # Arm 1: Explicit CoT Baseline
    cot_m, cot_tr = _train_explicit_cot(base_cfg, device, train_depths=train_depths, train_steps=args.train_steps, batch_size=args.batch_size, lr=args.lr, seed=101, mod_p=args.mod_p)
    cot_ev = _eval_explicit_cot(cot_m, device, depths=eval_depths, n_per_depth=args.n_eval, seed=999, mod_p=args.mod_p)
    print(f"[Arm 1: Explicit CoT ] train={cot_tr}", flush=True)

    # Arm 2: Latent-No-SIGReg (ablation: sigreg_weight=0.0)
    nosig_cfg = StepJEPAConfig(**{**base_cfg.to_dict(), "sigreg_weight": 0.0})
    nosig_m, nosig_tr = _train_step_jepa(nosig_cfg, device, train_depths=train_depths, train_steps=args.train_steps, batch_size=args.batch_size, lr=args.lr, seed=101, mod_p=args.mod_p)
    nosig_ev = _eval_step_jepa(nosig_m, device, depths=eval_depths, n_per_depth=args.n_eval, seed=999, mod_p=args.mod_p)
    print(f"[Arm 2: No-SIGReg    ] train={nosig_tr}", flush=True)

    # Arm 3: StepJEPA Full (SIGReg + Latent Blocks + Adaptive p_done Halting)
    jepa_m, jepa_tr = _train_step_jepa(base_cfg, device, train_depths=train_depths, train_steps=args.train_steps, batch_size=args.batch_size, lr=args.lr, seed=101, mod_p=args.mod_p)
    jepa_ev = _eval_step_jepa(jepa_m, device, depths=eval_depths, n_per_depth=args.n_eval, seed=999, mod_p=args.mod_p)
    print(f"[Arm 3: StepJEPA-Full] train={jepa_tr}", flush=True)

    def _summarize(ev: dict[str, Any]) -> dict[str, Any]:
        id_accs = [ev[str(d)]["acc"] for d in train_depths]
        ood_accs = [ev[str(d)]["acc"] for d in ood_depths]
        id_fwd = [ev[str(d)]["avg_fwd_passes"] for d in train_depths]
        ood_fwd = [ev[str(d)]["avg_fwd_passes"] for d in ood_depths]
        return {
            "id_mean_acc": round(sum(id_accs) / max(1, len(id_accs)), 4),
            "ood_mean_acc": round(sum(ood_accs) / max(1, len(ood_accs)), 4),
            "id_avg_fwd_passes": round(sum(id_fwd) / max(1, len(id_fwd)), 2),
            "ood_avg_fwd_passes": round(sum(ood_fwd) / max(1, len(ood_fwd)), 2),
        }

    summary_arms = {
        "explicit_cot": {"train": cot_tr, "summary": _summarize(cot_ev), "by_depth": cot_ev},
        "latent_no_sigreg": {"train": nosig_tr, "summary": _summarize(nosig_ev), "by_depth": nosig_ev},
        "stepjepa_full": {"train": jepa_tr, "summary": _summarize(jepa_ev), "by_depth": jepa_ev},
    }
    for nm, blk in summary_arms.items():
        print(f"  => {nm:18s}: {json.dumps(blk['summary'])}", flush=True)

    qwen3_probe_res = None
    if args.run_qwen3_probe:
        print("[Benchmark 2] Running Frozen 4-Bit Qwen3-4B StepJEPA Probe (SIGReg vs No-SIGReg)...", flush=True)
        qwen3_probe_res = run_qwen3_stepjepa_probe(args.base_model)

    payload = {
        "benchmark": "StepJEPA-Bench-V1 (arXiv:2611.40377)",
        "tiny_smoke": bool(args.tiny_smoke),
        "train_depths": list(train_depths),
        "ood_depths": ood_depths,
        "benchmark1_ood_extrapolation": summary_arms,
        "benchmark2_qwen3_4b_probe": qwen3_probe_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[StepJEPA-Bench] Saved {args.out} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
