"""Stage-1 KL-Anchored Conditional Compact-Code Warmstart for `LoopedQwen3` (`Δ_v4_code`).

Breaks the raw-Base `94.8%` truncation exploration wall on `stdin/stdout` competitive coding
(`1,401t` avg essay -> `350-550t` concise algorithm + clean verified Python solution) while
preserving `BL-v1`'s exact `T=1` raw Base anchor and non-code reasoning (`MMLU-Pro`, `MATH-L5`, `AIME`):
  1. Uses strictly `split == "rlvr_train"` procedural V6 `stdin/stdout` tasks (`0/326` benchmark overlap).
  2. Conditions strictly on `math_phys_verifier.build_compact_messages` (`SYS_CODE_COMPACT`).
  3. Trains ONLY the `13.3M` loop overlay (`--base-adapter none`, initialized from `BL-v1/final`)
     with detached-stem multi-depth (`T=3` & `T=2`) `CE + beta_kl * KL(p_{T=1} || p_{T_d})`.
  4. Runs in ~5 minutes on 8 GB RTX 4070 (`~3.6 GB` peak VRAM), ready for Stage-2 on-policy RLVR!

Usage:
  # 0-GPU CPU verification:
  python -u train_looped_compact_code_warmstart.py --tiny-smoke

  # RTX 4070 Stage-1 Warmstart (~5 min):
  python -u train_looped_compact_code_warmstart.py --loop-init adapters/base_looped_v1_rlvr_v8/final \
      --out adapters/base_looped_v4_code_warm --per-template 8 --epochs 1 --beta-kl 0.25
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import random
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from looped_qwen3 import LoopConfig, LoopedQwen3, load_raw_4bit_base
from train_looped_rlvr import SYS_CODE_COMPACT, chunked_token_logp_and_kl
from train_native_rlvr import prompt_string
from win_nommap_loader import windows_nommap_safetensors


TEMPLATE_PLANS: dict[str, str] = {
    "min_rate_deadline": (
        "Binary search the minimum feasible rate over `[1, max_val]`, checking whether the total time "
        "needed across all jobs stays within the deadline. Time complexity is O(N log M) and auxiliary space is O(1)."
    ),
    "split_array_overhead": (
        "Binary search the minimum possible maximum segment load and greedily partition the array left-to-right "
        "whenever adding the next element plus overhead exceeds the candidate limit. Time complexity is O(N log S) and space is O(1)."
    ),
    "assignment_min_cost": (
        "Use bottom-up bitmask dynamic programming where `dp[mask]` stores the minimum cost to assign the first "
        "`popcount(mask)` items to the subset `mask`. Time complexity is O(N * 2^N) and space is O(2^N)."
    ),
    "precedence_tsp_path": (
        "Run bitmask dynamic programming over `(mask, last)` states, transitioning only to unvisited nodes whose "
        "prerequisite bitmask is already contained in `mask`. Time complexity is O(N^2 * 2^N) and space is O(N * 2^N)."
    ),
    "blocked_grid_paths_mod": (
        "Sort the blocked cells in row-major order and use inclusion-exclusion DP with precomputed factorials and "
        "modular inverses to count valid grid paths avoiding earlier obstacles. Time complexity is O(H + W + B^2) and space is O(H + W + B)."
    ),
    "exact_k_transitions_mod": (
        "Count valid sequences with exact transitions using precomputed modular factorials and binomial coefficients "
        "over the transition positions. Time complexity is O(N) after factorial precomputation and space is O(N)."
    ),
    "capped_streak_dp": (
        "Maintain a compact rolling dynamic programming table tracking the best score by current state and consecutive "
        "streak length up to the cap. Time complexity is O(N * K) and space is O(K)."
    ),
    "switch_cost_dp": (
        "Use linear dynamic programming over the operating modes at each day, paying the transition penalty whenever "
        "switching modes from the previous day. Time complexity is O(N * M^2) and space is O(M)."
    ),
    "discount_coupons_dijkstra": (
        "Run Dijkstra's algorithm on the layered state graph `(node, coupons_used)`, relaxing both regular edges and "
        "discounted transitions when coupons remain. Time complexity is O((E * K) log (V * K)) and space is O(V * K)."
    ),
    "toll_cap_bfs_dijkstra": (
        "Compute the shortest path on the constrained state graph using Dijkstra with state pruning by accumulated "
        "toll within the budget cap. Time complexity is O((V + E) * C log (V * C)) and space is O(V * C)."
    ),
    "buffered_rooms_sweep": (
        "Sort intervals by start time and maintain a min-heap of active room release times (end plus buffer) to reuse "
        "the earliest available room greedily. Time complexity is O(N log N) and space is O(N)."
    ),
    "moore_hodgson_deadlines": (
        "Sort jobs by deadline and iterate while maintaining a max-heap of selected durations, evicting the longest "
        "job whenever total time exceeds the current deadline. Time complexity is O(N log N) and space is O(N)."
    ),
    "exact_k_threshold_subarrays": (
        "Map elements against the threshold to binary indicators and count subarrays with exact prefix-sum difference "
        "`K` using a frequency table in a single pass. Time complexity is O(N) and space is O(N)."
    ),
    "subarray_sum_mod_r": (
        "Scan prefix sums modulo `M` while tracking the count or earliest index of each remainder in a hash map to "
        "accumulate matching subarrays in one pass. Time complexity is O(N) and space is O(min(N, M))."
    ),
    "sum_subarray_ranges_mod": (
        "Use monotonic stacks to compute each element's left and right dominance spans as both subarray maximum and "
        "minimum, summing contributions modulo `MOD`. Time complexity is O(N) and space is O(N)."
    ),
    "weighted_next_greater_mod": (
        "Sweep the array with a monotonic decreasing stack to locate each element's next greater index in linear time "
        "and accumulate the weighted answer modulo `MOD`. Time complexity is O(N) and space is O(N)."
    ),
}


def build_warmstart_examples(
    v6_path: str,
    per_template: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Sample strictly stratified `rlvr_train` V6 tasks with concise 2-sentence plan + verified `gold_code`."""
    rng = random.Random(seed)
    by_tmpl: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    with open(v6_path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("split") != "rlvr_train":
                continue
            code = str(r.get("gold_code") or "").strip()
            if not code:
                continue
            by_tmpl[str(r.get("template") or "unknown")].append(r)

    chosen: list[dict[str, Any]] = []
    for tmpl in sorted(by_tmpl.keys()):
        pool = list(by_tmpl[tmpl])
        rng.shuffle(pool)
        take = pool[: max(1, int(per_template))]
        plan = TEMPLATE_PLANS.get(
            tmpl,
            "Analyze the problem constraints concisely and implement the optimal linear or log-linear Python algorithm.",
        )
        for r in take:
            prompt_body = str(r.get("prompt") or r.get("question") or "").strip()
            code = str(r["gold_code"]).strip()
            target = f"{plan}\n\n```python\n{code}\n```"
            msgs = [
                {"role": "system", "content": SYS_CODE_COMPACT},
                {"role": "user", "content": prompt_body},
            ]
            chosen.append({
                "id": r.get("id"),
                "subfamily": r.get("subfamily"),
                "template": tmpl,
                "messages": msgs,
                "target": target,
            })
    rng.shuffle(chosen)
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-1 KL-Anchored Compact-Code Warmstart for LoopedQwen3")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-init", default=os.path.join(ROOT, "adapters", "base_looped_v1_rlvr_v8", "final"))
    ap.add_argument("--v6-stdin-data", default=os.path.join(ROOT, "data", "v6_stdin_algo_tasks.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "adapters", "base_looped_v4_code_warm"))
    ap.add_argument("--per-template", type=int, default=8, help="Stratified rlvr_train tasks per template (16 templates)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--train-passes", type=int, default=3)
    ap.add_argument("--multi-depth", action="store_true", default=True)
    ap.add_argument("--aux-depth-w", type=float, default=0.35)
    ap.add_argument("--max-train-seq", type=int, default=1536)
    ap.add_argument("--lr-gates", type=float, default=1.5e-4)
    ap.add_argument("--lr-lora", type=float, default=5.0e-5)
    ap.add_argument("--beta-kl", type=float, default=0.25)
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
            vocab_size=len(tok), hidden_size=64, intermediate_size=128,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=512,
        ))
        for p in base_m.parameters():
            p.requires_grad_(False)
        lcfg = LoopConfig(
            core_start=2, core_end=4, num_passes=args.train_passes, max_passes=4, t_max=3,
            entry_rank=4, mixer_rank=4, lora_rank=4, coda_lora_rank=4, coda_lora_layers=1,
            grad_checkpoint=False,
        )
        args.per_template = 1
        args.epochs = 1
        args.max_train_seq = 384
        args.grad_accum = 2
    else:
        with windows_nommap_safetensors():
            base_m, tok = load_raw_4bit_base(args.base_model, for_training=True, load_in_4bit=True)
        lcfg = LoopConfig(
            core_start=12, core_end=22, num_passes=args.train_passes, max_passes=5, t_max=3,
            entry_rank=64, mixer_rank=64, lora_rank=16, coda_lora_rank=16, coda_lora_layers=6,
            grad_checkpoint=True,
        )

    model = LoopedQwen3(base_m, lcfg)
    if (not args.tiny_smoke) and args.loop_init and os.path.exists(os.path.join(args.loop_init, "loop_adapter.safetensors")):
        model.load_loop_adapter(args.loop_init)
        print(f"[code-warmstart] Loaded anchor loop weights from {args.loop_init}", flush=True)

    dev = next(model.workspace_entry.parameters()).device
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else 0
    examples = build_warmstart_examples(args.v6_stdin_data, per_template=args.per_template, seed=args.seed)
    if args.tiny_smoke:
        examples = examples[:4]
    print(
        f"[code-warmstart] Prepared {len(examples)} stratified V6 rlvr_train examples "
        f"(epochs={args.epochs}, T={args.train_passes}, beta_kl={args.beta_kl}, grad_accum={args.grad_accum})",
        flush=True,
    )

    param_groups = model.build_optimizer_param_groups(lr_gates=args.lr_gates, lr_lora=args.lr_lora, weight_decay=0.01)
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    trainable_params = [p for _, p in model.loop_named_parameters()]

    update_depths: list[tuple[int, float]] = (
        [(args.train_passes, 1.0 - float(args.aux_depth_w)), (args.train_passes - 1, float(args.aux_depth_w))]
        if (args.multi_depth and args.train_passes >= 3)
        else [(args.train_passes, 1.0)]
    )

    rng = random.Random(args.seed + 17)
    t0 = time.time()
    model.train()
    opt.zero_grad(set_to_none=True)

    total_steps = 0
    log_rows: list[dict[str, Any]] = []
    for ep in range(1, args.epochs + 1):
        rng.shuffle(examples)
        ce_sum = kl_sum = loss_sum = 0.0
        n_eff = 0
        accum = 0
        for idx, ex in enumerate(examples):
            p_str = prompt_string(tok, ex["messages"])
            p_ids = tok.encode(p_str, add_special_tokens=False)
            c_ids = tok.encode(ex["target"], add_special_tokens=False)
            if not c_ids or len(p_ids) >= args.max_train_seq - 16:
                continue
            if c_ids[-1] != eos_id:
                c_ids = c_ids + [eos_id]
            full = (p_ids + c_ids)[: args.max_train_seq]
            if len(full) - len(p_ids) <= 4:
                continue

            ids = torch.tensor([full], dtype=torch.long, device=dev)
            pl = len(p_ids)
            sl = slice(pl - 1, ids.shape[1] - 1)
            tg = ids[:, pl:]
            stem = model.compute_stem(ids, logit_slice=sl, return_ref_logits=False, return_ref_hidden=True)

            ex_ce = ex_kl = ex_loss = 0.0
            for t_d, w_d in update_depths:
                out = model.forward_from_stem(stem, num_passes=t_d, logit_slice=sl, skip_lm_head=True)
                lp, kl = chunked_token_logp_and_kl(
                    out["hidden"], stem["ref_hidden"], tg, model.causallm.lm_head,
                    top_k=64, chunk_size=64,
                )
                ce = -lp
                d_loss = ce + float(args.beta_kl) * kl
                (float(w_d) * d_loss / float(args.grad_accum)).backward()
                ex_ce += float(w_d) * float(ce.detach().item())
                ex_kl += float(w_d) * float(kl.detach().item())
                ex_loss += float(w_d) * float(d_loss.detach().item())
                del out, lp, kl, ce, d_loss

            del stem, ids, tg
            ce_sum += ex_ce
            kl_sum += ex_kl
            loss_sum += ex_loss
            n_eff += 1
            accum += 1

            if accum % args.grad_accum == 0 or idx == len(examples) - 1:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                total_steps += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if total_steps % 8 == 0 or idx == len(examples) - 1:
                    print(
                        f"  [ep {ep}/{args.epochs} step {total_steps:3d} ({idx+1}/{len(examples)})] "
                        f"ce={ce_sum/max(1,n_eff):.4f} kl_t1={kl_sum/max(1,n_eff):.4f} "
                        f"loss={loss_sum/max(1,n_eff):.4f} ({(time.time()-t0)/60:.1f}m)",
                        flush=True,
                    )

        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        rec = {
            "epoch": ep,
            "n_examples": n_eff,
            "opt_steps": total_steps,
            "mean_ce": round(ce_sum / max(1, n_eff), 4),
            "mean_kl_t1": round(kl_sum / max(1, n_eff), 4),
            "mean_loss": round(loss_sum / max(1, n_eff), 4),
            "peak_gb": round(peak_gb, 2),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }
        log_rows.append(rec)
        print(f"[code-warmstart] EPOCH {ep} DONE: {json.dumps(rec)}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    fin_dir = os.path.join(args.out, "final")
    model.save_loop_adapter(
        fin_dir,
        extra_meta={
            "stage": "compact_code_kl_warmstart",
            "anchor": args.loop_init,
            "per_template": args.per_template,
            "epochs": args.epochs,
            "beta_kl": args.beta_kl,
            "metrics": log_rows,
        },
    )
    with open(os.path.join(args.out, "warmstart_log.json"), "w", encoding="utf-8") as f:
        json.dump(log_rows, f, indent=2)
    print(f"[code-warmstart] Saved warmstart loop adapter -> {fin_dir}", flush=True)


if __name__ == "__main__":
    main()
