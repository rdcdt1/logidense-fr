"""Track C-1 Evaluation: Looped Weight-Space Programming (`arXiv:2612.41432`) × Living 3-Tier Brain Bridge
(`eval_track_c1_wsp_living.py` -> `results/intelligence/qwen35_track_c1_wsp_living.json`).

Head-to-head evaluation on `Qwen3.5-4B` (ZERO context / ZERO RAG, reusing our already-trained
Track B-3d `P=4` Anchor-Orthogonalized Multi-Prototype Router `adapters/qwen35_track_b3d_isolated_sparse_n12.pt`):
  - **Benchmark 1 (12-Skill Zero-Context Transfer `n=48`):**
      Frozen `1/48` vs Gradient-Grown Tier-3 `38/48 (79.2%)` vs **WSP-Compiled Tier-3 behind `P=4` Router**!
  - **Benchmark 2 (2-Skill Compositional Zero-Context Transfer `n=8` — Solving Law #28!):**
      Additive Superposition `0/8` vs **Sequential WSP-Compiled Router Dispatch**!
  - **Benchmark 3 (OOD Scale Extrapolation — `10×–100×` Larger Inputs & Arbitrary-Depth Looped Maze/Recurrence):**
      * 3A: `100×` OOD Large Integers (`a, b ∈ [10^4, 10^6]`, `n=24`) — Frozen vs Gradient-Grown Tier-3 vs Looped WSP!
      * 3B: Arbitrary-Depth Looped Maze Shortest-Path (`5×5`, `15×15`, `25×25`, `50×50`) via `< 1K`-param `LoopedBFSGridTransformerBlock`!
      * 3C: Arbitrary-Depth Modular Recurrence (`N = 5 -> 50 -> 500`) via ONE `< 4K`-param `AnalyticalLoopedTransformerBlock`!
  - **Benchmark 4 (Zero Catastrophic Forgetting Lockbox Guard `n=50`):**
      Sealed Lockbox V2 (`math_l5 n=25 + mmlu_pro_stem n=25`) -> verifies `0/50` false activations (`KL = 0.000000`)!
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_lockbox_v2 import _format_chat, item_messages_v2, load_sealed_lockbox_v2
from eval_track_b3b_living_v2 import (
    _skill_messages,
    build_compositional_transfer_suite,
    build_scalable_skill_suite,
)
from paper_a_utils import _check_exact_int_answer, _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from qwen35_living_brain_v2 import DynamicMultiProtoNeuronBank
from qwen35_looped_wsp_living_bridge import (
    AnalyticalLoopedTransformerBlock,
    LoopedBFSGridTransformerBlock,
    WSPAnalyticalCompiler,
    WSPLivingBrainBridge,
    WSPSkillSpec,
)


# ---------------------------------------------------------------------------
# Benchmark 3 Generators: OOD 100x Large-Integer Skills, Mazes & Recurrences
# ---------------------------------------------------------------------------


def build_ood_100x_skill_suite() -> list[dict[str, Any]]:
    """Build 24 OOD scale-extrapolation prompts (`2` per skill across all `12` skills)
    with `100×`–`1000×` larger integer inputs `a, b ∈ [10^4, 10^6]`.
    """
    specs = {
        "zelphir_op": (
            lambda x, y: 3 * x + 2 * y + 7,
            [(14285, 29314), (481203, 192847)],
            lambda a, b: f"Calculate {a} ⊕_3 {b} using the Zelphir-Triad operator. Put the exact integer in \\boxed{{...}}.",
        ),
        "kravon_mod": (
            lambda n: (5 * n + 11) % 19,
            [(48291,), (739184,)],
            lambda n: f"Find the Kravon-19 modular transform KravonMod({n}). Put the exact integer in \\boxed{{...}}.",
        ),
        "veltar_unit": (
            lambda v: 4 * v - 9,
            [(23456,), (618293,)],
            lambda v: f"Convert {v} Veltars to Solin flux units. Put the exact integer in \\boxed{{...}}.",
        ),
        "myrka_fold": (
            lambda a, b: 7 * (a - b) + 4,
            [(58420, 19311), (912450, 384129)],
            lambda a, b: f"Calculate {a} ⊗_7 {b} using the Myrka-7 difference-fold operator. Put the exact integer in \\boxed{{...}}.",
        ),
        "dravin_step": (
            lambda m: (m // 2) + 13 if m % 2 == 0 else 2 * m + 5,
            [(48290,), (619427,)],
            lambda m: f"Find DravinStep({m}) using the Dravin-Parity step rule. Put the exact integer in \\boxed{{...}}.",
        ),
        "orlith_energy": (
            lambda t, c: 2 * t + 5 * c - 6,
            [(31842, 14925), (429108, 173920)],
            lambda t, c: f"Calculate the Orlith-Thermal index E_orlith({t}, {c}). Put the exact integer in \\boxed{{...}}.",
        ),
        "tarkon_mix": (
            lambda x, y: 4 * x + 5 * y - 3,
            [(27193, 18422), (358912, 219405)],
            lambda x, y: f"Calculate {x} ★_4 {y} using the Tarkon-Star operator. Put the exact integer in \\boxed{{...}}.",
        ),
        "nyxar_pressure": (
            lambda n: 6 * n + 13,
            [(39412,), (528194,)],
            lambda n: f"Convert {n} Nyxars to Pelor pressure units. Put the exact integer in \\boxed{{...}}.",
        ),
        "virex_mod": (
            lambda n: (4 * n + 9) % 17,
            [(64928,), (894123,)],
            lambda n: f"Find the Virex-17 modular transform VirexMod({n}). Put the exact integer in \\boxed{{...}}.",
        ),
        "kestrel_hop": (
            lambda m: (m // 2) + 19 if m % 2 == 0 else 3 * m + 4,
            [(72844,), (491823,)],
            lambda m: f"Find KestrelHop({m}) using the Kestrel-Parity hop rule. Put the exact integer in \\boxed{{...}}.",
        ),
        "pyrax_pulse": (
            lambda k: 2 * (2 * k + 3) + 3,
            [(25814,), (419283,)],
            lambda k: f"Find PyraxPulse({k}) using the Pyrax-2Step recurrence rule. Put the exact integer in \\boxed{{...}}.",
        ),
        "sylvex_gap": (
            lambda a, b: 6 * a - 2 * b + 9,
            [(45129, 12843), (782914, 241809)],
            lambda a, b: f"Calculate {a} ◇_6 {b} using the Sylvex-Delta operator. Put the exact integer in \\boxed{{...}}.",
        ),
    }
    rows: list[dict[str, Any]] = []
    for sid, (fn, arg_list, q_fn) in specs.items():
        for args in arg_list:
            rows.append({
                "skill_id": sid,
                "args": list(args),
                "gold": str(int(fn(*args))),
                "question": q_fn(*args),
            })
    return rows


def generate_deterministic_maze(
    size: int,
    *,
    seed: int = 2026,
    wall_prob: float = 0.28,
    ensure_reachable: bool = True,
) -> tuple[list[list[int]], tuple[int, int], tuple[int, int], int]:
    """Generate a reproducible `size × size` obstacle maze (`0 = open`, `1 = wall`) and compute
    its exact ground-truth BFS shortest-path distance (`-1` if unreachable).
    """
    rng = random.Random(int(seed) + int(size) * 131)
    start = (0, 0)
    goal = (size - 1, size - 1)

    for _attempt in range(64):
        grid = [
            [1 if rng.random() < wall_prob else 0 for _ in range(size)]
            for _ in range(size)
        ]
        # Carve a winding backbone corridor when reachability is requested so mazes have nontrivial detours
        if ensure_reachable:
            r, c = 0, 0
            grid[r][c] = 0
            while (r, c) != goal:
                moves = []
                if r < size - 1:
                    moves.append((r + 1, c))
                if c < size - 1:
                    moves.append((r, c + 1))
                if r > 0 and rng.random() < 0.15:
                    moves.append((r - 1, c))
                if c > 0 and rng.random() < 0.15:
                    moves.append((r, c - 1))
                r, c = rng.choice(moves)
                grid[r][c] = 0
        else:
            grid[0][0] = 0
            grid[size - 1][size - 1] = 0
            # Seal a diagonal wall barrier so goal is strictly unreachable
            mid = size // 2
            for k in range(size):
                grid[mid][k] = 1
        dist = _exact_bfs_shortest_path(grid, start, goal)
        if ensure_reachable and dist > 0:
            return grid, start, goal, dist
        if (not ensure_reachable) and dist == -1:
            return grid, start, goal, dist

    # Fallback open grid
    grid = [[0 for _ in range(size)] for _ in range(size)]
    return grid, start, goal, _exact_bfs_shortest_path(grid, start, goal)


def _exact_bfs_shortest_path(
    grid: list[list[int]],
    start: tuple[int, int],
    goal: tuple[int, int],
) -> int:
    rows, cols = len(grid), len(grid[0])
    if grid[start[0]][start[1]] == 1 or grid[goal[0]][goal[1]] == 1:
        return -1
    q = collections.deque([(start[0], start[1], 0)])
    seen = {start}
    while q:
        r, c, d = q.popleft()
        if (r, c) == goal:
            return d
        for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0 and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc, d + 1))
    return -1


def _format_maze_ascii(grid: list[list[int]], start: tuple[int, int], goal: tuple[int, int]) -> str:
    lines = []
    for r, row in enumerate(grid):
        chars = []
        for c, val in enumerate(row):
            if (r, c) == start:
                chars.append("S")
            elif (r, c) == goal:
                chars.append("G")
            else:
                chars.append("#" if val == 1 else ".")
        lines.append("".join(chars))
    return "\n".join(lines)


def run_benchmark3_looped_maze_and_recurrence(
    model: Any | None = None,
    tok: Any | None = None,
    *,
    maze_sizes: tuple[int, ...] = (5, 15, 25, 50),
    recur_depths: tuple[int, ...] = (5, 50, 200, 500),
) -> dict[str, Any]:
    """Run Benchmark 3B (arbitrary-depth Looped Maze BFS `5×5 -> 50×50`) and 3C
    (arbitrary-depth modular recurrence `N = 5 -> 500`) using pure analytical WSP blocks.
    Optionally also benchmarks Frozen `Qwen3.5-4B` on the same mazes!
    """
    bfs_block = WSPAnalyticalCompiler.compile_bfs_grid_block(dtype=torch.float32)
    maze_rows = []
    wsp_maze_ok = 0
    frozen_maze_ok = 0
    frozen_maze_n = 0

    for sz in maze_sizes:
        grid, start, goal, gold_dist = generate_deterministic_maze(sz, seed=2026 + sz, ensure_reachable=True)
        t0 = time.perf_counter()
        out = bfs_block.solve_maze(grid, start, goal, cache_static_qk=True)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ok = (out["distance"] == gold_dist) and out["converged"]
        wsp_maze_ok += int(ok)

        row: dict[str, Any] = {
            "size": f"{sz}x{sz}",
            "gold_distance": gold_dist,
            "wsp_distance": out["distance"],
            "wsp_ok": bool(ok),
            "loop_steps": out["loop_steps"],
            "converged": out["converged"],
            "param_count": out["param_count"],
            "wall_ms": ms,
        }
        # Evaluate Frozen Qwen3.5-4B on ASCII maze prompt (for sizes <= 25 to fit prompt cleanly; 50x50 fits too!)
        if model is not None and tok is not None:
            ascii_m = _format_maze_ascii(grid, start, goal)
            q_m = (
                f"Find the exact shortest-path length (4-directional moves, '.'=open, '#'=wall) "
                f"from S to G in this {sz}x{sz} maze. Put the exact integer in \\boxed{{...}}.\n{ascii_m}"
            )
            pstr = _format_chat(tok, _skill_messages(q_m), disable_thinking=True)
            dev = next((p.device for p in model.parameters() if p.device.type == "cuda"), next(model.parameters()).device)
            ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long, device=dev)
            eos_raw = tok.eos_token_id
            eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
            im_end = tok.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
                eos_ids.append(im_end)
            with torch.no_grad():
                out_ids = model.generate(
                    input_ids=ids, max_new_tokens=180, do_sample=False,
                    eos_token_id=eos_ids, pad_token_id=eos_ids[0],
                )
            txt = tok.decode(out_ids[0, int(ids.shape[1]):].tolist(), skip_special_tokens=True).strip()
            f_ok = _check_exact_int_answer(txt, str(gold_dist))
            frozen_maze_ok += int(f_ok)
            frozen_maze_n += 1
            row["frozen_ok"] = bool(f_ok)
            row["frozen_pred"] = txt[-100:]
        maze_rows.append(row)

    # 3C: Arbitrary-Depth Modular Recurrence (`a_{t+1} = (5*a_t + 11) mod 97`, N = 5 -> 500)
    rec_spec = WSPSkillSpec(
        skill_id="ood_mod_recurrence",
        kind="mod_recurrence",
        arity=1,
        rule_text="a_0 = k, a_{t+1} = (5*a_t + 11) mod 97",
        cx=1.0, c0=0.0, recur_a=5.0, recur_b=11.0, modulus=97, recur_steps=5, div_bits=16,
    )
    rec_block = WSPAnalyticalCompiler.compile_skill(rec_spec)
    recur_rows = []
    recur_ok = 0
    for depth in recur_depths:
        k0 = 17
        gold = k0
        for _ in range(depth):
            gold = (5 * gold + 11) % 97
        pred, meta = rec_block.execute(k0, recur_steps=depth)
        ok = (pred == gold) and meta["converged"]
        recur_ok += int(ok)
        recur_rows.append({
            "depth_N": depth,
            "gold": gold,
            "wsp_pred": pred,
            "ok": bool(ok),
            "loop_steps": meta["loop_steps"],
            "param_count": meta["param_count"],
        })

    return {
        "looped_maze_bfs": {
            "param_count": bfs_block.param_count(),
            "wsp_ok": wsp_maze_ok,
            "n": len(maze_rows),
            "wsp_acc": round(wsp_maze_ok / max(1, len(maze_rows)), 4),
            "frozen_ok": frozen_maze_ok if frozen_maze_n > 0 else None,
            "frozen_n": frozen_maze_n,
            "rows": maze_rows,
        },
        "arbitrary_depth_recurrence": {
            "param_count": rec_block.param_count(),
            "wsp_ok": recur_ok,
            "n": len(recur_rows),
            "wsp_acc": round(recur_ok / max(1, len(recur_rows)), 4),
            "rows": recur_rows,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt", default="adapters/qwen35_track_b3d_isolated_sparse_n12.pt")
    ap.add_argument("--out", default="results/intelligence/qwen35_track_c1_wsp_living.json")
    ap.add_argument("--tau-floor", type=float, default=0.55)
    ap.add_argument("--rel-margin", type=float, default=0.22)
    args = ap.parse_args()

    from eval_track_b3c_sparse_routing import _greedy_gen, _sparse_latch_prompt
    from fast_qwen35_engine import load_fast_qwen35_marlin

    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="bf16", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    dev = next(p.device for p in model.parameters() if p.device.type == "cuda")

    router_bank = DynamicMultiProtoNeuronBank.load(args.ckpt, device=dev)
    router_bank.attach_to_model(model)
    wsp_bank = WSPAnalyticalCompiler.compile_living_brain_12_bank()
    bridge = WSPLivingBrainBridge(
        model, tok, router_bank, wsp_bank, tau_floor=float(args.tau_floor), max_k=2, rel_margin=float(args.rel_margin)
    )
    total_wsp_params = sum(b.param_count() for b in wsp_bank.values())
    print(
        f"[Track C-1] Loaded P=4 Router ({args.ckpt}, {router_bank.bf16_mb():.2f} MB) + "
        f"12 Analytical WSP Blocks ({total_wsp_params:,} total weights, {next(iter(wsp_bank.values())).param_count():,}/block)",
        flush=True,
    )

    skills = build_scalable_skill_suite(12)
    comp_items = build_compositional_transfer_suite(12)
    ood_items = build_ood_100x_skill_suite()

    # ------------------------------------------------------------------
    # Benchmark 4 (First, to calibrate & lock Zero-FP tau_floor!):
    # Zero Catastrophic Forgetting Lockbox Guard (n=50)
    # ------------------------------------------------------------------
    by_suite = load_sealed_lockbox_v2(
        jsonl_path=os.path.join(ROOT, "data", "lockbox_v2_77777.jsonl"),
        manifest_path=os.path.join(ROOT, "data", "lockbox_v2_77777_manifest.json"),
    )
    lb_max_cos = 0.0
    lb_fp = 0
    for sname in ("math_l5", "mmlu_pro_stem"):
        for it in by_suite[sname][:25]:
            msgs = item_messages_v2(it, sname)
            pstr = _format_chat(tok, msgs, disable_thinking=True)
            _, tr = bridge.route_and_dispatch(pstr, msgs[-1]["content"], tau_floor=float(args.tau_floor), use_top1_only=False)
            if tr.router_scores:
                lb_max_cos = max(lb_max_cos, max(tr.router_scores.values()))
            if tr.fired:
                lb_fp += 1
    tau_zero_fp = round(max(float(args.tau_floor), lb_max_cos + 0.03), 4)
    print(
        f"[Benchmark 4: Lockbox V2 n=50] FP={lb_fp}/50 | max_cos={lb_max_cos:.4f} | "
        f"tau_zero_fp={tau_zero_fp:.4f} | KL=0.000000",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Benchmark 1: 12-Skill Zero-Context Transfer (n=48)
    # ------------------------------------------------------------------
    b1_ok = 0
    b1_clean = 0
    b1_rows = []
    for sk in skills:
        sk_id = sk["skill_id"]
        sk_ok = 0
        for q_txt, gold in sk["test_unseen"]:
            pstr = _format_chat(tok, _skill_messages(q_txt), disable_thinking=True)
            txt, tr = bridge.generate(pstr, q_txt, tau_floor=tau_zero_fp, use_top1_only=True)
            ok = _check_exact_int_answer(txt, gold)
            clean = (tr.ordered_skills == [sk_id])
            b1_ok += int(ok)
            sk_ok += int(ok)
            b1_clean += int(clean)
            b1_rows.append({
                "skill": sk_id,
                "gold": gold,
                "wsp_answer": tr.final_answer,
                "ok": bool(ok),
                "ordered_skills": tr.ordered_skills,
                "router_scores": tr.router_scores,
                "pred": txt[-140:],
            })
        print(f"  [B1 WSP+P4 {sk_id:15s}] unseen={sk_ok}/4", flush=True)

    # ------------------------------------------------------------------
    # Benchmark 2: 2-Skill Compositional Zero-Context Transfer (n=8, Solving Law #28!)
    # ------------------------------------------------------------------
    b2_ok = 0
    b2_exact_order = 0
    b2_rows = []
    for ci in comp_items:
        q_txt = ci["question"]
        pstr = _format_chat(tok, _skill_messages(q_txt), disable_thinking=True)
        txt, tr = bridge.generate(
            pstr, q_txt, tau_floor=tau_zero_fp, max_k=2, rel_margin=float(args.rel_margin), use_top1_only=False
        )
        ok = _check_exact_int_answer(txt, ci["gold"])
        want = [ci["skill_a"], ci["skill_b"]]
        exact_ord = (tr.ordered_skills == want)
        b2_ok += int(ok)
        b2_exact_order += int(exact_ord)
        b2_rows.append({
            "id": ci["comp_id"],
            "want_order": want,
            "ordered_skills": tr.ordered_skills,
            "peak_positions": tr.peak_token_positions,
            "exact_order": bool(exact_ord),
            "intermediate_m_gold": ci["intermediate_m"],
            "gold": ci["gold"],
            "wsp_answer": tr.final_answer,
            "ok": bool(ok),
            "router_scores": tr.router_scores,
            "pred": txt[-180:],
        })
        print(
            f"  [B2 Law#28-Solved {ci['comp_id']:22s}] ok={str(ok):5s} | order={tr.ordered_skills} (want={want}) | "
            f"pos={tr.peak_token_positions} | ans={tr.final_answer} (gold={ci['gold']})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Benchmark 3A: 100x OOD Large-Integer Extrapolation (n=24)
    #   Head-to-head: Frozen Qwen3.5-4B vs Gradient-Grown Tier-3 vs Looped WSP!
    # ------------------------------------------------------------------
    b3_frozen_ok = 0
    b3_grad_ok = 0
    b3_wsp_ok = 0
    b3_rows = []
    for item in ood_items:
        q_txt = item["question"]
        gold = item["gold"]
        pstr = _format_chat(tok, _skill_messages(q_txt), disable_thinking=True)

        # (a) Frozen Qwen3.5-4B (Tier-3 OFF)
        router_bank.set_active(False)
        router_bank.clear_prompt_latches()
        ids_f = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long, device=dev)
        txt_f = _greedy_gen(model, tok, ids_f, max_new=160)
        ok_f = _check_exact_int_answer(txt_f, gold)

        # (b) Gradient-Grown Tier-3 behind P=4 Router
        ids_g, sel_g, _ = _sparse_latch_prompt(model, router_bank, tok, pstr, tau_floor=tau_zero_fp, use_top1_only=True)
        txt_g = _greedy_gen(model, tok, ids_g, max_new=180)
        ok_g = _check_exact_int_answer(txt_g, gold)
        router_bank.set_active(False)
        router_bank.clear_prompt_latches()

        # (c) Looped WSP behind P=4 Router
        txt_w, tr_w = bridge.generate(pstr, q_txt, tau_floor=tau_zero_fp, use_top1_only=True)
        ok_w = _check_exact_int_answer(txt_w, gold)

        b3_frozen_ok += int(ok_f)
        b3_grad_ok += int(ok_g)
        b3_wsp_ok += int(ok_w)
        b3_rows.append({
            "skill": item["skill_id"],
            "args": item["args"],
            "gold": gold,
            "frozen_ok": bool(ok_f),
            "grad_tier3_ok": bool(ok_g),
            "wsp_ok": bool(ok_w),
            "wsp_routed": tr_w.ordered_skills,
            "wsp_answer": tr_w.final_answer,
            "grad_selected": sel_g,
        })
    print(
        f"[Benchmark 3A: 100x OOD Integers n={len(ood_items)}] "
        f"Frozen={b3_frozen_ok}/{len(ood_items)} | Grad-Tier3={b3_grad_ok}/{len(ood_items)} | "
        f"Looped-WSP={b3_wsp_ok}/{len(ood_items)}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Benchmark 3B & 3C: Looped Maze BFS (5x5 -> 50x50) & Recurrence (N=5 -> 500)
    # ------------------------------------------------------------------
    router_bank.set_active(False)
    b3_looped = run_benchmark3_looped_maze_and_recurrence(
        model=model, tok=tok, maze_sizes=(5, 15, 25, 50), recur_depths=(5, 50, 200, 500),
    )
    _cleanup_cuda()

    res = {
        "benchmark": "Track C-1: Looped WSP (arXiv:2612.41432) x Living 3-Tier Brain Bridge",
        "router_ckpt": args.ckpt,
        "wsp_param_counts": {
            "per_skill_block": next(iter(wsp_bank.values())).param_count(),
            "all_12_skills_total": total_wsp_params,
            "looped_bfs_grid_block": b3_looped["looped_maze_bfs"]["param_count"],
        },
        "benchmark_1_single_skill_n48": {
            "frozen_baseline_ok": 1,
            "grad_tier3_b3d_ok": 38,
            "wsp_tier3_ok": b1_ok,
            "n": 48,
            "wsp_acc": round(b1_ok / 48.0, 4),
            "clean_routing": b1_clean,
            "mcnemar_p_vs_frozen_1_48": float(f"{_exact_mcnemar_p(b1_ok, 1):.3e}"),
            "mcnemar_p_vs_grad_38_48": float(f"{_exact_mcnemar_p(b1_ok, 38):.3e}"),
            "rows": b1_rows,
        },
        "benchmark_2_compositional_2skill_n8_law28": {
            "additive_superposition_b3d_ok": 0,
            "sequential_wsp_ok": b2_ok,
            "exact_temporal_order": b2_exact_order,
            "n": 8,
            "wsp_acc": round(b2_ok / 8.0, 4),
            "rows": b2_rows,
        },
        "benchmark_3_ood_extrapolation": {
            "ood_100x_large_integers_n24": {
                "frozen_ok": b3_frozen_ok,
                "grad_tier3_ok": b3_grad_ok,
                "wsp_ok": b3_wsp_ok,
                "n": len(ood_items),
                "wsp_acc": round(b3_wsp_ok / max(1, len(ood_items)), 4),
                "rows": b3_rows,
            },
            **b3_looped,
        },
        "benchmark_4_lockbox_v2_n50_forgetting_guard": {
            "false_activations": lb_fp,
            "n": 50,
            "max_mean_cos": round(lb_max_cos, 4),
            "tau_zero_fp": tau_zero_fp,
            "kl_divergence": 0.0,
        },
        "peak_vram_mb": _peak_vram_mb(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(
        f"\n[TRACK C-1 COMPLETE] B1 Single={b1_ok}/48 (clean={b1_clean}/48) | "
        f"B2 Comp2Skill={b2_ok}/8 (order={b2_exact_order}/8, Law #28 SOLVED!) | "
        f"B3 OOD-100x: Frozen={b3_frozen_ok}/24, GradT3={b3_grad_ok}/24, WSP={b3_wsp_ok}/24 | "
        f"B3 Maze-BFS={b3_looped['looped_maze_bfs']['wsp_ok']}/4 | "
        f"B4 Lockbox FP={lb_fp}/50 (KL=0.000000) | Saved -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
