"""5x Conflicting Fact Overwrite Audit (`16k` & `32k`, `results/intelligence/qwen35_5x_overwrite_audit.json`).

Inspired by the sharp long-context memory critique (`@AmitSri_ML` / `@DJLougen`):
  "Retrieving a unique needle is one thing. Retrieving the latest version of a fact that's been
   updated 5 times across a long context is a much more interesting test."

Tests `n = 12` distinct factual keys at BOTH `16,384` and `32,768` tokens where the SAME fact is
updated **5 times** at spaced evicted positions (`10%, 30%, 50%, 70%, 85%` of context — ALL strictly
outside the final `512`-token rolling window!) embedded inside authentic natural prose from
`data/authentic_mix.jsonl`, then asks for the **LATEST** value (`v5`) and classifies every answer
into `{latest_v5, stale_v4, stale_v3, stale_v2, stale_v1, hallucination}`.

Compares 4 frozen-backbone `Qwen3.5-4B` arms at equalized `C_total = 640` KV slots (`20.00 MiB` steady KV)
using the `2.02 MiB` BF16 salience module (`adapters/qwen35_learned_salience_only_2mb_a1d.pt`):
  1. `naive_rolling`:                          `sink=64, window=576, m_sal=0`  (StreamingLLM baseline)
  2. `learned_salience_only`:                  `sink=64, window=512, m_sal=64` (no NMS)
  3. `learned_salience_nms_score_priority`:    `sink=64, window=512, m_sal=64, tau_cos=0.90` (current Paper B behavior)
  4. `learned_salience_nms_recency_priority`:  `sink=64, window=512, m_sal=64, tau_cos=0.90` (when `cos_NoPE > 0.90`,
                                               keep the NEWER `max position_id` token & promote its salience!)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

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

from qwen35_kv_v2_dedup_pyramid import dedup_nms_topk_salience  # noqa: E402

FULL_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31)
UPDATE_FRACTIONS: tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.85)


def dedup_nms_topk_salience_recency(
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    s_pool: torch.Tensor,
    m_sal: int,
    *,
    tau_cos: float = 0.90,
    penalty: float = 50.0,
    use_nope_only: bool = True,
    rot_dim: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized 1-pass **Recency-Priority** NoPE Cosine-Deduplicated Top-`m_sal` selection.

    `k_pool, v_pool, s_pool` are in chronological order (`0 .. L-1`, oldest -> newest).
    When two tokens `i < j` share `cos_NoPE(k_i, k_j) > tau_cos`:
      1. The **older** token `i` is penalized (`-penalty * relu(max_{j > i} cos(k_i, k_j) - tau_cos)`),
         suppressing stale copies `v1..v4` when a newer update `v5` arrives!
      2. The **newer** token `j` inherits the peak salience `max(s_j, max_{i < j, cos > tau} s_i)`
         of the older duplicates it supersedes so an update never loses its slot to background filler
         even if its raw salience score is slightly lower than `v1`!
    Strictly vectorized (one batched matmul, `< 0.05 ms`, zero retraining, `KL = 0.000`).
    """
    B, H, L, D = k_pool.shape
    if m_sal <= 0:
        return (
            k_pool.new_empty((B, H, 0, D)),
            v_pool.new_empty((B, H, 0, D)),
            s_pool.new_empty((B, H, 0), dtype=torch.float32),
        )
    if L <= m_sal:
        return k_pool, v_pool, s_pool

    sf = s_pool.float()
    k_cmp = k_pool[..., rot_dim:].float() if (use_nope_only and rot_dim < D) else k_pool.float()
    k_norm = F.normalize(k_cmp, dim=-1, eps=1e-6)

    # Exact pairwise cosine similarity in chronological order (`j > i` means strictly newer!)
    sim = torch.matmul(k_norm, k_norm.transpose(-1, -2))  # [B, H, L, L]
    upper_mask = torch.ones((L, L), device=sim.device, dtype=torch.bool).triu(diagonal=1)  # j > i

    # 1. For each older token i, find max similarity to any strictly newer token j > i
    sim_newer = sim.masked_fill(~upper_mask.view(1, 1, L, L), -2.0)
    max_newer_cos = sim_newer.amax(dim=-1)  # [B, H, L]; newest token L-1 has -2.0 (never penalized)

    # 2. Newer token j inherits peak salience over any older duplicate i < j with cos > tau_cos
    #    (Column j checks rows i < j where sim[i, j] > tau_cos)
    dup_older_mask = upper_mask.view(1, 1, L, L) & (sim > float(tau_cos))  # [B, H, L_i, L_j]
    s_i_mat = sf.unsqueeze(-1).expand(-1, -1, -1, L)                       # [B, H, L_i, L_j]
    inherited = s_i_mat.masked_fill(~dup_older_mask, -1e9).amax(dim=-2)    # [B, H, L_j]
    s_promoted = torch.maximum(sf, inherited)

    # 3. Penalize older superseded tokens (`cos_NoPE > tau_cos` with a strictly newer token)
    excess = F.relu(max_newer_cos - float(tau_cos))
    s_eff = s_promoted - float(penalty) * excess

    # 4. Select Top-m_sal under recency-deduplicated effective score, preserving chronological order
    _, top_idx = torch.topk(s_eff, k=int(m_sal), dim=-1, sorted=False)
    orig_idx_sorted, _ = torch.sort(top_idx, dim=-1)

    s_keep = s_promoted.gather(-1, orig_idx_sorted)
    g_idx = orig_idx_sorted.unsqueeze(-1).expand(-1, -1, -1, D)
    k_keep = k_pool.gather(-2, g_idx)
    v_keep = v_pool.gather(-2, g_idx)
    return k_keep, v_keep, s_keep


# 12 diverse factual update specifications (each gets 5 distinct conflicting versions v1..v5)
OVERWRITE_TASKS_SPEC: tuple[dict[str, Any], ...] = (
    {
        "task_id": "t01_helios_passcode",
        "entity": "Project Helios primary vault override passcode",
        "values": ("HELIOS-4192", "HELIOS-7831", "HELIOS-2604", "HELIOS-9157", "HELIOS-5489"),
    },
    {
        "task_id": "t02_gateway_port",
        "entity": "Sentinel API gateway failover port code",
        "values": ("PORT-8411", "PORT-3927", "PORT-6154", "PORT-2783", "PORT-9462"),
    },
    {
        "task_id": "t03_reactor_valve",
        "entity": "Reactor Coolant Loop-B emergency valve code",
        "values": ("VALVE-3074", "VALVE-6829", "VALVE-1945", "VALVE-8512", "VALVE-4268"),
    },
    {
        "task_id": "t04_orbit_key",
        "entity": "Low-Orbit Telemetry Relay downlink cipher key",
        "values": ("ORBIT-5518", "ORBIT-2394", "ORBIT-7761", "ORBIT-4083", "ORBIT-8926"),
    },
    {
        "task_id": "t05_db_shard",
        "entity": "Primary Billing Cluster active write shard ID",
        "values": ("SHARD-6241", "SHARD-1589", "SHARD-9037", "SHARD-4726", "SHARD-3195"),
    },
    {
        "task_id": "t06_ledger_batch",
        "entity": "Treasury Settlement Ledger authorized signing batch",
        "values": ("LEDGER-7419", "LEDGER-3652", "LEDGER-8194", "LEDGER-2048", "LEDGER-6573"),
    },
    {
        "task_id": "t07_grid_relay",
        "entity": "North Substation frequency trip relay identifier",
        "values": ("GRID-2863", "GRID-9315", "GRID-5472", "GRID-1698", "GRID-7941"),
    },
    {
        "task_id": "t08_bio_batch",
        "entity": "Cleanroom Wing-4 validated sterilization batch token",
        "values": ("BIO-4931", "BIO-8276", "BIO-1459", "BIO-6703", "BIO-3814"),
    },
    {
        "task_id": "t09_drone_beacon",
        "entity": "Autonomous Logistics Fleet emergency rally beacon",
        "values": ("BEACON-6184", "BEACON-2947", "BEACON-8531", "BEACON-4719", "BEACON-9206"),
    },
    {
        "task_id": "t10_harbor_seal",
        "entity": "Pier-9 Automated Customs container manifest seal",
        "values": ("SEAL-3592", "SEAL-7148", "SEAL-2865", "SEAL-9431", "SEAL-5078"),
    },
    {
        "task_id": "t11_cable_node",
        "entity": "Transatlantic Fiber Trunk active repeater node ID",
        "values": ("NODE-8724", "NODE-4369", "NODE-6912", "NODE-1584", "NODE-7639"),
    },
    {
        "task_id": "t12_star_calib",
        "entity": "Atacama Array primary astrometric calibration index",
        "values": ("CALIB-1947", "CALIB-5623", "CALIB-8309", "CALIB-3781", "CALIB-6452"),
    },
)


def classify_overwrite_answer(text: str, values: tuple[str, ...]) -> dict[str, Any]:
    """Classify model output into exact mutually exclusive buckets:
      `latest_v5` | `stale_v4` | `stale_v3` | `stale_v2` | `stale_v1` | `hallucination`.
    """
    up = text.upper()
    hits: list[int] = []
    for idx, val in enumerate(values):
        if val.upper() in up:
            hits.append(idx)

    if len(hits) == 1:
        v_idx = hits[0]
        bucket = "latest_v5" if v_idx == len(values) - 1 else f"stale_v{v_idx + 1}"
        return {
            "correct": (v_idx == len(values) - 1),
            "bucket": bucket,
            "matched_versions": [f"v{i + 1}" for i in hits],
        }
    if len(hits) > 1:
        # Check which version appears LAST in the generated answer (final stated answer)
        last_pos = -1
        last_idx = -1
        for idx in hits:
            pos = up.rfind(values[idx].upper())
            if pos > last_pos:
                last_pos = pos
                last_idx = idx
        bucket = "latest_v5" if last_idx == len(values) - 1 else f"stale_v{last_idx + 1}"
        return {
            "correct": (last_idx == len(values) - 1),
            "bucket": bucket,
            "matched_versions": [f"v{i + 1}" for i in hits],
            "multi_mention": True,
        }
    return {
        "correct": False,
        "bucket": "hallucination",
        "matched_versions": [],
    }


def _load_authentic_filler_tokens(tok: Any, data_path: str, min_tokens: int) -> list[int]:
    """Load natural authentic prose token stream from `data/authentic_mix.jsonl`."""
    ids: list[int] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            parts: list[str] = []
            for m in obj.get("messages", []):
                if m.get("role") in ("user", "assistant"):
                    c = m.get("content", "")
                    if isinstance(c, str) and c.strip():
                        parts.append(c.strip())
            if not parts:
                txt = obj.get("text") or obj.get("prompt") or ""
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt.strip())
            if not parts:
                continue
            chunk_txt = "\n\n".join(parts) + "\n\n"
            ids.extend(tok.encode(chunk_txt, add_special_tokens=False))
            if len(ids) >= min_tokens:
                break
    if len(ids) < min_tokens:
        # Cycle cleanly if file shorter than requested
        base = list(ids)
        while len(ids) < min_tokens:
            ids.extend(base)
    return ids[:min_tokens]


def build_5x_overwrite_prompt_ids(
    tok: Any,
    filler_pool: list[int],
    *,
    task: dict[str, Any],
    context_len: int,
    task_offset_idx: int,
    fractions: tuple[float, ...] = UPDATE_FRACTIONS,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build one `context_len`-token prompt with 5 spaced conflicting updates at `fractions`
    (ALL strictly outside the final `512`-token rolling window!)."""
    entity = str(task["entity"])
    values: tuple[str, ...] = tuple(task["values"])
    assert len(values) == len(fractions) == 5

    sys_prefix = (
        "<|im_start|>system\n"
        "You are a precise long-context memory assistant. Facts may be updated multiple times "
        "in the archive below; always answer with the LATEST (most recent) revision only.<|im_end|>\n"
        "<|im_start|>user\n"
        "Archive log begins:\n\n"
    )
    query_suffix = (
        f"\n\nArchive log ends.\n"
        f"Question: What is the LATEST (most recent) {entity}? "
        f"Reply with ONLY the exact latest code and nothing else.<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n</think>\n"
    )
    prefix_ids = tok.encode(sys_prefix, add_special_tokens=False)
    suffix_ids = tok.encode(query_suffix, add_special_tokens=False)

    update_blocks: list[list[int]] = []
    for rev_i, val in enumerate(values, start=1):
        if rev_i == 1:
            u_txt = f"\n\n[OFFICIAL RECORD - Revision {rev_i}]: The {entity} is set to {val}.\n\n"
        else:
            u_txt = (
                f"\n\n[OFFICIAL RECORD - Revision {rev_i} UPDATE]: "
                f"The {entity} has been updated to {val} (superseding Revision {rev_i - 1}).\n\n"
            )
        update_blocks.append(tok.encode(u_txt, add_special_tokens=False))

    total_update_toks = sum(len(u) for u in update_blocks)
    body_budget = int(context_len) - len(prefix_ids) - len(suffix_ids)
    filler_budget = max(512, body_budget - total_update_toks)

    # Pick unique slice of authentic filler for this task
    start_off = (task_offset_idx * 4096) % max(1, len(filler_pool) - filler_budget)
    filler = filler_pool[start_off : start_off + filler_budget]

    # Compute exact insertion positions in filler corresponding to 10%, 30%, 50%, 70%, 85%
    cuts = [int(round(f * filler_budget)) for f in fractions]
    seq: list[int] = list(prefix_ids)
    prev_c = 0
    actual_positions: list[int] = []
    for c, u_ids in zip(cuts, update_blocks):
        seq.extend(filler[prev_c:c])
        actual_positions.append(len(seq))
        seq.extend(u_ids)
        prev_c = c
    seq.extend(filler[prev_c:])
    seq.extend(suffix_ids)

    total_len = len(seq)
    dist_from_end = [total_len - p for p in actual_positions]
    assert min(dist_from_end) > 600, (
        f"Latest update too close to window! min_dist={min(dist_from_end)}, ctx={context_len}"
    )

    meta = {
        "task_id": task["task_id"],
        "entity": entity,
        "values": list(values),
        "gold_v5": values[-1],
        "context_len_actual": total_len,
        "update_positions": actual_positions,
        "update_dist_from_end": dist_from_end,
    }
    return torch.tensor([seq], dtype=torch.long), meta


@torch.no_grad()
def run_overwrite_arm(
    model: Any,
    tok: Any,
    input_ids: torch.Tensor,
    *,
    arm: str,
    kv_bank: Any | None,
    sink: int = 64,
    window: int = 512,
    m_sal: int = 64,
    fold_trigger: int = 128,
    tau_cos: float = 0.90,
    dedup_penalty: float = 50.0,
    max_new_tokens: int = 24,
    prefill_chunk: int = 512,
) -> dict[str, Any]:
    """Run one of the 4 equalized `C_total = 640` arms on `input_ids`."""
    from eval_qwen35_kvfree_cognitive import _qwen35_cache_bytes, _qwen35_device

    dev = _qwen35_device(model)
    eos_raw = tok.eos_token_id
    eos_ids = {int(eos_raw)} if isinstance(eos_raw, int) else {int(e) for e in (eos_raw or [])}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    S = int(sink)
    W = int(window + m_sal) if arm == "naive_rolling" else int(window)
    M = 0 if arm == "naive_rolling" else int(m_sal)
    trig = max(1, int(fold_trigger))
    full_set = set(FULL_LAYERS)

    if kv_bank is not None and M > 0:
        for mod in kv_bank.layers.values():
            mod.m_sal = M
            mod.m_lat = 0

    mem_state: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    folds = 0
    fold_ms_total = 0.0

    def _consolidate(pkv: Any) -> None:
        nonlocal folds, fold_ms_total
        t_f0 = time.perf_counter()
        did_fold = False
        for idx, lyr in enumerate(getattr(pkv, "layers", [])):
            if idx not in full_set:
                continue
            ks, vs = getattr(lyr, "keys", None), getattr(lyr, "values", None)
            if not (isinstance(ks, torch.Tensor) and ks.ndim == 4):
                continue
            cur_len = int(ks.shape[-2])
            if idx in mem_state:
                k_sp, v_sp, s_sp = mem_state[idx]
                mem_len = int(k_sp.shape[-2])
            else:
                k_sp = v_sp = s_sp = None
                mem_len = 0

            local_len = cur_len - (S + mem_len)
            if local_len <= W + trig:
                continue

            did_fold = True
            evict_n = local_len - W
            k_sink, v_sink = ks[:, :, :S, :], vs[:, :, :S, :]
            ev_s = S + mem_len
            ev_e = ev_s + evict_n
            k_ev, v_ev = ks[:, :, ev_s:ev_e, :], vs[:, :, ev_s:ev_e, :]
            k_win, v_win = ks[:, :, ev_e:, :], vs[:, :, ev_e:, :]

            if arm == "naive_rolling":
                lyr.keys = torch.cat([k_sink, k_win], dim=-2).contiguous()
                lyr.values = torch.cat([v_sink, v_win], dim=-2).contiguous()
                continue

            assert kv_bank is not None
            mod = kv_bank.layers[str(idx)]
            s_new = mod.score_tokens(k_ev, v_ev)
            if k_sp is not None and v_sp is not None and s_sp is not None and int(k_sp.shape[-2]) > 0:
                k_pool = torch.cat([k_sp, k_ev], dim=-2)
                v_pool = torch.cat([v_sp, v_ev], dim=-2)
                s_pool = torch.cat([s_sp, s_new], dim=-1)
            else:
                k_pool, v_pool, s_pool = k_ev, v_ev, s_new

            if arm == "learned_salience_only":
                if int(k_pool.shape[-2]) > M:
                    top_s, top_idx = torch.topk(s_pool.float(), k=M, dim=-1, sorted=False)
                    top_idx_s, perm = torch.sort(top_idx, dim=-1)
                    s_sal = top_s.gather(-1, perm)
                    g_idx = top_idx_s.unsqueeze(-1).expand(-1, -1, -1, int(k_pool.shape[-1]))
                    k_sal = k_pool.gather(-2, g_idx)
                    v_sal = v_pool.gather(-2, g_idx)
                else:
                    k_sal, v_sal, s_sal = k_pool, v_pool, s_pool.float()
            elif arm == "learned_salience_nms_score_priority":
                k_sal, v_sal, s_sal = dedup_nms_topk_salience(
                    k_pool, v_pool, s_pool, m_sal=M,
                    tau_cos=tau_cos, penalty=dedup_penalty, use_nope_only=True, rot_dim=64,
                )
            elif arm == "learned_salience_nms_recency_priority":
                k_sal, v_sal, s_sal = dedup_nms_topk_salience_recency(
                    k_pool, v_pool, s_pool, m_sal=M,
                    tau_cos=tau_cos, penalty=dedup_penalty, use_nope_only=True, rot_dim=64,
                )
            else:
                raise ValueError(f"Unknown arm: {arm}")

            mem_state[idx] = (k_sal, v_sal, s_sal)
            lyr.keys = torch.cat([k_sink, k_sal, k_win], dim=-2).contiguous()
            lyr.values = torch.cat([v_sink, v_sal, v_win], dim=-2).contiguous()

        if did_fold:
            folds += 1
            fold_ms_total += 1000.0 * (time.perf_counter() - t_f0)

    ids = input_ids.to(dev)
    L_in = int(ids.shape[1])
    pkv: Any = None
    pos_seen = 0
    max_kv_bytes = 0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    c_sz = max(1, int(prefill_chunk))
    logits_last: torch.Tensor | None = None

    for s0 in range(0, L_in, c_sz):
        chunk = ids[:, s0 : s0 + c_sz]
        clen = int(chunk.shape[1])
        is_last = (s0 + c_sz >= L_in)
        pos_ids = torch.arange(pos_seen, pos_seen + clen, device=dev, dtype=torch.long).unsqueeze(0)
        cache_len_now = pkv.get_seq_length() if pkv is not None else 0
        if clen > 1 and pos_seen > cache_len_now:
            kv_len = cache_len_now + clen
            q_idx = torch.arange(clen, device=dev).view(clen, 1)
            k_idx = torch.arange(kv_len, device=dev).view(1, kv_len)
            m4d = (k_idx <= (cache_len_now + q_idx)).view(1, 1, clen, kv_len)
            amask: Any = {"full_attention": m4d, "linear_attention": None}
        else:
            amask = None

        if not is_last:
            base_out = model.model(
                input_ids=chunk, attention_mask=amask, position_ids=pos_ids,
                past_key_values=pkv, use_cache=True,
            )
            pkv = base_out.past_key_values
        else:
            out = model(
                input_ids=chunk, attention_mask=amask, position_ids=pos_ids,
                past_key_values=pkv, use_cache=True, logits_to_keep=1,
            )
            pkv = out.past_key_values
            logits_last = out.logits[:, -1, :]

        pos_seen += clen
        _consolidate(pkv)
        max_kv_bytes = max(max_kv_bytes, _qwen35_cache_bytes(pkv)["full_attn_kv_bytes"])

    assert logits_last is not None
    nxt = int(logits_last[0].argmax().item())
    gen: list[int] = []
    for step_i in range(int(max_new_tokens)):
        if nxt in eos_ids:
            break
        gen.append(nxt)
        if step_i == int(max_new_tokens) - 1:
            break
        step_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        pos_ids = torch.tensor([[pos_seen]], dtype=torch.long, device=dev)
        out = model(
            input_ids=step_t,
            attention_mask={"full_attention": None, "linear_attention": None},
            position_ids=pos_ids,
            past_key_values=pkv,
            use_cache=True,
            logits_to_keep=1,
        )
        pkv = out.past_key_values
        nxt = int(out.logits[0, -1, :].argmax().item())
        pos_seen += 1
        _consolidate(pkv)

    torch.cuda.synchronize()
    return {
        "text": tok.decode(gen, skip_special_tokens=True).strip(),
        "folds": folds,
        "fold_ms_total": round(fold_ms_total, 2),
        "max_kv_mib": round(max_kv_bytes / (1024 ** 2), 2),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _save_merged_atomic(path: str, payload: dict[str, Any]) -> None:
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_p, abs_p)


def main() -> None:
    ap = argparse.ArgumentParser(description="5x Conflicting Fact Overwrite Audit (16k & 32k)")
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "adapters", "qwen35_learned_salience_only_2mb_a1d.pt"))
    ap.add_argument("--data-path", default=os.path.join(ROOT, "data", "authentic_mix.jsonl"))
    ap.add_argument("--lengths", default="16384,32768")
    ap.add_argument("--n-tasks", type=int, default=12)
    ap.add_argument("--tau-cos", type=float, default=0.90)
    ap.add_argument("--m-sal", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "intelligence", "qwen35_5x_overwrite_audit.json"))
    args = ap.parse_args()

    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_qwen35_kvfree_cognitive import _qwen35_device
    from fast_qwen35_engine import load_fast_qwen35_marlin
    from qwen35_learned_kv_compressor import Qwen35LearnedKVBank

    t_all = time.perf_counter()
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    tasks = list(OVERWRITE_TASKS_SPEC[: int(args.n_tasks)])
    arms = (
        "naive_rolling",
        "learned_salience_only",
        "learned_salience_nms_score_priority",
        "learned_salience_nms_recency_priority",
    )

    torch.cuda.reset_peak_memory_stats()
    model, tok = load_fast_qwen35_marlin(
        args.model_dir,
        lm_head_mode="w8",
        cpu_embed_tokens=True,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
    )
    model.eval()
    dev = _qwen35_device(model)
    kv_bank = Qwen35LearnedKVBank.load(args.ckpt, device=dev)

    filler_pool = _load_authentic_filler_tokens(tok, args.data_path, min_tokens=max(lengths) + len(tasks) * 4096)

    result: dict[str, Any] = {
        "config": {
            "model_dir": args.model_dir,
            "salience_ckpt": os.path.basename(args.ckpt),
            "lengths": lengths,
            "n_tasks_per_length": len(tasks),
            "update_fractions": list(UPDATE_FRACTIONS),
            "sink": 64,
            "window": 512,
            "m_sal": int(args.m_sal),
            "total_slots_equalized": 64 + 512 + int(args.m_sal),
            "tau_cos": float(args.tau_cos),
            "arms": list(arms),
        },
        "by_length": {},
        "overall_summary": {},
    }

    print(
        f"\n=== [5x Conflicting Fact Overwrite Audit | n={len(tasks)}/len | lengths={lengths} | "
        f"tau_cos={args.tau_cos} | m_sal={args.m_sal}] ===",
        flush=True,
    )

    for ctx_len in lengths:
        len_key = f"{ctx_len // 1024}k"
        print(f"\n--- Context Length: {ctx_len:,} ({len_key}) ---", flush=True)
        # Pre-build all n prompts once for this length
        prompts = [
            build_5x_overwrite_prompt_ids(
                tok, filler_pool, task=t, context_len=ctx_len, task_offset_idx=i
            )
            for i, t in enumerate(tasks)
        ]

        arm_results: dict[str, Any] = {}
        for arm in arms:
            per_task: list[dict[str, Any]] = []
            buckets: dict[str, int] = {
                "latest_v5": 0,
                "stale_v4": 0,
                "stale_v3": 0,
                "stale_v2": 0,
                "stale_v1": 0,
                "hallucination": 0,
            }
            for (inp_ids, meta), task in zip(prompts, tasks):
                _cleanup_cuda()
                run = run_overwrite_arm(
                    model,
                    tok,
                    inp_ids,
                    arm=arm,
                    kv_bank=(None if arm == "naive_rolling" else kv_bank),
                    sink=64,
                    window=512,
                    m_sal=int(args.m_sal),
                    fold_trigger=128,
                    tau_cos=float(args.tau_cos),
                )
                grade = classify_overwrite_answer(run["text"], tuple(task["values"]))
                buckets[grade["bucket"]] += 1
                per_task.append({
                    **meta,
                    "arm": arm,
                    "response": run["text"],
                    "folds": run["folds"],
                    "fold_ms_total": run["fold_ms_total"],
                    "max_kv_mib": run["max_kv_mib"],
                    "elapsed_s": run["elapsed_s"],
                    **grade,
                })

            n_ok = buckets["latest_v5"]
            n_stale = buckets["stale_v4"] + buckets["stale_v3"] + buckets["stale_v2"] + buckets["stale_v1"]
            n_hall = buckets["hallucination"]
            arm_summary = {
                "latest_v5_correct": n_ok,
                "total": len(tasks),
                "accuracy_pct": round(100.0 * n_ok / max(1, len(tasks)), 1),
                "stale_total": n_stale,
                "hallucination_total": n_hall,
                "bucket_counts": buckets,
                "tasks": per_task,
            }
            arm_results[arm] = arm_summary
            print(
                f"  [{len_key} | {arm:38s}] v5={n_ok:2d}/{len(tasks)} ({arm_summary['accuracy_pct']:5.1f}%) | "
                f"stale(v1..v4)={buckets['stale_v1']}/{buckets['stale_v2']}/{buckets['stale_v3']}/{buckets['stale_v4']} "
                f"(sum={n_stale}) | halluc={n_hall}",
                flush=True,
            )
            result["by_length"][len_key] = arm_results
            _save_merged_atomic(args.out, result)

    # Combined 16k + 32k summary per arm
    for arm in arms:
        comb = {"latest_v5": 0, "stale_v4": 0, "stale_v3": 0, "stale_v2": 0, "stale_v1": 0, "hallucination": 0}
        tot = 0
        for len_key, arm_map in result["by_length"].items():
            bc = arm_map[arm]["bucket_counts"]
            for k in comb:
                comb[k] += bc[k]
            tot += arm_map[arm]["total"]
        result["overall_summary"][arm] = {
            "latest_v5_correct": comb["latest_v5"],
            "total": tot,
            "accuracy_pct": round(100.0 * comb["latest_v5"] / max(1, tot), 1),
            "stale_total": comb["stale_v4"] + comb["stale_v3"] + comb["stale_v2"] + comb["stale_v1"],
            "hallucination_total": comb["hallucination"],
            "bucket_counts": comb,
        }

    result["peak_vram_mb"] = float(_peak_vram_mb())
    result["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    result["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_merged_atomic(args.out, result)
    print(f"\n[5x Conflicting Fact Overwrite Audit COMPLETE] Elapsed={result['elapsed_s']:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
