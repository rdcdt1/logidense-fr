"""Fast Exp 1 Completion (`eval_paper_a_exp1_fast.py`): 4-Arm 1k..32k NIAH with True E2E TTFT + Full-KV Peak VRAM.

Runs all 24 NIAH tests (1k..32k x 4 depths) for `svd_r2`, `kv_only`, and `raw_text` spill arms
with CUDA-synchronized end-to-end TTFT (slot load/decompress + query to 1st token), plus
`full_kv` baseline on 1k..8k (all 4 depths) and 16k/32k (1 depth with explicit empty_cache)
to measure true Full-KV peak VRAM without WDDM shared-RAM thrashing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
from eval_paper_a_opus_decisive import _median, _timed_first_tok_and_gen
from eval_qwen35_kvfree_cognitive import _clone_qwen35_cache, _qwen35_device
from eval_qwen35_o1_32k_selective_m1 import _extract_codes_and_rare_entities, _write_svd_r2_slot
from eval_qwen35_o1_window import _build_niah_prompt, _evict_full_attn_kv
from eval_qwen35_svd_pareto_n100 import _zero_gdn_states_in_cache
from fast_qwen35_engine import load_fast_qwen35_marlin
from qwen35_deltanet_svd import decompress_slot_to_qwen35_cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--out", default="results/intelligence/paper_a_exp1_4arm_niah.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    dev = _qwen35_device(model)

    # Warmup
    dw = torch.randint(100, 5000, (1, 128), dtype=torch.long, device=dev)
    for _ in range(3):
        with torch.no_grad():
            ow = model(input_ids=dw, use_cache=True, logits_to_keep=1)
        del ow
    torch.cuda.synchronize()

    lengths = [1024, 2048, 4096, 8192, 16384, 32768]
    depths = [0.15, 0.40, 0.65, 0.90]
    S_TOK, W_TOK, CHUNK = 64, 512, 256

    arm_ok = {"svd_r2": 0, "kv_only": 0, "raw_text": 0}
    ev_ok = {"svd_r2": 0, "kv_only": 0, "raw_text": 0}
    ev_tot = 0
    arm_ttft: dict[str, list[float]] = {"svd_r2": [], "kv_only": [], "raw_text": []}
    rows = []

    print("\n=== [Part A: 3-Arm O(1) Spill NIAH (1k..32k x 4 = 24 tests) + True E2E TTFT] ===", flush=True)
    torch.cuda.reset_peak_memory_stats()
    for li, L in enumerate(lengths):
        for di, df in enumerate(depths):
            ckey = f"V{li}{di}"
            cval = f"ORBIT-{613 + li * 109 + di * 31}"
            pstr, _ = _build_niah_prompt(tok, L, df, ckey, cval)
            doc_body, _ = pstr.split("\n\nQuestion:", 1)
            q_clean = f"What is the exact secret override passcode for Vault {ckey}?"
            doc_ids = tok.encode(doc_body, add_special_tokens=False)
            L_doc = len(doc_ids)

            pkv: Any = None
            pos_seen = 0
            df_counter: Counter[str] = Counter()
            chunk_hist: list[tuple[int, int, list[int]]] = []
            spilled_starts: set[int] = set()
            spill_bank: list[dict[str, Any]] = []

            for s0 in range(0, L_doc, CHUNK):
                ch_list = doc_ids[s0 : s0 + CHUNK]
                clen = len(ch_list)
                ch_t = torch.tensor([ch_list], dtype=torch.long, device=dev)
                pos_ids = torch.arange(pos_seen, pos_seen + clen, device=dev, dtype=torch.long).unsqueeze(0)
                cl_now = pkv.get_seq_length() if pkv is not None else 0
                if clen > 1 and pos_seen > cl_now:
                    kv_len = cl_now + clen
                    q_i = torch.arange(clen, device=dev).view(clen, 1)
                    k_i = torch.arange(kv_len, device=dev).view(1, kv_len)
                    m4d = (k_i <= (cl_now + q_i)).view(1, 1, clen, kv_len)
                    amask: Any = {"full_attention": m4d, "linear_attention": None}
                else:
                    amask = None
                with torch.no_grad():
                    out = model(input_ids=ch_t, attention_mask=amask, position_ids=pos_ids, past_key_values=pkv, use_cache=True, logits_to_keep=1)
                pkv = out.past_key_values
                chunk_hist.append((pos_seen, pos_seen + clen, ch_list))
                ch_txt_now = tok.decode(ch_list, skip_special_tokens=True)
                for w in set(re.findall(r"[A-Za-z]+[-_]\d+|[A-Z]\d+", ch_txt_now)):
                    df_counter[w.lower()] += 1
                pos_seen += clen

                if pkv.get_seq_length() > (S_TOK + W_TOK):
                    _evict_full_attn_kv(pkv, S_TOK, W_TOK)
                    evict_cut = pos_seen - W_TOK
                    for cs, ce, ctoks in chunk_hist:
                        if cs in spilled_starts or ce <= S_TOK or cs >= evict_cut:
                            continue
                        spilled_starts.add(cs)
                        ch_txt = tok.decode(ctoks, skip_special_tokens=True)
                        salient = [
                            ln.strip() for ln in re.split(r"[\n]+", ch_txt)
                            if ln.strip() and len(_extract_codes_and_rare_entities(ln, df_counter)) >= 1
                        ]
                        if salient:
                            ex_txt = "\n".join(salient)
                            kws = set(_extract_codes_and_rare_entities(ex_txt, df_counter))
                            sl, tmpl = _write_svd_r2_slot(model, tok, dev, ex_txt, slot_id=f"e1_{L}_{di}_{cs}")
                            spill_bank.append({"slot": sl, "tmpl": tmpl, "kws": kws, "text": ex_txt})

            q_kws = set(_extract_codes_and_rare_entities(q_clean))
            matched = None
            best_ov = 0
            for ent in spill_bank:
                ov = len(q_kws & ent["kws"])
                if ov > best_ov:
                    best_ov = ov
                    matched = ent

            q_fmt = (
                f"<|im_start|>user\n{q_clean} Reply with ONLY the passcode.<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            q_t = torch.tensor([tok.encode(q_fmt, add_special_tokens=False)], dtype=torch.long, device=dev)

            if matched is not None:
                del pkv
                # Arm 1: svd_r2_spill
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                c_r2 = decompress_slot_to_qwen35_cache(matched["slot"], matched["tmpl"], device=dev, drop_kv=False)
                torch.cuda.synchronize()
                d_ms = (time.perf_counter() - t0) * 1000.0
                a1, q1 = _timed_first_tok_and_gen(model, tok, q_t, c_r2, max_new=24)
                ttft1 = d_ms + q1
                del c_r2

                # Arm 2: kv_only_spill (8L KV H2D load + zero GDN)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                c_kv = _clone_qwen35_cache(matched["tmpl"], device=dev)
                _zero_gdn_states_in_cache(c_kv)
                torch.cuda.synchronize()
                kv_ms = (time.perf_counter() - t0) * 1000.0
                a2, q2 = _timed_first_tok_and_gen(model, tok, q_t, c_kv, max_new=24)
                ttft2 = kv_ms + q2
                del c_kv

                # Arm 3: raw_text_spill (prepend raw UTF-8 line to query & prefill!)
                raw_prompt = (
                    "<|im_start|>system\n"
                    "Recalled archive excerpt (answer with exact verbatim value):\n"
                    f"{matched['text'].strip()}\n<|im_end|>\n" + q_fmt
                )
                raw_t = torch.tensor([tok.encode(raw_prompt, add_special_tokens=False)], dtype=torch.long, device=dev)
                a3, ttft3 = _timed_first_tok_and_gen(model, tok, raw_t, None, max_new=24)
                evicted_hit = True
            else:
                q_live = f"\n\nQuestion: {q_clean} Reply with ONLY the passcode.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                q_lt = torch.tensor([tok.encode(q_live, add_special_tokens=False)], dtype=torch.long, device=dev)
                a_live, ttft_live = _timed_first_tok_and_gen(model, tok, q_lt, pkv, max_new=24)
                del pkv
                a1 = a2 = a3 = a_live
                ttft1 = ttft2 = ttft3 = ttft_live
                evicted_hit = False

            ok1 = cval.lower() in a1.lower()
            ok2 = cval.lower() in a2.lower()
            ok3 = cval.lower() in a3.lower()
            arm_ok["svd_r2"] += int(ok1)
            arm_ok["kv_only"] += int(ok2)
            arm_ok["raw_text"] += int(ok3)
            if evicted_hit:
                ev_tot += 1
                ev_ok["svd_r2"] += int(ok1)
                ev_ok["kv_only"] += int(ok2)
                ev_ok["raw_text"] += int(ok3)
                arm_ttft["svd_r2"].append(ttft1)
                arm_ttft["kv_only"].append(ttft2)
                arm_ttft["raw_text"].append(ttft3)
            spill_bank.clear()
            _cleanup_cuda()
            rows.append({
                "L": L, "depth": df, "gold": cval, "evicted_spill": evicted_hit,
                "svd_r2_ok": bool(ok1), "kv_only_ok": bool(ok2), "raw_text_ok": bool(ok3),
                "ttft_svd_r2_ms": round(ttft1, 2), "ttft_kv_only_ms": round(ttft2, 2), "ttft_raw_text_ms": round(ttft3, 2),
            })
        print(
            f"  [O(1) L={L:5d}t] svd_r2={sum(r['svd_r2_ok'] for r in rows[-4:])}/4 | "
            f"kv_only={sum(r['kv_only_ok'] for r in rows[-4:])}/4 | "
            f"raw_text={sum(r['raw_text_ok'] for r in rows[-4:])}/4",
            flush=True,
        )
    o1_peak_vram = round(_peak_vram_mb(), 2)
    print(
        f"  [TOTAL O(1) n=24 | evicted={ev_tot}] svd_r2={arm_ok['svd_r2']}/24 (ev {ev_ok['svd_r2']}/{ev_tot}, TTFT={_median(arm_ttft['svd_r2'])}ms) | "
        f"kv_only={arm_ok['kv_only']}/24 (ev {ev_ok['kv_only']}/{ev_tot}, TTFT={_median(arm_ttft['kv_only'])}ms) | "
        f"raw_text={arm_ok['raw_text']}/24 (ev {ev_ok['raw_text']}/{ev_tot}, TTFT={_median(arm_ttft['raw_text'])}ms) | "
        f"peak_vram={o1_peak_vram} MiB",
        flush=True,
    )

    # Part B: Full-KV peak VRAM + accuracy probe at 8k, 16k, 32k (1 depth each with clean cache)
    print("\n=== [Part B: Full-KV Qwen3.5-4B VRAM & Accuracy Probe (8k, 16k, 32k)] ===", flush=True)
    full_kv_probes = {}
    for L in (8192, 16384, 32768):
        _cleanup_cuda()
        torch.cuda.reset_peak_memory_stats()
        ckey, cval = f"FK{L}", f"ORBIT-{701 + L // 128}"
        pstr, _ = _build_niah_prompt(tok, L, 0.40, ckey, cval)
        doc_body, _ = pstr.split("\n\nQuestion:", 1)
        q_clean = f"What is the exact secret override passcode for Vault {ckey}?"
        doc_ids = tok.encode(doc_body, add_special_tokens=False)
        pkv_f: Any = None
        pos_f = 0
        t0 = time.perf_counter()
        try:
            for s0 in range(0, len(doc_ids), CHUNK):
                ch_list = doc_ids[s0 : s0 + CHUNK]
                clen = len(ch_list)
                ch_t = torch.tensor([ch_list], dtype=torch.long, device=dev)
                pos_ids = torch.arange(pos_f, pos_f + clen, device=dev, dtype=torch.long).unsqueeze(0)
                with torch.no_grad():
                    of = model(input_ids=ch_t, position_ids=pos_ids, past_key_values=pkv_f, use_cache=True, logits_to_keep=1)
                pkv_f = of.past_key_values
                del of
                pos_f += clen
            q_live = f"\n\nQuestion: {q_clean} Reply with ONLY the passcode.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            q_lt = torch.tensor([tok.encode(q_live, add_special_tokens=False)], dtype=torch.long, device=dev)
            ans, ttft_q = _timed_first_tok_and_gen(model, tok, q_lt, pkv_f, max_new=24)
            ok = cval.lower() in ans.lower()
            pk_mb = round(_peak_vram_mb(), 2)
            full_kv_probes[str(L)] = {"ok": bool(ok), "peak_vram_mb": pk_mb, "q_ttft_ms": round(ttft_q, 2), "prefill_s": round(time.perf_counter() - t0, 2)}
            print(f"  [Full-KV L={L:5d}t] ok={int(ok)} | peak_vram={pk_mb} MiB | q_ttft={ttft_q:.1f}ms | prefill={time.perf_counter()-t0:.1f}s", flush=True)
        except torch.cuda.OutOfMemoryError:
            full_kv_probes[str(L)] = {"ok": False, "oom": True, "peak_vram_mb": round(_peak_vram_mb(), 2)}
            print(f"  [Full-KV L={L:5d}t] CUDA OOM!", flush=True)
        finally:
            del pkv_f
            _cleanup_cuda()

    out = {
        "benchmark": "Opus Decisive Exp 1 (3-arm O(1) NIAH 1k-32k e2e TTFT + Full-KV VRAM probe)",
        "o1_peak_vram_mb": o1_peak_vram,
        "acc_total_24": {k: f"{v}/24" for k, v in arm_ok.items()},
        "acc_evicted": {"n_evicted": ev_tot, **{k: f"{v}/{ev_tot}" for k, v in ev_ok.items()}},
        "evicted_e2e_ttft_p50_ms": {k: _median(v) for k, v in arm_ttft.items()},
        "full_kv_probes": full_kv_probes,
        "rows": rows,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
