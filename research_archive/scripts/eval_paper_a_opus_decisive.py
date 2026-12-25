"""Decisive Opus-Review Experiments (`eval_paper_a_opus_decisive.py`).

Runs three decisive controlled experiments on `Qwen3.5-4B` (RTX 4070 8 GiB, offline):
  1. Exp 1: 4-Arm End-to-End `1k..32k` NIAH (`n=24`) comparing:
     - `svd_r2_spill` (`<= 2.88 MiB` SVD r=2 INT8 CPU slot)
     - `kv_only_spill` (`~1.43 MiB` 8L KV only, zeroed GDN)
     - `raw_text_spill` (`~200 B` UTF-8 line prepended to query & re-prefilled)
     - `full_kv_baseline` (un-evicted `Qwen3.5-4B` Full O(L) KV + actual peak GPU VRAM at 32k)
     Measuring TRUE end-to-end query TTFT (slot load/decompress + question prefill to 1st token).
  2. Exp 2: High-Power `n=30` Long-Document SVD Sweep (`L = 512, 1024, 2048` x 10 docs = 30)
     testing `exact_fp32`, `svd_r4_int8`, `svd_r2_int8`, and `gdn_zeroed` (0-GDN) with paired
     McNemar p-values + end-to-end long-prefix TTFT vs raw-text prefill.
  3. Exp 3: Untruncated `app30` WITHOUT `"Answer concisely."` at `max_new_tokens=512`
     comparing `full_prefill`, `svd_r2_int8`, and `gdn_zeroed`.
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

from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_qwen35_kvfree_cognitive import _clone_qwen35_cache, _greedy_gen_qwen35, _qwen35_cache_bytes, _qwen35_device
from eval_qwen35_o1_32k_selective_m1 import _extract_codes_and_rare_entities, _write_svd_r2_slot
from eval_qwen35_o1_window import _FILLER_SENTENCES, _build_niah_prompt, _evict_full_attn_kv
from eval_qwen35_svd_pareto_n100 import _build_100_probes, _grade_probe, _zero_gdn_states_in_cache
from fast_qwen35_engine import load_fast_qwen35_marlin
from qwen35_deltanet_svd import compress_qwen35_cache_svd, decompress_slot_to_qwen35_cache


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return round(0.5 * (s[n // 2 - 1] + s[n // 2]) if n % 2 == 0 else s[n // 2], 2)


def _paired(a: list[bool], b: list[bool]) -> dict[str, Any]:
    w = sum(1 for x, y in zip(a, b) if x and not y)
    l = sum(1 for x, y in zip(a, b) if y and not x)
    return {"wins": w, "losses": l, "mcnemar_p": round(_exact_mcnemar_p(w, l), 6)}


@torch.no_grad()
def _timed_first_tok_and_gen(model: Any, tok: Any, q_t: torch.Tensor, pkv: Any, max_new: int = 24) -> tuple[str, float]:
    """Measure CUDA-synchronized query forward to 1st generated token (ms), then finish greedy decode."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=q_t, past_key_values=pkv, use_cache=True, logits_to_keep=1)
    nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    gen_ids = [int(nxt.item())]
    cur_pkv = out.past_key_values
    eos_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    for _ in range(max_new - 1):
        if gen_ids[-1] in eos_ids:
            break
        o2 = model(input_ids=nxt, past_key_values=cur_pkv, use_cache=True, logits_to_keep=1)
        nxt = torch.argmax(o2.logits[:, -1, :], dim=-1, keepdim=True)
        cur_pkv = o2.past_key_values
        gen_ids.append(int(nxt.item()))
    txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return txt, ttft_ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--out", default="results/intelligence/paper_a_opus_decisive.json")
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

    # =========================================================================
    # EXP 3 FIRST (fast): Untruncated app30 WITHOUT "Answer concisely." @ 512t
    # =========================================================================
    print("\n=== [Exp 3: Untruncated app30 WITHOUT 'Answer concisely.' @ max_new=512] ===", flush=True)
    app_probes = [p for p in _build_100_probes() if p["kind"] == "app"]
    e3_full, e3_r2, e3_gdn0 = [], [], []
    e3_tf, e3_tr, e3_tg = [], [], []
    e3_rows = []
    for pr in app_probes:
        pref = (
            "<|im_start|>system\n"
            "Authoritative current episodic memory (report ONLY the latest state if updated):\n"
            f"{pr['fact']}<|im_end|>\n"
        )
        q_str = f"<|im_start|>user\n{pr['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        full_ids = torch.tensor([tok.encode(pref + q_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        pf = _greedy_gen_qwen35(model, tok, full_ids, past_key_values=None, max_new_tokens=512)
        ok_f = _grade_probe(pr, pf)
        tf = len(tok.encode(pf, add_special_tokens=False))
        e3_full.append(bool(ok_f)); e3_tf.append(tf)

        p_ids = torch.tensor([tok.encode(pref, add_special_tokens=False)], dtype=torch.long, device=dev)
        q_ids = torch.tensor([tok.encode(q_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        with torch.no_grad():
            o = model(input_ids=p_ids, use_cache=True, logits_to_keep=1)
        tmpl = _clone_qwen35_cache(o.past_key_values, device="cpu")
        sl_r2 = compress_qwen35_cache_svd(o.past_key_values, slot_id=f"nc512_{pr['id']}", rank=2, quant="int8", keep_conv=True, keep_kv=True)
        c_g0 = _clone_qwen35_cache(o.past_key_values, device=dev)
        _zero_gdn_states_in_cache(c_g0)
        del o

        c_r2 = decompress_slot_to_qwen35_cache(sl_r2, tmpl, device=dev, drop_kv=False)
        pr2 = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_r2, max_new_tokens=512)
        ok_r = _grade_probe(pr, pr2)
        tr = len(tok.encode(pr2, add_special_tokens=False))
        e3_r2.append(bool(ok_r)); e3_tr.append(tr)
        del c_r2, tmpl, sl_r2

        pg0 = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_g0, max_new_tokens=512)
        ok_g = _grade_probe(pr, pg0)
        tg = len(tok.encode(pg0, add_special_tokens=False))
        e3_gdn0.append(bool(ok_g)); e3_tg.append(tg)
        del c_g0

        e3_rows.append({"id": pr["id"], "gold": pr["gold"], "full_ok": bool(ok_f), "full_toks": tf,
                        "r2_ok": bool(ok_r), "r2_toks": tr, "gdn0_ok": bool(ok_g), "gdn0_toks": tg})

    print(
        f"  [Exp 3 @ 512t] full={sum(e3_full)}/30 (avg {sum(e3_tf)/30:.1f}t) | "
        f"svd_r2={sum(e3_r2)}/30 (avg {sum(e3_tr)/30:.1f}t) | gdn0={sum(e3_gdn0)}/30 (avg {sum(e3_tg)/30:.1f}t)",
        flush=True,
    )
    _cleanup_cuda()

    # =========================================================================
    # EXP 2: High-Power n=30 Long-Document SVD Sweep (L=512,1024,2048 x 10)
    # =========================================================================
    print("\n=== [Exp 2: n=30 Long-Document SVD Sweep (exact, r=4, r=2, gdn_zeroed)] ===", flush=True)
    sent_lens = [len(tok.encode(s + " ", add_special_tokens=False)) for s in _FILLER_SENTENCES]
    e2_exact, e2_r4, e2_r2, e2_g0 = [], [], [], []
    e2_ttft_raw, e2_ttft_r2 = {512: [], 1024: [], 2048: []}, {512: [], 1024: [], 2048: []}
    e2_rows = []
    prefixes = ["ALPHA", "BRAVO", "CYBER", "DELTA", "EMBER", "FROST", "GAMMA", "HELIX", "IONIC", "JUPTR"]
    for L_doc in (512, 1024, 2048):
        for idx_d in range(10):
            depth = 0.10 + 0.085 * idx_d
            ckey = f"LD{L_doc}_{idx_d}"
            cval = f"{prefixes[idx_d]}-{217 + L_doc // 4 + idx_d * 37}"
            needle = f"CRITICAL ARCHIVE RECORD: The secret override passcode for Vault {ckey} is {cval}."
            pref_hdr = "<|im_start|>system\nArchive Document:\n"
            budget = max(32, L_doc - len(tok.encode(pref_hdr + needle + "\n<|im_end|>\n", add_special_tokens=False)))
            before_tok = int(budget * depth)
            b_parts, a_parts = [], []
            acc, si = 0, idx_d * 5 + (L_doc // 256)
            while acc < before_tok:
                b_parts.append(_FILLER_SENTENCES[si % len(_FILLER_SENTENCES)])
                acc += sent_lens[si % len(sent_lens)]
                si += 1
            acc = 0
            while acc < (budget - before_tok):
                a_parts.append(_FILLER_SENTENCES[si % len(_FILLER_SENTENCES)])
                acc += sent_lens[si % len(sent_lens)]
                si += 1
            doc_str = pref_hdr + " ".join(b_parts) + f"\n{needle}\n" + " ".join(a_parts) + "\n<|im_end|>\n"
            q_str = (
                f"<|im_start|>user\nWhat is the exact secret override passcode for Vault {ckey}? Reply with ONLY the passcode.<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            doc_ids = torch.tensor([tok.encode(doc_str, add_special_tokens=False)], dtype=torch.long, device=dev)
            q_ids = torch.tensor([tok.encode(q_str, add_special_tokens=False)], dtype=torch.long, device=dev)
            actual_L = int(doc_ids.shape[1])

            # Prefill doc (also time raw doc + query end-to-end TTFT on first 3 of each length)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                o_doc = model(input_ids=doc_ids, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            doc_pf_ms = (time.perf_counter() - t0) * 1000.0

            tmpl = _clone_qwen35_cache(o_doc.past_key_values, device="cpu")
            sl_r4 = compress_qwen35_cache_svd(o_doc.past_key_values, slot_id=f"ld4_{ckey}", rank=4, quant="int8", keep_conv=True, keep_kv=True)
            sl_r2 = compress_qwen35_cache_svd(o_doc.past_key_values, slot_id=f"ld2_{ckey}", rank=2, quant="int8", keep_conv=True, keep_kv=True)

            # 1) exact_fp32
            c_ex = _clone_qwen35_cache(o_doc.past_key_values, device=dev)
            ans_ex, q_ms_ex = _timed_first_tok_and_gen(model, tok, q_ids, c_ex, max_new=24)
            ok_ex = cval.lower() in ans_ex.lower()
            e2_exact.append(bool(ok_ex))
            e2_ttft_raw[L_doc].append(doc_pf_ms + q_ms_ex)
            del c_ex

            # 2) gdn_zeroed
            c_g0 = _clone_qwen35_cache(o_doc.past_key_values, device=dev)
            _zero_gdn_states_in_cache(c_g0)
            del o_doc
            ans_g0, _ = _timed_first_tok_and_gen(model, tok, q_ids, c_g0, max_new=24)
            ok_g0 = cval.lower() in ans_g0.lower()
            e2_g0.append(bool(ok_g0))
            del c_g0

            # 3) svd_r4_int8
            c_r4 = decompress_slot_to_qwen35_cache(sl_r4, tmpl, device=dev, drop_kv=False)
            ans_r4, _ = _timed_first_tok_and_gen(model, tok, q_ids, c_r4, max_new=24)
            ok_r4 = cval.lower() in ans_r4.lower()
            e2_r4.append(bool(ok_r4))
            del c_r4, sl_r4

            # 4) svd_r2_int8 (timed end-to-end: decompress + query first token!)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c_r2 = decompress_slot_to_qwen35_cache(sl_r2, tmpl, device=dev, drop_kv=False)
            torch.cuda.synchronize()
            dec_ms = (time.perf_counter() - t0) * 1000.0
            ans_r2, q_ms_r2 = _timed_first_tok_and_gen(model, tok, q_ids, c_r2, max_new=24)
            ok_r2 = cval.lower() in ans_r2.lower()
            e2_r2.append(bool(ok_r2))
            e2_ttft_r2[L_doc].append(dec_ms + q_ms_r2)
            del c_r2, sl_r2, tmpl

            e2_rows.append({"target_L": L_doc, "actual_L": actual_L, "depth": round(depth, 2), "gold": cval,
                            "exact": bool(ok_ex), "r4": bool(ok_r4), "r2": bool(ok_r2), "gdn0": bool(ok_g0)})
            _cleanup_cuda()
        print(
            f"  [Exp 2 L={L_doc:4d}t (n=10)] exact={sum(r['exact'] for r in e2_rows[-10:])}/10 | "
            f"r4={sum(r['r4'] for r in e2_rows[-10:])}/10 | r2={sum(r['r2'] for r in e2_rows[-10:])}/10 | "
            f"gdn0={sum(r['gdn0'] for r in e2_rows[-10:])}/10 | "
            f"e2e_TTFT raw={_median(e2_ttft_raw[L_doc]):.1f}ms vs r2={_median(e2_ttft_r2[L_doc]):.1f}ms",
            flush=True,
        )

    print(
        f"  [Exp 2 TOTAL n=30] exact={sum(e2_exact)}/30 | r4={sum(e2_r4)}/30 | r2={sum(e2_r2)}/30 | "
        f"gdn0={sum(e2_g0)}/30 | gdn0_vs_exact={_paired(e2_g0, e2_exact)} | r2_vs_gdn0={_paired(e2_r2, e2_g0)}",
        flush=True,
    )

    # =========================================================================
    # EXP 1: 4-Arm End-to-End 1k..32k NIAH (n=24) with TRUE End-to-End Query TTFT
    # =========================================================================
    print("\n=== [Exp 1: 4-Arm 1k..32k NIAH (svd_r2 vs kv_only vs raw_text vs full_kv)] ===", flush=True)
    lengths = [1024, 2048, 4096, 8192, 16384, 32768]
    depths = [0.15, 0.40, 0.65, 0.90]
    S_TOK, W_TOK, CHUNK = 64, 512, 256

    arm_ok = {"svd_r2": 0, "kv_only": 0, "raw_text": 0, "full_kv": 0}
    arm_ttft: dict[str, list[float]] = {"svd_r2": [], "kv_only": [], "raw_text": [], "full_kv": []}
    e1_rows = []
    full_kv_peak_vram_by_L: dict[int, float] = {}

    for li, L in enumerate(lengths):
        torch.cuda.reset_peak_memory_stats()
        for di, df in enumerate(depths):
            ckey = f"V{li}{di}"
            cval = f"ORBIT-{613 + li * 109 + di * 31}"
            pstr, _ = _build_niah_prompt(tok, L, df, ckey, cval)
            doc_body, _ = pstr.split("\n\nQuestion:", 1)
            q_clean = f"What is the exact secret override passcode for Vault {ckey}?"
            doc_ids = tok.encode(doc_body, add_special_tokens=False)
            L_doc = len(doc_ids)

            # A) O(1) streaming pass ONCE to produce the evicted salient line & spill bank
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
                # Arm 1: svd_r2_spill (decompress + query first token)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                c_r2 = decompress_slot_to_qwen35_cache(matched["slot"], matched["tmpl"], device=dev, drop_kv=False)
                torch.cuda.synchronize()
                d_ms = (time.perf_counter() - t0) * 1000.0
                a1, q1 = _timed_first_tok_and_gen(model, tok, q_t, c_r2, max_new=24)
                ttft1 = d_ms + q1
                del c_r2

                # Arm 2: kv_only_spill (8L KV H2D load + zero GDN + query first token)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                c_kv = _clone_qwen35_cache(matched["tmpl"], device=dev)
                _zero_gdn_states_in_cache(c_kv)
                torch.cuda.synchronize()
                kv_ms = (time.perf_counter() - t0) * 1000.0
                a2, q2 = _timed_first_tok_and_gen(model, tok, q_t, c_kv, max_new=24)
                ttft2 = kv_ms + q2
                del c_kv

                # Arm 3: raw_text_spill (prepend raw UTF-8 line to query & prefill to first token!)
                raw_prompt = (
                    "<|im_start|>system\n"
                    "Recalled archive excerpt (answer with exact verbatim value):\n"
                    f"{matched['text'].strip()}\n<|im_end|>\n" + q_fmt
                )
                raw_t = torch.tensor([tok.encode(raw_prompt, add_special_tokens=False)], dtype=torch.long, device=dev)
                a3, ttft3 = _timed_first_tok_and_gen(model, tok, raw_t, None, max_new=24)

                evicted_hit = True
            else:
                # Needle still in live O(1) window: all 3 spill arms answer directly from live pkv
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
                arm_ttft["svd_r2"].append(ttft1)
                arm_ttft["kv_only"].append(ttft2)
                arm_ttft["raw_text"].append(ttft3)
            spill_bank.clear()
            _cleanup_cuda()

            # Arm 4: full_kv_baseline (un-evicted Qwen3.5-4B Full O(L) KV)
            pkv_f: Any = None
            pos_f = 0
            for s0 in range(0, L_doc, CHUNK):
                ch_list = doc_ids[s0 : s0 + CHUNK]
                clen = len(ch_list)
                ch_t = torch.tensor([ch_list], dtype=torch.long, device=dev)
                pos_ids = torch.arange(pos_f, pos_f + clen, device=dev, dtype=torch.long).unsqueeze(0)
                with torch.no_grad():
                    of = model(input_ids=ch_t, position_ids=pos_ids, past_key_values=pkv_f, use_cache=True, logits_to_keep=1)
                pkv_f = of.past_key_values
                pos_f += clen
            q_live = f"\n\nQuestion: {q_clean} Reply with ONLY the passcode.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            q_lt = torch.tensor([tok.encode(q_live, add_special_tokens=False)], dtype=torch.long, device=dev)
            a4, ttft4 = _timed_first_tok_and_gen(model, tok, q_lt, pkv_f, max_new=24)
            ok4 = cval.lower() in a4.lower()
            arm_ok["full_kv"] += int(ok4)
            arm_ttft["full_kv"].append(ttft4)
            del pkv_f
            _cleanup_cuda()

            e1_rows.append({
                "L": L, "depth": df, "gold": cval, "evicted_spill": evicted_hit,
                "svd_r2_ok": bool(ok1), "kv_only_ok": bool(ok2), "raw_text_ok": bool(ok3), "full_kv_ok": bool(ok4),
                "ttft_svd_r2_ms": round(ttft1, 2), "ttft_kv_only_ms": round(ttft2, 2),
                "ttft_raw_text_ms": round(ttft3, 2), "ttft_full_kv_ms": round(ttft4, 2),
            })

        full_kv_peak_vram_by_L[L] = round(_peak_vram_mb(), 2)
        print(
            f"  [Exp 1 L={L:5d}t] svd_r2={sum(r['svd_r2_ok'] for r in e1_rows[-4:])}/4 | "
            f"kv_only={sum(r['kv_only_ok'] for r in e1_rows[-4:])}/4 | "
            f"raw_text={sum(r['raw_text_ok'] for r in e1_rows[-4:])}/4 | "
            f"full_kv={sum(r['full_kv_ok'] for r in e1_rows[-4:])}/4 | "
            f"full_kv_peak_vram={full_kv_peak_vram_by_L[L]} MiB",
            flush=True,
        )

    out = {
        "benchmark": "Opus Decisive Experiments (4-arm 1k-32k NIAH e2e TTFT + n=30 long-doc SVD + app30@512t no-concise)",
        "exp1_4arm_niah_32k": {
            "n": 24,
            "acc": {k: f"{v}/24" for k, v in arm_ok.items()},
            "evicted_e2e_ttft_p50_ms": {k: _median(v) for k, v in arm_ttft.items()},
            "full_kv_peak_vram_mb_by_L": full_kv_peak_vram_by_L,
            "rows": e1_rows,
        },
        "exp2_longdoc_n30": {
            "n": 30,
            "exact_ok": sum(e2_exact), "r4_ok": sum(e2_r4), "r2_ok": sum(e2_r2), "gdn0_ok": sum(e2_g0),
            "gdn0_vs_exact": _paired(e2_g0, e2_exact),
            "r2_vs_exact": _paired(e2_r2, e2_exact),
            "r2_vs_gdn0": _paired(e2_r2, e2_g0),
            "e2e_ttft_p50_ms_by_L": {
                str(L): {"raw_doc_plus_q": _median(e2_ttft_raw[L]), "svd_r2_dec_plus_q": _median(e2_ttft_r2[L])}
                for L in (512, 1024, 2048)
            },
            "rows": e2_rows,
        },
        "exp3_app30_no_concise_512t": {
            "n": 30,
            "full_ok": sum(e3_full), "full_avg_toks": round(sum(e3_tf) / 30.0, 2),
            "r2_ok": sum(e3_r2), "r2_avg_toks": round(sum(e3_tr) / 30.0, 2),
            "gdn0_ok": sum(e3_gdn0), "gdn0_avg_toks": round(sum(e3_tg) / 30.0, 2),
            "r2_vs_full": _paired(e3_r2, e3_full),
            "gdn0_vs_full": _paired(e3_gdn0, e3_full),
            "rows": e3_rows,
        },
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
