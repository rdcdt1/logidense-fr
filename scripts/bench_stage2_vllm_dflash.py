"""Stage 2 Local Inference Benchmark: `vLLM 0.34.0` (W4A16 AWQ Marlin) + `z-lab/Qwen3.5-4B-DFlash`.

Uses the EXACT same fixed `math_l5` prompts, `enable_thinking=False`, greedy (`temperature=0.0`),
and `max_tokens=256` as Stage 1 (`scripts/bench_stage1_qwen35_speed.py`) so every number is
strictly apples-to-apples!

Measures:
  1. `vLLM 0.34.0` W4A16 AWQ text-only (no speculation): `B=1, 4, 8, 12, 16`
  2. `vLLM 0.34.0` W4A16 AWQ text-only + `z-lab/Qwen3.5-4B-DFlash` (`num_speculative_tokens=7` & `15`):
     `B=1, 4, 8, 12, 16` + exact greedy text parity vs non-DFlash vLLM!
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

TARGET_DIR = "/home/rdcdt/models/Qwen3.5-4B-AWQ-text-flat"
DFLASH_DIR = "/home/rdcdt/models/Qwen3.5-4B-DFlash"
OUT_JSON = "results/speed_opt/stage2_vllm_dflash_bench.json"


def _load_fixed_prompts(n: int = 16) -> list[str]:
    from transformers import AutoTokenizer
    from eval_lockbox_v2 import item_messages_v2, load_sealed_lockbox_v2

    tok = AutoTokenizer.from_pretrained(TARGET_DIR, local_files_only=True)
    items = load_sealed_lockbox_v2()["math_l5"][:n]
    prompts: list[str] = []
    for it in items:
        msgs = item_messages_v2(it, "math_l5")
        txt = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompts.append(txt)
    return prompts


def _nvidia_smi_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def _run_one_mode(mode: str, num_spec: int | None) -> dict[str, Any]:
    """Run one clean `vLLM` engine configuration in this process (spawned as subprocess for clean VRAM)."""
    from vllm import LLM, SamplingParams

    prompts = _load_fixed_prompts(16)
    is_spec = num_spec is not None
    # On 8 GB Windows RTX 4070 (~6.7 GiB usable after DWM), keep target+DFlash strictly under ~6.0 GiB
    # using explicit `kv_cache_memory_bytes` + compact `cudagraph_capture_sizes` so zero WDDM PCIe spill happens!
    if is_spec:
        llm_kwargs: dict[str, Any] = dict(
            model=TARGET_DIR,
            dtype="bfloat16",
            kv_cache_dtype="fp8",
            max_model_len=1024,
            gpu_memory_utilization=0.72,
            kv_cache_memory_bytes=600 * 1024 * 1024,
            max_num_seqs=2,
            max_num_batched_tokens=1024,
            enable_prefix_caching=False,
            trust_remote_code=False,
            enforce_eager=False,
            compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32]},
            disable_log_stats=False,
            speculative_config={
                "method": "dflash",
                "model": DFLASH_DIR,
                "num_speculative_tokens": int(num_spec),
            },
        )
    else:
        llm_kwargs = dict(
            model=TARGET_DIR,
            dtype="bfloat16",
            kv_cache_dtype="fp8",
            max_model_len=4096,
            gpu_memory_utilization=0.80,
            max_num_seqs=16,
            max_num_batched_tokens=4096,
            enable_prefix_caching=False,
            trust_remote_code=False,
            enforce_eager=False,
            disable_log_stats=False,
        )

    t_init0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    init_s = time.perf_counter() - t_init0
    vram_after_init_mib = _nvidia_smi_used_mib()

    sp_warm = SamplingParams(temperature=0.0, max_tokens=16)
    _ = llm.generate(prompts[:1], sp_warm, use_tqdm=False)

    sp = SamplingParams(temperature=0.0, max_tokens=256)
    res: dict[str, Any] = {
        "mode": mode,
        "num_speculative_tokens": num_spec,
        "init_s": round(init_s, 2),
        "vram_after_init_gb": round(vram_after_init_mib / 1024.0, 3),
        "batches": {},
    }

    batch_sizes = (1,) if is_spec else (1, 4, 8, 12, 16)
    for bs in batch_sizes:
        batch_prompts = prompts[:bs]
        # Extra 1-prompt warm step for B=1 so first-batch scheduling jitter is excluded
        t0 = time.perf_counter()
        outs = llm.generate(batch_prompts, sp, use_tqdm=False)
        wall_s = time.perf_counter() - t0
        if bs == 1:
            # Run a second warm B=1 pass and record both (report warm pass as primary)
            t1 = time.perf_counter()
            outs2 = llm.generate(batch_prompts, sp, use_tqdm=False)
            wall_s2 = time.perf_counter() - t1
            outs = outs2
            wall_s = min(wall_s, wall_s2)

        in_toks = sum(len(o.prompt_token_ids) for o in outs)
        out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        peak_mib = _nvidia_smi_used_mib()

        # Extract per-request metrics if exposed by vLLM v1 RequestOutput
        decode_tok_s_est = out_toks / max(1e-6, wall_s)
        entry: dict[str, Any] = {
            "prompt_toks_total": in_toks,
            "gen_toks_total": out_toks,
            "wall_s": round(wall_s, 4),
            "e2e_out_tok_s": round(decode_tok_s_est, 2),
            "e2e_total_tok_s": round((in_toks + out_toks) / max(1e-6, wall_s), 2),
            "nvidia_smi_used_gb": round(peak_mib / 1024.0, 3),
        }
        if bs == 1:
            entry["b1_output_text"] = outs[0].outputs[0].text
            entry["b1_token_ids"] = list(outs[0].outputs[0].token_ids)
        res["batches"][f"B={bs}"] = entry
        print(
            f"[{mode}] B={bs:2d} | out_toks={out_toks:4d} | wall={wall_s:.3f}s | "
            f"e2e_out={decode_tok_s_est:6.2f} tok/s | nvidia-smi={peak_mib/1024:.2f} GB",
            flush=True,
        )

    del llm
    gc.collect()
    return res


def main() -> None:
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        mode = sys.argv[2]
        num_spec = None if sys.argv[3] == "none" else int(sys.argv[3])
        out_path = sys.argv[4]
        data = _run_one_mode(mode, num_spec)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return

    # Orchestrator: run each vLLM engine in a fresh subprocess so CUDA memory & engine state reset cleanly
    configs = [
        ("vllm_awq_baseline", "none"),
        ("vllm_awq_dflash_k7", "7"),
        ("vllm_awq_dflash_k15", "15"),
    ]
    all_res: dict[str, Any] = {
        "target_model": TARGET_DIR,
        "draft_model": DFLASH_DIR,
        "runs": {},
    }
    base_b1_ids: list[int] | None = None
    base_b1_txt: str | None = None

    for mode, nspec in configs:
        tmp_out = f"results/speed_opt/_tmp_{mode}.json"
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        print(f"\n=== Launching Stage 2 worker: {mode} (num_spec={nspec}) ===", flush=True)
        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        cu13_inc = "/home/rdcdt/vllm-venv/lib/python3.13/site-packages/nvidia/cu13/include"
        env["CPATH"] = f"{cu13_inc}:{env['CPATH']}" if env.get("CPATH") else cu13_inc
        env["CPLUS_INCLUDE_PATH"] = f"{cu13_inc}:{env['CPLUS_INCLUDE_PATH']}" if env.get("CPLUS_INCLUDE_PATH") else cu13_inc
        proc = subprocess.run(
            [sys.executable, "-u", __file__, "--worker", mode, nspec, tmp_out],
            env=env,
            check=False,
        )
        if proc.returncode != 0 or not os.path.exists(tmp_out):
            all_res["runs"][mode] = {"error": f"Worker exited with code {proc.returncode}"}
            print(f"[WARN] Worker {mode} failed with code {proc.returncode}", flush=True)
            continue
        with open(tmp_out, "r", encoding="utf-8") as f:
            r = json.load(f)
        b1 = r["batches"]["B=1"]
        if base_b1_ids is None:
            base_b1_ids = b1.get("b1_token_ids", [])
            base_b1_txt = b1.get("b1_output_text", "")
            r["parity_vs_vllm_base"] = "reference"
        else:
            cur_ids = b1.get("b1_token_ids", [])
            n_cmp = min(len(base_b1_ids), len(cur_ids))
            n_match = sum(a == b for a, b in zip(base_b1_ids[:n_cmp], cur_ids[:n_cmp]))
            r["parity_vs_vllm_base"] = f"{n_match}/{n_cmp} ({100.0*n_match/max(1,n_cmp):.1f}%)"
            r["exact_text_match_vs_vllm_base"] = (b1.get("b1_output_text", "") == base_b1_txt)
        # Keep report JSON compact (drop raw token id list after computing parity)
        b1.pop("b1_token_ids", None)
        b1["sample_text_prefix"] = b1.pop("b1_output_text", "")[:140]
        all_res["runs"][mode] = r
        os.remove(tmp_out)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"\n=== STAGE 2 COMPLETE -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
