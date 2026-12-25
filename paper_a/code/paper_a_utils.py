"""Shared lightweight utilities for Paper A evaluation scripts."""
from __future__ import annotations

import copy
import gc
import math
import re
from typing import Any

import torch


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _peak_vram_mb() -> float:
    return round(float(torch.cuda.max_memory_allocated()) / (1024 ** 2), 1)


def _cur_vram_mb() -> float:
    return round(float(torch.cuda.memory_allocated()) / (1024 ** 2), 1)


def _exact_mcnemar_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def _check_exact_int_answer(text: str, expected_int_str: str) -> bool:
    exp = str(expected_int_str).strip()
    t = text or ""
    m_box = re.findall(r"\\boxed\{([^}]+)\}", t)
    if m_box:
        nums = re.findall(r"-?\d+", m_box[-1])
        if nums and nums[-1] == exp:
            return True
    nums_all = re.findall(r"(?<![A-Za-z0-9\-])(\d+)(?![A-Za-z0-9])", t)
    return bool(nums_all and (nums_all[-1] == exp or exp in nums_all[-3:]))


def _iter_cache_tensors(obj: Any):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, torch.Tensor):
                yield v
    elif isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, torch.Tensor):
                yield v


def _move_cache_field(obj: Any, device: str | torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device=device).clone()
    if isinstance(obj, list):
        return [
            v.detach().to(device=device).clone() if isinstance(v, torch.Tensor) else v
            for v in obj
        ]
    if isinstance(obj, dict):
        return {
            k: (v.detach().to(device=device).clone() if isinstance(v, torch.Tensor) else v)
            for k, v in obj.items()
        }
    return obj


def _clone_qwen35_cache(cache: Any, device: str | torch.device = "cpu") -> Any:
    """Deep-clone a Qwen3.5 DynamicCache (24 Gated-DeltaNet + 8 Full-Attn layers)."""
    out = copy.deepcopy(cache)
    for attr in ("conv_states", "recurrent_states", "key_cache", "value_cache"):
        val = getattr(out, attr, None)
        if val is not None:
            setattr(out, attr, _move_cache_field(val, device))
    if hasattr(out, "layers") and out.layers:
        for lyr in out.layers:
            for a in (
                "keys",
                "values",
                "conv_states",
                "recurrent_states",
                "conv_state",
                "recurrent_state",
            ):
                val = getattr(lyr, a, None)
                if val is not None:
                    setattr(lyr, a, _move_cache_field(val, device))
            if hasattr(lyr, "device") and lyr.device is not None:
                lyr.device = torch.device(device)
    return out


def _qwen35_cache_bytes(cache: Any) -> dict[str, int]:
    """Measure exact bytes split between Gated-DeltaNet recurrent/conv states and Full-Attn KV."""
    gdn_b = 0
    kv_b = 0
    for attr in ("conv_states", "recurrent_states"):
        for t in _iter_cache_tensors(getattr(cache, attr, None)):
            gdn_b += t.numel() * t.element_size()
    for attr in ("key_cache", "value_cache"):
        for t in _iter_cache_tensors(getattr(cache, attr, None)):
            kv_b += t.numel() * t.element_size()
    if hasattr(cache, "layers") and cache.layers:
        for lyr in cache.layers:
            for a in ("conv_states", "recurrent_states", "conv_state", "recurrent_state"):
                for t in _iter_cache_tensors(getattr(lyr, a, None)):
                    gdn_b += t.numel() * t.element_size()
            for a in ("keys", "values"):
                for t in _iter_cache_tensors(getattr(lyr, a, None)):
                    kv_b += t.numel() * t.element_size()
    return {
        "gdn_ssm_bytes": gdn_b,
        "full_attn_kv_bytes": kv_b,
        "total_bytes": gdn_b + kv_b,
    }


@torch.no_grad()
def _greedy_gen_qwen35(
    model: Any,
    tok: Any,
    input_ids: torch.Tensor,
    *,
    past_key_values: Any = None,
    max_new_tokens: int = 128,
) -> str:
    dev = (
        next(model.lm_head.buffers()).device
        if len(list(model.lm_head.buffers()))
        else next(model.parameters()).device
    )
    eos_raw = tok.eos_token_id
    eos_ids = (
        {int(eos_raw)}
        if isinstance(eos_raw, int)
        else {int(e) for e in (eos_raw or [])}
    )
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    pkv = past_key_values
    out = model(
        input_ids=input_ids.to(dev),
        past_key_values=pkv,
        use_cache=True,
        logits_to_keep=1,
    )
    pkv = out.past_key_values
    nxt = int(out.logits[0, -1, :].argmax().item())
    gen: list[int] = []
    for _ in range(int(max_new_tokens)):
        if nxt in eos_ids:
            break
        gen.append(nxt)
        step = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        out = model(
            input_ids=step,
            past_key_values=pkv,
            use_cache=True,
            logits_to_keep=1,
        )
        pkv = out.past_key_values
        nxt = int(out.logits[0, -1, :].argmax().item())
    return tok.decode(gen, skip_special_tokens=True).strip()


def _qwen35_device(model: Any) -> torch.device:
    for p in model.model.norm.parameters():
        return p.device
    return torch.device("cuda")
