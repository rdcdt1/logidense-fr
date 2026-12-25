"""Coda-Driven Ping-Pong (`D -> R -> F -> C`) for Hybrid Gated-DeltaNet `Qwen3.5-4B` (`qwen35_pingpong.py`, Track #5).

Standalone subclass of `PingPongLoopedQwen3` tailored for `Qwen3_5ForCausalLM` (32 layers:
24 `linear_attention` Gated-DeltaNet layers + 8 `full_attention` layers, `hidden=2560`):
  1. Attaches `PassGatedLoRALinear` cleanly to BOTH layer types:
       - `linear_attention` layers: `linear_attn.in_proj_qkv`, `linear_attn.out_proj`, `mlp.(up_proj, down_proj)`
       - `full_attention` layers: `self_attn.(q_proj, k_proj, v_proj, o_proj)`, `mlp.(up_proj, down_proj)`
  2. Builds both `"full_attention"` (`create_causal_mask`) and `"linear_attention"`
     (`create_recurrent_attention_mask`) masks + 3-D mRoPE `position_ids` (`[3, B, L]`) for `rotary_emb`.
  3. Reuses `LoopedDynamicCache` so every Ping-Pong pass (`F_0`, `R_1`, `F_2`) owns an isolated
     `DynamicCache` containing BOTH its per-pass Gated-DeltaNet recurrent SSM states AND its
     full-attention KV caches!
  4. Includes `load_qwen35_marlin_text_base()` — zero-disk GPU Marlin INT4 loader that strips
     `model.visual.*` and `mtp.*` from the multimodal `Qwen3.5-4B` checkpoint, loading pure
     text-only `Qwen3_5ForCausalLM` in ~2.4 GB VRAM on an 8 GB RTX 4070!
"""
from __future__ import annotations

import json
import os
from typing import Any

import safetensors.torch as st
import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask

from looped_qwen3 import (
    CrossPassMixer,
    PassGatedLoRALinear,
    WorkspaceEntry,
    _MASK_ACCEPTS_CACHE_POSITION,
)
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


def _get_recurrent_mask_fn() -> Any:
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import create_recurrent_attention_mask
        return create_recurrent_attention_mask
    except Exception:
        return None


class Qwen35PingPongLooped(PingPongLoopedQwen3):
    """Hybrid Gated-DeltaNet + Full-Attention Coda-Driven Ping-Pong wrapper for `Qwen3_5ForCausalLM`."""

    _disable_cudagraph: bool = True

    def generate(self, *args: Any, **kwargs: Any) -> torch.LongTensor:
        kwargs["use_cudagraph"] = False
        return super().generate(*args, **kwargs)

    def __init__(self, base_causallm: nn.Module, cfg: PingPongConfig | None = None) -> None:
        tmp_causallm = base_causallm.get_base_model() if hasattr(base_causallm, "get_base_model") else base_causallm
        nl = int(tmp_causallm.config.num_hidden_layers)
        if cfg is None:
            # Default balanced span on 32-layer Qwen3.5-4B: layers 10..19 (8 linear_attn + 2 full_attn)
            c0 = max(1, nl // 3)
            c1 = min(nl - 1, max(c0 + 1, c0 + max(1, (nl * 10) // 32)))
            cfg = PingPongConfig(
                core_start=c0,
                core_end=c1,
                num_passes=3,
                max_passes=5,
                t_max=5,
                entry_rank=28,
                mixer_rank=18,
                rev_mixer_rank=18,
                coda_feedback=True,
                coda_fb_rank=24,
                lora_rank=16,
                lora_alpha=32.0,
                lora_targets="routing_and_out",
                coda_lora_rank=16,
                coda_lora_layers=min(6, nl - c1),
            )
        elif not isinstance(cfg, PingPongConfig):
            cfg = PingPongConfig.from_dict(cfg.to_dict())

        # Temporarily bypass `LoopedQwen3.__init__`'s hardcoded `layer.self_attn` LoRA loop by
        # running `super().__init__` with lora_rank=0, coda_lora_rank=0, then attaching hybrid LoRAs!
        saved_lora_rank = cfg.lora_rank
        saved_coda_rank = cfg.coda_lora_rank
        init_cfg = PingPongConfig.from_dict(cfg.to_dict())
        init_cfg.lora_rank = 0
        init_cfg.coda_lora_rank = 0
        super().__init__(base_causallm, cfg=init_cfg)

        cfg.lora_rank = saved_lora_rank
        cfg.coda_lora_rank = saved_coda_rank
        self.cfg = cfg

        dev = next(self.causallm.parameters()).device
        max_ep = cfg.max_extra_passes if cfg.per_pass_conditioning else 0

        # Attach PassGatedLoRALinear cleanly across BOTH `linear_attention` and `full_attention` layers
        self.core_loras = []
        full_attn_targets = ("q_proj", "k_proj", "v_proj", "o_proj") if cfg.lora_targets == "routing_and_out" else ("o_proj",)
        lin_attn_targets = ("in_proj_qkv", "out_proj") if cfg.lora_targets == "routing_and_out" else ("out_proj",)
        mlp_targets = ("up_proj", "down_proj") if cfg.lora_targets == "routing_and_out" else ("down_proj",)

        if cfg.lora_rank > 0:
            for lid in range(cfg.core_start, cfg.core_end):
                layer = self.qwen_model.layers[lid]
                ltype = getattr(layer, "block_type", self.config.layer_types[lid])
                if ltype == "linear_attention" and hasattr(layer, "linear_attn"):
                    for nm in lin_attn_targets:
                        if hasattr(layer.linear_attn, nm):
                            w = PassGatedLoRALinear(getattr(layer.linear_attn, nm), cfg.lora_rank, cfg.lora_alpha, max_ep).to(dev)
                            setattr(layer.linear_attn, nm, w)
                            self.core_loras.append(w)
                elif hasattr(layer, "self_attn"):
                    for nm in full_attn_targets:
                        if hasattr(layer.self_attn, nm):
                            w = PassGatedLoRALinear(getattr(layer.self_attn, nm), cfg.lora_rank, cfg.lora_alpha, max_ep).to(dev)
                            setattr(layer.self_attn, nm, w)
                            self.core_loras.append(w)
                for nm in mlp_targets:
                    if hasattr(layer.mlp, nm):
                        w = PassGatedLoRALinear(getattr(layer.mlp, nm), cfg.lora_rank, cfg.lora_alpha, max_ep).to(dev)
                        setattr(layer.mlp, nm, w)
                        self.core_loras.append(w)

        self.coda_loras = []
        if cfg.coda_lora_rank > 0 and cfg.coda_lora_layers > 0:
            coda_first = max(cfg.core_end, self.num_layers - cfg.coda_lora_layers)
            for lid in range(coda_first, self.num_layers):
                layer = self.qwen_model.layers[lid]
                ltype = getattr(layer, "block_type", self.config.layer_types[lid])
                pairs: list[tuple[Any, str]] = [(layer.mlp, "down_proj")]
                if ltype == "linear_attention" and hasattr(layer, "linear_attn"):
                    pairs.insert(0, (layer.linear_attn, "out_proj"))
                elif hasattr(layer, "self_attn"):
                    pairs.insert(0, (layer.self_attn, "o_proj"))
                for parent, nm in pairs:
                    if hasattr(parent, nm):
                        w = PassGatedLoRALinear(getattr(parent, nm), cfg.coda_lora_rank, cfg.lora_alpha, max_extra_passes=0).to(dev)
                        setattr(parent, nm, w)
                        self.coda_loras.append(w)

        self._set_core_lora_active(False)
        self._set_coda_lora_active(False)

    def _prepare_masks_and_pos(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.LongTensor | None,
        past_cache: Any | None,
        cache_position: torch.LongTensor | None = None,
    ) -> tuple[dict[str, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor], torch.LongTensor]:
        if position_ids is None:
            past_seen = int(past_cache.get_seq_length()) if past_cache is not None else 0
            text_pos = (
                torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device, dtype=torch.long) + past_seen
            ).unsqueeze(0).expand(inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_pos = position_ids[0]
        elif position_ids.ndim == 3:
            text_pos = position_ids[0]
        else:
            text_pos = position_ids

        # Qwen3.5 mRoPE expects [3, B, L]
        mrope_pos = text_pos.unsqueeze(0).expand(3, -1, -1)

        mask_kwargs: dict[str, Any] = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past_cache,
            "position_ids": text_pos,
        }
        if cache_position is not None and _MASK_ACCEPTS_CACHE_POSITION:
            mask_kwargs["cache_position"] = cache_position

        rec_fn = _get_recurrent_mask_fn()
        causal_mask_mapping: dict[str, torch.Tensor | None] = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": (rec_fn(**mask_kwargs) if rec_fn is not None else attention_mask),
        }
        position_embeddings = self.qwen_model.rotary_emb(inputs_embeds, mrope_pos)
        return causal_mask_mapping, position_embeddings, text_pos


def load_qwen35_marlin_text_base(
    model_dir: str,
    *,
    group_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> tuple[nn.Module, Any]:
    """Zero-disk GPU Marlin INT4 loader for text-only `Qwen3_5ForCausalLM` (strips vision & MTP).

    Reads `model.language_model.*` tensors directly from the multimodal `Qwen3.5-4B` shards on
    disk, quantizes eligible `nn.Linear` layers on GPU via `MarlinInt4Linear`, and keeps the
    entire 32-layer hybrid backbone under ~2.5 GB VRAM!
    """
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from marlin_qwen3 import MarlinLinear, _ensure_vllm_marlin, quantize_linear_weight_to_marlin

    if device.startswith("cuda"):
        _ensure_vllm_marlin()

    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    tcfg = Qwen3_5TextConfig(**raw_cfg.get("text_config", raw_cfg))
    tcfg.dtype = dtype

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(tcfg)

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(index_path, "r", encoding="utf-8") as f:
        wmap: dict[str, str] = json.load(f)["weight_map"]

    shard_to_keys: dict[str, list[tuple[str, str]]] = {}
    for src_k, shard in wmap.items():
        if src_k.startswith("model.language_model."):
            dst_k = "model." + src_k[len("model.language_model."):]
        elif src_k == "lm_head.weight":
            dst_k = src_k
        else:
            continue  # Skip vision encoder (`model.visual.*`) & `mtp.*`
        shard_to_keys.setdefault(shard, []).append((src_k, dst_k))

    # Materialize meta params/buffers cleanly
    dev = torch.device(device)
    quantized_names: set[str] = set()
    state_target: dict[str, torch.Tensor] = {}

    def _set_submod(root: nn.Module, dotted: str, new_mod: nn.Module) -> None:
        parts = dotted.split(".")
        parent = root
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], new_mod)

    for shard, pairs in shard_to_keys.items():
        shard_path = os.path.join(model_dir, shard)
        with st.safe_open(shard_path, framework="pt", device="cpu") as f:
            for src_k, dst_k in pairs:
                w = f.get_tensor(src_k)
                # Quantize decoder layer nn.Linear weights with K%128==0 and N%64==0 on CUDA
                if (
                    dst_k.startswith("model.layers.")
                    and dst_k.endswith(".weight")
                    and w.ndim == 2
                    and device.startswith("cuda")
                    and (w.shape[1] % 128 == 0)
                    and (w.shape[0] % 64 == 0)
                    and (w.shape[1] % group_size == 0)
                ):
                    mod_name = dst_k[:-len(".weight")]
                    out_f, in_f = int(w.shape[0]), int(w.shape[1])
                    ml = MarlinLinear(
                        in_f, out_f, group_size=group_size, has_zp=True, has_bias=False, dtype=dtype
                    ).to(dev)
                    qw, sc, qz, _ = quantize_linear_weight_to_marlin(
                        w.to(device=dev, dtype=dtype),
                        group_size=group_size,
                        has_zp=True,
                        mse_grid=8,
                        scale_dtype=dtype,
                    )
                    ml.qweight.copy_(qw)
                    ml.scales.copy_(sc)
                    ml.qzeros.copy_(qz)
                    _set_submod(model, mod_name, ml)
                    quantized_names.add(dst_k)
                else:
                    state_target[dst_k] = w.to(device=dev, dtype=(torch.float32 if w.dtype == torch.float32 else dtype))

    # Materialize remaining unquantized tensors + tie lm_head <-> embed_tokens
    for name, mod in model.named_modules():
        for pname, p in list(mod.named_parameters(recurse=False)):
            full = f"{name}.{pname}" if name else pname
            if full in quantized_names:
                continue
            if full in state_target:
                setattr(mod, pname, nn.Parameter(state_target[full], requires_grad=False))
            elif p.is_meta:
                if full == "lm_head.weight" and "model.embed_tokens.weight" in state_target:
                    setattr(mod, pname, nn.Parameter(state_target["model.embed_tokens.weight"], requires_grad=False))
                else:
                    setattr(mod, pname, nn.Parameter(torch.zeros(p.shape, device=dev, dtype=dtype), requires_grad=False))
        for bname, b in list(mod.named_buffers(recurse=False)):
            full = f"{name}.{bname}" if name else bname
            if full in state_target:
                mod.register_buffer(bname, state_target[full])
            elif b is not None and b.is_meta:
                mod.register_buffer(bname, torch.zeros(b.shape, device=dev, dtype=b.dtype))

    # Re-instantiate rotary_emb cleanly on target device (buffers not saved in safetensors)
    re_mod = model.model.rotary_emb
    model.model.rotary_emb = type(re_mod)(config=tcfg).to(dev)
    if getattr(tcfg, "tie_word_embeddings", True):
        model.lm_head.weight = model.model.embed_tokens.weight
    model.eval()
    return model, tok
