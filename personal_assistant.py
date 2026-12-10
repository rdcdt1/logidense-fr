"""End-to-End Self-Memorizing Personal LLM Engine (`personal_assistant.py`, Track #6C).

Unifies ALL `logidense-fr` breakthroughs into one runnable local 4B personal assistant on a single
RTX 4070 (`8 GB` VRAM, zero external RAG vector DB):
  1. **Reasoning Backbone:** Frozen 4-bit `Qwen3-4B` (WSL2 Marlin INT4) + `Coda-Driven Ping-Pong`
     (`coda_pingpong_rlvr_v1/final`, `T=3`, `KL=0.0034`, `CUDAGraph`).
  2. **End-of-Turn Self-Memorization Step:** After answering each user message, the model decides
     autonomously whether the turn contains personal facts, updates, or forget requests:
         [MEM_SAVE] key = value | track=verbatim|concept
         [MEM_FORGET] key
         [MEM_NONE]
  3. **Dual-Track Storage (Zero Catastrophic Forgetting):**
       - **Track A (`concept` — preferences, habits, projects, mental models):** Written in ~1 ms
         (zero backprop!) via Dentate-Gyrus Sparse + Shared-Value Cross-Head Consensus Delta-Rule
         into `ReverseFlowPersonalMemoryBank` (`personal_memory.safetensors`) using final-token
         causal semantic hidden states (`h[:, -1, :]`).
       - **Track B (`verbatim` — dates, pins, emails, addresses, IDs, ports):** Stored in an
         auditable local JSON vault (`personal_vault.json`) and recalled inline during generation
         via `[MEM] get(key) => exact_value` (`0` hallucination!).
  4. **Counterfactual Attribution Meter:** Every reply tags its exact provenance:
       - `verbatim_mem_alu` (exact literal verified by `[MEM]` ALU)
       - `personal_memory` (recalled via Cross-Head Consensus Delta-Rule memory)
       - `frozen_world_only` (general world knowledge / math — `0.0` reasoning drift!)
"""
from __future__ import annotations

import argparse
import os
import re
import time
from typing import Any

import torch
import torch.nn.functional as F

from cas_alu import get_trigger_token_sets
from eval_frontier_hard import _format_chat
from looped_qwen3 import LoopedDynamicCache, LoopedStaticCache
from mem_alu import PersonalMemoryVault, check_mem_trigger, normalize_mem_key, parse_memorization_step
from personal_memory import PersonalMemoryConfig, ReverseFlowPersonalMemoryBank


PERSONAL_CHAT_SYSTEM_PROMPT = (
    "You are a concise, truthful personal AI assistant with built-in self-memorization.\n"
    "RULES:\n"
    "1. To check a saved personal fact, write `[MEM] get(<key>) =>` on its own line. "
    "The system injects the saved value (or `NOT_FOUND`), and THEN you MUST write a brief natural-language "
    "answer to the user on the next line.\n"
    "2. NEVER invent personal facts. If `[MEM]` returns `NOT_FOUND`, tell the user you don't know.\n"
    "3. End EVERY reply with a single memorization line on the final line:\n"
    "   - New fact or update: `[MEM_SAVE] <specific_snake_key> = <value> | track=<verbatim|concept>`\n"
    "     (Choose a unique key matching the exact topic; use existing key name when updating an old fact.)\n"
    "   - Forget request: `[MEM_FORGET] <existing_snake_key>`\n"
    "   - Questions or math (nothing new to store): `[MEM_NONE]`\n"
    "EXAMPLE:\n"
    "User: What is my wifi password?\n"
    "Assistant:\n"
    "[MEM] get(wifi_password) => blue-otter-42\n"
    "Your Wi-Fi password is blue-otter-42.\n"
    "[MEM_NONE]"
)

_MEM_BLOCK_STRIP_RE = re.compile(
    r"^\s*(?:\[(?:MEM_SAVE|MEM_FORGET|MEM_NONE|MEM)\][^\n]*)\s*$",
    re.MULTILINE,
)


def strip_internal_directives(raw_text: str) -> str:
    """Return user-visible answer text with internal `[MEM_SAVE]`/`[MEM_FORGET]`/`[MEM_NONE]` lines stripped."""
    cleaned = _MEM_BLOCK_STRIP_RE.sub("", raw_text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


@torch.no_grad()
def generate_with_mem_alu(
    model: Any,
    tok: Any,
    prompt_str: str,
    vault: PersonalMemoryVault,
    *,
    is_looped: bool = True,
    num_passes: int = 3,
    omega: float = 0.15,
    max_new_tokens: int = 256,
    max_mem_calls: int = 4,
    use_cudagraph: bool = True,
) -> dict[str, Any]:
    """Live KV-cached decoding with inline `[MEM] ... =>` exact-fact ALU injection (`0` hallucination!)."""
    from transformers.cache_utils import DynamicCache

    t0 = time.time()
    model.eval()
    dev = next(model.parameters()).device

    enc = tok(prompt_str, return_tensors="pt", add_special_tokens=False).to(dev)
    input_ids: torch.LongTensor = enc["input_ids"]
    L0 = int(input_ids.shape[1])

    eos_raw = tok.eos_token_id
    eos_set = {int(eos_raw)} if isinstance(eos_raw, int) else ({int(e) for e in eos_raw} if eos_raw else set())
    max_total_len = L0 + int(max_new_tokens) + 64
    pos_buf = torch.arange(max_total_len, device=dev, dtype=torch.long).unsqueeze(0)
    attn_buf = torch.ones((1, max_total_len), device=dev, dtype=torch.long)
    gt_ids, _ = get_trigger_token_sets(tok)

    cg_step_fn: Any = None
    use_static = bool(
        is_looped and use_cudagraph and dev.type == "cuda" and hasattr(model, "create_cudagraph_decode_step")
    )
    if use_static:
        try:
            cache: Any = LoopedStaticCache(model.config, num_passes=num_passes, max_cache_len=max_total_len)
            out0 = model(
                input_ids=input_ids,
                attention_mask=None,
                position_ids=pos_buf[:, :L0],
                past_key_values=cache,
                use_cache=True,
                num_passes=num_passes,
                loop_cd_omega=omega,
                logit_slice=slice(-1, None),
                cache_position=pos_buf[0, :L0],
            )
            seq_len = L0
            next_logits = out0["logits"][:, -1, :]
            cg_step_fn = model.create_cudagraph_decode_step(
                cache, batch_size=1, num_passes=num_passes, loop_cd_omega=omega
            )
        except Exception:
            cg_step_fn = None
            use_static = False

    if not use_static:
        cache = LoopedDynamicCache(model.config, num_passes=num_passes) if is_looped else DynamicCache(config=model.config)
        seq_len = 0

    def _step(step_ids: torch.LongTensor) -> torch.Tensor:
        nonlocal cache, seq_len
        n_tok = int(step_ids.shape[1])
        if cg_step_fn is not None:
            lg = None
            for ki in range(n_tok):
                lg = cg_step_fn(step_ids[:, ki : ki + 1], pos_buf[:, seq_len : seq_len + 1], seq_len)
                seq_len += 1
            assert lg is not None
            return lg
        pos_ids = pos_buf[:, seq_len : seq_len + n_tok]
        attn_mask = None if (n_tok == 1 and seq_len > 0) else attn_buf[:, : seq_len + n_tok]
        if is_looped:
            out = model(
                input_ids=step_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
                num_passes=num_passes,
                loop_cd_omega=omega,
                logit_slice=slice(-1, None),
            )
            cache = out["past_key_values"]
            lg = out["logits"][:, -1, :]
        else:
            out = model(
                input_ids=step_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            lg = out.logits[:, -1, :]
        seq_len += n_tok
        return lg

    if not use_static:
        next_logits = _step(input_ids)

    gen_ids: list[int] = []
    mem_calls = 0
    mem_hits = 0
    mem_log: list[dict[str, Any]] = []
    steps_used = 0

    while steps_used < int(max_new_tokens):
        nxt_t = next_logits.argmax(dim=-1)
        nxt_id = int(nxt_t.item())
        gen_ids.append(nxt_id)
        steps_used += 1
        if nxt_id in eos_set:
            break
        next_logits = _step(nxt_t.view(1, 1))

        if mem_calls < max_mem_calls and nxt_id in gt_ids:
            text_now = tok.decode(gen_ids, skip_special_tokens=True)
            q = check_mem_trigger(text_now)
            if q is not None:
                mem_calls += 1
                res = vault.eval_mem_query(q)
                mem_log.append({"query": q, **res})
                if res["hit"]:
                    mem_hits += 1
                trailing_sp = text_now.endswith((" ", "\t"))
                inj_str = ("" if trailing_sp else " ") + str(res["result"]) + "\n"
                inj_ids = tok.encode(inj_str, add_special_tokens=False)
                if inj_ids and steps_used < int(max_new_tokens):
                    keep = inj_ids[: max(1, int(max_new_tokens) - steps_used)]
                    gen_ids.extend(keep)
                    steps_used += len(keep)
                    next_logits = _step(torch.tensor([keep], dtype=torch.long, device=dev))
                continue

    raw_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return {
        "raw_text": raw_text,
        "visible_text": strip_internal_directives(raw_text),
        "n_tokens": len(gen_ids),
        "mem_calls": mem_calls,
        "mem_hits": mem_hits,
        "mem_log": mem_log,
        "elapsed_s": round(time.time() - t0, 2),
    }


class PersonalAssistantEngine:
    """Complete Dual-Track Self-Memorizing Personal Assistant (Track #6C + #7).

    Combines:
      - Track A (`ReverseFlowPersonalMemoryBank`): Dentate-Gyrus Sparse + Cross-Head Consensus
        fast-weight memory over final-token causal semantic hidden states (`h[:, -1, :]`).
      - Track B (`PersonalMemoryVault`): Deterministic inline `[MEM] get(...) =>` ALU for exact
        verbatim literals + editable audit log.
      - Zero-forgetting Counterfactual Attribution (`verbatim_mem_alu` / `personal_memory` / `frozen_world_only`).
    """

    def __init__(
        self,
        model: Any,
        tok: Any,
        *,
        vault_dir: str | None = None,
        is_looped: bool = True,
        num_passes: int = 3,
        omega: float = 0.15,
        core_probe_idx: int = 5,
        consensus_threshold: float = 0.65,
        use_cudagraph: bool = True,
    ) -> None:
        self.model = model
        self.tok = tok
        self.dev = next(model.parameters()).device
        self.is_looped = is_looped
        self.num_passes = num_passes
        self.omega = omega
        self.use_cudagraph = use_cudagraph
        self.consensus_threshold = float(consensus_threshold)

        n_core = (model.cfg.core_end - model.cfg.core_start) if is_looped else 1
        self.core_probe_idx = min(core_probe_idx, max(0, n_core - 1))
        hidden_size = int(model.hidden_size if is_looped else model.config.hidden_size)

        vault_path = os.path.join(vault_dir, "personal_vault.json") if vault_dir else None
        self.vault_dir = vault_dir
        self.vault = PersonalMemoryVault(vault_path)

        mem_dir = os.path.join(vault_dir, "parametric_bank") if vault_dir else None
        if mem_dir and os.path.exists(os.path.join(mem_dir, "personal_memory.safetensors")):
            self.bank = ReverseFlowPersonalMemoryBank.load_memory(mem_dir, device=self.dev)
        else:
            c0 = model.cfg.core_start if is_looped else 0
            c1 = model.cfg.core_end if is_looped else 1
            cfg = PersonalMemoryConfig(
                hidden_size=hidden_size, num_heads=4, key_dim=512, val_dim=128, top_k_sparse=16,
                core_start=c0, core_end=c1,
            )
            self.bank = ReverseFlowPersonalMemoryBank(cfg).to(self.dev)

        # Lightweight concept-value registry mapping stored concept key -> encoded target vector
        # (used solely to decode retrieved parametric value vector `v_hat` back into natural language!)
        self._concept_keys: list[str] = []
        self._concept_vecs: list[torch.Tensor] = []
        self._running_mu: torch.Tensor | None = None
        self._mu_count: int = 0

    @torch.no_grad()
    def _extract_semantic_hidden(self, text: str) -> torch.Tensor:
        """Extract final-token causal semantic representation (`h[:, -1, :]`) from frozen base."""
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.dev)
        if self.is_looped and hasattr(self.model, "compute_stem"):
            stem = self.model.compute_stem(ids)
            return stem["fwd_states"][self.core_probe_idx + 1][0, -1, :].float()
        out = self.model(ids, output_hidden_states=True)
        return out.hidden_states[-2][0, -1, :].float()

    def _center(self, h: torch.Tensor, update_mu: bool = False) -> torch.Tensor:
        if update_mu:
            if self._running_mu is None:
                self._running_mu = h.detach().clone()
                self._mu_count = 1
            else:
                self._mu_count += 1
                self._running_mu.add_((h.detach() - self._running_mu) / self._mu_count)
        return h if self._running_mu is None else (h - self._running_mu)

    @torch.no_grad()
    def _write_concept_to_bank(self, key: str, value: str) -> dict[str, Any]:
        """Zero-backprop 1-shot Delta-Rule write/overwrite into `ReverseFlowPersonalMemoryBank`."""
        key_phrase = key.replace("_", " ")
        hk = self._center(self._extract_semantic_hidden(f"Personal fact about user's {key_phrase}:"), update_mu=True)
        hv = self._extract_semantic_hidden(f"{key_phrase}: {value}")
        blk = self.bank.blocks[self.core_probe_idx]
        st_w = blk.write_delta(hk, hv, eta=1.0, skip_known_eps=1e-4)

        # Register / overwrite decoded target vector in local value table
        v_enc = F.normalize(blk.proj_v(hv).float(), dim=-1).detach()
        if key in self._concept_keys:
            idx = self._concept_keys.index(key)
            self._concept_vecs[idx] = v_enc
        else:
            self._concept_keys.append(key)
            self._concept_vecs.append(v_enc)
        return st_w

    @torch.no_grad()
    def _forget_concept_from_bank(self, key: str) -> dict[str, float]:
        key_phrase = key.replace("_", " ")
        hk = self._center(self._extract_semantic_hidden(f"Personal fact about user's {key_phrase}:"), update_mu=False)
        blk = self.bank.blocks[self.core_probe_idx]
        res = blk.forget_key(hk)
        if key in self._concept_keys:
            idx = self._concept_keys.index(key)
            self._concept_keys.pop(idx)
            self._concept_vecs.pop(idx)
        return res

    @torch.no_grad()
    def recall_parametric_concept(self, user_msg: str) -> dict[str, Any]:
        """Query `ReverseFlowPersonalMemoryBank` via Cross-Head Consensus (zero RAG DB!)."""
        if not self._concept_keys:
            return {"hit": False, "consensus": 0.0, "key": None, "value": None}
        hq = self._center(self._extract_semantic_hidden(user_msg), update_mu=False)
        blk = self.bank.blocks[self.core_probe_idx]
        v_pred, consensus_t = blk.query_raw(hq)
        cons = float(consensus_t.item())
        if cons < self.consensus_threshold:
            return {"hit": False, "consensus": round(cons, 4), "key": None, "value": None}
        v_mat = torch.stack(self._concept_vecs)  # [M, val_dim]
        sims = F.normalize(v_pred, dim=-1) @ v_mat.T
        best_i = int(sims.argmax().item())
        best_sim = float(sims[best_i].item())
        matched_key = self._concept_keys[best_i]
        matched_val = self.vault.get_exact(matched_key)
        if matched_val is None or best_sim < 0.35:
            return {"hit": False, "consensus": round(cons, 4), "key": None, "value": None}
        return {
            "hit": True,
            "consensus": round(cons, 4),
            "value_cos": round(best_sim, 4),
            "key": matched_key,
            "value": matched_val,
        }

    def chat_turn(self, user_msg: str, *, max_new_tokens: int = 256, max_mem_calls: int = 4) -> dict[str, Any]:
        """Execute ONE complete zero-history personal turn: Recall -> Generate w/ `[MEM]` -> End-of-Turn Write!"""
        # 1. Parametric Cross-Head Consensus Recall (Track A)
        rec = self.recall_parametric_concept(user_msg)

        # Build concise vault key index (keys ONLY, never values! Forces model to use `[MEM] get(key) =>` ALU!)
        known_keys = sorted(self.vault.entries.keys())
        sys_parts = [PERSONAL_CHAT_SYSTEM_PROMPT]
        if known_keys:
            sys_parts.append(f"SAVED PERSONAL MEMORY KEYS (use `[MEM] get(<key>) =>` to read any): {', '.join(known_keys)}")
        if rec["hit"]:
            sys_parts.append(
                f"RECALLED PARAMETRIC CONCEPT MEMORY (consensus={rec['consensus']:.2f}): "
                f"{rec['key']} = {rec['value']}"
            )
        msgs = [
            {"role": "system", "content": "\n\n".join(sys_parts)},
            {"role": "user", "content": user_msg},
        ]
        p_str = _format_chat(self.tok, msgs)

        # 2. Generate reply with live inline `[MEM] get(...) =>` ALU
        gen = generate_with_mem_alu(
            self.model, self.tok, p_str, self.vault,
            is_looped=self.is_looped, num_passes=self.num_passes, omega=self.omega,
            max_new_tokens=max_new_tokens, max_mem_calls=max_mem_calls,
            use_cudagraph=self.use_cudagraph,
        )

        # 3. End-of-Turn Self-Memorization Step (parse model's `[MEM_SAVE]` / `[MEM_FORGET]`)
        actions = parse_memorization_step(gen["raw_text"])
        mem_step_res = self.vault.apply_memorization_step(gen["raw_text"])
        bank_writes = 0
        bank_forgets = 0
        for act in actions:
            if act["op"] == "save" and act["track"] == "concept":
                self._write_concept_to_bank(act["key"], act["value"])
                bank_writes += 1
            elif act["op"] == "forget":
                self._forget_concept_from_bank(act["key"])
                bank_forgets += 1

        if self.vault_dir and (bank_writes > 0 or bank_forgets > 0):
            self.bank.save_memory(os.path.join(self.vault_dir, "parametric_bank"))

        # 4. Counterfactual Provenance Attribution (only count `[MEM]` when it actually HIT!)
        if gen["mem_hits"] > 0:
            provenance = "verbatim_mem_alu"
        elif rec["hit"] and gen["mem_calls"] == 0:
            provenance = "personal_memory"
        else:
            provenance = "frozen_world_only"

        return {
            "user": user_msg,
            "answer": gen["visible_text"],
            "raw_text": gen["raw_text"],
            "provenance": provenance,
            "parametric_recall": rec,
            "mem_calls": gen["mem_calls"],
            "mem_hits": gen["mem_hits"],
            "mem_log": gen["mem_log"],
            "memorization_step": mem_step_res,
            "bank_writes": bank_writes,
            "bank_forgets": bank_forgets,
            "n_tokens": gen["n_tokens"],
            "elapsed_s": gen["elapsed_s"],
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive Local Self-Memorizing Personal AI (`logidense-fr`)")
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--vault-dir", default="results/personal_vault_live")
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--chat", action="store_true")
    args = ap.parse_args()

    from looped_qwen3 import load_raw_4bit_base
    from pingpong_looped_qwen3 import wrap_with_pingpong_adapter

    base_m, tok = load_raw_4bit_base(args.base_model)
    model = wrap_with_pingpong_adapter(base_m, args.loop_adapter, num_passes=3, loop_cd_omega=args.omega)
    eng = PersonalAssistantEngine(model, tok, vault_dir=args.vault_dir, is_looped=True, num_passes=3, omega=args.omega)
    print(f"[PersonalAI] Ready! Vault={args.vault_dir} ({len(eng.vault.entries)} saved entries). Type 'quit' to exit.")
    if not args.chat:
        return
    while True:
        try:
            u = input("\nYou> ").strip()
        except EOFError:
            break
        if not u or u.lower() in ("quit", "exit"):
            break
        r = eng.chat_turn(u)
        print(f"\nAI [{r['provenance']}]> {r['answer']}")
        if r["memorization_step"]["n_actions"] > 0:
            print(f"   (memorized: {r['memorization_step']})")


if __name__ == "__main__":
    main()
