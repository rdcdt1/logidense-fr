"""Track C-1: Unified Persistent 3-Tier Cognitive Engine (`LogiDenseCognitiveEngine`).

Unifies ALL FOUR empirically verified pillars from Tracks S-1, M-50B, G-1..G-7, and F-2..F-3
into a single clean, persistent Wake/Sleep continual-learning runtime on a single 8 GB GPU:

  - **Core Looped Reasoner:** Frozen 4-bit `Qwen3-4B` + `Coda-PP-v1 (T=3, omega=0.15)`.
  - **Tier 1 — Wake Fast-Weight KV Bank (`AnalyticFastWeightKVBank`):**
      * `~220 ms` zero-backprop writes, `O(1)` entity-key temporal overwrites, Multi-Slot RoPE
        composition (`top_k <= 3`), lossless fidelity for dense multi-equation theorems (**Law #16**).
  - **Tier 2 — Sleep-Consolidated Parametric Neurogenesis (`GrowBeforeLoopController` + `GrowingNeuroLibrary`):**
      * Autonomous sleep consolidation promotes stable Tier-1 episodic/formula facts into compact
        sparse SwiGLU FFN + skip-connection bundles (`~2.7 MB` BF16 vs `~12.8 MB` KV -> `~4.7x` RAM
        compression, `~4 ms` routing, `0` KV prefix cost) and reclaims Tier-1 KV RAM.
      * Anti-Stale-Shadow Rule: Any fresh `wake_remember` update for an entity already consolidated
        in Tier-2 immediately retires the stale Tier-2 bundle so Tier-1 always serves the latest state!
  - **Tier 3 — Cold Episodic Archive (Inverted Rare-Entity Index / `51.20B`-Token NVMe Compatible):**
      * Passive `0 MB`-VRAM archive storing every ingested fact; on-demand recall hot-promotes
        cold facts back into Tier-1 Fast-Weight KV!
  - **Strict Cone-Gated Zero-Interference Routing (`0/41` FP, `0.000000` drift):**
      * Queries outside all 3 tiers execute frozen `Coda-PP-v1 (T=3)` completely untouched!
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from analytic_fast_weight_kv import AnalyticFastWeightKVBank, _extract_primary_entity
from eval_autonomous_self_growth import _extract_code_block, run_python_repl_auto_print
from eval_grow_before_loop import _fmt_knowledge_prompt
from eval_lockbox_v2 import _format_chat
from grow_before_loop import (
    GrowBeforeLoopController,
    GrowingNeuroLibrary,
    NeuroBundleConfig,
    NeuroNodeBundle,
    extract_rare_entity_keywords,
)


def _classify_fact_kind(fact_text: str) -> str:
    """Law #16 policy: dense multi-equation Olympiad theorems stay lossless in Tier-1 KV;
    compact episodic/formula facts consolidate into Tier-2 FFN+skip during sleep!
    """
    t = fact_text or ""
    low = t.lower()
    if "theorem " in low or "lemma " in low or len(t) >= 220 or t.count("=") >= 3:
        return "dense_theorem"
    return "episodic_fact"


@dataclass
class EngineRecord:
    entity_key: str
    fact_text: str
    kind: str            # "episodic_fact" or "dense_theorem"
    tier: str            # "tier1_kv", "tier2_ffn", "tier3_cold"
    keywords: list[str] = field(default_factory=list)
    version: int = 1
    access_count: int = 0
    ts: float = 0.0


class LogiDenseCognitiveEngine:
    """Unified Persistent 3-Tier Wake/Sleep Cognitive Engine on frozen `Qwen3-4B` + `Coda-PP-v1`."""

    def __init__(
        self,
        model: Any,
        tok: Any,
        *,
        num_passes: int = 3,
        loop_cd_omega: float = 0.15,
    ) -> None:
        self.model = model
        self.tok = tok
        self.num_passes = int(num_passes)
        self.loop_cd_omega = float(loop_cd_omega)
        self.hidden_size = int(getattr(model, "hidden_size", model.config.hidden_size))
        self.dev = next((model.causallm if hasattr(model, "causallm") else model).parameters()).device

        # Tier 1: Wake Fast-Weight KV Bank (zero-backprop, O(1) overwrite, Multi-Slot RoPE)
        self.tier1_kv = AnalyticFastWeightKVBank(
            model, anchor_layer=21, tau_cone=0.45, keyword_boost=0.45, num_passes=self.num_passes
        )
        # Tier 2: Sleep-Consolidated Parametric Neurogenesis (`Grow-Before-Loop`)
        self.tier2_lib = GrowingNeuroLibrary(hidden_size=self.hidden_size, anchor_layer=21)
        self.tier2_ctrl = GrowBeforeLoopController(model, self.tier2_lib)

        # Tier 3: Cold Episodic Inverted Archive (`0 MB` GPU VRAM; entity_key -> EngineRecord)
        self.records: dict[str, EngineRecord] = {}
        self.cold_inverted: dict[str, set[str]] = {}  # rare_keyword -> set[entity_key]

    def calibrate_global_mean(self, sample_texts: list[str]) -> None:
        hs = [self.tier2_ctrl.extract_content_anchor(t, self.tok) for t in sample_texts]
        mu = torch.stack(hs, dim=0).mean(dim=0)
        self.tier1_kv.set_global_mean(mu)
        self.tier2_lib.set_global_mean(mu)

    def _retire_tier2_entity(self, entity_key: str) -> bool:
        """Anti-Stale-Shadow Law: remove any obsolete Tier-2 bundle when an entity is updated at Wake time."""
        bid = f"t2_{entity_key}"
        if bid in self.tier2_lib.bundles:
            del self.tier2_lib.bundles[bid]
            self.tier2_lib.bundle_order = [x for x in self.tier2_lib.bundle_order if x != bid]
            self.tier2_lib._rebuild_anchor_index()
            return True
        return False

    def wake_remember(
        self,
        fact_text: str,
        *,
        kind: str = "auto",
        slot_key_override: str | None = None,
        archive_only: bool = False,
    ) -> dict[str, Any]:
        """Instant Wake Ingestion: `~220 ms` zero-backprop Tier-1 KV write + Tier-3 cold archival."""
        primary, kws = _extract_primary_entity(fact_text)
        ek = (slot_key_override or primary or f"fact_{len(self.records)}").lower()
        eff_kind = _classify_fact_kind(fact_text) if kind == "auto" else kind
        clean_kws = list(dict.fromkeys(([ek] + list(kws))))

        # Anti-stale-shadow: retire any older Tier-2 consolidated bundle for this entity!
        retired_t2 = self._retire_tier2_entity(ek)
        prev = self.records.get(ek)
        ver = (prev.version + 1) if prev is not None else 1

        # Always store latest authoritative version in Tier-3 cold inverted archive (< 0.1 ms, 0 VRAM!)
        rec = EngineRecord(
            entity_key=ek,
            fact_text=fact_text,
            kind=eff_kind,
            tier=("tier3_cold" if archive_only else "tier1_kv"),
            keywords=clean_kws,
            version=ver,
            access_count=0,
            ts=time.time(),
        )
        self.records[ek] = rec
        for kw in clean_kws:
            self.cold_inverted.setdefault(kw, set()).add(ek)

        if archive_only:
            # Evict from Tier-1 if previously present (explicit archival)
            if ek in self.tier1_kv.slots:
                del self.tier1_kv.slots[ek]
            return {"entity_key": ek, "kind": eff_kind, "tier": "tier3_cold", "version": ver, "retired_t2": retired_t2, "write_ms": 0.1}

        w_info = self.tier1_kv.write_fact(fact_text, self.tok, slot_key_override=ek)
        # Ensure clean keyword list on slot
        self.tier1_kv.slots[ek].keywords = clean_kws
        return {
            "entity_key": ek,
            "kind": eff_kind,
            "tier": "tier1_kv",
            "version": ver,
            "overwrote_t1": w_info["overwrote_existing"],
            "retired_t2": retired_t2,
            "write_ms": w_info["write_ms"],
            "slot_ram_mb": w_info["slot_ram_mb"],
        }

    def sleep_consolidate(
        self,
        *,
        compile_steps: int = 28,
        lr: float = 1.5e-3,
        loss_stop: float = 0.08,
        use_self_python: bool = True,
    ) -> dict[str, Any]:
        """Idle Sleep Cycle:
        - Promotes stable Tier-1 `episodic_fact` slots into compact Tier-2 FFN+skip `NeuroNodeBundle`s
          (`~2.7 MB` BF16 vs `~12.8 MB` KV) and evicts them from Tier-1 KV to reclaim RAM!
        - Respects **Law #16**: keeps `dense_theorem` slots lossless in Tier-1 Fast-Weight KV!
        """
        t0 = time.perf_counter()
        eos_id = self.tok.eos_token_id
        pad_id = int(self.tok.pad_token_id if self.tok.pad_token_id is not None else eos_id)

        promoted: list[str] = []
        kept_dense: list[str] = []
        ram_freed_mb = 0.0

        for ek in list(self.tier1_kv.slots.keys()):
            rec = self.records.get(ek)
            if rec is None:
                continue
            if rec.kind == "dense_theorem":
                kept_dense.append(ek)
                continue

            fact = rec.fact_text
            ent_disp = ek.upper() if "-" in ek else ek.capitalize()
            pairs_qa: list[tuple[str, str]] = [
                (f"What is the exact fact or constant for {ent_disp}?", fact),
                (f"State the rule and details for {ent_disp}.", fact),
            ]
            # Optional autonomous self-Python worked examples for formula rules (ZERO human examples!)
            if use_self_python and "=" in fact and any(c.isdigit() for c in fact):
                conv_ex = [
                    {
                        "role": "system",
                        "content": (
                            "Given a scientific rule/formula, write a tiny Python 3 script that evaluates the formula "
                            "at input=1 and input=2 and prints two lines:\n"
                            "EX1: <short question for input=1> || <concise calculation ending with Final answer: \\boxed{val1}>\n"
                            "EX2: <short question for input=2> || <concise calculation ending with Final answer: \\boxed{val2}>\n"
                            "Use Python arithmetic so all numbers are exact."
                        ),
                    },
                    {"role": "user", "content": f"Rule: {fact}"},
                ]
                ex_pstr = _format_chat(self.tok, conv_ex, disable_thinking=True) + "```python\n"
                ex_ids = torch.tensor([self.tok.encode(ex_pstr, add_special_tokens=False)], dtype=torch.long, device=self.dev)
                with torch.no_grad():
                    ex_out = self.model.generate(
                        input_ids=ex_ids, max_new_tokens=300, num_passes=self.num_passes, loop_cd_omega=0.0,
                        temperature=0.0, eos_token_id=eos_id, pad_token_id=pad_id, use_cudagraph=False,
                    )
                ex_code = _extract_code_block(self.tok.decode(ex_out[0, ex_ids.shape[1]:], skip_special_tokens=True), prefilled=True)
                ex_ok, ex_stdout = run_python_repl_auto_print(ex_code, timeout_s=5.0)
                if ex_ok:
                    clean_out = ex_stdout.replace("\x08oxed", "\\boxed")
                    for ln in clean_out.splitlines():
                        if "||" in ln:
                            lhs, rhs = ln.split("||", 1)
                            lhs = re.sub(r"^EX\d+:\s*", "", lhs.strip()).strip()
                            rhs = rhs.strip()
                            if len(lhs) >= 8 and len(rhs) >= 10:
                                pairs_qa.append((lhs, rhs))

            anc_vecs = []
            train_pairs: list[tuple[list[int], list[int]]] = []
            for q_tr, a_tr in pairs_qa[:4]:
                pstr = _fmt_knowledge_prompt(self.tok, q_tr)
                p_ids = self.tok.encode(pstr, add_special_tokens=False)
                c_ids = self.tok.encode(a_tr, add_special_tokens=False) + [int(eos_id)]
                train_pairs.append((p_ids, c_ids))
                h_c = self.tier2_ctrl.extract_content_anchor(q_tr, self.tok)
                anc_vecs.append(self.tier2_lib.center_and_normalize(h_c))

            auto_kws = list(dict.fromkeys(rec.keywords + extract_rare_entity_keywords(fact, max_kw=6)))
            n_lyrs = len(self.tier2_ctrl.layers)
            if n_lyrs >= 36:
                ffn_lyrs = [24, 28, 32]
                sk_edges = [[16, 30], [22, 34]]
            else:
                ffn_lyrs = [max(1, (2 * n_lyrs) // 3), max(2, n_lyrs - 2)]
                sk_edges = [[max(1, n_lyrs // 2 - 1), max(2, n_lyrs - 3)], [max(1, n_lyrs // 2), n_lyrs - 1]]
            bcfg = NeuroBundleConfig(
                bundle_id=f"t2_{ek}",
                mode="sleep_consolidated",
                hidden_size=self.hidden_size,
                ffn_layers=ffn_lyrs,
                n_neurons_per_layer=48 if n_lyrs >= 36 else 8,
                skip_edges=sk_edges,
                skip_rank=24 if n_lyrs >= 36 else 4,
                tau_cone=0.52,
                keyword_boost=0.45,
                keywords=auto_kws,
                meta={"entity_key": ek, "version": rec.version},
            )
            bundle = NeuroNodeBundle(bcfg)
            bundle.set_anchors(torch.stack(anc_vecs, dim=0))
            self.tier2_ctrl.compile_bundle_live(bundle, train_pairs, steps=compile_steps, lr=lr, loss_stop=loss_stop)
            self.tier2_lib.add_bundle(bundle)

            # Evict from Tier-1 KV to reclaim RAM!
            slot_obj = self.tier1_kv.slots.pop(ek, None)
            if slot_obj is not None:
                ram_freed_mb += slot_obj.bytes_ram / (1024 ** 2)
                self.tier1_kv.entity_to_slot = {k: v for k, v in self.tier1_kv.entity_to_slot.items() if v != ek}
            rec.tier = "tier2_ffn"
            promoted.append(ek)

        return {
            "promoted_to_tier2": promoted,
            "kept_lossless_in_tier1": kept_dense,
            "tier1_ram_freed_mb": round(ram_freed_mb, 2),
            "tier1_slots_remaining": len(self.tier1_kv.slots),
            "tier2_bundles_total": len(self.tier2_lib.bundle_order),
            "wall_s": round(time.perf_counter() - t0, 2),
        }

    def _lookup_tier3_cold(self, query: str) -> list[EngineRecord]:
        q_low = (query or "").lower()
        q_toks = set(re.findall(r"[a-z][a-z0-9_\-]{2,}", q_low))
        hits: dict[str, int] = {}
        for tok_w in q_toks:
            for ek in self.cold_inverted.get(tok_w, ()):
                hits[ek] = hits.get(ek, 0) + 1
        ranked = sorted(hits.items(), key=lambda kv: -kv[1])
        return [self.records[ek] for ek, _ in ranked[:3] if ek in self.records]

    @torch.no_grad()
    def answer(
        self,
        query: str,
        *,
        max_new_tokens: int = 160,
        top_k_kv: int = 3,
        allow_python_tool_on_tier2: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        """Strict Cone-Gated 3-Tier Cascade: Tier-1 KV -> Tier-2 Grown Weights -> Tier-3 Cold -> Frozen Coda-PP-v1."""
        t0 = time.perf_counter()
        q_anc = self.tier2_ctrl.extract_content_anchor(query, self.tok)
        eos_id = self.tok.eos_token_id
        pad_id = int(self.tok.pad_token_id if self.tok.pad_token_id is not None else eos_id)

        # 1. Check Tier-1 Wake Fast-Weight KV Bank (supports Multi-Slot RoPE composition & lossless theorems!)
        t1_matches = self.tier1_kv.route_multi(q_anc, query, top_k=top_k_kv)
        if t1_matches:
            slot_ids = [s.slot_id for s, _, _ in t1_matches]
            for sid in slot_ids:
                if sid in self.records:
                    self.records[sid].access_count += 1
            txt, info = self.tier1_kv.generate_with_multislot_kv_memory(
                query, self.tok, explicit_slot_ids=slot_ids, max_new_tokens=max_new_tokens,
                loop_cd_omega=self.loop_cd_omega,
            )
            return txt, {
                "tier_used": "tier1_kv",
                "activated": slot_ids,
                "route_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                **info,
            }

        # 2. Check Tier-2 Sleep-Consolidated Parametric FFN+Skip Bundles (`~4 ms`, 0 KV prefix cost!)
        t2_matches = self.tier2_lib.route(q_anc, query_text=query, top_k=1)
        if t2_matches:
            bid = t2_matches[0][0]
            ek = bid[3:] if bid.startswith("t2_") else bid
            if ek in self.records:
                self.records[ek].access_count += 1
            pstr = _fmt_knowledge_prompt(self.tok, query)
            ids = torch.tensor([self.tok.encode(pstr, add_special_tokens=False)], dtype=torch.long, device=self.dev)
            out_ids, rinfo = self.tier2_ctrl.generate_with_preloop_routing(
                ids, query_text=query, max_new_tokens=max_new_tokens,
                num_passes=self.num_passes, loop_cd_omega=self.loop_cd_omega,
                eos_token_id=eos_id, pad_token_id=pad_id, use_cudagraph=True, top_k=1, content_anchor=q_anc,
            )
            txt = self.tok.decode(out_ids[0, ids.shape[1]:], skip_special_tokens=True).strip()

            # Optional Grown-Weights -> Python REPL execution when query asks for numeric formula evaluation!
            used_py = False
            if allow_python_tool_on_tier2 and any(w in query.lower() for w in ("compute", "calculate", "evaluate", "find")) and re.search(r"\(\s*\d+\s*\)", query):
                ent_disp = ek.upper() if "-" in ek else ek.capitalize()
                rec_q = f"State the rule and details for {ent_disp}."
                rec_ids = torch.tensor([self.tok.encode(_fmt_knowledge_prompt(self.tok, rec_q), add_special_tokens=False)], dtype=torch.long, device=self.dev)
                h_rec = self.tier2_ctrl.extract_content_anchor(rec_q, self.tok)
                rec_out, _ = self.tier2_ctrl.generate_with_preloop_routing(
                    rec_ids, query_text=rec_q, max_new_tokens=96, num_passes=self.num_passes,
                    loop_cd_omega=self.loop_cd_omega, eos_token_id=eos_id, pad_token_id=pad_id,
                    use_cudagraph=True, top_k=1, content_anchor=h_rec,
                )
                recalled = self.tok.decode(rec_out[0, rec_ids.shape[1]:], skip_special_tokens=True).strip()
                py_msgs = [
                    {"role": "system", "content": "Write a 3-line Python 3 script evaluating the recalled formula for the requested input and call print(int(answer))."},
                    {"role": "user", "content": f"Recalled rule: {recalled}\nQuestion: {query}"},
                ]
                py_pstr = _format_chat(self.tok, py_msgs, disable_thinking=True) + "```python\n"
                py_ids = torch.tensor([self.tok.encode(py_pstr, add_special_tokens=False)], dtype=torch.long, device=self.dev)
                py_out = self.model.generate(
                    input_ids=py_ids, max_new_tokens=140, num_passes=self.num_passes, loop_cd_omega=0.0,
                    temperature=0.0, eos_token_id=eos_id, pad_token_id=pad_id, use_cudagraph=False,
                )
                py_code = _extract_code_block(self.tok.decode(py_out[0, py_ids.shape[1]:], skip_special_tokens=True), prefilled=True)
                py_ok, py_stdout = run_python_repl_auto_print(py_code, timeout_s=5.0)
                if py_ok and py_stdout:
                    ans_val = py_stdout.splitlines()[-1].strip()
                    txt = f"{recalled} Computed result: \\boxed{{{ans_val}}}"
                    used_py = True

            return txt, {
                "tier_used": "tier2_ffn_py" if used_py else "tier2_ffn",
                "activated": [bid],
                "route_ms": round(rinfo["route_ms"], 3),
            }

        # 3. Check Tier-3 Cold Episodic Archive -> On-Demand Hot-Promote into Tier-1 KV!
        cold_hits = self._lookup_tier3_cold(query)
        if cold_hits:
            promoted_ids: list[str] = []
            for rec in cold_hits:
                if rec.entity_key not in self.tier1_kv.slots:
                    self.tier1_kv.write_fact(rec.fact_text, self.tok, slot_key_override=rec.entity_key)
                    self.tier1_kv.slots[rec.entity_key].keywords = list(rec.keywords)
                    rec.tier = "tier1_kv"
                rec.access_count += 1
                promoted_ids.append(rec.entity_key)
            txt, info = self.tier1_kv.generate_with_multislot_kv_memory(
                query, self.tok, explicit_slot_ids=promoted_ids, max_new_tokens=max_new_tokens,
                loop_cd_omega=self.loop_cd_omega,
            )
            return txt, {
                "tier_used": "tier3_cold_promoted",
                "activated": promoted_ids,
                "route_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                **info,
            }

        # 4. Outside ALL 3 Cones -> Untouched Frozen Coda-PP-v1 (exact 0.000000 drift!)
        pstr = _fmt_knowledge_prompt(self.tok, query)
        ids = torch.tensor([self.tok.encode(pstr, add_special_tokens=False)], dtype=torch.long, device=self.dev)
        out_ids = self.model.generate(
            input_ids=ids, max_new_tokens=max_new_tokens, num_passes=self.num_passes,
            loop_cd_omega=self.loop_cd_omega, temperature=0.0,
            eos_token_id=eos_id, pad_token_id=pad_id, use_cudagraph=False,
        )
        txt = self.tok.decode(out_ids[0, ids.shape[1]:], skip_special_tokens=True).strip()
        return txt, {
            "tier_used": "frozen_base",
            "activated": [],
            "route_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def save_state(self, save_dir: str) -> dict[str, Any]:
        """Persist ALL 3 tiers (Tier-1 KV manifest, Tier-2 NeuroNodeBundle weights, Tier-3 cold records)."""
        os.makedirs(save_dir, exist_ok=True)
        manifest = {
            "records": {
                ek: {
                    "entity_key": r.entity_key, "fact_text": r.fact_text, "kind": r.kind,
                    "tier": r.tier, "keywords": r.keywords, "version": r.version,
                    "access_count": r.access_count, "ts": r.ts,
                }
                for ek, r in self.records.items()
            },
            "tier1_active_keys": list(self.tier1_kv.slots.keys()),
            "tier2_bundle_configs": {bid: b.cfg.to_dict() for bid, b in self.tier2_lib.bundles.items()},
        }
        with open(os.path.join(save_dir, "cognitive_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        t2_state = {
            "global_mean": self.tier2_lib.mean_vec.cpu() if self.tier2_lib.has_mean else None,
            "bundles": {bid: {k: v.cpu() for k, v in b.state_dict().items()} for bid, b in self.tier2_lib.bundles.items()},
            "anchors": {bid: b.anchors.cpu() for bid, b in self.tier2_lib.bundles.items()},
        }
        torch.save(t2_state, os.path.join(save_dir, "tier2_bundles.pt"))
        return {"saved_records": len(self.records), "saved_tier1": len(self.tier1_kv.slots), "saved_tier2": len(self.tier2_lib.bundles)}

    def load_state(self, save_dir: str) -> dict[str, Any]:
        """Restore persistent 3-tier cognitive state cleanly onto a fresh engine instance!"""
        with open(os.path.join(save_dir, "cognitive_manifest.json"), "r", encoding="utf-8") as f:
            manifest = json.load(f)
        t2_state = torch.load(os.path.join(save_dir, "tier2_bundles.pt"), map_location="cpu", weights_only=False)
        if t2_state.get("global_mean") is not None:
            self.tier1_kv.set_global_mean(t2_state["global_mean"])
            self.tier2_lib.set_global_mean(t2_state["global_mean"])

        self.records.clear()
        self.cold_inverted.clear()
        for ek, d in manifest["records"].items():
            rec = EngineRecord(**d)
            self.records[ek] = rec
            for kw in rec.keywords:
                self.cold_inverted.setdefault(kw, set()).add(ek)

        # Restore Tier-2 compiled FFN+skip weights directly from disk (0 retraining!)
        for bid, cfg_d in manifest["tier2_bundle_configs"].items():
            bcfg = NeuroBundleConfig(**cfg_d)
            b = NeuroNodeBundle(bcfg)
            b.load_state_dict({k: v for k, v in t2_state["bundles"][bid].items() if k != "anchors"}, strict=False)
            b.set_anchors(t2_state["anchors"][bid])
            self.tier2_lib.add_bundle(b)

        # Re-hydrate active Tier-1 Fast-Weight KV slots in ~220ms/slot!
        for ek in manifest.get("tier1_active_keys", []):
            rec = self.records.get(ek)
            if rec is not None:
                self.tier1_kv.write_fact(rec.fact_text, self.tok, slot_key_override=ek)
                self.tier1_kv.slots[ek].keywords = list(rec.keywords)

        return {"loaded_records": len(self.records), "loaded_tier1": len(self.tier1_kv.slots), "loaded_tier2": len(self.tier2_lib.bundles)}

    def telemetry(self) -> dict[str, Any]:
        t1_ram = sum(s.bytes_ram for s in self.tier1_kv.slots.values()) / (1024 ** 2)
        t2_st = self.tier2_lib.stats()
        return {
            "tier1_kv_slots": len(self.tier1_kv.slots),
            "tier1_kv_ram_mb": round(t1_ram, 2),
            "tier2_ffn_bundles": t2_st["n_bundles"],
            "tier2_ffn_ram_mb": t2_st["library_cpu_mb"],
            "tier3_cold_records": len(self.records),
        }
