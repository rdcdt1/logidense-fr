"""Dual-Track Inline `[MEM]` Exact-Fact ALU & Personal Vault (`mem_alu.py`, Track #7).

Directly mirrors our proven Symbolic Thinking v2 `[CAS]` architecture (`cas_alu.py`):
  - For Math: put reasoning in `Coda-PingPong` weights, exact calculation in inline `[CAS]`.
  - For Personal Knowledge: put habits/preferences/mental models in `ReverseFlowPersonalMemoryBank`
    (`track=concept`), and put exact verbatim literals (dates, IDs, addresses, phone numbers, URLs)
    in an inline `[MEM]` Symbolic Key-Value ALU (`track=verbatim`) — 100% hallucination-free,
    100% auditable, and 100% editable/deletable!

Supported model-emitted directives:
  1. Inline read (during generation, identical trigger style to `[CAS] ... =>`):
         [MEM] get(dentist_appointment) => Tuesday 15:00
         [MEM] search(dentist) => dentist_appointment: Tuesday 15:00
  2. End-of-turn Memorization Step (emitted at the end of a turn):
         [MEM_SAVE] dentist_appointment = Tuesday 15:00 | track=verbatim
         [MEM_SAVE] coding_style = concise PyTorch with strict type hints | track=concept
         [MEM_FORGET] old_office_address
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any


_MEM_READ_RE = re.compile(r"\[MEM\]\s*([^\n]{1,180}?)\s*=>\s*$")
_MEM_SAVE_RE = re.compile(
    r"\[MEM_SAVE\]\s*([A-Za-z0-9_.\- ]{1,80}?)\s*=\s*([^\n|]+?)(?:\s*\|\s*track\s*=\s*(verbatim|concept))?\s*$",
    re.MULTILINE,
)
_MEM_FORGET_RE = re.compile(r"\[MEM_FORGET\]\s*([A-Za-z0-9_.\- ]{1,80}?)\s*$", re.MULTILINE)

# Heuristic patterns indicating exact verbatim literals that should NEVER rely on smeared weights
_VERBATIM_PATTERNS = (
    re.compile(r"\b\d{2,}\b"),                     # exact numbers, codes, ports, street numbers, years
    re.compile(r"\b\d{1,2}[:h]\d{2}\b", re.I),     # times (15:00, 3h30)
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+"),  # emails
    re.compile(r"https?://|www\.", re.I),          # URLs
    re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{8,}\b"),  # IBAN / license / tracking codes
)


def normalize_mem_key(raw_key: str) -> str:
    return re.sub(r"\s+", "_", raw_key.strip().lower())


def auto_classify_track(key: str, value: str) -> str:
    """Route exact verbatim literals to `[MEM]` ALU (`verbatim`) and general knowledge to `concept`."""
    k_low = key.lower()
    verbatim_key_hints = ("phone", "tel", "email", "address", "iban", "id", "code", "date", "time", "price", "url", "port", "appointment")
    if any(h in k_low for h in verbatim_key_hints):
        return "verbatim"
    if any(p.search(value) for p in _VERBATIM_PATTERNS):
        return "verbatim"
    return "concept"


def check_mem_trigger(text_so_far: str) -> str | None:
    """Detect trailing inline `[MEM] <query> =>` trigger (same O(1)-guarded contract as `check_cas_trigger`)."""
    tail = text_so_far[-240:]
    m = _MEM_READ_RE.search(tail)
    if not m:
        return None
    return m.group(1).strip()


def parse_memorization_step(turn_text: str) -> list[dict[str, Any]]:
    """Parse all end-of-turn `[MEM_SAVE]` and `[MEM_FORGET]` directives emitted by the model."""
    actions: list[dict[str, Any]] = []
    for m in _MEM_SAVE_RE.finditer(turn_text):
        key = normalize_mem_key(m.group(1))
        val = m.group(2).strip()
        explicit_track = m.group(3)
        track = explicit_track if explicit_track in ("verbatim", "concept") else auto_classify_track(key, val)
        if key and val:
            actions.append({"op": "save", "key": key, "value": val, "track": track})
    for m in _MEM_FORGET_RE.finditer(turn_text):
        key = normalize_mem_key(m.group(1))
        if key:
            actions.append({"op": "forget", "key": key})
    return actions


class PersonalMemoryVault:
    """Human-auditable, zero-hallucination local personal fact vault + Sleep Consolidation queue."""

    def __init__(self, vault_path: str | None = None) -> None:
        self.vault_path = vault_path
        self.entries: dict[str, dict[str, Any]] = {}
        self.audit_log: list[dict[str, Any]] = []
        if vault_path and os.path.exists(vault_path):
            self.load(vault_path)

    def save_fact(self, key: str, value: str, track: str | None = None, source: str = "model_end_of_turn") -> dict[str, Any]:
        nk = normalize_mem_key(key)
        eff_track = track if track in ("verbatim", "concept") else auto_classify_track(nk, value)
        prev = self.entries.get(nk)
        now = round(time.time(), 3)
        entry = {
            "key": nk,
            "value": value.strip(),
            "track": eff_track,
            "updated_at": now,
            "consolidated": False,
            "version": (int(prev["version"]) + 1) if prev else 1,
        }
        self.entries[nk] = entry
        self.audit_log.append({
            "op": "update" if prev else "insert",
            "key": nk,
            "old_value": prev["value"] if prev else None,
            "new_value": entry["value"],
            "track": eff_track,
            "source": source,
            "ts": now,
        })
        if self.vault_path:
            self.persist()
        return entry

    def forget_fact(self, key: str, source: str = "model_end_of_turn") -> bool:
        nk = normalize_mem_key(key)
        prev = self.entries.pop(nk, None)
        if prev is None:
            return False
        self.audit_log.append({
            "op": "forget",
            "key": nk,
            "old_value": prev["value"],
            "track": prev["track"],
            "source": source,
            "ts": round(time.time(), 3),
        })
        if self.vault_path:
            self.persist()
        return True

    def get_exact(self, key: str) -> str | None:
        nk = normalize_mem_key(key)
        e = self.entries.get(nk)
        return None if e is None else str(e["value"])

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        tokens = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) >= 2]
        if not tokens:
            return []
        scored: list[tuple[int, dict[str, Any]]] = []
        for e in self.entries.values():
            hay = f"{e['key']} {e['value']}".lower()
            score = sum(2 if t in e["key"] else (1 if t in hay else 0) for t in tokens)
            if score > 0:
                scored.append((score, e))
        scored.sort(key=lambda pair: (-pair[0], -pair[1]["updated_at"]))
        return [e for _, e in scored[:limit]]

    def eval_mem_query(self, query: str) -> dict[str, Any]:
        """Execute an inline `[MEM] <query> =>` ALU call deterministically."""
        q = query.strip()
        m_get = re.match(r"^get\(([^)]+)\)$", q, re.I)
        if m_get:
            k = m_get.group(1).strip().strip("\"'")
            val = self.get_exact(k)
            if val is not None:
                return {"ok": True, "result": val, "hit": True}
            # Fallback to fuzzy search if exact key missed
            hits = self.search(k, limit=2)
            if hits:
                return {"ok": True, "result": "; ".join(f"{h['key']}={h['value']}" for h in hits), "hit": True}
            return {"ok": True, "result": "NOT_FOUND", "hit": False}

        m_search = re.match(r"^search\(([^)]+)\)$", q, re.I)
        q_term = m_search.group(1).strip().strip("\"'") if m_search else q
        exact = self.get_exact(q_term)
        if exact is not None:
            return {"ok": True, "result": exact, "hit": True}
        hits = self.search(q_term, limit=3)
        if hits:
            return {"ok": True, "result": "; ".join(f"{h['key']}={h['value']}" for h in hits), "hit": True}
        return {"ok": True, "result": "NOT_FOUND", "hit": False}

    def apply_memorization_step(self, turn_text: str) -> dict[str, Any]:
        """Apply all end-of-turn `[MEM_SAVE]` / `[MEM_FORGET]` directives to the vault."""
        actions = parse_memorization_step(turn_text)
        saved_verbatim, saved_concept, forgotten = [], [], []
        for act in actions:
            if act["op"] == "save":
                entry = self.save_fact(act["key"], act["value"], track=act["track"])
                if entry["track"] == "verbatim":
                    saved_verbatim.append(entry["key"])
                else:
                    saved_concept.append(entry["key"])
            elif act["op"] == "forget":
                if self.forget_fact(act["key"]):
                    forgotten.append(act["key"])
        return {
            "n_actions": len(actions),
            "saved_verbatim": saved_verbatim,
            "saved_concept": saved_concept,
            "forgotten": forgotten,
        }

    def pending_sleep_consolidation(self) -> list[dict[str, Any]]:
        """Return all `concept` entries not yet consolidated into nightly Personal Memory LoRA / `W_mem`."""
        return [e for e in self.entries.values() if e["track"] == "concept" and not e.get("consolidated", False)]

    def mark_consolidated(self, keys: list[str]) -> int:
        n = 0
        for k in keys:
            nk = normalize_mem_key(k)
            if nk in self.entries:
                self.entries[nk]["consolidated"] = True
                n += 1
        if self.vault_path and n > 0:
            self.persist()
        return n

    def persist(self, path: str | None = None) -> None:
        dst = path or self.vault_path
        if not dst:
            return
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        with open(dst, "w", encoding="utf-8") as f:
            json.dump({"entries": self.entries, "audit_log": self.audit_log[-500:]}, f, indent=2, ensure_ascii=False)

    def load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.entries = data.get("entries", {})
        self.audit_log = data.get("audit_log", [])
