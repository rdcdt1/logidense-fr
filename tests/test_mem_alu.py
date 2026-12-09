"""0-GPU CPU verification suite for Dual-Track Inline `[MEM]` ALU & Personal Vault (`mem_alu.py`)."""
from __future__ import annotations

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mem_alu import (
    PersonalMemoryVault,
    auto_classify_track,
    check_mem_trigger,
    parse_memorization_step,
)


def test_auto_track_routing_and_triggers() -> None:
    # Exact literals -> verbatim; conceptual habits -> concept
    assert auto_classify_track("dentist_appointment", "Tuesday 15:00") == "verbatim"
    assert auto_classify_track("office_code", "Door pin is 7382") == "verbatim"
    assert auto_classify_track("contact", "alice@example.com") == "verbatim"
    assert auto_classify_track("coding_style", "concise PyTorch with explicit type hints") == "concept"
    assert auto_classify_track("learning_preference", "prefers concrete math analogies before code") == "concept"

    # Inline trigger matches `[MEM] ... =>` identically to `[CAS]`
    assert check_mem_trigger("Let me check.\n[MEM] get(dentist_appointment) =>") == "get(dentist_appointment)"
    assert check_mem_trigger("No trigger here => 5") is None
    print("[PASS] test_auto_track_routing_and_triggers")


def test_end_of_turn_memorization_vault_overwrite_forget_and_sleep_queue() -> None:
    with tempfile.TemporaryDirectory() as td:
        vpath = os.path.join(td, "personal_vault.json")
        v = PersonalMemoryVault(vpath)

        turn1 = (
            "Got it, I'll remember that!\n"
            "[MEM_SAVE] dentist_appointment = Tuesday 15:00\n"
            "[MEM_SAVE] coding_style = concise PyTorch with strict type hints\n"
            "[MEM_SAVE] current_city = Paris | track=concept\n"
        )
        res1 = v.apply_memorization_step(turn1)
        assert res1["saved_verbatim"] == ["dentist_appointment"]
        assert set(res1["saved_concept"]) == {"coding_style", "current_city"}

        # Inline read works deterministically with zero hallucination
        r_dent = v.eval_mem_query("get(dentist_appointment)")
        assert r_dent["ok"] and r_dent["hit"] and r_dent["result"] == "Tuesday 15:00"
        r_miss = v.eval_mem_query("get(nonexistent_secret)")
        assert r_miss["ok"] and not r_miss["hit"] and r_miss["result"] == "NOT_FOUND"

        # Update/overwrite + forget in turn 2
        turn2 = (
            "Updated!\n"
            "[MEM_SAVE] current_city = Lyon | track=concept\n"
            "[MEM_FORGET] dentist_appointment\n"
        )
        res2 = v.apply_memorization_step(turn2)
        assert res2["forgotten"] == ["dentist_appointment"]
        assert v.get_exact("current_city") == "Lyon"
        assert v.get_exact("dentist_appointment") is None

        # Sleep consolidation queue contains ONLY unconsolidated `concept` items
        pending = v.pending_sleep_consolidation()
        assert {e["key"] for e in pending} == {"coding_style", "current_city"}
        v.mark_consolidated(["coding_style"])
        assert {e["key"] for e in v.pending_sleep_consolidation()} == {"current_city"}

        # Disk persistence roundtrip
        v2 = PersonalMemoryVault(vpath)
        assert v2.get_exact("current_city") == "Lyon"
        assert len(v2.audit_log) >= 5

    print("[PASS] test_end_of_turn_memorization_vault_overwrite_forget_and_sleep_queue")


if __name__ == "__main__":
    test_auto_track_routing_and_triggers()
    test_end_of_turn_memorization_vault_overwrite_forget_and_sleep_queue()
    print("\nALL DUAL-TRACK [MEM] ALU & PERSONAL VAULT CPU TESTS PASSED!")
